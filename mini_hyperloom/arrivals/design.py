"""Separate the offered arrival rate from the in-flight HTTP limit."""

from __future__ import annotations

from pathlib import Path

from ..quant.design import SLO_US, cache_for, protocol
from ..quant.models import kv_bytes
from ..repack.design import BIG, PAIR, args_for
from ..repack.design import contract as loader_contract
from ..serving.runner import read
from ..spec import digest, file_hash
from .inputs import COUNTS, prompts

RATES = {"32-awq": (6, 10, 13, 16, 19), "72-awq": (2, 4, 6, 8, 10)}
WINDOW = 1024
SLOTS = 8
HERE = Path(__file__).resolve().parent
PINS = read(HERE / "inputs.json")
MIN_CORRECT = 97
MIN_TIMELY = 95
MAX_LAG = 100000
MAX_DRAIN = 1000000


def name(key):
    if key not in RATES:
        raise ValueError("unknown arrival study")
    return "arrivals-" + key.split("-")[0]


def prior(key):
    return {"32-awq": PAIR, "72-awq": BIG}[key]


def contract(key):
    rules = protocol()
    loader = loader_contract(prior(key))
    if not (set(PINS) == set(COUNTS) == set(prompts())):
        raise ValueError("incomplete ticket bank")
    for split, pins in PINS.items():
        if (
            len(pins["lengths"]) != COUNTS[split]
            or len(prompts()[split]) != COUNTS[split]
        ):
            raise ValueError("ticket count")
        max_tokens = max(pins["lengths"]) + 32
        if max_tokens > 192 or (max_tokens + 15) // 16 * 16 * kv_bytes(
            key
        ) * SLOTS > cache_for(key, WINDOW):
            raise ValueError("would exceed KV budget")
    return {
        "schema": "mh-arrivals-v1",
        "study": name(key),
        "key": key,
        "versions": loader["versions"],
        "sources": {
            p: file_hash(HERE / p)
            for p in (
                "__init__.py",
                "inputs.py",
                "inputs.json",
                "design.py",
                "judge.py",
                "runner.py",
                "client.py",
            )
        },
        "loader": digest(loader),
        "window": WINDOW,
        "argv": args_for(key, WINDOW),
        "sampling": rules["sampling"],
        "inputs": digest(prompts()),
        "pin": digest(PINS),
        "schedule": {
            "rates": list(RATES[key]),
            "requests_per_batch": COUNTS,
            "max_in_flight": SLOTS,
            "order": "ascending then descending, different bank per direction",
            "target_us": "floor(index * 1000000 / rate)",
            "validation": "highest contiguous eligible rate and next higher, or lowest only if none",
            "clock": ["scheduled", "awakened", "http_start", "response_read"],
            "max_wakeup_delay_us": MAX_LAG,
            "max_drain_us": MAX_DRAIN,
        },
        "criteria": {
            "deadline_us": SLO_US,
            "correct_pct": MIN_CORRECT,
            "timely_correct_pct": MIN_TIMELY,
        },
        "columns": [
            "index",
            "input",
            "output",
            "start_us",
            "end_us",
            "answer",
            "scheduled_us",
            "awake_us",
        ],
    }


def schedule(key, phase, choice=None):
    rates = RATES[key]
    if phase == "fit" and choice is None:
        options = rates
    elif phase == "test" and choice is not None:
        winner = choice["selected"]
        options = (
            (rates[0],)
            if winner is None
            else rates[rates.index(winner) : rates.index(winner) + 2]
        )
    else:
        raise ValueError("phase and selection disagree")
    return [
        (phase + str(i), rate)
        for i, order in enumerate((options, options[::-1]), 1)
        for rate in order
    ]


def select(key, fit):
    highest = None
    passed = []
    contiguous = True
    for rate in RATES[key]:
        ok = all(fit[f"fit{i}-{rate}"]["passed"] for i in (1, 2))
        if ok:
            passed.append(rate)
            if contiguous:
                highest = rate
        else:
            contiguous = False
    return {"selected": highest, "passed": passed}
