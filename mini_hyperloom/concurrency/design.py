"""Budgeted 7B client-side load search. Freeze the winner before the final batches."""

from __future__ import annotations

import random
import re
from functools import lru_cache

from ..curve import protocol as curve_protocol
from ..field_check.design import cases as field_cases
from ..field_check.design import scenario
from ..goodput.design import SLO_US, WARM, cases
from ..scale.design import BASE, probes
from ..spec import digest, file_hash

SIZE = "7"
PILOT = 256
HOLDOUT = 512
CONTROL = 16
ALTERNATIVES = (8, 4)
TAGS = ("S1", "S2", "H1", "H2")
MIN_ACCURACY = 0.98
MAX_ACCURACY_DROP = 0.01
MIN_EXTRA = 5


@lru_cache(None)
def bank():
    used = set()
    for case in (
        cases() + cases(True) + field_cases() + field_cases(True) + probes("unseen")
    ):
        used.update(re.findall(r"[0-9]{6}", case.get("prompt") or case["X"]))
    rng = random.Random(714032)

    def fresh():
        while True:
            value = str(rng.randrange(100000, 1000000))
            if value not in used:
                used.add(value)
                return value

    pools = {}
    for key, n in (("warm", WARM), ("search", PILOT), ("holdout", HOLDOUT)):
        rows = []
        for i in range(n):
            # Original short-ticket templates only. Balanced language, position and distractor.
            template = scenario(i % 8, fresh(), fresh())
            rows.append(
                {
                    "prompt": template["X"],
                    **{
                        k: template[k]
                        for k in ("target", "other", "first", "lang", "kind")
                    },
                }
            )
        rng.shuffle(rows)
        pools[key] = rows
    return pools


def split(tag):
    if tag not in TAGS:
        raise ValueError("unknown visit")
    return "search" if tag.startswith("S") else "holdout"


def limits(tag, pick):
    if split(tag) == "search":
        if pick is not None:
            raise ValueError("winner not known until after both searches")
        order = (CONTROL, *ALTERNATIVES)
    else:
        if pick not in ALTERNATIVES:
            raise ValueError("only validate the frozen alternative")
        order = (CONTROL, pick)
    return order if tag.endswith("1") else order[::-1]


def protocol():
    base = curve_protocol(SIZE)
    sources = {**base["source"]}
    for src in (
        "field_check/__init__.py",
        "field_check/design.py",
        "concurrency/__init__.py",
        "concurrency/__main__.py",
        "concurrency/design.py",
        "concurrency/judge.py",
        "concurrency/runner.py",
    ):
        sources[src] = file_hash(BASE / src)
    base.pop("timed_hash")
    base.pop("count")
    base.pop("concurrency")
    return {
        **base,
        "schema": "mh-concurrency-v1",
        "source": sources,
        "order": list(TAGS),
        "control": CONTROL,
        "alternatives": list(ALTERNATIVES),
        "pilot": PILOT,
        "holdout": HOLDOUT,
        **{k + "_hash": digest(v) for k, v in bank().items()},
        "selection": "prefer >=98% accuracy in both pilots, then higher minimum on-time correct rate, lower worst P95, lower concurrency. Freeze before holdout.",
        "acceptance": {
            "candidate_min_accuracy": MIN_ACCURACY,
            "maximum_fractional_accuracy_loss": MAX_ACCURACY_DROP,
            "minimum_added_goodput_per_pair": MIN_EXTRA,
            "candidate_p95_at_most_us": SLO_US,
            "must_beat_control_on_worst_search_goodput": True,
        },
    }
