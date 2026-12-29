"""Fixed-input natural stop experiment. Does not reopen the size comparison."""

from __future__ import annotations

import random
from functools import lru_cache

from ..graphs.quality import PATTERNS
from ..scale.design import BASE, validate_runtime
from ..scale.design import arguments as scale_args
from ..scale.design import protocol as scale_protocol
from ..spec import digest, file_hash

SIZE = "1.5"
COUNT = 512
C = 16
WARM = 32
SLO_US = 200_000
LIMIT_S = 600
ORDER = ("D1", "B1", "A1", "A2", "B2", "D2")
REGEX = PATTERNS["ticket"]


def arguments(group):
    if group not in ("A", "B", "D"):
        raise ValueError("unknown goodput arm")
    if group != "D":
        return scale_args(group)
    argv = scale_args("A")
    # Deliberately leave both compilation and graph choice to vLLM.
    i = argv.index("--compilation-config")
    del argv[i : i + 2]
    return argv


def validate(group, cfg):
    if group in ("A", "B"):
        validate_runtime(group, SIZE, cfg)
    elif group == "D":
        # Compare all fixed settings without guessing the automatic graph policy.
        validate_runtime("A", SIZE, dict(cfg, mode="NONE", compilation=0, sizes=[]))
        if (
            type(cfg["compilation"]) is not int
            or cfg["compilation"] <= 0
            or cfg["mode"]
            not in ("FULL", "FULL_AND_PIECEWISE", "PIECEWISE", "FULL_DECODE_ONLY")
            or not cfg["sizes"]
            or any(type(x) is not int or x <= 0 for x in cfg["sizes"])
        ):
            raise ValueError("unexpected automatic execution policy")
    else:
        raise ValueError("unrecognized arm")


@lru_cache(None)
def cases(warm=False):
    """Eight balanced strata. Same prompts in all arms. Both numbers are six digits."""
    rng = random.Random(4827907)
    ids = rng.sample(range(100000, 999999), 2 * (COUNT + WARM))
    items = []
    for i in range(COUNT + WARM):
        target, other = map(str, ids[2 * i : 2 * i + 2])
        lang = "zh" if i % 2 == 0 else "en"
        first = i % 4 < 2
        kind = "account" if i % 8 < 4 else "closed"
        if lang == "zh":
            query = "请从客服交接单中提取当前待处理的工单编号。只返回数字。"
            correct = "待处理工单 " + target
            distractor = (
                "客户账号 " if kind == "account" else "已关闭的旧工单 "
            ) + other
            note = (
                "。".join([correct, distractor] if first else [distractor, correct])
                + "。"
            )
        else:
            query = "Read the support handover. Return only the digits of the pending ticket ID. "
            correct = "Pending ticket " + target
            distractor = (
                "Account " if kind == "account" else "Previously closed ticket "
            ) + other
            note = (
                ". ".join([correct, distractor] if first else [distractor, correct])
                + "."
            )
        items.append(
            {
                "prompt": query + note,
                "target": target,
                "other": other,
                "lang": lang,
                "first": first,
                "kind": kind,
            }
        )
    selected = items[:WARM] if warm else items[WARM:]
    rng.shuffle(selected)
    return selected


def protocol():
    base = scale_protocol(SIZE)
    sources = {**base["source"]}
    for name in ("__init__", "__main__", "design", "server", "runner", "judge"):
        path = f"goodput/{name}.py"
        sources[path] = file_hash(BASE / path)
    return {
        "schema": "mh-goodput-v1",
        "source": sources,
        "size_protocol": digest(base),
        "versions": base["versions"],
        "model": base["model"],
        "environment_lock": base["environment_lock"],
        "arms": {g: arguments(g) for g in "ABD"},
        "order": list(ORDER),
        "warm_hash": digest(cases(True)),
        "timed_hash": digest(cases()),
        "warm": WARM,
        "count": COUNT,
        "concurrency": C,
        "temperature": 0,
        "max_tokens": 32,
        "regex": REGEX,
        "ignore_eos": False,
        "stream": False,
        "limit_s": LIMIT_S,
        "request_timeout_s": 35,
        "slo_us": SLO_US,
        "samples": [
            "index",
            "input_tokens",
            "output_tokens",
            "start_us",
            "finish_us",
            "answer",
        ],
        "target": "correct AND response including queue <= 200 ms per wall second",
        "cache": "separate local cache for each server; server startup excluded",
    }
