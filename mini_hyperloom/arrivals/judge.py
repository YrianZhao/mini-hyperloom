"""Count every scheduled arrival, including scheduler lag and semaphore wait."""

import math
import re

from ..quant.design import MAX_S, SLO_US, validate_runtime
from ..quant.models import LIMIT_MIB, weight_bytes
from ..quant.workloads import REGEX
from ..repack.judge import phases
from ..search import p95
from ..spec import digest
from .design import (
    MAX_DRAIN,
    MAX_LAG,
    MIN_CORRECT,
    MIN_TIMELY,
    PINS,
    SLOTS,
    WINDOW,
    name,
    schedule,
    select,
)
from .inputs import COUNTS, prompts


def audit(r, split, rate, seen):
    n = COUNTS[split]
    warm = COUNTS["warm"]
    before, after = r["queue_before"], r["queue_after"]
    usec = r["elapsed_us"]
    paths = r["dispatch"]
    if (
        type(r["rate"]) is not int
        or r["rate"] != rate
        or r["bank"] != split
        or r["encoded"] != PINS[split]["ids"]
        or r["warm_encoded"] != PINS["warm"]["ids"]
        or r["warm_n"] != warm
        or len(r["samples"]) != n
        or before[0] != seen + warm
        or after[0] != seen + warm + n
        or not 0 <= before[1] <= after[1]
        or not math.isfinite(after[1])
        or any(type(x[0]) is not int for x in (before, after))
        or r["preemptions"] != [0, 0]
        or set(paths) != {"FULL", "NONE", "PIECEWISE"}
        or any(type(c) is not int or c < 0 for c in paths.values())
        or not paths["FULL"]
        or not paths["NONE"]
        or paths["PIECEWISE"]
        or type(usec) is not int
        or usec <= 0
    ):
        raise ValueError("arrival schedule, input or service counters changed")
    events, latency, wait, http, lag = [], [], [], [], []
    tokens = right = timely = http_timely = 0
    for j, row in enumerate(r["samples"]):
        idx, prompt, count, s, e, answer, target, awake = row
        if (
            any(type(t) is not int for t in (*row[:5], target, awake))
            or idx != j
            or target != j * 1_000_000 // rate
            or not target <= awake <= s < e <= usec
            or awake - target > MAX_LAG
            or prompt != PINS[split]["lengths"][j]
            or not 0 < count <= 32
            or not isinstance(answer, str)
            or not re.fullmatch(REGEX, answer)
        ):
            raise ValueError("missed, delayed, truncated or invalid request")
        correct = answer == prompts()[split][j]["target"]
        tokens += count
        right += int(correct)
        timely += int(correct and e - target <= SLO_US)
        http_timely += int(correct and e - s <= SLO_US)
        latency.append(e - target)
        wait.append(s - target)
        lag.append(awake - target)
        http.append(e - s)
        events.extend(((s, 1), (e, -1)))
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(active, peak)
    if (
        active
        or not 0 < peak <= SLOTS
        or usec - max(t[4] for t in r["samples"]) > MAX_DRAIN
    ):
        raise ValueError("in-flight cap, clock or drain violation")
    tail = p95(latency)
    return {
        "rate": rate,
        "bank": split,
        "n": n,
        "output_tokens": tokens,
        "elapsed_us": usec,
        "n_right": right,
        "on_time": timely,
        "http_only_on_time": http_timely,
        "goodput": timely * 1_000_000 / usec,
        "rps": n * 1_000_000 / usec,
        "p95_ms": tail / 1000,
        "http_p95_ms": p95(http) / 1000,
        "wait_p95_ms": p95(wait) / 1000,
        "max_lag_ms": max(lag) / 1000,
        "mean_server_queue_ms": (after[1] - before[1]) * 1000 / n,
        "in_flight": peak,
        "passed": tail <= SLO_US
        and 100 * right >= n * MIN_CORRECT
        and 100 * timely >= n * MIN_TIMELY,
    }


def visit(raw, key, phase, choice, surface):
    if (
        (raw["key"], raw["visit"], raw["tag"], raw["surface"])
        != (key, phase, phase, surface)
        or not 0 <= raw["pre_mib"] <= 16
        or not 0 <= raw["post_mib"] <= 16
        or raw["port_released"] is not True
        or raw["group_released"] is not True
        or raw["shutdown_warning"] is not False
        or raw["max_gpu_processes"] < 1
        or not 0 < raw["ready_s"] < raw["wall_s"] <= MAX_S + 35
        or any(
            not weight_bytes(key) * 0.9 < v < LIMIT_MIB[key] * 2**20
            for v in (raw["peak_mib"] * 2**20, raw["torch_peak_bytes"])
        )
    ):
        raise ValueError("resource or release check failed")
    validate_runtime(key, raw["effective"], WINDOW)
    memory = phases(raw, key, "triton")
    order = schedule(key, phase, choice)
    groups = raw["batches"]
    if list(groups) != [f"{split}-{rate}" for split, rate in order]:
        raise ValueError("arrival grid is incomplete or out of order")
    seen = 0
    result = {}
    for split, rate in order:
        label = f"{split}-{rate}"
        result[label] = audit(groups[label], split, rate, seen)
        seen += COUNTS[split] + COUNTS["warm"]
    total = sum(g["elapsed_us"] for g in groups.values())
    if total / 1e6 > raw["wall_s"] - raw["ready_s"] + 0.002:
        raise ValueError("aggregate measurements exceed service time")
    return {
        "key": key,
        "tag": phase,
        "visit": phase,
        "impl": "triton",
        "batches": result,
        "sha256": digest(raw),
        "peak_mib": raw["peak_mib"],
        "wall_s": raw["wall_s"],
        "effective": raw["effective"],
        **memory,
    }


def campaign(key, surface, measure):
    fit = visit(measure("fit", None), key, "fit", None, surface)
    choice = select(key, fit["batches"])
    test = visit(measure("test", choice), key, "test", choice, surface)
    if fit["effective"] != test["effective"]:
        raise ValueError("configuration changed between search and verification")
    winner = choice["selected"]
    accepted = winner is not None and all(
        test["batches"][f"test{i}-{winner}"]["passed"] for i in (1, 2)
    )
    rounds = [fit, test]
    groups = [b for r in rounds for b in r["batches"].values()]
    return {
        "schema": "mh-arrivals-v1",
        "campaign": name(key),
        "study": key,
        "window": WINDOW,
        "rounds": rounds,
        "selection": choice,
        "confirmed": winner if accepted else None,
        "completed": sum(x["n"] for x in groups),
        "output_tokens": sum(x["output_tokens"] for x in groups),
        "warmup": len(groups) * COUNTS["warm"],
        "peak_mib": max(r["peak_mib"] for r in rounds),
    }
