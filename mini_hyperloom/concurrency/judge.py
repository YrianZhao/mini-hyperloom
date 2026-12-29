"""Recompute all service-level and accuracy constraints before accepting a client limit."""

from __future__ import annotations

import re
from statistics import fmean

from ..curve import validate_auto
from ..goodput.design import REGEX, SLO_US, WARM
from ..scale.models import CATALOG
from ..search import p95, positive
from ..spec import digest
from .design import (
    ALTERNATIVES,
    CONTROL,
    MAX_ACCURACY_DROP,
    MIN_ACCURACY,
    MIN_EXTRA,
    SIZE,
    TAGS,
    bank,
    limits,
    split,
)


def summarize(row, pool, seen, limit):
    data = bank()[pool]
    count = len(data)
    if row["hash"] != digest(data) or row["warm_hash"] != digest(bank()["warm"]):
        raise ValueError("input drift or wrong wording")
    if row["limit"] != limit or row["warm_n"] != WARM or row["preemptions"] != [0, 0]:
        raise ValueError("preempted or unprepared workload")
    if (
        not 0 <= row["queue_before"][1] <= row["queue_after"][1] < float("inf")
        or row["queue_before"][0] != seen + WARM
        or row["queue_after"][0] != seen + WARM + count
    ):
        raise ValueError("unaccounted requests")
    dispatch = row["dispatch"]
    if (
        set(dispatch) != {"FULL", "NONE", "PIECEWISE"}
        or any(type(x) is not int or x < 0 for x in dispatch.values())
        or not dispatch["FULL"]
    ):
        raise ValueError("unexpected execution path")
    elapsed = positive(row["elapsed_us"])
    if len(row["samples"]) != count or type(elapsed) is not int:
        raise ValueError("missing observations")
    wrong = []
    late = []
    events = []
    latencies = []
    lengths = []
    outputs = []
    strata = {}
    for i, (idx, prompt, n, start, end, answer) in enumerate(row["samples"]):
        if (
            any(type(x) is not int for x in (idx, prompt, n, start, end))
            or idx != i
            or not (0 < prompt <= 480 and 0 < n <= 32 and 0 <= start < end <= elapsed)
            or re.fullmatch(REGEX, answer) is None
        ):
            raise ValueError("invalid response or timeline")
        q = data[idx]
        key = "_".join((q["lang"], q["kind"], "first" if q["first"] else "last"))
        group = strata.setdefault(key, {"n": 0, "correct": 0, "good": 0})
        group["n"] += 1
        if answer != q["target"]:
            wrong.append(idx)
        else:
            group["correct"] += 1
            group["good"] += int(end - start <= SLO_US)
        if end - start > SLO_US:
            late.append(idx)
        lengths.append(prompt)
        outputs.append(n)
        latencies.append((end - start) / 1000)
        events.extend(((start, 1), (end, -1)))
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    if peak != limit or active != 0:
        raise ValueError("observed concurrency changed")
    passed = count - len(set(wrong) | set(late))
    return {
        "limit": limit,
        "n": count,
        "correct": count - len(wrong),
        "on_time_right": passed,
        "wrong": wrong,
        "late": late,
        "p95_ms": p95(latencies),
        "rps": count * 1e6 / elapsed,
        "goodput": passed * 1e6 / elapsed,
        "elapsed_s": elapsed / 1e6,
        "strata": strata,
        "input_hash": digest(lengths),
        "mean_input": fmean(lengths),
        "mean_output": fmean(outputs),
    }


def select(pilots):
    if [p["tag"] for p in pilots] != ["S1", "S2"]:
        raise ValueError("both search visits required, no holdout allowed")
    bounds = {}
    for limit in (CONTROL, *ALTERNATIVES):
        values = [v["batches"][str(limit)] for v in pilots]
        bounds[str(limit)] = {
            "min_accuracy": min(m["correct"] / m["n"] for m in values),
            "min_goodput": min(m["goodput"] for m in values),
            "max_p95_ms": max(m["p95_ms"] for m in values),
        }

    def ranking(c):
        p = bounds[str(c)]
        return (p["min_accuracy"] < MIN_ACCURACY, -p["min_goodput"], p["max_p95_ms"], c)

    winner = min(ALTERNATIVES, key=ranking)
    return winner, bounds


def comparison(a, b):
    checks = {
        "gain": b["goodput"] - a["goodput"] >= MIN_EXTRA,
        "latency": b["p95_ms"] <= SLO_US / 1000,
        "quality": b["correct"] >= MIN_ACCURACY * b["n"],
        "quality_drop": a["correct"] - b["correct"] <= MAX_ACCURACY_DROP * a["n"],
    }
    return {
        "added": b["goodput"] - a["goodput"],
        "rps_gain": b["rps"] / a["rps"] - 1,
        "errors": [key for key, valid in checks.items() if not valid],
        "lost": sorted(set(b["wrong"]) - set(a["wrong"])),
        "fixed": sorted(set(a["wrong"]) - set(b["wrong"])),
    }


def campaign(run, surface):
    rows = []
    settings = None
    lengths = {}
    winner = None
    vetoes = []
    pairs = []
    for tag in TAGS:
        if tag == "H1":
            winner, bounds = select(rows)
            if bounds[str(winner)]["min_accuracy"] < MIN_ACCURACY:
                vetoes.append("search:quality")
            if (
                bounds[str(winner)]["min_goodput"]
                <= bounds[str(CONTROL)]["min_goodput"]
            ):
                vetoes.append("search:speed")
        raw = run(tag, winner)
        order = limits(tag, winner)
        pool = split(tag)
        if (
            raw["tag"],
            raw["surface"],
            raw["config"],
            raw["size"],
            raw["winner"],
            tuple(raw["batches"]),
        ) != (tag, surface, "D", SIZE, winner, tuple(map(str, order))):
            raise ValueError("changed concurrency search or candidate")
        validate_auto(SIZE, raw["effective"])
        if settings is not None and raw["effective"] != settings:
            raise ValueError("different engine settings")
        settings = raw["effective"]
        if not (
            0 < positive(raw["peak_mib"]) < CATALOG[SIZE]["stop_mib"]
            and 0 <= raw["post_mib"] <= 16
            and 0 <= raw["pre_mib"] <= 16
            and raw["port_released"] is True
            and raw["group_released"] is True
            and raw["shutdown_warning"] is False
            and raw["monitor_samples"] >= 2
            and raw["max_gpu_processes"] >= 1
            and positive(raw["ready_s"]) < positive(raw["wall_s"]) <= 620
        ):
            raise ValueError("unsafe resource lifecycle")
        batches = {}
        for j, c in enumerate(order):
            val = summarize(
                raw["batches"][str(c)], pool, j * (WARM + len(bank()[pool])), c
            )
            if lengths.setdefault(pool, val["input_hash"]) != val["input_hash"]:
                raise ValueError("prompt length drift")
            batches[str(c)] = val
        if (
            sum(x["elapsed_s"] for x in batches.values())
            > raw["wall_s"] - raw["ready_s"] + 0.002
        ):
            raise ValueError("inconsistent timings")
        if pool == "holdout":
            p = comparison(batches[str(CONTROL)], batches[str(winner)])
            pairs.append(p)
            vetoes.extend(tag + ":" + e for e in p["errors"])
        rows.append(
            {
                **{
                    key: raw[key]
                    for key in (
                        "tag",
                        "ready_s",
                        "wall_s",
                        "peak_mib",
                        "effective",
                        "winner",
                    )
                },
                "batches": batches,
                "sha256": digest(raw),
            }
        )
    total = [m for x in rows for m in x["batches"].values()]
    held = {}
    for c in (CONTROL, winner):
        values = [r["batches"][str(c)] for r in rows[-2:]]
        held[str(c)] = {
            **{k: fmean(r[k] for r in values) for k in ("goodput", "rps", "p95_ms")},
            **{k: sum(r[k] for r in values) for k in ("correct", "on_time_right", "n")},
            "late": sum(len(r["late"]) for r in values),
        }
    return {
        "surface": surface,
        "size": SIZE,
        "rounds": rows,
        "winner": winner,
        "bounds": bounds,
        "validation": held,
        "pairs": pairs,
        "vetoes": vetoes,
        "passed": not vetoes,
        "completed": sum(r["n"] for r in total),
        "warm_requests": WARM * len(total),
        "trial_seconds": sum(r["wall_s"] for r in rows),
        "peak_mib": max(r["peak_mib"] for r in rows),
    }
