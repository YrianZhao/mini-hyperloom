"""Recalculate service-level success from every response, including incorrect IDs."""

from __future__ import annotations

import math
import re
from statistics import fmean

from ..scale.models import CATALOG
from ..search import p95, positive
from ..spec import digest
from .design import COUNT, LIMIT_S, ORDER, REGEX, SIZE, SLO_US, WARM, C, cases, validate


def measurements(samples, elapsed_us):
    if type(elapsed_us) is not int or elapsed_us <= 0 or len(samples) != COUNT:
        raise ValueError("incomplete timed workload")
    ids = set()
    events = []
    latencies = []
    correct = []
    late = []
    tokens = []
    prompts = []
    by_kind = {}
    for i, prompt, n, start, end, reply in samples:
        if any(type(x) is not int for x in (i, prompt, n, start, end)):
            raise ValueError("invalid sample")
        if i in ids or not 0 <= i < COUNT:
            raise ValueError("repeated or unexpected question")
        ids.add(i)
        if not (0 <= start < end <= elapsed_us and 0 < prompt <= 480 and 0 < n <= 32):
            raise ValueError("timeline or token accounting error")
        if not isinstance(reply, str) or re.fullmatch(REGEX, reply) is None:
            raise ValueError("regex was not enforced")
        q = cases()[i]
        key = q["lang"] + "_" + q["kind"] + ("_first" if q["first"] else "_last")
        group = by_kind.setdefault(key, {"n": 0, "right": 0, "on_time_right": 0})
        group["n"] += 1
        if reply == q["target"]:
            correct.append(i)
            group["right"] += 1
            if end - start <= SLO_US:
                group["on_time_right"] += 1
        if end - start > SLO_US:
            late.append(i)
        events.extend(((start, 1), (end, -1)))
        latencies.append((end - start) / 1000)
        tokens.append(n)
        prompts.append((i, prompt))
    active = peak = 0
    for _, n in sorted(events):
        active += n
        peak = max(active, peak)
    if active != 0 or peak != C:
        raise ValueError("unexpected concurrency")
    good = len(set(correct) - set(late))
    seconds = elapsed_us / 1e6
    return {
        "n": COUNT,
        "right": len(correct),
        "late": len(late),
        "on_time_right": good,
        "elapsed_s": seconds,
        "rps": COUNT / seconds,
        "correct_rps": len(correct) / seconds,
        "goodput": good / seconds,
        "p95_ms": p95(latencies),
        "p50_ms": sorted(latencies)[math.ceil(0.50 * COUNT) - 1],
        "mean_output": fmean(tokens),
        "output_range": [min(tokens), max(tokens)],
        "mean_input": fmean(x[1] for x in prompts),
        "prompt_token_hash": digest(sorted(prompts)),
        "strata": by_kind,
        "wrong": sorted(ids - set(correct)),
        "late_ids": sorted(late),
    }


def measure(raw, tag, surface):
    g = tag[0]
    if (raw["tag"], raw["config"], raw["surface"], raw["size"]) != (
        tag,
        g,
        surface,
        SIZE,
    ):
        raise ValueError("wrong study, model or order")
    validate(g, raw["effective"])
    if not (
        0 < positive(raw["peak_mib"]) < CATALOG[SIZE]["stop_mib"]
        and 0 <= raw["post_mib"] <= 16
        and 0 <= raw["pre_mib"] <= 16
        and raw["port_released"] is True
        and raw["group_released"] is True
        and raw["shutdown_warning"] is False
        and raw["monitor_samples"] >= 2
        and raw["max_gpu_processes"] >= 1
        and positive(raw["ready_s"]) < positive(raw["wall_s"]) <= LIMIT_S + 20
    ):
        raise ValueError("unsafe resource lifecycle")
    if (
        raw["hash"] != digest(cases())
        or raw["warm_hash"] != digest(cases(True))
        or raw["warm_n"] != WARM
    ):
        raise ValueError("input drift")
    before, after = raw["queue_before"], raw["queue_after"]
    if (
        before[0] != WARM
        or after[0] != WARM + COUNT
        or not 0 <= before[1] <= after[1]
        or not math.isfinite(after[1])
        or raw["preemptions"] != [0, 0]
    ):
        raise ValueError("server accounting or KV cache mismatch")
    counts = raw["dispatch"]
    if set(counts) != {"NONE", "FULL", "PIECEWISE"} or any(
        type(x) is not int or x < 0 for x in counts.values()
    ):
        raise ValueError("invalid dispatch evidence")
    if g == "A" and (counts["FULL"] or counts["PIECEWISE"] or not counts["NONE"]):
        raise ValueError("graph used by A")
    if g == "B" and (not counts["FULL"] or counts["PIECEWISE"] or not counts["NONE"]):
        raise ValueError("missing B dispatch")
    if g == "D" and not counts["FULL"] + counts["PIECEWISE"]:
        raise ValueError("no graph dispatch for D")
    values = measurements(raw["samples"], raw["elapsed_us"])
    if values["elapsed_s"] > raw["wall_s"] - raw["ready_s"] + 0.002:
        raise ValueError("batch longer than server lifetime")
    return {
        **{
            k: raw[k]
            for k in (
                "tag",
                "config",
                "ready_s",
                "wall_s",
                "peak_mib",
                "effective",
                "dispatch",
            )
        },
        **values,
        "sha256": digest(raw),
    }


def campaign(run, surface):
    rows = {}
    settings = {}
    for t in ORDER:
        row = measure(run(t), t, surface)
        if settings.setdefault(t[0], row["effective"]) != row["effective"]:
            raise ValueError("settings drift between visits")
        rows[t] = row
    if len({r["prompt_token_hash"] for r in rows.values()}) != 1:
        raise ValueError("different prompt lengths")
    arms = {}
    for g in "ABD":
        visits = [rows[g + "1"], rows[g + "2"]]
        arms[g] = {
            k: fmean(r[k] for r in visits)
            for k in (
                "goodput",
                "rps",
                "correct_rps",
                "p95_ms",
                "ready_s",
                "mean_output",
            )
        }
        arms[g].update(
            {
                k: sum(r[k] for r in visits)
                for k in ("n", "right", "late", "on_time_right")
            }
        )
        arms[g]["peak_mib"] = max(r["peak_mib"] for r in visits)
    pairs = {}
    for g in "AD":
        comparisons = []
        for i in "12":
            a, b = rows[g + i], rows["B" + i]
            comparisons.append(
                {
                    "reference": a["tag"],
                    "candidate": b["tag"],
                    "goodput_ratio": b["goodput"] / a["goodput"]
                    if a["goodput"]
                    else None,
                    "rps_ratio": b["rps"] / a["rps"],
                    "new_errors": sorted(set(b["wrong"]) - set(a["wrong"])),
                    "fixed": sorted(set(a["wrong"]) - set(b["wrong"])),
                }
            )
        pairs[g] = comparisons
    return {
        "surface": surface,
        "arms": arms,
        "pairs": pairs,
        "rounds": list(rows.values()),
        "completed": len(ORDER) * COUNT,
        "warm_requests": len(ORDER) * WARM,
        "peak_mib": max(x["peak_mib"] for x in rows.values()),
        "trial_seconds": sum(x["wall_s"] for x in rows.values()),
    }
