"""Compare matched question IDs within each fresh engine, retaining all regressions."""

from __future__ import annotations

import re
from statistics import fmean

from ..goodput.design import COUNT, REGEX, SIZE, SLO_US, WARM, C, validate
from ..scale.models import CATALOG
from ..search import p95, positive
from ..spec import digest
from .design import ORDER, cases, requests, variants


def summarize(row, v, seen, g):
    if row["hash"] != digest(requests(v)) or row["warm_hash"] != digest(
        requests(v, True)
    ):
        raise ValueError("input drift or wrong wording")
    if row["warm_n"] != WARM or row["preemptions"] != [0, 0]:
        raise ValueError("preempted or unprepared workload")
    if (
        row["queue_before"][0] != seen + WARM
        or row["queue_after"][0] != seen + WARM + COUNT
    ):
        raise ValueError("unaccounted requests")
    dispatch = row["dispatch"]
    if (
        set(dispatch) != {"FULL", "NONE", "PIECEWISE"}
        or any(type(x) is not int or x < 0 for x in dispatch.values())
        or not dispatch["FULL"]
        or (dispatch["PIECEWISE"] > 0) != (g == "D")
    ):
        raise ValueError("unexpected execution path")
    elapsed = positive(row["elapsed_us"])
    if len(row["samples"]) != COUNT or type(elapsed) is not int:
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
        q = cases()[idx]
        key = "_".join(
            (q["template"], q["lang"], q["kind"], "first" if q["first"] else "last")
        )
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
    if peak != C or active != 0:
        raise ValueError("observed concurrency changed")
    passed = COUNT - len(set(wrong) | set(late))
    return {
        "n": COUNT,
        "correct": COUNT - len(wrong),
        "on_time_right": passed,
        "wrong": wrong,
        "late": late,
        "p95_ms": p95(latencies),
        "rps": COUNT * 1e6 / elapsed,
        "goodput": passed * 1e6 / elapsed,
        "elapsed_s": elapsed / 1e6,
        "strata": strata,
        "input_hash": digest(lengths),
        "mean_input": fmean(lengths),
        "mean_output": fmean(outputs),
    }


def campaign(run, surface):
    rows = []
    lengths = {}
    configs = {}
    for tag in ORDER:
        raw = run(tag)
        g = tag[0]
        if (
            raw["tag"],
            raw["size"],
            raw["config"],
            raw["surface"],
            tuple(raw["variants"]),
        ) != (tag, SIZE, g, surface, variants(tag)):
            raise ValueError("unexpected order, model or protocol")
        validate(g, raw["effective"])
        if configs.setdefault(g, raw["effective"]) != raw["effective"]:
            raise ValueError("config mismatch")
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
        values = {}
        for j, (v, trial) in enumerate(raw["variants"].items()):
            x = summarize(trial, v, j * (WARM + COUNT), g)
            if lengths.setdefault(v, x["input_hash"]) != x["input_hash"]:
                raise ValueError("length drift")
            values[v] = x
        if (
            sum(x["elapsed_s"] for x in values.values())
            > raw["wall_s"] - raw["ready_s"] + 0.002
        ):
            raise ValueError("impossible elapsed time")
        a, b = values["X"], values["Y"]
        rows.append(
            {
                "tag": tag,
                "sha256": digest(raw),
                "variants": values,
                **{
                    key: raw[key]
                    for key in ("wall_s", "ready_s", "peak_mib", "effective")
                },
                "new_errors": sorted(set(b["wrong"]) - set(a["wrong"])),
                "fixes": sorted(set(a["wrong"]) - set(b["wrong"])),
                "ratio": b["goodput"] / a["goodput"] if a["goodput"] else None,
            }
        )
    return {
        "surface": surface,
        "rounds": rows,
        "completed": len(rows) * 2 * COUNT,
        "warm_requests": len(rows) * 2 * WARM,
        "peak_mib": max(r["peak_mib"] for r in rows),
        "trial_seconds": sum(r["wall_s"] for r in rows),
    }
