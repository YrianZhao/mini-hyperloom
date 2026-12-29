"""Verify the same serving path, time series, loader call counts and both A/B pairs."""

from __future__ import annotations

import math
from statistics import fmean

from ..quant.design import MAX_S
from ..quant.judge import visit as short_visit
from ..quant.long_trial import score as long_visit
from ..quant.models import LIMIT_MIB, weight_bytes
from .design import LONG, PAIR, SAVING, model, visits
from .layout import receipt_shapes


def phases(raw, key, impl):
    logs = raw["load"]
    n = logs["start_us"]
    m = logs["end_us"]
    if (
        logs["impl"] != impl
        or logs["calls"] != receipt_shapes(key)
        or logs["restored"] is not True
        or type(n) is not int
        or type(m) is not int
        or not 0 < n < m <= 1e6 * raw["ready_s"] + 1000
        or not weight_bytes(key) * 0.90
        < logs["end_allocated"]
        <= logs["peak_allocated"]
        <= logs["peak_reserved"]
        < LIMIT_MIB[key] * 2**20
        or not logs["end_allocated"] <= logs["end_reserved"] <= logs["peak_reserved"]
    ):
        raise ValueError("unverified layout conversion or allocator trace")
    points = raw["device"]
    if len(points) != raw["monitor_samples"] or len(points) < 3:
        raise ValueError("missing NVML sample")
    prev = 0
    for t, v in points:
        if (
            type(t) is not int
            or not prev < t <= raw["wall_s"] * 1e6 + 1000
            or type(v) not in (int, float)
            or not math.isfinite(v)
            or not 0 <= v < LIMIT_MIB[key]
        ):
            raise ValueError("invalid memory timeline")
        prev = t
    if round(max(v for _, v in points), 3) != raw["peak_mib"]:
        raise ValueError("peak differs from memory trace")
    return {
        "load_s": (m - n) / 1e6,
        "load_peak_mib": max(v for t, v in points if n <= t <= m),
        "after_load_mib": max(v for t, v in points if t > m),
        "serving_mib": max(v for t, v in points if t >= raw["ready_s"] * 1e6),
        "allocated": logs["peak_allocated"],
        "reserved": logs["peak_reserved"],
        "end_allocated": logs["end_allocated"],
        "end_reserved": logs["end_reserved"],
    }


def pair(a, b):
    a1, b1 = (r["batches"] for r in (a, b))
    lost = sorted(set(b1["route"]["wrong"]) - set(a1["route"]["wrong"]))
    decrease = a["peak_mib"] - b["peak_mib"]
    return {
        "saved_mib": decrease,
        "fraction": decrease / a["peak_mib"],
        "load_delta_s": b["load_s"] - a["load_s"],
        "fixed_gain": b1["batch"]["tps"] / a1["batch"]["tps"] - 1,
        "lost": lost,
        "stock_lost": sorted(set(b1["stock"]["wrong"]) - set(a1["stock"]["wrong"])),
        "stock_fixed": sorted(set(a1["stock"]["wrong"]) - set(b1["stock"]["wrong"])),
        "passed": decrease >= SAVING and not lost,
    }


def campaign(study, window, surface, live):
    key = model(study)
    rounds = []
    for label, tag, impl in visits(study):
        raw = live(label, tag, impl)
        if raw["visit"] != label or not 0 < raw["wall_s"] <= MAX_S + 35:
            raise ValueError("incorrect visit identity or duration")
        row = (
            long_visit(raw, key, tag, window, surface)
            if study == LONG
            else short_visit(raw, key, tag, surface)
        )
        if rounds and row["effective"] != rounds[0]["effective"]:
            raise ValueError("serving configuration changed")
        row.update(visit=label, impl=impl, **phases(raw, key, impl))
        rounds.append(row)
    groups = [b for r in rounds for b in r["batches"].values()]
    warm = 2 * len(groups) if study == LONG else 34 * len(rounds)
    result = {
        "schema": "mh-pack-v1",
        "campaign": study,
        "study": key,
        "window": window,
        "rounds": rounds,
        "peak_mib": max(r["peak_mib"] for r in rounds),
        "completed": sum(g["n"] for g in groups),
        "warmup": warm,
        "output_tokens": sum(g["output_tokens"] for g in groups),
    }
    if study == PAIR:
        comparisons = [pair(rounds[0], rounds[1]), pair(rounds[3], rounds[2])]
        result.update(
            pairs=comparisons,
            passed=all(p["passed"] for p in comparisons),
            mean_reduction=fmean(p["fraction"] for p in comparisons),
        )
    return result
