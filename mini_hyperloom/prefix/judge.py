"""Paired order comparison with and without prefix caching. Complete batches only."""

from __future__ import annotations

import math
from statistics import fmean

from ..goodput.design import COUNT, LIMIT_S, WARM
from ..goodput.judge import measurements
from ..scale.models import CATALOG
from ..spec import digest
from .design import (
    MAX_P95_RATIO,
    MIN_GAIN,
    MIN_HIT_DELTA,
    MIN_INTERACTION,
    MIN_QUALITY,
    TAGS,
    jobs,
    planned,
    validate,
)


def counter_delta(before, after, enabled, tokens):
    if any(set(row) != {"queries", "hits"} for row in (before, after)):
        raise ValueError("missing prefix counters")
    for row in (before, after):
        if (
            any(type(v) is not int or v < 0 for v in row.values())
            or row["hits"] > row["queries"]
        ):
            raise ValueError("invalid prefix counters")
    hits = after["hits"] - before["hits"]
    queries = after["queries"] - before["queries"]
    if not enabled and (before["queries"] or after["queries"]):
        raise ValueError("cache activity in control")
    if queries != (tokens if enabled else 0) or not 0 <= hits <= queries:
        raise ValueError("prefix counters disagree with prompt usage")
    return hits, queries


def measure(raw, tag, size, surface):
    if (raw["tag"], raw["size"], raw["config"], raw["surface"]) != (
        tag,
        size,
        tag[0],
        surface,
    ):
        raise ValueError("wrong model, visit or source")
    cfg = raw["effective"]
    validate(size, tag[0], cfg)
    if not (
        0 < raw["peak_mib"] < CATALOG[size]["stop_mib"]
        and raw["port_released"] is True
        and raw["group_released"] is True
        and raw["shutdown_warning"] is False
        and 0 <= raw["pre_mib"] <= 16
        and 0 <= raw["post_mib"] <= 16
        and 0 < raw["ready_s"] < raw["wall_s"] <= LIMIT_S + 20
        and raw["monitor_samples"] >= 2
        and raw["max_gpu_processes"] >= 1
    ):
        raise ValueError("unverified lifecycle")
    before, after = raw["queue_before"], raw["queue_after"]
    if not (
        raw["warm_n"] == WARM
        and before[0] == WARM
        and after[0] == WARM + COUNT
        and 0 <= before[1] <= after[1]
        and math.isfinite(after[1])
        and raw["preemptions"] == [0, 0]
    ):
        raise ValueError("server accounting or KV preemption")
    counts = raw["dispatch"]
    if (
        set(counts) != {"NONE", "PIECEWISE", "FULL"}
        or not counts["FULL"]
        or any(type(x) is not int or x < 0 for x in counts.values())
    ):
        raise ValueError("missing graph counters")
    samples = raw["samples"]
    expected = planned(tag)
    if (
        raw["warm_hash"] != digest(jobs(True))
        or raw["hash"] != digest(expected)
        or [s[0] for s in samples] != [row["index"] for row in expected]
        or [s[3] for s in samples] != sorted(s[3] for s in samples)
    ):
        raise ValueError("input content or actual dispatch order drifted")
    metrics = measurements(samples, raw["elapsed_us"])
    tokens = sum(s[1] for s in samples)
    hits, queries = counter_delta(
        raw["cache_before"], raw["cache_after"], cfg["prefix"], tokens
    )
    if digest([s[-1] for s in sorted(samples)]) != raw["reply_hash"]:
        raise ValueError("responses restored to wrong items")
    cost = raw["order_us"]
    restore_us = raw["restore_us"]
    if any(type(t) is not int or t < 0 for t in (cost, restore_us)):
        raise ValueError("invalid queue preparation time")
    wall = (cost + restore_us + raw["elapsed_us"]) / 1e6
    if wall > raw["wall_s"] - raw["ready_s"] + 0.002:
        raise ValueError("timings exceed server lifetime")
    # Request latency starts at dispatch. Batch throughput includes queue ordering.
    return {
        **{
            k: raw[k]
            for k in (
                "tag",
                "effective",
                "ready_s",
                "wall_s",
                "peak_mib",
                "order_us",
                "dispatch",
            )
        },
        **{
            k: metrics[k]
            for k in (
                "n",
                "right",
                "wrong",
                "p95_ms",
                "mean_input",
                "mean_output",
                "prompt_token_hash",
            )
        },
        "restore_us": restore_us,
        "seconds": wall,
        "rps": COUNT / wall,
        "correct_rps": metrics["right"] / wall,
        "tokens": tokens,
        "hits": hits,
        "queries": queries,
        "hit_share": hits / tokens,
        "sha256": digest(raw),
    }


def pair(base, optimized):
    ratio = (
        optimized["correct_rps"] / base["correct_rps"] if base["correct_rps"] else None
    )
    return {
        "from": base["tag"],
        "to": optimized["tag"],
        "gain": None if ratio is None else ratio - 1,
        "rps_gain": optimized["rps"] / base["rps"] - 1,
        "hit_delta": optimized["hit_share"] - base["hit_share"],
        "p95_ratio": optimized["p95_ms"] / base["p95_ms"],
        "lost": sorted(set(optimized["wrong"]) - set(base["wrong"])),
        "fixed": sorted(set(base["wrong"]) - set(optimized["wrong"])),
    }


def decide(rows):
    pairs = []
    vetoes = []
    for i in "12":
        r, g, x, y = (rows[k + i] for k in "RGXY")
        on, off = pair(r, g), pair(x, y)
        effect = None if None in (on["gain"], off["gain"]) else on["gain"] - off["gain"]
        checks = {
            "speed": on["gain"] is not None and on["gain"] >= MIN_GAIN,
            "mechanism": on["hit_delta"] >= MIN_HIT_DELTA,
            "control": effect is not None and effect >= MIN_INTERACTION,
            "p95": on["p95_ratio"] <= MAX_P95_RATIO,
            "new_errors": not on["lost"],
            "quality": min(t["right"] / t["n"] for t in (r, g)) >= MIN_QUALITY,
        }
        vetoes.extend("G" + i + ":" + reason for reason, ok in checks.items() if not ok)
        pairs.append({"enabled": on, "disabled": off, "gain_difference": effect})
    return pairs, vetoes


def campaign(run, size, surface):
    rows = {}
    settings = []
    for tag in TAGS:
        row = measure(run(tag), tag, size, surface)
        key = dict(row["effective"], prefix=False), row["prompt_token_hash"]
        if settings and key != settings[0]:
            raise ValueError("unmatched stimuli or runtime settings")
        settings.append(key)
        rows[tag] = row
    pairs, vetoes = decide(rows)
    groups = {}
    for k in "RGXY":
        visits = [rows[k + i] for i in "12"]
        groups[k] = {
            **{
                v: fmean(r[v] for r in visits)
                for v in (
                    "seconds",
                    "correct_rps",
                    "rps",
                    "p95_ms",
                    "hit_share",
                    "order_us",
                )
            },
            "right": sum(r["right"] for r in visits),
            "n": sum(r["n"] for r in visits),
        }
    return {
        "surface": surface,
        "size": size,
        "rounds": list(rows.values()),
        "groups": groups,
        "pairs": pairs,
        "vetoes": vetoes,
        "passed": not vetoes,
        "completed": len(rows) * COUNT,
        "warm_requests": len(rows) * WARM,
        "trial_seconds": sum(r["wall_s"] for r in rows.values()),
        "peak_mib": max(r["peak_mib"] for r in rows.values()),
    }
