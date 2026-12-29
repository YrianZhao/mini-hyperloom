"""Validate each observation and compare two pre-specified treatments to the same A."""

from __future__ import annotations

import re
from statistics import fmean

from ..graphs.quality import PATTERNS
from ..search import positive
from ..serving.judge import pair_verdict, quality_errors, reference, summarize
from ..serving.protocol import LOADS, WARM, N
from ..spec import digest
from .design import (
    BOOT_LIMIT,
    ORDER,
    SPLITS,
    arm,
    probes,
    quality_order,
    score,
    validate_runtime,
)
from .models import CATALOG


def measure(raw, tag, size, surface):
    cal = tag.startswith("cal")
    group = arm(tag)
    if (raw["tag"], raw["config"], raw["size"], raw["surface"]) != (
        tag,
        group,
        size,
        surface,
    ):
        raise ValueError("unexpected model, visit, arm or contract")
    validate_runtime(group, size, raw["effective"])
    if not (
        0 < positive(raw["peak_mib"]) < CATALOG[size]["stop_mib"]
        and 0 <= raw["post_mib"] <= 16
        and 0 <= raw["pre_mib"] <= 16
        and raw["port_released"] is True
        and raw["group_released"] is True
        and raw["shutdown_warning"] is False
        and raw["monitor_samples"] >= 2
        and raw["max_gpu_processes"] >= 1
        and positive(raw["ready_s"]) < positive(raw["wall_s"]) <= BOOT_LIMIT + 20
    ):
        raise ValueError("unverified resource lifecycle")
    splits = ("dev",) if cal else SPLITS
    if any(tuple(raw[k]) != splits for k in ("answers", "plain", "quality_us")):
        raise ValueError("missing or unexpected quality split")
    if tuple(raw["workloads"]) != (("main",) if cal else tuple(LOADS)):
        raise ValueError("missing or reordered load")
    for split, times in raw["quality_us"].items():
        if tuple(times) != quality_order(tag) or any(
            type(t) is not int or positive(t) > raw["wall_s"] * 1e6
            for t in times.values()
        ):
            raise ValueError("invalid quality timing or order")
        for q, a in zip(probes(split), raw["answers"][split]):
            if re.fullmatch(PATTERNS[q["kind"]], a) is None:
                raise ValueError("structured answer failed its grammar")
    r = {
        k: raw[k]
        for k in (
            "tag",
            "config",
            "size",
            "peak_mib",
            "wall_s",
            "ready_s",
            "effective",
            "quality_us",
            "shutdown_warning",
        )
    }
    if type(r["shutdown_warning"]) is not bool:
        raise ValueError("invalid shutdown status")
    r["raw_sha256"] = digest(raw)
    r["quality"] = {s: score(s, answers) for s, answers in raw["answers"].items()}
    r["plain"] = {s: score(s, answers) for s, answers in raw["plain"].items()}
    r["loads"] = {}
    seen = 0
    for name, work in raw["workloads"].items():
        counts = work["dispatch"]
        if (
            set(counts) != {"FULL", "NONE"}
            or any(type(x) is not int or x < 0 for x in counts.values())
            or counts["NONE"] == 0
            or (counts["FULL"] > 0) != (group == "B")
        ):
            raise ValueError("no dispatch evidence or silent graph fallback")
        if work["preemptions"] != [0, 0] or any(
            type(x) is not int for x in work["preemptions"]
        ):
            raise ValueError("KV preemption or missing counter")
        seen += WARM
        if work["queue_before"][0] != seen:
            raise ValueError("unexpected requests on private server")
        seen += N
        r["loads"][name] = dict(summarize(name, work), dispatch=counts)
        if r["loads"][name]["dropped"]:
            raise ValueError("missing or short request")
    total = (
        sum(x["elapsed_s"] for x in r["loads"].values())
        + sum(sum(v.values()) for v in r["quality_us"].values()) / 1e6
    )
    if total > r["wall_s"] - r["ready_s"] + 0.002:
        raise ValueError("timing exceeds lifetime of server")
    return r


def contrast(rows, group, bar):
    pairs = [pair_verdict(rows["A" + i], rows[group + i]) for i in ("1", "2")]
    gains = {s: 100 * (fmean(p["ratios"][s] for p in pairs) - 1) for s in LOADS}
    reasons = [p["b"] + ":" + e for p in pairs for e in p["errors"]]
    if gains["main"] <= bar:
        reasons.append("main:within_noise")
    # Free generation represents another service contract. Flag regression even
    # when a structured-only rollout would be eligible.
    free_regressions = [
        p["b"] + ":" + split + ":" + err
        for p in pairs
        for split in SPLITS
        for err in quality_errors(
            rows[p["a"]]["plain"][split], rows[p["b"]]["plain"][split]
        )
    ]
    return {
        "pairs": pairs,
        "gain_pct": gains,
        "vetoes": reasons,
        "passed": not reasons,
        "plain_regressions": free_regressions,
    }


def compare(run, size, surface):
    rows = {}
    configs = {}
    lengths = {}
    for tag in ORDER:
        row = measure(run(tag), tag, size, surface)
        cfg = row["effective"]
        if cfg != configs.setdefault(arm(tag), cfg):
            raise ValueError("effective settings changed between repeats")
        for name, x in row["loads"].items():
            if lengths.setdefault(name, x["length_hash"]) != x["length_hash"]:
                raise ValueError("inconsistent prompt lengths")
        rows[tag] = row
    base, noise, _, _ = reference([rows[t] for t in ORDER[:3]])
    loads = [x for r in rows.values() for x in r["loads"].values()]
    return {
        "surface": surface,
        "size": size,
        "kept": list(noise.kept),
        "noise_pct": base.bar_pct,
        "contrasts": {k: contrast(rows, k, base.bar_pct) for k in ("B", "C")},
        "timed": N * len(loads),
        "completed": sum(x["completed"] for x in loads),
        "warm_requests": WARM * len(loads),
        "quality_checks": 2
        * sum(q["n"] for r in rows.values() for q in r["quality"].values()),
        "peak_mib": max(r["peak_mib"] for r in rows.values()),
        "trial_seconds": sum(r["wall_s"] for r in rows.values()),
        "timed_seconds": sum(x["elapsed_s"] for x in loads),
        "rounds": list(rows.values()),
    }
