"""Paired CUDA Graph validation. It cannot change the scheduling recommendation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import fmean

from ..search import positive
from ..serving.judge import pair_verdict, quality_errors, reference, summarize
from ..serving.protocol import (
    DEFAULT,
    KV_BYTES,
    LOADS,
    WARM,
    N,
    contract,
    server_args,
)
from ..spec import digest, file_hash
from .quality import PATTERNS, assess, questions

CONTROL, GRAPH = "NONE", "FULL_DECODE_ONLY"
SIZES = [1, 2, 4, 8, 16]
ORDER = [
    ("base1", CONTROL),
    ("base2", CONTROL),
    ("base3", CONTROL),
    ("A1", CONTROL),
    ("B1", GRAPH),
    ("B2", GRAPH),
    ("A2", CONTROL),
]


def args_for(arm):
    if arm not in (CONTROL, GRAPH):
        raise ValueError("unknown graph configuration")
    common = server_args(DEFAULT)
    common.remove("--enforce-eager")
    config = {"mode": 0, "cudagraph_mode": arm, "cudagraph_capture_sizes": SIZES}
    return common + [
        "--cudagraph-metrics",
        "--compilation-config",
        json.dumps(config, separators=(",", ":")),
    ]


def protocol():
    parent = contract()
    keys = (
        "files",
        "model",
        "versions",
        "loads",
        "limits",
        "sample_columns",
        "sampling",
        "quality",
    )
    src = Path(__file__).resolve().parent
    return {
        **{k: parent[k] for k in keys},
        "schema": "mh-decode-1",
        "shared_source": parent["source"],
        "source": {
            k: file_hash(src / (k + ".py"))
            for k in ("design", "server", "run", "__main__", "quality")
        },
        "output_contract": {
            "regex": PATTERNS,
            "fresh": questions("fresh"),
            "historical_split": "test",
            "structured_first": ["B1", "A2"],
            "scope": "quality requests only, never the fixed-length performance traffic",
        },
        "arms": {arm: args_for(arm) for arm in (CONTROL, GRAPH)},
        "order": [list(obj) for obj in ORDER],
        "measurement": "vllm.scheduler_stats.cudagraph_stats",
    }


def dispatch_counts(text):
    result = {}
    for mode in ("NONE", "FULL"):
        rows = re.findall(
            r"^mh_" + mode.lower() + r"_steps_total[ \t]+(\S+)", text, re.MULTILINE
        )
        if len(rows) != 1 or not float(rows[0]).is_integer() or float(rows[0]) < 0:
            raise ValueError("missing or invalid graph dispatch counts")
        result[mode] = int(float(rows[0]))
    return result


def check_config(cfg, arm):
    expected = {
        "eager": False,
        "tp": 1,
        "kv_bytes": KV_BYTES,
        "dtype": "torch.bfloat16",
        "max_model_len": 512,
        "chunked": True,
        "prefix": False,
        "compilation": 0,
        "mode": arm,
    }
    if any(cfg[k] != v for k, v in expected.items()) or (
        arm == GRAPH and cfg["sizes"] != SIZES
    ):
        raise ValueError("different runtime or capture shapes")
    if (
        not cfg["torch"]
        or not cfg["cuda"]
        or any(
            type(cfg[k]) is not int or cfg[k] <= 0
            for k in ("max_num_seqs", "max_num_batched_tokens")
        )
    ):
        raise ValueError("unresolved device or scheduler")


def measure(raw):
    arm = raw["config"]
    check_config(raw["effective"], arm)
    final = raw["mode"] == "final"
    if set(raw["workloads"]) != (set(LOADS) if final else {"main"}) or set(
        raw["answers"]
    ) != ({"dev", "test", "fresh"} if final else {"dev"}):
        raise ValueError("missing or unexpected workload")
    if set(raw["plain"]) != set(raw["answers"]) or set(raw["quality_us"]) != set(
        raw["answers"]
    ):
        raise ValueError("unmatched quality probes")
    for split, times in raw["quality_us"].items():
        order = (
            ["structured", "plain"]
            if raw["tag"] in ("B1", "A2")
            else ["plain", "structured"]
        )
        if list(times) != order or any(
            positive(t) > raw["wall_s"] * 1e6 for t in times.values()
        ):
            raise ValueError("invalid quality timing or changed execution order")
        for q, reply in zip(questions(split), raw["answers"][split]):
            if re.fullmatch(PATTERNS[q["kind"]], reply) is None:
                raise ValueError("invalid structured reply")
    if not (
        0 < positive(raw["peak_mib"]) < 8192
        and 0 <= raw["post_mib"] <= 16
        and 0 <= raw["pre_mib"] <= 16
        and raw["port_released"] is True
        and raw["monitor_samples"] >= 2
        and raw["max_gpu_processes"] >= 1
        and positive(raw["ready_s"]) < positive(raw["wall_s"])
    ):
        raise ValueError("unverified resource lifecycle")
    r = {
        key: raw[key]
        for key in (
            "tag",
            "config",
            "mode",
            "peak_mib",
            "wall_s",
            "ready_s",
            "effective",
        )
    }
    r["raw_sha256"] = digest(raw)
    r["quality"] = {s: assess(s, answers) for s, answers in raw["answers"].items()}
    r["plain"] = {s: assess(s, answers) for s, answers in raw["plain"].items()}
    r["quality_us"] = raw["quality_us"]
    r["loads"] = {}
    for name, work in raw["workloads"].items():
        counts = work["dispatch"]
        if (
            set(counts) != {"NONE", "FULL"}
            or any(type(x) is not int or x < 0 for x in counts.values())
            or counts["NONE"] == 0
            or (counts["FULL"] > 0) != (arm == GRAPH)
        ):
            raise ValueError("unexpected runtime dispatch or silent fallback")
        r["loads"][name] = dict(summarize(name, work), dispatch=counts)
    if (
        sum(x["elapsed_s"] for x in r["loads"].values())
        > r["wall_s"] - r["ready_s"] + 0.002
    ):
        raise ValueError("timed requests exceed server lifetime")
    return r


def compare_modes(run, surface):
    rows = []
    common = None

    def take(tag, arm):
        nonlocal common
        mode = "baseline" if tag.startswith("base") else "final"
        raw = run(tag, arm, mode)
        if (raw["surface"], raw["tag"], raw["config"], raw["mode"]) != (
            surface,
            tag,
            arm,
            mode,
        ):
            raise ValueError("wrong graph arm, stage or protocol")
        cfg = {k: v for k, v in raw["effective"].items() if k not in ("mode", "sizes")}
        if common is None:
            common = cfg
        if common != cfg:
            raise ValueError("other engine parameters changed")
        row = measure(raw)
        rows.append(row)
        return row

    base, noise, _, _ = reference([take(*key) for key in ORDER[:3]])
    a1, b1, b2, a2 = [take(*key) for key in ORDER[3:]]
    pairs = [pair_verdict(a1, b1), pair_verdict(a2, b2)]
    gains = {s: 100 * (fmean(p["ratios"][s] for p in pairs) - 1) for s in LOADS}
    vetoes = [p["b"] + ":" + e for p in pairs for e in p["errors"]]
    if gains["main"] <= base.bar_pct:
        vetoes.append("main:within_noise")
    loads = [x for r in rows for x in r["loads"].values()]
    format_vetoes = [
        r["tag"] + ":" + split + ":" + e
        for r in rows
        for split, plain in r["plain"].items()
        for e in quality_errors(plain, r["quality"][split])
    ]
    if not all(
        r["quality"]["test"]["score"] > r["plain"]["test"]["score"]
        for r in (a1, b1, b2, a2)
    ):
        format_vetoes.append("test:no_consistent_improvement")
    return {
        "surface": surface,
        "root": CONTROL,
        "challenger": GRAPH,
        "recommendation": CONTROL if vetoes else GRAPH,
        "kept": list(noise.kept),
        "noise_pct": base.bar_pct,
        "vetoes": vetoes,
        "format_vetoes": format_vetoes,
        "pairs": pairs,
        "gain_pct": gains,
        "timed": N * len(loads),
        "completed": sum(x["completed"] for x in loads),
        "warm_requests": WARM * len(loads),
        "quality_checks": 2 * sum(x["n"] for r in rows for x in r["quality"].values()),
        "peak_mib": max(r["peak_mib"] for r in rows),
        "trial_seconds": sum(r["wall_s"] for r in rows),
        "timed_seconds": sum(x["elapsed_s"] for x in loads),
        "rounds": rows,
    }
