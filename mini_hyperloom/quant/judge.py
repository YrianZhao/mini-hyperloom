"""Live and offline evaluations share this pure code. Reject incomplete or mixed runs."""

from __future__ import annotations

import math
import re
from statistics import fmean

from ..search import p95
from ..spec import digest
from .design import (
    BASELINE,
    MAX_DROP,
    MAX_S,
    MIN_GAIN,
    OPTIONS,
    QUALITY,
    SCREEN,
    SLO_US,
    TOKENS,
    WEIGHT_BUDGET,
    loads,
    split,
    validate_runtime,
)
from .models import LIMIT_MIB, weight_bytes
from .workloads import FIXED, LIMITS, REGEX, N, bank


def summarize(work, pool, name, seen):
    count = N[pool][name]
    warm = N["warm"][name]
    if (
        work["load"] != name
        or work["warm_n"] != warm
        or work["concurrency"] != LIMITS[name]
        or work["encoded"] != TOKENS[pool][name]["ids"]
        or work["warm_encoded"] != TOKENS["warm"][name]["ids"]
    ):
        raise ValueError("prompt, warmup or load changed")
    if work["preemptions"] != [0, 0] or any(
        type(x) is not int for x in work["preemptions"]
    ):
        raise ValueError("KV cache preemption")
    before, after = work["queue_before"], work["queue_after"]
    if (
        before[0] != seen + warm
        or after[0] != seen + warm + count
        or any(
            type(s[0]) is not int
            or type(s[1]) not in (int, float)
            or not math.isfinite(s[1])
            for s in (before, after)
        )
        or not 0 <= before[1] <= after[1]
    ):
        raise ValueError("outstanding or unexplained requests")
    dispatch = work["dispatch"]
    if (
        set(dispatch) != {"FULL", "NONE", "PIECEWISE"}
        or any(type(n) is not int or n < 0 for n in dispatch.values())
        or not dispatch["FULL"]
        or dispatch["PIECEWISE"]
        or not dispatch["NONE"]
    ):
        raise ValueError("missing prefill or unexpected execution path")
    usec = work["elapsed_us"]
    if type(usec) is not int or usec <= 0 or len(work["samples"]) != count:
        raise ValueError("invalid duration or incomplete results")
    ttfts, tpots, e2es, wrong, late, events = [], [], [], [], [], []
    nt = 0
    groups = {}
    fixed = name in FIXED
    lengths = TOKENS[pool][name]["lengths"]
    cases = bank(pool, name)
    for i, row in enumerate(work["samples"]):
        if len(row) != (7 if fixed else 6) or any(
            type(y) is not int for y in (row if fixed else row[:-1])
        ):
            raise ValueError("invalid observation")
        idx, prompt, n, sent = row[:4]
        end = row[-1] if fixed else row[-2]
        if (
            idx != i
            or prompt != lengths[i]
            or not 0 < n <= 32
            or not 0 <= sent < end <= usec
            or prompt + n > 192
        ):
            raise ValueError("invalid id, token count or time order")
        nt += n
        events.extend(((sent, 1), (end, -1)))
        e2es.append((end - sent) / 1000)
        if fixed:
            if not (n == 32 and prompt == 128 and sent < row[4] <= row[5] <= end):
                raise ValueError("short or inconsistent stream")
            ttfts.append((row[4] - sent) / 1000)
            tpots.append((row[5] - row[4]) / 31000)
        else:
            answer = row[-1]
            if not isinstance(answer, str) or not re.fullmatch(REGEX, answer):
                raise ValueError("malformed numeric reply")
            q = cases[i]
            right = answer == q["target"]
            timely = end - sent <= SLO_US
            if not right:
                wrong.append(i)
            if not timely:
                late.append(i)
            group = groups.setdefault(
                q["lang"] + "-" + q["kind"], {"n": 0, "right": 0, "timely_right": 0}
            )
            group["n"] += 1
            group["right"] += int(right)
            group["timely_right"] += int(right and timely)
    c = peak = 0
    for _, delta in sorted(events):
        c += delta
        peak = max(c, peak)
    if c != 0 or peak != LIMITS[name]:
        raise ValueError("client concurrency not observed")
    res = {
        "n": count,
        "elapsed_us": usec,
        "output_tokens": nt,
        "peak_concurrency": peak,
        "tps": nt * 1e6 / usec,
        "rps": count * 1e6 / usec,
        "p95_ms": p95(e2es),
        "queue_ms": (after[1] - before[1]) * 1000 / count,
        "full": dispatch["FULL"],
    }
    if fixed:
        return dict(res, ttft_ms=p95(ttfts), tpot_ms=p95(tpots))
    on_time = count - len(set(wrong) | set(late))
    return dict(
        res,
        n_right=count - len(wrong),
        wrong=wrong,
        late=late,
        on_time=on_time,
        accuracy=(count - len(wrong)) / count,
        goodput=on_time * 1e6 / usec,
        groups=groups,
    )


def visit(raw, key, tag, surface):
    if (raw["key"], raw["tag"], raw["surface"]) != (key, tag, surface):
        raise ValueError("unexpected model, visit or source")
    validate_runtime(key, raw["effective"])
    for field in (
        "pre_mib",
        "post_mib",
        "monitor_samples",
        "max_gpu_processes",
        "torch_peak_bytes",
    ):
        if type(raw[field]) is not int:
            raise ValueError("invalid process data")
    if not (
        0 <= raw["pre_mib"] <= 16
        and 0 <= raw["post_mib"] <= 16
        and raw["port_released"] is True
        and raw["group_released"] is True
        and raw["shutdown_warning"] is False
        and raw["monitor_samples"] >= 2
        and raw["max_gpu_processes"] >= 1
        and 0 < raw["ready_s"] < raw["wall_s"] <= MAX_S + 35
        and weight_bytes(key) * 0.90 < raw["peak_mib"] * 2**20 < LIMIT_MIB[key] * 2**20
        and weight_bytes(key) * 0.90 < raw["torch_peak_bytes"] < LIMIT_MIB[key] * 2**20
    ):
        raise ValueError("resource check failed")
    if list(raw["batches"]) != list(loads(tag)):
        raise ValueError("load order or membership changed")
    batches = {}
    seen = duration = 0
    for name, work in raw["batches"].items():
        batches[name] = summarize(work, split(tag), name, seen)
        seen += batches[name]["n"] + work["warm_n"]
        duration += batches[name]["elapsed_us"]
    if duration / 1e6 > raw["wall_s"] - raw["ready_s"] + 0.002:
        raise ValueError("timing exceeds experiment duration")
    return {
        "key": key,
        "tag": tag,
        "batches": batches,
        "sha256": digest(raw),
        "peak_mib": raw["peak_mib"],
        "wall_s": raw["wall_s"],
        "ready_s": raw["ready_s"],
        "effective": raw["effective"],
        "post_mib": raw["post_mib"],
    }


def select(pilots):
    if set(pilots) != set(SCREEN):
        raise ValueError("selection requires exactly three 32B screens")
    candidates = {}
    for key in SCREEN:
        rows = pilots[key]["rounds"]
        if [(x["tag"], x["key"]) for x in rows] != [("S1", key), ("S2", key)]:
            raise ValueError("wrong profile or confirmation bank in search")
        data = [x["batches"]["route"] for x in rows]
        rec = {
            "min_accuracy": min(x["accuracy"] for x in data),
            "min_goodput": min(x["goodput"] for x in data),
            "max_p95_ms": max(x["p95_ms"] for x in data),
            "peak_mib": max(r["peak_mib"] for r in rows),
        }
        rec["reasons"] = [
            k
            for k, v in {
                "memory": rec["peak_mib"] >= WEIGHT_BUDGET,
                "quality": rec["min_accuracy"] < QUALITY,
                "latency": rec["max_p95_ms"] > SLO_US / 1000,
                "empty": rec["min_goodput"] <= 0,
            }.items()
            if v
        ]
        candidates[key] = rec

    def rank(k):
        row = candidates[k]
        return (-row["min_goodput"], row["max_p95_ms"], row["peak_mib"], k)

    winner = min(
        (k for k in OPTIONS if not candidates[k]["reasons"]), key=rank, default=None
    )
    return {
        "winner": winner,
        "candidates": candidates,
        "evidence": {k: [r["sha256"] for r in v["rounds"]] for k, v in pilots.items()},
    }


def compare(a, b):
    x, y = (row["batches"]["route"] for row in (a, b))
    z, w = (row["batches"]["stock"] for row in (a, b))
    if x["n"] != y["n"] or x["n"] != N["hold"]["route"]:
        raise ValueError("mismatched held-out questions")
    gain = y["goodput"] / x["goodput"] - 1 if x["goodput"] else None
    failures = [
        k
        for k, v in {
            "speed": gain is None or gain < MIN_GAIN,
            "latency": y["p95_ms"] > SLO_US / 1000,
            "quality": y["accuracy"] < QUALITY,
            "drop": x["n_right"] - y["n_right"] > x["n"] * MAX_DROP,
            "memory": b["peak_mib"] >= WEIGHT_BUDGET,
        }.items()
        if v
    ]
    return {
        "gain": gain,
        "fixed_gain": b["batches"]["batch"]["tps"] / a["batches"]["batch"]["tps"] - 1,
        "lost": sorted(set(y["wrong"]) - set(x["wrong"])),
        "fixed": sorted(set(x["wrong"]) - set(y["wrong"])),
        "stock_lost": sorted(set(w["wrong"]) - set(z["wrong"])),
        "stock_fixed": sorted(set(z["wrong"]) - set(w["wrong"])),
        "peak_reduction": 1 - b["peak_mib"] / a["peak_mib"],
        "errors": failures,
    }


def schedule(key, choice):
    if key != "confirm":
        if choice is not None or key not in LIMIT_MIB:
            raise ValueError("invalid screening profile")
        return [(t, key) for t in ("S1", "S2")]
    if not choice or choice["winner"] not in OPTIONS:
        raise ValueError("no eligible 32B configuration")
    selected = choice["winner"]
    return [("A1", BASELINE), ("B1", selected), ("B2", selected), ("A2", BASELINE)]


def campaign(run, key, surface, choice=None):
    rounds = []
    configs = {}
    for tag, profile in schedule(key, choice):
        record = visit(run(tag, profile), profile, tag, surface)
        if configs.setdefault(profile, record["effective"]) != record["effective"]:
            raise ValueError("different runtime within a pair")
        rounds.append(record)
    result = {
        "schema": "mh-quant-v1",
        "study": key,
        "rounds": rounds,
        "peak_mib": max(r["peak_mib"] for r in rounds),
        "completed": sum(b["n"] for r in rounds for b in r["batches"].values()),
        "warmup": sum(N["warm"][name] for r in rounds for name in r["batches"]),
        "output_tokens": sum(
            b["output_tokens"] for r in rounds for b in r["batches"].values()
        ),
    }
    if choice:
        pairs = [compare(rounds[0], rounds[1]), compare(rounds[3], rounds[2])]
        gains = [p["gain"] for p in pairs]
        result.update(
            selection=choice,
            pairs=pairs,
            passed=not any(p["errors"] for p in pairs),
            mean_gain=None if None in gains else fmean(gains),
        )
    return result
