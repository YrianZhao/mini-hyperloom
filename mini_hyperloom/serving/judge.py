"""One controller for live runs and offline replay. Selection never sees the held-out data."""

from __future__ import annotations

import math
from statistics import fmean, median

from ..gate.accuracy import baseline_accuracy
from ..gate.decision import Action, decide
from ..gate.inferencex import (
    DispersionThreshold,
    InferenceXBaseline,
    InferenceXReading,
    compare,
    confirm,
)
from ..gate.math_utils import GRADED_OUTPUT
from ..search import p95, positive
from ..spec import digest
from .launch import check_effective
from .protocol import (
    DEFAULT,
    DIAGNOSTIC,
    FACTORIAL,
    HOLDOUT_MIN,
    LOADS,
    MIDPOINT,
    OUTPUT,
    TPOT_MAX,
    TTFT_MAX,
    WARM,
    N,
    grade,
    inputs,
)


def summarize(name, run):
    concurrency, length = LOADS[name]
    if run["hash"] != digest(inputs(name)) or run["warm_n"] != WARM:
        raise ValueError("input or warmup drift")
    elapsed = positive(run["elapsed_us"])
    ids, intervals, firsts, tpot, latency, lengths = set(), [], [], [], [], []
    for idx, prompt, n, sent, first, last, end in run["samples"]:
        if any(type(x) is not int for x in (idx, prompt, n, sent, first, last, end)):
            raise ValueError("non-integer sample")
        if not 0 <= idx < N or idx in ids:
            raise ValueError("duplicate or unknown ID")
        ids.add(idx)
        if not (0 <= sent < first <= last <= end <= elapsed) or not (
            0 < prompt <= 512 - OUTPUT
        ):
            raise ValueError("invalid timestamp or context length")
        if length and prompt != length:
            raise ValueError("unexpected prompt token count")
        intervals += [(sent, 1), (end, -1)]
        if not 0 <= n <= OUTPUT:
            raise ValueError("impossible token count")
        if n != OUTPUT:
            continue
        firsts.append((first - sent) / 1000)
        latency.append((end - sent) / 1000)
        tpot.append((last - first) / (n - 1) / 1000)
        lengths.append((idx, prompt))
    if not firsts:
        raise ValueError("no completed requests")
    high = active = 0
    for _, change in sorted(intervals):
        active += change
        high = max(high, active)
    if high > concurrency or (len(ids) == N and high != concurrency):
        raise ValueError("concurrency changed")
    count0, sum0 = run["queue_before"]
    count1, sum1 = run["queue_after"]
    if (
        type(count0) is not int
        or type(count1) is not int
        or count0 < WARM
        or count1 - count0 != N
        or not 0 <= sum0 <= sum1
        or not math.isfinite(sum1)
    ):
        raise ValueError("server did not account for the timed requests")
    sizes = [size for _, size in sorted(lengths)]
    return {
        "tps": len(firsts) * OUTPUT * 1e6 / elapsed,
        "elapsed_s": elapsed / 1e6,
        "completed": len(firsts),
        "dropped": N - len(firsts),
        "concurrency": high,
        "ttft_ms": p95(firsts),
        "tpot_ms": p95(tpot),
        "e2e_ms": p95(latency),
        "mean_queue_ms": (sum1 - sum0) * 1000 / N,
        "input_range": [min(sizes), max(sizes)],
        "mean_input": fmean(sizes),
        "length_hash": digest(sizes),
    }


def measure(raw):
    final = raw["mode"] == "final"
    if set(raw["workloads"]) != (set(LOADS) if final else {"main"}) or (
        set(raw["answers"]) != ({"dev", "test"} if final else {"dev"})
    ):
        raise ValueError("unexpected split")
    check_effective(raw["config"], raw["effective"])
    if (
        not 0 < positive(raw["peak_mib"]) < 8192
        or not 0 <= raw["pre_mib"] <= 16
        or not 0 <= raw["post_mib"] <= 16
        or raw["port_released"] is not True
        or raw["monitor_samples"] < 2
        or raw["max_gpu_processes"] < 1
        or positive(raw["ready_s"]) >= positive(raw["wall_s"])
    ):
        raise ValueError("unverified resource lifecycle")
    row = {
        k: raw[k]
        for k in ("tag", "config", "mode", "peak_mib", "ready_s", "wall_s", "effective")
    }
    row["quality"] = {s: grade(s, v) for s, v in raw["answers"].items()}
    row["loads"] = {s: summarize(s, v) for s, v in raw["workloads"].items()}
    row["raw_sha256"] = digest(raw)
    if (
        sum(x["elapsed_s"] for x in row["loads"].values())
        > row["wall_s"] - row["ready_s"] + 0.002
    ):
        raise ValueError("timed requests exceed the lifetime of the server")
    if raw["mode"] == "diagnostic" and row["loads"]["main"]["dropped"]:
        raise ValueError("incomplete diagnostic measurement")
    return row


def quality_errors(reference, observed):
    """Compare per-question identities: losing a correct item is still a regression at a tie."""
    errors = []
    for key in ("strict_miss", "value_miss"):
        new = sorted(set(observed[key]) - set(reference[key]))
        if new:
            errors.append(key + "=" + ",".join(map(str, new)))
    return errors


def load_errors(a, b):
    errors = []
    if b["dropped"]:
        errors.append("dropped_or_short")
    if b["ttft_ms"] > a["ttft_ms"] * TTFT_MAX:
        errors.append("ttft_p95")
    if b["tpot_ms"] > a["tpot_ms"] * TPOT_MAX:
        errors.append("tpot_p95")
    return errors


def reference(rows):
    stats = [r["loads"]["main"] for r in rows]
    if any(x["dropped"] for x in stats):
        raise ValueError("incomplete default baseline")
    dev = [r["quality"]["dev"] for r in rows]
    noise = DispersionThreshold(tuple(x["tps"] for x in stats))
    base = InferenceXBaseline(
        noise.threshold_pct, baseline_accuracy([x["score"] for x in dev])
    )
    # Conservative comparison: only a consistently missed question is safe to miss.
    allowed = {
        key: sorted(set.intersection(*(set(q[key]) for q in dev)))
        for key in ("strict_miss", "value_miss")
    }
    latencies = {k: median(x[k] for x in stats) for k in ("ttft_ms", "tpot_ms")}
    return base, noise, allowed, latencies


def pair_verdict(a, b):
    ratios, errors = {}, []
    for split, qa in a["quality"].items():
        qb = b["quality"][split]
        if qa["score"] < 0.5 or qb["score"] < 0.5:
            errors.append(split + ":strict_below_floor")
        for e in quality_errors(qa, qb):
            errors.append(split + ":" + e)
    for name, ra in a["loads"].items():
        rb = b["loads"][name]
        if ra["dropped"]:
            raise ValueError("invalid final default")
        if not rb["dropped"] and ra["length_hash"] != rb["length_hash"]:
            raise ValueError("different prompt lengths in pair")
        ratio = rb["tps"] / ra["tps"]
        ratios[name] = ratio
        if ratio <= 1 if name == "main" else ratio < HOLDOUT_MIN:
            errors.append(name + ":throughput")
        errors.extend(name + ":" + e for e in load_errors(ra, rb))
    return {"a": a["tag"], "b": b["tag"], "ratios": ratios, "errors": errors}


def should_probe_midpoint(trials):
    # Spend a fifth search slot only if relaxing a binding cap helped but no
    # full-cap candidate cleared the gates. This branch never reads final data.
    speed = {t["config"]: t["first_tps"] for t in trials}
    return (
        not any(t["eligible"] for t in trials)
        and speed["16x512"] > 1.5 * speed["4x512"]
    )


def campaign(run, surface):
    rows, trials = [], []
    configs = {}
    runtime = None

    def take(tag, label, mode):
        nonlocal runtime
        raw = run(tag, label, mode)
        if (raw["tag"], raw["config"], raw["mode"], raw["surface"]) != (
            tag,
            label,
            mode,
            surface,
        ):
            raise ValueError("wrong round identity or protocol drift at " + tag)
        cfg = raw["effective"]
        if configs.setdefault(label, cfg) != cfg:
            raise ValueError("effective configuration changed")
        software = (cfg["torch"], cfg["cuda"])
        if runtime is None:
            runtime = software
        if runtime != software:
            raise ValueError("runtime drift")
        row = measure(raw)
        rows.append(row)
        return row

    baselines = [take(f"default-{i}", DEFAULT, "baseline") for i in range(1, 4)]
    base, noise, allowed, latencies = reference(baselines)
    parent = {GRADED_OUTPUT: fmean(noise.kept)}
    best = DEFAULT
    best_tps = parent[GRADED_OUTPUT]

    def reading(row):
        loads = row["loads"]["main"]
        return InferenceXReading(
            loads["tps"], row["quality"]["dev"]["score"], loads["dropped"]
        )

    def probe(label, reason):
        nonlocal best, best_tps
        tag = "probe-" + label
        first = take(tag, label, "search")
        sample = [first]
        decision = compare(reading(first), base, parent, tag)
        if decide(decision) == Action.RETEST:
            second = take(tag + "-again", label, "confirm")
            sample.append(second)
            decision = confirm(decision, reading(second), base, parent, second["tag"])
        action = decide(decision)
        errors = list(decision.refused_by)
        if decision.accuracy.value == "failed":
            errors.append("accuracy")
        for r in sample:
            failed = load_errors(latencies, r["loads"]["main"]) + quality_errors(
                allowed, r["quality"]["dev"]
            )
            errors.extend(r["tag"] + ":" + e for e in failed)
        eligible = action == Action.COMMIT and not errors
        score = decision.recorded_value[GRADED_OUTPUT]
        if eligible and score > best_tps:
            best, best_tps = label, score
        trials.append(
            {
                "config": label,
                "reason": reason,
                "action": action.value,
                "tags": [r["tag"] for r in sample],
                "eligible": eligible,
                "gain_pct": decision.gain_pct,
                "reasons": errors,
                "incumbent": best,
                "first_tps": first["loads"]["main"]["tps"],
            }
        )

    for label in FACTORIAL:
        probe(label, "factorial")
    if should_probe_midpoint(trials):
        probe(MIDPOINT, "binding_cap_but_no_winner")

    # Choose once. A diagnostic comparison is never allowed to change this choice.
    challenger = best if best != DEFAULT else DIAGNOSTIC
    a1, b1, b2, a2 = [
        take(tag, label, "final")
        for tag, label in (
            ("A1", DEFAULT),
            ("B1", challenger),
            ("B2", challenger),
            ("A2", DEFAULT),
        )
    ]
    pairs = [pair_verdict(a1, b1), pair_verdict(a2, b2)]
    gains = {s: 100 * (fmean(p["ratios"][s] for p in pairs) - 1) for s in LOADS}
    vetoes = [] if best != DEFAULT else ["no_eligible_candidate"]
    for p in pairs:
        vetoes.extend(p["b"] + ":" + err for err in p["errors"])
    if gains["main"] <= base.bar_pct:
        vetoes.append("main:within_noise")
    recommendation = DEFAULT if vetoes else best

    # Matched factorial observations in reverse order. Diagnostic only. They
    # cannot re-open the search, even if the provisional favourite looks worse.
    for label in reversed(FACTORIAL):
        take("mirror-" + label, label, "diagnostic")
    groups = {
        k: [
            r
            for r in rows
            if r["config"] == k and r["mode"] in ("search", "diagnostic")
        ]
        for k in FACTORIAL
    }
    means = {
        k: {
            field: fmean(r["loads"]["main"][field] for r in group)
            for field in ("tps", "ttft_ms", "tpot_ms", "e2e_ms", "mean_queue_ms")
        }
        for k, group in groups.items()
    }
    loads = [w for r in rows for w in r["loads"].values()]
    return {
        "root": DEFAULT,
        "surface": surface,
        "baseline_tps": parent[GRADED_OUTPUT],
        "kept": list(noise.kept),
        "noise_pct": base.bar_pct,
        "latency_reference_ms": latencies,
        "trials": trials,
        "locked": best,
        "challenger": challenger,
        "pairs": pairs,
        "gain_pct": gains,
        "vetoes": vetoes,
        "recommendation": recommendation,
        "factorial_means": means,
        "completed": sum(w["completed"] for w in loads),
        "timed": N * len(loads),
        "quality_checks": sum(q["n"] for r in rows for q in r["quality"].values()),
        "warm_requests": WARM * len(loads),
        "trial_seconds": sum(r["wall_s"] for r in rows),
        "search_seconds": sum(
            r["wall_s"] for r in rows if r["mode"] in ("baseline", "search", "confirm")
        ),
        "timed_seconds": sum(w["elapsed_s"] for w in loads),
        "peak_mib": max(r["peak_mib"] for r in rows),
        "rounds": rows,
    }
