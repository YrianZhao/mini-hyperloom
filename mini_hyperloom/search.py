"""The same deterministic controller drives real runs and CPU-only replay."""

from __future__ import annotations

import math
from statistics import fmean, median

from .gate.accuracy import baseline_accuracy
from .gate.decision import Action, decide
from .gate.inferencex import (
    DispersionThreshold,
    InferenceXBaseline,
    InferenceXReading,
    compare,
    confirm,
)
from .gate.math_utils import GRADED_OUTPUT
from .spec import LOADS, ROOT, answers, prompt_hash

TTFT_FACTOR = 1.15
TPOT_LIMIT_MS = 20
HOLDOUT_FLOOR = 0.95


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("missing or invalid measurement")
    return value


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def summarize(name, raw):
    """Rebuild every metric from request completions, counting short outputs as drops."""
    work = LOADS[name]
    if raw["prompt_hash"] != prompt_hash(name):
        raise ValueError("prompt drift")
    elapsed = positive(raw["elapsed_s"])
    seen, ttft, tpot = set(), [], []
    for idx, n, first, total in raw["samples"]:
        if type(idx) is not int or idx in seen or not 0 <= idx < work.requests:
            raise ValueError("duplicate or unknown request")
        seen.add(idx)
        if type(n) is not int or not 0 <= n <= work.output_len:
            raise ValueError("invalid token count")
        if n != work.output_len:
            continue
        if positive(first) >= positive(total) or total > elapsed * 1000:
            raise ValueError("invalid timestamps")
        ttft.append(first)
        tpot.append((total - first) / (n - 1))
    if not ttft:
        raise ValueError("no complete requests")
    return {
        "tps": len(ttft) * work.output_len / elapsed,
        "completed": len(ttft),
        "dropped": work.requests - len(ttft),
        "ttft_ms": p95(ttft),
        "tpot_ms": p95(tpot),
    }


def measure(raw, final):
    expected = set(LOADS) if final else {"tune"}
    if set(raw["workloads"]) != expected:
        raise ValueError("wrong evaluation split")
    expected_answers = answers()
    if len(raw["answers"]) != len(expected_answers) or not all(
        isinstance(x, str) for x in raw["answers"]
    ):
        raise ValueError("incomplete quality probe")
    misses = [
        i
        for i, (a, b) in enumerate(zip(raw["answers"], expected_answers))
        if a.strip() != b
    ]
    return dict(
        tag=raw["tag"],
        config=raw["config"],
        miss=misses,
        score=1 - len(misses) / len(expected_answers),
        **{k: summarize(k, v) for k, v in raw["workloads"].items()},
    )


def defects(row, name, ttft_limit, allowed_misses):
    r = row[name]
    errors = []
    if r["dropped"]:
        errors.append("dropped_or_short")
    if r["ttft_ms"] > ttft_limit:
        errors.append("ttft_p95")
    if r["tpot_ms"] > TPOT_LIMIT_MS:
        errors.append("tpot_p95")
    if set(row["miss"]) - allowed_misses:
        errors.append("new_wrong_answer")
    return errors


def proposals(trials):
    """Probe the concurrency cap first, then use feedback. Always include a wide control."""
    if not trials:
        return "8x512", "raise_sequence_cap"
    if len(trials) == 1:
        if trials[0]["eligible"]:
            return "16x512", "fill_concurrency_after_gain"
        return "2x512", "check_smaller_batches_after_rejection"
    return "16x2048", "full_batch_control"


def campaign(run):
    rows, trials = [], []
    surface = None

    def take(tag, config, final=False):
        nonlocal surface
        raw = run(tag, config, final)
        if not rows:
            surface = raw["surface"]
        if not surface or (raw["tag"], raw["config"], raw["surface"]) != (
            tag,
            config,
            surface,
        ):
            raise ValueError("out-of-order or incomparable run")
        row = measure(raw, final)
        rows.append(row)
        return row

    roots = [take(f"base{i}", ROOT) for i in range(1, 4)]
    if any(r["tune"]["dropped"] or r["tune"]["tpot_ms"] > TPOT_LIMIT_MS for r in roots):
        raise ValueError("unhealthy baseline")
    noise = DispersionThreshold(tuple(r["tune"]["tps"] for r in roots))
    base = InferenceXBaseline(
        noise.threshold_pct, baseline_accuracy([r["score"] for r in roots])
    )
    parent = {GRADED_OUTPUT: fmean(noise.kept)}
    allowed = set.intersection(*(set(r["miss"]) for r in roots))
    limit = TTFT_FACTOR * median(r["tune"]["ttft_ms"] for r in roots)

    def reading(row):
        t = row["tune"]
        return InferenceXReading(t["tps"], row["score"], t["dropped"])

    locked, best_tps = ROOT, parent[GRADED_OUTPUT]
    for i in range(1, 4):
        config, why = proposals(trials)
        first = take(f"try{i}", config)
        candidate = [first]
        judge = compare(reading(first), base, parent, first["tag"])
        if decide(judge) == Action.RETEST:
            second = take(f"try{i}-confirm", config)
            candidate.append(second)
            judge = confirm(judge, reading(second), base, parent, second["tag"])
        action = decide(judge)
        reasons = list(judge.refused_by)
        for row in candidate:
            reasons.extend(
                f"{row['tag']}:{e}" for e in defects(row, "tune", limit, allowed)
            )
        if judge.accuracy.value == "failed":
            reasons.append("accuracy")
        eligible = action == Action.COMMIT and not reasons
        tps = judge.recorded_value[GRADED_OUTPUT]
        # A small difference between two eligible configurations does not justify switching.
        if eligible and tps > best_tps * (1 + base.bar_pct / 100):
            locked, best_tps = config, tps
        trials.append(
            {
                "config": config,
                "proposal": why,
                "runs": [r["tag"] for r in candidate],
                "action": action.value,
                "gain_pct": judge.gain_pct,
                "eligible": eligible,
                "reasons": reasons,
                "incumbent": locked,
            }
        )

    # Freeze the choice before opening the holdout. There is no runner-up retry.
    vetoes, gains = [], {}
    if locked != ROOT:
        a1, b1, b2, a2 = [
            take(f"final-{label}", c, True)
            for label, c in (("a1", ROOT), ("b1", locked), ("b2", locked), ("a2", ROOT))
        ]
        for name in LOADS:
            ratios = []
            for a, b in ((a1, b1), (a2, b2)):
                cap = a[name]["ttft_ms"] * TTFT_FACTOR
                if name == "tune":
                    cap = min(cap, limit)
                for row in (a, b):
                    for err in defects(row, name, cap, allowed):
                        vetoes.append(f"{name}:{row['tag']}:{err}")
                ratio = b[name]["tps"] / a[name]["tps"]
                ratios.append(ratio)
                if (name == "holdout" and ratio < HOLDOUT_FLOOR) or (
                    name == "tune" and ratio <= 1
                ):
                    vetoes.append(f"{name}:{b['tag']}:throughput")
            gains[name] = (fmean(ratios) - 1) * 100
        if gains["tune"] <= base.bar_pct:
            vetoes.append("tune:within_noise")
    return {
        "root": ROOT,
        "kept": list(noise.kept),
        "noise_pct": base.bar_pct,
        "ttft_budget_ms": limit,
        "trials": trials,
        "locked": locked,
        "vetoes": vetoes,
        "recommendation": ROOT if vetoes else locked,
        "gain_pct": gains,
        "rounds": rows,
    }
