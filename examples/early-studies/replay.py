"""Replay the two pre-vLLM studies from recorded values. No CUDA imports."""

# ruff: noqa: E402  # The standalone entry point loads the sibling source tree.

import json
import math
import sys
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from mini_hyperloom.gate.accuracy import baseline_accuracy
from mini_hyperloom.gate.decision import decide
from mini_hyperloom.gate.inferencex import (
    DispersionThreshold,
    InferenceXBaseline,
    InferenceXReading,
    compare,
    confirm,
)
from mini_hyperloom.gate.judgement import Verdict
from mini_hyperloom.gate.math_utils import GRADED_OUTPUT


def read(filename):
    return json.loads((HERE / filename).read_text(encoding="utf-8"))


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} changed: {actual!r} != {expected!r}")


def replay(data, evidence):
    """Run the pinned AMD rules and compare every stored decision field."""
    check(data["source"], evidence["source"], "source")
    spread = DispersionThreshold(tuple(data["root_tps"]))
    baseline = InferenceXBaseline(
        spread.threshold_pct, baseline_accuracy(data["root_scores"])
    )
    check(list(spread.kept), evidence["kept"], "baseline")
    if not math.isclose(baseline.bar_pct, evidence["bar_pct"], abs_tol=1e-10):
        raise ValueError("noise threshold changed")
    results = []
    for trial in data["trials"]:
        key, score = trial["id"], trial["parent"]
        parent = {GRADED_OUTPUT: fmean(spread.kept) if score == "root" else score}
        first = compare(
            InferenceXReading(*trial["first"]), baseline, parent, key + "-1"
        )
        answer = first
        if first.verdict == Verdict.NEEDS_CONFIRM and "again" in trial:
            answer = confirm(
                first, InferenceXReading(*trial["again"]), baseline, parent, key + "-2"
            )
        results.append(
            {
                "id": key,
                "first": first.verdict.value,
                "verdict": answer.verdict.value,
                "gain_pct": round(answer.gain_pct, 4),
                "refused": list(answer.refused_by),
                "accuracy": answer.accuracy.value,
                "action": decide(answer).value,
            }
        )
    check(results, evidence["trials"], "trial results")
    return results


def check_probe(probe):
    batch, _, qlen, _, _ = probe["shape"]
    for arm, values in probe["raw"].items():
        check(len(values), probe["order"].count(arm), "visits")
        for item in values:
            speed = batch * qlen * probe["rounds"] * 1000 / item["ms_total"]
            if not math.isclose(speed, item["queries_per_s"], rel_tol=1e-10):
                raise ValueError("per-query throughput disagrees with raw timing")
    check([x["queries_per_s"] for x in probe["raw"]["A"]], probe["root_tps"], "A")
    check([x["score"] for x in probe["raw"]["A"]], probe["root_scores"], "A scores")
    for key, item in zip(("first", "again"), probe["raw"]["B"]):
        check([item["queries_per_s"], item["score"], 0], probe["trials"][0][key], key)


def check_final(case, result):
    """Check this two-candidate example independently of the upstream scheduler."""
    curves = case["curves"]
    primary = str(case["primary"])
    degraded = {}
    for name, curve in curves.items():
        degraded[name] = sorted(
            int(c)
            for c, value in curve.items()
            if value < 0.95 * max(other[c] for other in curves.values())
        )
    check(degraded, result["degraded"], "regressions")
    eligible = [name for name in curves if not degraded[name]]
    check(
        max(eligible, key=lambda name: curves[name][primary]),
        result["chosen"],
        "winner",
    )


if __name__ == "__main__":
    cases, saved = read("cases.json"), read("replay.json")
    for row in replay(cases, saved):
        print(f"{row['id']:>6}  {row['gain_pct']:+8.4f}%  {row['action']}")
    check_final(cases["final"], saved["final"])
    print("Separate synthetic curve comparison:", saved["final"]["chosen"])
    profile = read("rtx4090.json")
    check_probe(profile)
    sdpa = replay(profile, read("decision.json"))[0]
    print(
        f"SDPA / explicit attention: {1 + sdpa['gain_pct'] / 100:.3f}x (operator only)"
    )
