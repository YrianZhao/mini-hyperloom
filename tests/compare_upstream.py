"""Optional differential check against an unmodified local Hyperloom checkout."""

import itertools
import subprocess
import sys
from pathlib import Path

PIN = "352dd7e57ea32420b6ebed0c9499bc743628acca"


def results(gate, decision):
    for levels in ((99, 100, 101), (100, 100, 82), (100, 100, 100)):
        spread = gate.DispersionThreshold(levels)
        parent = {"output_throughput": 100.0}
        bar = gate.InferenceXBaseline(spread.threshold_pct, 0.9)
        for a, b, q1, q2, d1, d2 in itertools.product(
            (97, 100, 102, 110),
            (99, 100, 101, 106),
            (0.7, 0.9, None),
            (0.7, 0.9),
            (0, 1),
            (0, 1),
        ):
            j = gate.compare(gate.InferenceXReading(a, q1, d1), bar, parent, "first")
            first = j.verdict.value
            if first == "needs_confirm":
                j = gate.confirm(
                    j, gate.InferenceXReading(b, q2, d2), bar, parent, "second"
                )
            yield (
                spread.kept,
                bar.bar_pct,
                first,
                j.verdict.value,
                j.gain_pct,
                j.accuracy.value,
                j.refused_by,
                decision.decide(j).value,
            )


def main(path):
    revision = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PIN:
        raise ValueError("expected Hyperloom " + PIN)
    sys.path[:0] = [
        str(path / "hyperloom" / d)
        for d in ("program", "libs", "tools/bench-config-mgr")
    ]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hyperloom.rulegate import decision, inferencex

    from mini_hyperloom.gate import decision as local_decision
    from mini_hyperloom.gate import inferencex as local_gate

    expected = list(results(inferencex, decision))
    actual = list(results(local_gate, local_decision))
    if actual != expected:
        raise AssertionError("gate diverged from upstream")
    print(f"{len(actual)} cases agree with {PIN[:7]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
