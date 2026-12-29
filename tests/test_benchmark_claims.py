"""Independently verify published effects from paired measurements."""

import csv
import math
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "artifacts"


def read_rows(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


class PublishedEvidence(unittest.TestCase):
    def test_published_totals_from_the_ledger(self):
        rows = read_rows(EVIDENCE / "experiments.csv")
        self.assertEqual(len(rows), 33)
        readme = (ROOT / "README.md").read_text()
        for field, expected in (("starts", 171), ("timed", 66856), ("batches", 433)):
            self.assertEqual(sum(int(row[field]) for row in rows), expected)
            self.assertIn(f"{expected:,}", readme)

    def test_reordering_claims_are_paired_on_each_permutation(self):
        records = read_rows(EVIDENCE / "rtx4090-prefix/measurements.csv")
        r = {v["visit"]: v for v in records if v["size_b"] == "7"}
        self.assertEqual(set(r), {g + n for g in "RGXY" for n in "12"})
        for row in r.values():
            self.assertEqual(int(row["n"]), 512)
            self.assertEqual(int(row["right"]), 512)
        sentence = (ROOT / "docs/prefix.md").read_text()
        for key in ("R", "G"):
            share = mean(
                int(r[key + n]["hits"]) / int(r[key + n]["queries"]) for n in "12"
            )
            self.assertIn(f"{share:.2%}", sentence)
        # All correct counts match, so throughput ratios equal inverse wall time ratios.
        for a, b in (("R", "G"), ("X", "Y")):
            gain = mean(
                float(r[a + n]["seconds"]) / float(r[b + n]["seconds"]) - 1
                for n in "12"
            )
            self.assertIn(f"{gain:.2%}", sentence)

    def test_independent_closed_loop_effects_and_relaxed_deadline(self):
        folder = EVIDENCE / "rtx4090-concurrency"
        report = (ROOT / "docs/concurrency.md").read_text()
        gains = []
        for where in (folder / "host1", folder):
            measured = {
                (v["visit"], v["limit"]): float(v["elapsed_s"])
                for v in read_rows(where / "measurements.csv")
            }
            rows = defaultdict(list)
            for record in read_rows(where / "requests.csv"):
                if record["phase"] == "holdout":
                    rows[record["visit"], record["limit"]].append(record)
            self.assertEqual(len(rows), 4)
            observations = {}
            for (tag, limit), samples in rows.items():
                self.assertEqual(len(samples), 512)
                elapsed = measured[tag, limit]
                right, times = [], []
                for item in samples:
                    us = int(item["end_us"]) - int(item["start_us"])
                    times.append(us)
                    if item["answer"] == item["target"]:
                        right.append(us)
                self.assertEqual(len(right), 510)
                observations[tag, limit] = {
                    "p95": sorted(times)[math.ceil(0.95 * len(times)) - 1],
                    "total": len(times) / elapsed,
                    "due": sum(us <= 200000 for us in right) / elapsed,
                    "relaxed": sum(us <= 250000 for us in right) / elapsed,
                }

            def both(limit, key, recorded=observations):
                return mean(recorded[tag, limit][key] for tag in ("H1", "H2"))

            reduction = 1 - both("8", "p95") / both("16", "p95")
            self.assertIn(f"{reduction:.2%}", report)
            lost = 1 - both("8", "total") / both("16", "total")
            self.assertEqual(round(lost * 100), 30)
            self.assertIn(
                f"{both('16', 'total'):.2f} → {both('8', 'total'):.2f}", report
            )
            gains.append(both("8", "due") - both("16", "due"))
            self.assertGreater(both("16", "relaxed"), both("8", "relaxed"))
            self.assertGreater(observations["H1", "16"]["p95"], 250000)
        for delta in gains:
            self.assertIn(f"{delta:.2f}", report)
