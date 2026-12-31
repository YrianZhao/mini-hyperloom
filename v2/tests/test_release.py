"""Cross-check the public headline numbers against individual rows."""
import csv
import json
import unittest
from pathlib import Path

ROOT = Path("night/report/final")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class PublishedResults(unittest.TestCase):
    def test_release(self):
        status = json.loads(Path("night/ops/release.json").read_text())
        runs = table(ROOT / "resources/runs.csv")
        self.assertEqual(len({row["device"] for row in status}), 5)
        self.assertEqual(len(runs), 470)
        for row in status:
            group = [r for r in runs if r["card"] == row["device"]]
            self.assertEqual(len(group), row["records"])
            self.assertEqual(sum(int(r["started"]) for r in group), row["services"])
            self.assertTrue(row["closed"] and row["empty"])
            self.assertFalse(row["own"] or row["unfinished"] or row["blocked"])

    def test_usage(self):
        summary = json.loads((ROOT / "results.json").read_text())["resources"]
        usage = table(Path("night/ops/api_costs.csv"))
        for name in ("attempts", "success", "length", "total", "unknown_usage"):
            self.assertEqual(sum(int(r[name]) for r in usage), summary["api"][name])
        self.assertEqual(summary["valid"]["timed"], 340776)

    def test_selection(self):
        rows = table(ROOT / "agent/episodes.csv")
        self.assertEqual(sum(r["mode"] != "control" for r in rows), 612)
        self.assertEqual(sum(r["mode"] == "control" for r in rows), 324)
        for method, found, accepted, gain in [
            ("glm-5.3-flash", 10, 6, 1.501),
            ("glm-5.3", 12, 6, 2.075),
            ("glm-5.4", 10, 5, 1.425),
        ]:
            cases = [r for r in rows if r["band"] == "primary" and r["method"] == method
                     and r["mode"] == "adaptive" and r["effort"] == "high"]
            self.assertEqual(len(cases), 16)
            self.assertEqual(sum(float(r["oracle"]) > 0 for r in cases), 12)
            self.assertEqual(sum(float(r["best_seen"]) > 0 for r in cases), found)
            self.assertEqual(sum(r["accepted"] == "True" for r in cases), accepted)
            self.assertAlmostEqual(sum(float(r["kept"]) for r in cases) / 16, gain, places=3)
            self.assertAlmostEqual(sum(float(r["p0_keep"]) for r in cases) / 16, 3.418, places=3)
            for r in cases:
                self.assertEqual(float(r["p0_keep"]) > 0, r["task"] in ("docs", "traffic"))

    def test_planning(self):
        rows = table(ROOT / "agent/portfolios.csv")
        self.assertEqual(len(rows), 108)
        winners = set()
        for method, count in [("glm-5.3-flash", 12), ("glm-5.3", 13), ("glm-5.4", 20)]:
            cases = [r for r in rows if r["model"] == method and r["effort"] == "high"]
            self.assertEqual(len(cases), 20)
            self.assertEqual(sum(r["explicitly_optimal"] == "True" for r in cases), count)
            passed = {(r["tag"], r["regime"]) for r in cases if r["accepted"] == "True"}
            self.assertEqual(len(passed), 4)
            self.assertEqual(passed, {(r["tag"], r["regime"]) for r in cases if r["opportunity"] == "True"})
            winners.update(passed)
        self.assertEqual(len(winners), 4)
