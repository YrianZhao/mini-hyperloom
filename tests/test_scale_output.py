"""Verify derived CSV, chart values, cross-device identity checks and bad traces."""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_hyperloom.scale.replication import align
from mini_hyperloom.scale.report import ROOT, details, quality_deltas
from mini_hyperloom.scale.runner import replay
from mini_hyperloom.scale.tables import gate_sensitivity, read_series


class ExportedScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sizes = ("0.5", "1.5", "3", "7", "14")
        cls.other = ROOT.parent / "rtx4090-replica"
        cls.primary = read_series(ROOT)
        cls.replica = align(ROOT, cls.other, cls.primary)

    def test_exports_have_matching_counts(self):
        for folder, r in ((ROOT, self.primary), (self.other, self.replica)):
            for name, expected in (
                ("measurements", 27),
                ("comparisons", 8),
                ("answers", 672),
                ("sensitivity", 2),
            ):
                with (folder / (name + ".csv")).open(newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), expected * len(r))
                self.assertEqual({row["size_b"] for row in rows}, set(r))
            for x in gate_sensitivity(r):
                self.assertEqual(
                    x["decision_flips"],
                    x["registered_pass"] != x["pass_with_all_three"],
                )
        with (self.other / "across_devices.csv").open(newline="") as f:
            pairs = list(csv.DictReader(f))
        self.assertEqual(len(pairs), 16)
        self.assertEqual(
            [r["pass_both"] for r in pairs if r["size_b"] == "1.5" and r["arm"] == "B"],
            ["True"] * 4,
        )

    def test_displayed_quality_changes_match_actual_responses(self):
        for d in details(ROOT, self.primary):
            for group in "BC":
                for row in d["changes"][group]:
                    correct = []
                    for arm in ("a", "b"):
                        reply = row[arm]
                        if reply.startswith("{"):
                            reply = json.loads(reply)["id"]
                        correct.append(reply == row["expected"])
                    expected = {
                        "fixed": [False, True],
                        "lost": [True, False],
                        "both": [False, False],
                    }
                    self.assertEqual(correct, expected[row["outcome"]])
        r = self.primary["0.5"]
        raw = {
            v["tag"]: v
            for v in map(
                json.loads, (ROOT / "0.5" / "rounds.jsonl").read_text().splitlines()
            )
        }
        events = quality_deltas(r, raw, "B")
        self.assertEqual(sum(x["outcome"] == "lost" for x in events), 10)
        self.assertEqual(sum(x["outcome"] == "fixed" for x in events), 3)

    def test_same_physical_card_is_not_replication(self):
        with patch(
            "mini_hyperloom.scale.replication.read_series", return_value=self.replica
        ):
            with self.assertRaisesRegex(ValueError, "different physical GPU"):
                align(ROOT, ROOT, self.primary)

    def test_missing_or_mismatched_round_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            shutil.copytree(ROOT / "0.5", dest)
            p = dest / "rounds.jsonl"
            lines = p.read_text().splitlines()
            for data in (lines[:-1], lines + lines[:1], lines[::-1]):
                p.write_text("\n".join(data))
                with self.assertRaises(ValueError):
                    replay(dest, "0.5")
            p.write_text("\n".join(lines))
            with self.assertRaises(ValueError):
                replay(dest, "1.5")
            (dest / "aborted.json").write_text("{}")
            with self.assertRaises(ValueError):
                replay(dest, "0.5")
