"""Arithmetic check using the fixed, public experiment format, outside the tuner."""

import csv
import json
import math
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

ART = Path(__file__).resolve().parents[1] / "artifacts"
ROOT = ART / "rtx4090-goodput"


class GoodputEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = list(
            map(json.loads, (ROOT / "rounds.jsonl").read_text().splitlines())
        )
        cls.result = json.loads((ROOT / "summary.json").read_text())
        with (ROOT / "requests.csv").open(newline="") as f:
            cls.samples = list(csv.DictReader(f))

    def test_automatically_selected_strategy(self):
        self.assertEqual(
            [r["tag"] for r in self.raw], ["D1", "B1", "A1", "A2", "B2", "D2"]
        )
        m = json.loads((ROOT / "manifest.json").read_text())
        exp = m["contract"]
        self.assertEqual(exp["slo_us"], 200000)
        self.assertNotIn("--compilation-config", exp["arms"]["D"])
        self.assertEqual(exp["arms"]["D"], exp["arms"]["B"][:-2])
        for raw in self.raw:
            group = raw["config"]
            self.assertEqual(
                raw["effective"]["mode"],
                {"D": "FULL_AND_PIECEWISE", "B": "FULL_DECODE_ONLY", "A": "NONE"}[
                    group
                ],
            )
            self.assertEqual(raw["effective"]["compilation"], 3 if group == "D" else 0)
            self.assertEqual(raw["preemptions"], [0, 0])
            self.assertTrue(raw["port_released"] and raw["group_released"])
            self.assertFalse(raw["shutdown_warning"])

    def test_workload_and_service_numbers(self):
        self.assertEqual(len(self.samples), 3072)
        self.assertEqual(len({s["prompt"] for s in self.samples}), 512)
        distribution = Counter((s["lang"], s["first"], s["kind"]) for s in self.samples)
        self.assertEqual((len(distribution), set(distribution.values())), (8, {384}))
        per = {}
        for raw, row in zip(self.raw, self.result["rounds"]):
            self.assertEqual(raw["tag"], row["tag"])
            tag = raw["tag"]
            table = {int(x["item"]): x for x in self.samples if x["visit"] == tag}
            self.assertEqual(sorted(table), list(range(512)))
            self.assertEqual(len(raw["samples"]), 512)
            right = late = valid = 0
            times = []
            for i, _, _, start, end, response in raw["samples"]:
                t = table[i]
                self.assertEqual(response, t["answer"])
                self.assertIn(t["target"], t["prompt"])
                self.assertIn(t["other"], t["prompt"])
                ok = response == t["target"]
                timely = end - start <= 200000
                right += ok
                late += not timely
                valid += ok and timely
                times.append((end - start) / 1000)
            self.assertEqual(
                (right, late, valid), (row["right"], row["late"], row["on_time_right"])
            )
            self.assertEqual(
                row["p95_ms"], sorted(times)[math.ceil(len(times) * 0.95) - 1]
            )
            per[tag] = valid * 1e6 / raw["elapsed_us"]
            self.assertAlmostEqual(row["goodput"], per[tag])
        for group in "ABD":
            self.assertAlmostEqual(
                self.result["arms"][group]["goodput"],
                mean(per[group + i] for i in "12"),
            )
        for k in "AD":
            for i, p in enumerate(self.result["pairs"][k], 1):
                self.assertAlmostEqual(
                    p["goodput_ratio"], per["B" + str(i)] / per[k + str(i)]
                )
