"""Recompute descriptive 32B comparisons without using the prebuilt summaries."""

import json
import unittest
from statistics import mean

from mini_hyperloom.quant.evidence import ROOT
from mini_hyperloom.quant.report import answers_for
from mini_hyperloom.quant.workloads import bank


def raw(key):
    return [
        json.loads(r) for r in (ROOT / key / "rounds.jsonl").read_text().splitlines()
    ]


class PrecisionEvidence(unittest.TestCase):
    def test_matched_14b_quality_cost(self):
        old, new = raw("14-fp16"), raw("14-awq")
        groups = ("batch", "route")
        gain = {}
        for name in groups:
            rates = []
            for records in (old, new):
                scores = []
                for rec in records:
                    b = rec["batches"][name]
                    if name == "route":
                        for idx, _, _, s, e, a in b["samples"]:
                            self.assertTrue(
                                e - s <= 500000
                                and a == bank("pilot", "route")[idx]["target"]
                            )
                    value = (
                        len(b["samples"])
                        if name == "route"
                        else sum(v[2] for v in b["samples"])
                    )
                    scores.append(value * 1e6 / b["elapsed_us"])
                rates.append(mean(scores))
            gain[name] = rates[1] / rates[0]
        self.assertEqual(f"{gain['batch']:.2f}", "2.13")
        self.assertEqual(f"{gain['route'] - 1:.2%}", "66.30%")
        a, b = (max(r["peak_mib"] for r in records) for records in (old, new))
        self.assertEqual(f"{1 - b / a:.2%}", "59.86%")
        for x, y in zip(old, new):
            v = answers_for("pilot", x, y)["stock"]
            self.assertEqual((v["correct"], v["lost"], v["fixed"]), ([37, 29], 11, 3))

    def test_peak_vs_mean_throughput(self):
        eight, four = raw("32-g8"), raw("32-g4")

        def speed(records):
            batches = [r["batches"]["batch"] for r in records]
            return mean(
                sum(s[2] for s in b["samples"]) * 1e6 / b["elapsed_us"] for b in batches
            )

        peak8, peak4 = (max(x["peak_mib"] for x in group) for group in (eight, four))
        self.assertEqual(f"{1 - peak4 / peak8:.2%}", "41.86%")
        self.assertEqual(f"{speed(four) / speed(eight) - 1:.2%}", "56.66%")
        for observed, count in ((eight, 0), (four, 240), (raw("32-awq"), 208)):
            passed = 0
            for rec in observed:
                group = rec["batches"]["route"]
                self.assertEqual(len(group["samples"]), 128)
                for i, _, _, start, stop, answer in group["samples"]:
                    self.assertEqual(answer, bank("pilot", "route")[i]["target"])
                    passed += stop - start <= 500000
            self.assertEqual(passed, count)

    def test_ticket_explorer_includes_churn_in_each_round(self):
        for x, y in zip(raw("32-g8"), raw("32-g4")):
            view = answers_for("pilot", x, y)["stock"]
            self.assertEqual(
                (view["correct"], view["lost"], view["fixed"]), ([35, 32], 7, 4)
            )
            (case,) = (r for r in view["examples"] if r["id"] == 5)
            self.assertEqual(case["outcome"], "lost")
            self.assertEqual(int(case["left"]), 404729 - 44793 + 52411)
            self.assertEqual(case["right"], "352347")
            self.assertIn("404729", case["prompt"])
