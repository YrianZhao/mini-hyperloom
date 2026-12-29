"""The budget filter cannot erase a veto or hide a slower repeat."""

import copy
import unittest

from test_scale import visit

from mini_hyperloom.scale.judge import compare
from mini_hyperloom.scale.select import Limits, select
from mini_hyperloom.scale.tables import encode


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primary = {"0.5": compare(visit, "0.5", "x")}
        cls.targets = Limits(4, 900, 30, 20, 1)

    def test_minimax_and_veto(self):
        r = select(self.primary, {}, self.targets)
        self.assertEqual(r["selected"]["group"], "B")
        self.assertEqual(r["eligible"], 1)
        self.assertIn("campaign_veto", r["profiles"][2]["blockers"])
        self.assertIn("throughput", r["profiles"][0]["blockers"])

    def test_budget_and_no_silent_relaxation(self):
        for limits in [
            Limits(1, 900, 30, 20, 1),
            Limits(4, 2000, 30, 20, 1),
            Limits(4, 100, 1, 20, 1),
            Limits(4, 100, 30, 1, 1),
            Limits(4, 100, 30, 20, 1, replicated=True),
        ]:
            self.assertIsNone(select(self.primary, {}, limits)["selected"])

    def test_worst_visit_even_on_another_card(self):
        second = copy.deepcopy(self.primary)
        row = next(x for x in second["0.5"]["rounds"] if x["tag"] == "B2")
        row["loads"]["main"]["tps"] = 875
        row["quality"]["fresh"]["score"] = 0.9
        r = select(self.primary, second, self.targets)
        self.assertIsNone(r["selected"])
        p = r["profiles"][1]
        self.assertEqual((p["tps"], p["devices"], p["visits"]), (875, 2, 4))
        self.assertEqual(p["blockers"], ["throughput", "strict"])

    def test_strict_bounds_and_ties(self):
        limits = Limits(2500 / 1024, 1000, 15, 10, 1)
        r = select(self.primary, {}, limits)
        self.assertEqual(r["selected"]["group"], "B")
        self.assertEqual(r["selected"]["peak_gib"], 2500 / 1024)
        self.assertIsNone(
            select(self.primary, {}, Limits(4, 1000, 15, 10, 1, "c8"))["selected"]
        )

    def test_invalid_targets(self):
        for invalid in (0, True, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                Limits(invalid, 1000, 15, 10, 1)
        with self.assertRaises(ValueError):
            Limits(4, 1000, 15, 10, 95)
        with self.assertRaises(ValueError):
            Limits(4, 1000, 15, 10, 1, "absent")

    def test_csv_outputs_remain_text(self):
        for tok in ["=1+1", " @1", "+5", "-0"]:
            self.assertIn("'" + tok, encode([{"answer": tok}]))
