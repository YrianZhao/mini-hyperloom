"""Boundary cases for the optional offline what-if comparison, not the GPU gate."""

import unittest

from mini_hyperloom.curve_report import service_options
from mini_hyperloom.scale.models import SIZES


def option(items, *, p95=False, accuracy=95):
    return next(
        o
        for o in service_options(items)
        if o["require_p95"] == p95
        and o["min_accuracy_pct"] == accuracy
        and o["limit_ms"] == 200
    )


def profiles():
    return [
        {
            "size": s,
            "peak_gib": 8,
            "min_accuracy": 0.95,
            "worst_p95_ms": 200,
            **{"ms_" + str(t): 10 for t in (50, 100, 150, 200, 250, 400)},
        }
        for s in SIZES
    ]


class ServiceOptions(unittest.TestCase):
    def test_exact_thresholds_and_conservative_rounds(self):
        items = profiles()
        items[0]["min_accuracy"] = 0.94999
        items[1]["worst_p95_ms"] = 200.001
        self.assertEqual(option(items)["selected_b"], "1.5")
        strict = option(items, p95=True)
        self.assertEqual(strict["selected_b"], "3")
        self.assertEqual(strict["0.5B"], "accuracy")
        self.assertEqual(strict["1.5B"], "p95")
        self.assertEqual(strict["eligible"], 3)
        self.assertEqual(len(list(service_options(items))), 48)

    def test_empty_or_no_correct_reply(self):
        items = profiles()
        for x in items:
            x["ms_200"] = 0
        result = option(items)
        self.assertEqual(result["eligible"], 0)
        self.assertIsNone(result["selected_b"])
        self.assertIsNone(result["mean_goodput"])
        self.assertEqual(option(items, accuracy=99)["7B"], "accuracy+no_timely_correct")
        with self.assertRaises(ValueError):
            list(service_options(items[1:]))

    def test_tie_break_uses_memory_then_size(self):
        items = profiles()
        items[3]["peak_gib"] = items[4]["peak_gib"] = 7
        self.assertEqual(option(items)["selected_b"], "7")
        items[4]["ms_200"] = 10.0001
        self.assertEqual(option(items)["selected_b"], "14")
        self.assertEqual(items[0]["ms_200"], 10)
