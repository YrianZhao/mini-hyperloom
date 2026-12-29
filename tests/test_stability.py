"""Repeatability is observational only. It must not change a locked verdict."""

import copy
import unittest

from mini_hyperloom.graphs.run import replay
from mini_hyperloom.graphs.stability import repeatability
from mini_hyperloom.verify import ROOT


def rows(*misses):
    return [
        {
            "mode": "final",
            "tag": tag,
            "quality": {"fresh": {"strict_miss": missed, "n": 6}},
        }
        for tag, missed in zip(("A1", "B1", "B2", "A2"), misses)
    ]


class StabilityTests(unittest.TestCase):
    def test_disjoint_repeated_and_intermittent_errors(self):
        data = rows([2, 3], [1, 3, 4], [1, 3], [2, 3, 5])
        self.assertEqual(
            repeatability(data),
            {
                "n": 6,
                "a_flips": [5],
                "b_flips": [4],
                "lost_both": [1],
                "fixed_both": [2],
            },
        )

    def test_incomplete_or_incompatible_records_fail(self):
        mismatch = rows([], [], [], [])
        mismatch[-1]["quality"]["fresh"]["n"] = 7
        for data in (
            rows([], [], []),
            rows([], [], [], [6]),
            rows([1, 1], [], [], []),
            mismatch,
        ):
            with self.assertRaises(ValueError):
                repeatability(data)

    def test_real_abba_unchanged(self):
        result = replay(ROOT / "artifacts" / "rtx4090-graphs")
        original = copy.deepcopy(result)
        check = repeatability(result["rounds"])
        self.assertEqual(check["a_flips"], [7, 8, 20])
        self.assertEqual(check["b_flips"], [1, 2, 4, 6, 8, 26])
        self.assertEqual(check["lost_both"], [])
        self.assertEqual(check["fixed_both"], [])
        self.assertEqual(original, result)
        self.assertEqual(result["recommendation"], "NONE")
        self.assertTrue(result["vetoes"])
