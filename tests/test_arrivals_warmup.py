"""Verify paired pacing, time accounting and the fixed entry criterion."""

import unittest

from mini_hyperloom.arrivals.design import PINS
from mini_hyperloom.arrivals.warm_design import check_warm, compare


def series(rate):
    rows = []
    for i, n in enumerate(PINS["warm"]["lengths"]):
        if rate:
            at = i * 1000000 // rate
            row = [i, n, 7, at + 100, at + 200000, "123456", at, at + 30]
        else:
            s = i // 8 * 400000
            row = [i, n, 7, s, s + 400000, "123456"]
        rows.append(row)
    return {"warm_rows": rows, "warm_us": rows[-1][4] + 1}


class WarmControl(unittest.TestCase):
    def test_identical_counts_different_schedule(self):
        self.assertEqual(check_warm(series(None), True, 6)["warm_peak"], 8)
        self.assertEqual(check_warm(series(6), False, 6)["warm_peak"], 2)
        for rows, control, rate in [
            (series(6), False, 10),
            (series(6), True, 6),
            (series(None), False, 6),
        ]:
            with self.assertRaises(ValueError):
                check_warm(rows, control, rate)
        short = series(16)
        short["warm_rows"].pop()
        with self.assertRaises(ValueError):
            check_warm(short, False, 16)

    def test_no_adoption_if_a_pair_exceeds_warmup_budget_or_loses_answers(self):
        def arm(tail, seconds, errors=(), passed=True):
            return {
                "batches": {
                    "6": {
                        "warm_us": seconds * 1e6,
                        "p95_ms": tail,
                        "passed": passed,
                        "on_time": 96,
                        "wrong": list(errors),
                    }
                }
            }

        a = arm(670, 1)
        self.assertTrue(compare(a, arm(300, 5))["accepted"])
        for b in (
            arm(300, 5.001),
            arm(550, 2),
            arm(400, 3, [12]),
            arm(340, 2, passed=False),
        ):
            self.assertFalse(compare(a, b)["accepted"])
