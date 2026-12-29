"""Artificial timelines to exercise the service budget, never part of releases."""

import copy
import unittest
from collections import Counter

from test_scale import visit

from mini_hyperloom.goodput.design import (
    COUNT,
    ORDER,
    SLO_US,
    WARM,
    C,
    arguments,
    cases,
)
from mini_hyperloom.goodput.judge import campaign, measurements
from mini_hyperloom.spec import digest


def batch_samples(delay=50000):
    rows = []
    for i, q in enumerate(cases()):
        t = i // C * delay
        rows.append([i, 55, 7, t, t + delay, q["target"]])
    return rows, (COUNT // C) * delay


def fake(tag):
    g = tag[0]
    raw = visit("B1" if g == "B" else "A1")
    rows, elapsed = batch_samples()
    raw["effective"].update(layers=28, hidden_size=1536)
    if g == "D":
        raw["effective"].update(
            mode="FULL_AND_PIECEWISE", compilation=3, sizes=[1, 2, 4]
        )
    raw.update(
        tag=tag,
        config=g,
        size="1.5",
        samples=rows,
        elapsed_us=elapsed,
        hash=digest(cases()),
        warm_hash=digest(cases(True)),
        warm_n=WARM,
        queue_before=[WARM, 0],
        queue_after=[COUNT + WARM, 0.8],
        preemptions=[0, 0],
        dispatch={"NONE": 1, "FULL": 0 if g == "A" else 5, "PIECEWISE": int(g == "D")},
    )
    return raw


class GoodputTests(unittest.TestCase):
    def test_balanced_question_bank(self):
        ids = {
            x[k]
            for rows in (cases(True), cases())
            for x in rows
            for k in ("target", "other")
        }
        self.assertEqual(len(ids), 2 * (COUNT + WARM))
        counts = Counter((x["lang"], x["kind"], x["first"]) for x in cases())
        self.assertEqual((len(counts), set(counts.values())), (8, {64}))

    def test_auto_vs_manual(self):
        d = arguments("D")
        self.assertNotIn("--compilation-config", d)
        self.assertNotIn("--enforce-eager", d)
        for g in "AB":
            self.assertEqual(arguments(g)[:-2], d)
        self.assertEqual(ORDER, ("D1", "B1", "A1", "A2", "B2", "D2"))

    def test_correct_on_budget_boundary(self):
        rows, elapsed = batch_samples(SLO_US)
        x = measurements(rows, elapsed)
        self.assertEqual((x["right"], x["on_time_right"], x["late"]), (COUNT, COUNT, 0))
        self.assertEqual(x["goodput"], C * 1e6 / SLO_US)

    def test_late_and_wrong_counted_once(self):
        rows, elapsed = batch_samples(SLO_US + 1)
        rows[0][-1] = cases()[0]["other"]
        x = measurements(rows, elapsed)
        self.assertEqual((x["right"], x["late"], x["goodput"]), (COUNT - 1, COUNT, 0))

    def test_reject_invalid_trace(self):
        rows, elapsed = batch_samples()
        for idx, val in (
            (0, 1),
            (1, 512),
            (2, 0),
            (3, 60000),
            (4, elapsed + 1),
            (5, "incomplete"),
        ):
            bad = copy.deepcopy(rows)
            bad[0][idx] = val
            with self.assertRaises(ValueError):
                measurements(bad, elapsed)
        with self.assertRaises(ValueError):
            measurements(rows[1:], elapsed)

    def test_pairwise_regression(self):
        def run(tag):
            r = fake(tag)
            if tag == "B1":
                r["samples"][20][-1] = cases()[20]["other"]
            return r

        r = campaign(run, "x")
        self.assertEqual(r["completed"], 3072)
        self.assertEqual(r["pairs"]["D"][0]["new_errors"], [20])
        self.assertEqual(r["arms"]["B"]["right"], 1023)
        self.assertAlmostEqual(r["pairs"]["D"][0]["goodput_ratio"], 511 / 512)
