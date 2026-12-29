"""Arrival schedules, timing invariants and queueing at the client."""

import asyncio
import re
import unittest

from mini_hyperloom.arrivals.client import at_rate
from mini_hyperloom.arrivals.design import (
    PINS,
    RATES,
    SLOTS,
    contract,
    schedule,
    select,
)
from mini_hyperloom.arrivals.inputs import COUNTS, prompts
from mini_hyperloom.arrivals.judge import audit
from mini_hyperloom.quant.workloads import N, bank


def synthetic():
    rows = []
    n = COUNTS["fit1"]
    for i, q in enumerate(prompts()["fit1"]):
        t = i * 1000000 // 6
        rows.append(
            [
                i,
                PINS["fit1"]["lengths"][i],
                7,
                t + 150000,
                t + 510000,
                q["target"],
                t,
                t,
            ]
        )
    return {
        "bank": "fit1",
        "rate": 6,
        "warm_n": 16,
        "warm_encoded": PINS["warm"]["ids"],
        "encoded": PINS["fit1"]["ids"],
        "queue_before": [16, 0],
        "queue_after": [n + 16, 0.4],
        "preemptions": [0, 0],
        "dispatch": {"NONE": 20, "FULL": 32, "PIECEWISE": 0},
        "samples": rows,
        "elapsed_us": rows[-1][4] + 1,
    }


class ScheduledArrivals(unittest.TestCase):
    def test_eligible_prefix_never_skips_a_failure(self):
        for k, rates in RATES.items():
            contract(k)
            plan = schedule(k, "fit")
            fit = {f"{pool}-{rate}": {"passed": True} for pool, rate in plan}
            self.assertEqual(select(k, fit)["selected"], rates[-1])
            fit[f"fit2-{rates[2]}"]["passed"] = False
            choice = select(k, fit)
            self.assertEqual(choice["selected"], rates[1])
            self.assertEqual(
                [x[1] for x in schedule(k, "test", choice)],
                [rates[1], rates[2], rates[2], rates[1]],
            )
            fit[f"fit1-{rates[0]}"]["passed"] = False
            choice = select(k, fit)
            self.assertIsNone(choice["selected"])
            self.assertEqual(len(schedule(k, "test", choice)), 2)

    def test_distinct_ids_and_balanced_groups(self):
        rows = [row for part in N for row in bank(part, "route")]
        rows += [r for g in prompts().values() for r in g]
        numbers = [n for r in rows for n in re.findall(r"\d{6}", r["text"])]
        self.assertEqual(len(numbers), 4 * len(rows))
        self.assertEqual(len(numbers), len(set(numbers)))
        for group in prompts().values():
            self.assertEqual(sum(q["lang"] == "zh" for q in group), len(group) // 2)
            self.assertEqual(sum(q["kind"] == "team" for q in group), len(group) // 2)

    def test_wait_counts_and_timestamp_tampering_fails(self):
        rec = synthetic()
        out = audit(rec, "fit1", 6, 0)
        self.assertFalse(out["passed"])
        self.assertEqual(out["p95_ms"], 510)
        self.assertEqual(out["http_p95_ms"], 360)
        self.assertEqual(out["http_only_on_time"], out["n"])
        self.assertEqual(out["goodput"], 0)
        for idx, value in (
            (0, 3),
            (2, 0),
            (3, 510001),
            (4, -1),
            (5, ""),
            (6, 2),
            (7, 100001),
        ):
            altered = synthetic()
            altered["samples"][0][idx] = value
            with self.assertRaises(ValueError):
                audit(altered, "fit1", 6, 0)
        rec["samples"].pop()
        with self.assertRaises(ValueError):
            audit(rec, "fit1", 6, 0)

    def test_inclusive_deadline_and_new_errors(self):
        rec = synthetic()
        for s in rec["samples"]:
            s[4] = s[6] + 500000
        result = audit(rec, "fit1", 6, 0)
        self.assertTrue(result["passed"])
        for s in rec["samples"][:2]:
            s[5] = "0"
        self.assertFalse(audit(rec, "fit1", 6, 0)["passed"])

    def test_bounded_slots_keep_the_original_arrival(self):
        async def busy():
            current = peak = 0

            async def send(session, i, ids, now):
                nonlocal current, peak
                current += 1
                peak = max(peak, current)
                start = now()
                await asyncio.sleep(0.02)
                current -= 1
                return [i, len(ids), 1, start, now(), "1"]

            data, elapsed = await at_rate(None, [[1]] * 20, 100000, send=send)
            self.assertEqual(peak, SLOTS)
            self.assertEqual([r[6] for r in data], [10 * i for i in range(20)])
            self.assertGreater(data[-1][3] - data[-1][6], 10000)
            self.assertGreaterEqual(elapsed, max(s[4] for s in data))

        asyncio.run(busy())
