"""Verify candidate selection and service constraints without any GPU."""

import json
import unittest
from collections import Counter
from pathlib import Path

from mini_hyperloom.concurrency.design import WARM, bank, limits, protocol, split
from mini_hyperloom.concurrency.judge import campaign, comparison, select
from mini_hyperloom.field_check.design import cases as new_cases
from mini_hyperloom.goodput.design import cases
from mini_hyperloom.spec import digest


def batch(c, name, prior):
    data = bank()[name]
    delay = {16: 225000, 8: 150000, 4: 125000}[c]
    return {
        "limit": c,
        "hash": digest(data),
        "warm_hash": digest(bank()["warm"]),
        "warm_n": WARM,
        "preemptions": [0, 0],
        "queue_before": [prior + WARM, 2.0],
        "queue_after": [prior + WARM + len(data), 4.0],
        "dispatch": {"NONE": 10, "FULL": 40, "PIECEWISE": 5},
        "elapsed_us": len(data) // c * delay,
        "samples": [
            [i, 64, 7, i // c * delay, (i // c + 1) * delay, q["target"]]
            for i, q in enumerate(data)
        ],
    }


def mock(tag, pick):
    cfg = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "artifacts/rtx4090-curve/7/summary.json"
        ).read_text()
    )["rounds"][0]["effective"]
    name = split(tag)
    return {
        "tag": tag,
        "surface": "test",
        "config": "D",
        "size": "7",
        "winner": pick,
        "effective": cfg,
        "peak_mib": 17800,
        "post_mib": 1,
        "pre_mib": 1,
        "port_released": True,
        "group_released": True,
        "shutdown_warning": False,
        "monitor_samples": 600,
        "max_gpu_processes": 2,
        "ready_s": 65,
        "wall_s": 105,
        "batches": {
            str(c): batch(c, name, i * (WARM + len(bank()[name])))
            for i, c in enumerate(limits(tag, pick))
        },
    }


class ConcurrencySearch(unittest.TestCase):
    def test_disjoint_ids_and_balanced_shapes(self):
        def get_ids(items):
            return {item[k] for item in items for k in ("target", "other")}

        seen = get_ids(cases() + cases(True) + new_cases() + new_cases(True))
        for pool, n in (("warm", 32), ("search", 256), ("holdout", 512)):
            data = bank()[pool]
            keys = get_ids(data)
            self.assertEqual(len(keys), 2 * n)
            self.assertFalse(keys & seen)
            seen |= keys
            strata = Counter((q["lang"], q["first"], q["kind"]) for q in data)
            self.assertEqual(len(strata), 8)
            self.assertEqual(set(strata.values()), {n // 8})
            self.assertTrue(
                all(
                    q["target"] in q["prompt"] and q["other"] in q["prompt"]
                    for q in data
                )
            )
        self.assertEqual(protocol()["model"]["repository"], "Qwen/Qwen2.5-7B-Instruct")

    def test_adaptive_frozen_choice(self):
        r = campaign(mock, "test")
        self.assertEqual(r["winner"], 8)
        self.assertTrue(r["passed"])
        self.assertEqual(r["validation"]["16"]["goodput"], 0)
        self.assertAlmostEqual(r["validation"]["8"]["goodput"], 8 / 0.15)
        self.assertEqual((r["warm_requests"], r["completed"]), (320, 3584))
        self.assertEqual(list(r["rounds"][-1]["batches"]), ["8", "16"])
        with self.assertRaises(ValueError):
            select(r["rounds"])
        with self.assertRaises(ValueError):
            limits("S1", 8)
        with self.assertRaises(ValueError):
            limits("H1", 16)

    def test_loser_promoted_only_after_search_evidence(self):
        def quality_failure(tag, pick):
            row = mock(tag, pick)
            if tag == "S2":
                for sample in row["batches"]["8"]["samples"][:10]:
                    sample[-1] = "0"
            return row

        r = campaign(quality_failure, "test")
        self.assertEqual(r["winner"], 4)
        self.assertEqual(list(r["validation"]), ["16", "4"])
        self.assertTrue(r["passed"])

    def test_changed_holdout_order_counter_or_timeline_invalid(self):
        for fault in ("order", "winner", "counter", "timeline", "output"):

            def mutate(t, w, kind=fault):
                row = mock(t, w)
                if t == "H1":
                    b = row["batches"]["16"]
                    if kind == "order":
                        row["batches"] = dict(reversed(list(row["batches"].items())))
                    elif kind == "winner":
                        row["winner"] = 4
                    elif kind == "counter":
                        b["queue_after"][0] -= 1
                    elif kind == "timeline":
                        b["samples"][16][3] = 1
                    else:
                        b["samples"][5][-1] = ""
                return row

            with self.subTest(reason=fault), self.assertRaises(ValueError):
                campaign(mutate, "test")

    def test_quality_and_latency_are_independent_checks(self):
        base = {
            "n": 512,
            "correct": 512,
            "goodput": 0,
            "p95_ms": 225,
            "rps": 72,
            "wrong": [],
        }
        candidate = {
            **base,
            "goodput": 5,
            "p95_ms": 200,
            "correct": 507,
            "wrong": list(range(5)),
        }
        self.assertEqual(comparison(base, candidate)["errors"], [])
        candidate.update({"p95_ms": 200.001, "correct": 506, "wrong": list(range(6))})
        self.assertEqual(
            comparison(base, candidate)["errors"], ["latency", "quality_drop"]
        )
        candidate["correct"] = 501
        candidate["wrong"] = list(range(11))
        self.assertIn("quality", comparison(base, candidate)["errors"])
