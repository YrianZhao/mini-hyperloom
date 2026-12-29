"""Independent checks on the opt-in loading path and its stricter forecasting rule."""

import unittest

from mini_hyperloom.quant.design import arguments
from mini_hyperloom.repack.design import PAIR, args_for, project, visits
from mini_hyperloom.repack.judge import pair, phases
from mini_hyperloom.repack.layout import receipt_shapes


class LoaderGate(unittest.TestCase):
    def test_only_worker_changes(self):
        for k in ("32-awq", "72-awq"):
            for w in (192, 4096):
                original = arguments(k, w)
                flags = args_for(k, w)
                self.assertEqual(len(original), len(flags))
                self.assertEqual(
                    [i for i, (a, b) in enumerate(zip(flags, original)) if a != b],
                    [original.index("--worker-cls") + 1],
                )

    def test_fail_closed_on_small_savings_or_new_route_error(self):
        def make(mib, bad):
            return {
                "peak_mib": mib,
                "load_s": 5,
                "batches": {
                    "batch": {"tps": 100},
                    "route": {"wrong": bad},
                    "stock": {"wrong": [9]},
                },
            }

        self.assertTrue(pair(make(22000, []), make(20500, []))["passed"])
        self.assertFalse(pair(make(22000, []), make(20500, [2]))["passed"])
        self.assertFalse(pair(make(22000, []), make(21000, []))["passed"])

    def test_new_forecast_keeps_threshold_and_shape_margin(self):
        def plan(peak, passed):
            items = [
                {
                    "visit": visit,
                    "impl": impl,
                    "peak_mib": peak if impl == "triton" else 22000,
                    "sha256": visit,
                }
                for visit, _, impl in visits(PAIR)
            ]
            return project({"rounds": items, "campaign": PAIR, "passed": passed})

        self.assertFalse(plan(19999, False)["eligible"])
        self.assertFalse(plan(22000, True)["eligible"])
        self.assertTrue(plan(20600, True)["eligible"])
        self.assertGreaterEqual(plan(20600, True)["shape_mib"], 256)
        self.assertEqual(plan(20600, True)["stop_mib"], 43520)

    def test_sampling_continuity_and_allocator(self):
        key = "32-awq"
        stats = {
            "start_us": 10**6,
            "end_us": 5 * 10**6,
            "peak_allocated": 19 * 2**30,
            "peak_reserved": 20 * 2**30,
            "end_allocated": 18 * 2**30,
            "end_reserved": 19 * 2**30,
            "impl": "triton",
            "calls": receipt_shapes(key),
            "restored": True,
        }
        item = {
            "wall_s": 20,
            "ready_s": 10,
            "monitor_samples": 5,
            "peak_mib": 21000,
            "load": stats,
            "device": [
                [500, 1],
                [3000000, 21000],
                [7000000, 20000],
                [12000000, 20100],
                [15000000, 20200],
            ],
        }
        self.assertEqual(phases(item, key, "triton")["load_peak_mib"], 21000)
        for k, v in (("restored", False), ("calls", {}), ("impl", "vllm")):
            bad = dict(item, load=dict(stats, **{k: v}))
            with self.assertRaises(ValueError):
                phases(bad, key, "triton")
        with self.assertRaises(ValueError):
            phases(dict(item, peak_mib=20000), key, "triton")
