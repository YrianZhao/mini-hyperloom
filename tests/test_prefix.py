"""Exercise the scheduling policy and gate on synthetic events without a GPU."""

import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from mini_hyperloom.goodput.design import COUNT, WARM, cases
from mini_hyperloom.prefix.design import (
    TAGS,
    arguments,
    jobs,
    order,
    planned,
    protocol,
    restore,
)
from mini_hyperloom.prefix.judge import campaign, counter_delta, measure
from mini_hyperloom.prefix.runner import parse_counters
from mini_hyperloom.spec import digest


def demo(tag):
    source = (
        Path(__file__).resolve().parents[1] / "artifacts/rtx4090-curve/3/summary.json"
    )
    cfg = json.loads(source.read_text())["rounds"][0]["effective"]
    on = tag[0] in ("G", "R")
    cfg["prefix"] = on
    group = tag.startswith("G")
    queue = planned(tag)
    delay = 80000 if group else 100000
    events = []
    restored = []
    for j, item in enumerate(queue):
        i = item["index"]
        t = j // 16 * delay
        events.append([i, 352, 7, t, t + delay, cases()[i]["target"]])
        restored.append((i, cases()[i]["target"]))
    return {
        "surface": "mock",
        "tag": tag,
        "config": tag[0],
        "size": "3",
        "effective": cfg,
        "wall_s": 90,
        "ready_s": 51,
        "peak_mib": 9500,
        "pre_mib": 1,
        "post_mib": 1,
        "shutdown_warning": False,
        "group_released": True,
        "port_released": True,
        "monitor_samples": 90,
        "max_gpu_processes": 1,
        "warm_n": WARM,
        "queue_before": [WARM, 0.2],
        "queue_after": [WARM + COUNT, 10.0],
        "preemptions": [0, 0],
        "dispatch": {"FULL": 32, "NONE": 32, "PIECEWISE": 24},
        "hash": digest(queue),
        "warm_hash": digest(jobs(True)),
        "cache_before": {"queries": 0, "hits": 0},
        "cache_after": {
            "queries": 352 * COUNT if on else 0,
            "hits": COUNT * (240 if group else 144) if on else 0,
        },
        "order_us": 60,
        "restore_us": 80,
        "reply_hash": digest([value for i, value in sorted(restored)]),
        "samples": events,
        "elapsed_us": 32 * delay,
    }


class PrefixOrder(unittest.TestCase):
    def test_only_one_flag_changes(self):
        self.assertEqual(arguments("R"), arguments("G"))
        self.assertEqual(arguments("X"), arguments("Y"))
        self.assertEqual(
            [(x, y) for x, y in zip(arguments("R"), arguments("Y")) if x != y],
            [("--enable-prefix-caching", "--no-enable-prefix-caching")],
        )
        self.assertFalse(
            {q["prefix"] for q in jobs()} & {q["prefix"] for q in jobs(True)}
        )
        contract = protocol("3")
        self.assertEqual(set(contract["order"]), set(TAGS))
        self.assertEqual(contract["timed_hash"], protocol("7")["timed_hash"])
        with self.assertRaises(ValueError):
            protocol("14")

    def test_permutations_retain_fifo_and_answers(self):
        for pair in ("1", "2"):
            random_list, grouped = planned("R" + pair), planned("G" + pair)
            self.assertEqual(random_list, planned("X" + pair))
            self.assertEqual(grouped, planned("Y" + pair))
            self.assertEqual(len({x["prompt"] for x in grouped}), 512)
            self.assertEqual(len({x["prefix"] for x in grouped[:16]}), 16)
            self.assertEqual(
                [x["prefix"] for x in grouped[:16]],
                [x["prefix"] for x in grouped[16:32]],
            )
            self.assertEqual(
                Counter(x["prefix"] for x in grouped), {x["prefix"]: 4 for x in jobs()}
            )

            def by_prefix(rows):
                ids = defaultdict(list)
                for q in rows:
                    ids[q["prefix"]].append(q["index"])
                return ids

            self.assertEqual(by_prefix(random_list), by_prefix(grouped))
            replies = [
                [n, cases()[q["index"]]["target"]] for n, q in enumerate(grouped)
            ]
            self.assertEqual(restore(grouped, replies), [q["target"] for q in cases()])
        self.assertNotEqual(planned("G1"), planned("G2"))

    def test_arbitrary_windows_and_corruption(self):
        rows = [{"index": i, "prefix": v} for i, v in enumerate("AAABCC")]
        self.assertEqual([r["index"] for r in order(rows, True, 2)], [0, 3, 1, 2, 4, 5])
        self.assertEqual(order([], True), [])
        with self.assertRaises(ValueError):
            order([], True, 0)
        for batch in ([[0, "1"]], [[0, "1"], [0, "2"]], [[0, "1"], [1, ""]]):
            with self.assertRaises(ValueError):
                restore(rows[:2], batch)
        with self.assertRaises(ValueError):
            restore([rows[0], rows[0]], [[0, "1"], [1, "2"]])

    def test_counters(self):
        lines = 'vllm:prefix_cache_queries_total{engine="0"} 1.024e3\nvllm:prefix_cache_hits_total 240.0\n'
        self.assertEqual(parse_counters(lines), {"queries": 1024, "hits": 240})
        for s in (
            "",
            lines + lines,
            lines.replace("240.0", "-1"),
            lines.replace("240.0", "0.1"),
        ):
            with self.assertRaises(ValueError):
                parse_counters(s)
        full = {"queries": 10, "hits": 3}
        for a, b, enabled in (
            (full, full, False),
            (full, {"queries": 20, "hits": 2}, True),
            (full, {"queries": 19, "hits": 9}, True),
        ):
            with self.assertRaises(ValueError):
                counter_delta(a, b, enabled, 10)

    def test_happy_path_and_bad_samples(self):
        result = campaign(demo, "3", "mock")
        self.assertTrue(result["passed"])
        self.assertEqual(result["completed"], 4096)
        self.assertAlmostEqual(result["rounds"][0]["seconds"], 3.20014)
        for fault in (
            "order",
            "reply",
            "timestamp",
            "cache",
            "preemption",
            "cost",
            "dispatch",
            "flag",
        ):
            raw = demo("G1")
            if fault == "order":
                raw["samples"][:2] = reversed(raw["samples"][:2])
            elif fault == "reply":
                raw["reply_hash"] = "oops"
            elif fault == "timestamp":
                raw["samples"][0][3] = 1
            elif fault == "cache":
                raw["cache_after"]["queries"] -= 1
            elif fault == "cost":
                raw["restore_us"] = -1
            elif fault == "dispatch":
                raw["dispatch"]["FULL"] = 0
            elif fault == "flag":
                raw["effective"]["prefix"] = False
            else:
                raw["preemptions"][1] = 1
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                measure(raw, "G1", "3", "mock")

    def test_faster_alone_is_insufficient(self):
        def broken(tag):
            r = demo(tag)
            if tag == "G1":
                r["samples"][0][-1] = "0"
                r["reply_hash"] = digest([s[-1] for s in sorted(r["samples"])])
            if tag == "G2":
                r["cache_after"]["hits"] = COUNT * 144
            return r

        result = campaign(broken, "3", "mock")
        self.assertFalse(result["passed"])
        self.assertEqual(result["vetoes"], ["G1:new_errors", "G2:mechanism"])
