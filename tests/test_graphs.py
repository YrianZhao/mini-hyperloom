import copy
import json
import unittest

from test_http_judge import fake

from mini_hyperloom.graphs.design import (
    CONTROL,
    GRAPH,
    args_for,
    compare_modes,
    dispatch_counts,
)
from mini_hyperloom.graphs.quality import PATTERNS, assess, questions
from mini_hyperloom.serving.protocol import DEFAULT


def trial(tag, arm, stage):
    r = fake(tag, DEFAULT, stage)
    r["config"] = arm
    if stage == "final":
        r["answers"]["fresh"] = [q["target"] for q in questions("fresh")]
    r["plain"] = copy.deepcopy(r["answers"])
    if stage == "final":
        r["plain"]["test"][1] = "Ticket " + r["plain"]["test"][1]
    order = (
        ["plain", "structured"] if tag not in ("B1", "A2") else ["structured", "plain"]
    )
    r["quality_us"] = {split: dict.fromkeys(order, 10000) for split in r["plain"]}
    r["effective"].update(
        eager=False,
        mode=arm,
        compilation=0,
        sizes=[1, 2, 4, 8, 16] if arm == GRAPH else [],
    )
    for load in r["workloads"].values():
        load["dispatch"] = {"NONE": 30, "FULL": 301 if arm == GRAPH else 0}
        if arm == CONTROL:
            load["elapsed_us"] *= 2
    return r


class ExecutionTests(unittest.TestCase):
    def test_format_does_not_fix_semantics(self):
        replies = [q["target"] for q in questions("fresh")]
        replies[1] = "89021"
        self.assertRegex(replies[1], PATTERNS["ticket"])
        self.assertEqual(assess("fresh", replies)["value_miss"], [1])
        self.assertEqual(
            len({q["target"] for s in ("dev", "test", "fresh") for q in questions(s)}),
            96,
        )

    def test_only_decode_strategy_differs(self):
        a, b = args_for(CONTROL), args_for(GRAPH)
        self.assertEqual(a[:-1], b[:-1])
        for mode, args in ((CONTROL, a), (GRAPH, b)):
            self.assertNotIn("--max-num-seqs", args)
            self.assertNotIn("--max-num-batched-tokens", args)
            self.assertNotIn("--enforce-eager", args)
            self.assertIn("--cudagraph-metrics", args)
            runtime = json.loads(args[-1])
            self.assertEqual(runtime["mode"], 0)
            self.assertEqual(runtime["cudagraph_mode"], mode)
        with self.assertRaises(ValueError):
            args_for("other")

    def test_dispatch_proof(self):
        expected = {"NONE": 12, "FULL": 20}
        self.assertEqual(
            dispatch_counts("mh_none_steps_total 12.0\nmh_full_steps_total 20.0\n"),
            expected,
        )
        with self.assertRaises(ValueError):
            dispatch_counts("mh_full_steps_total 0.0\n")
        with self.assertRaises(ValueError):
            dispatch_counts("mh_none_steps_total 11.1\nmh_full_steps_total 1\n")

    def test_positive_and_negative_cases(self):
        r = compare_modes(trial, "x")
        self.assertEqual(r["recommendation"], GRAPH)
        self.assertEqual(r["gain_pct"]["main"], 100)
        self.assertEqual(len(r["rounds"]), 7)

        def bad(tag, arm, stage):
            r = trial(tag, arm, stage)
            if tag == "B2":
                r["answers"]["test"][0] = "0"
            return r

        r = compare_modes(bad, "x")
        self.assertEqual(r["recommendation"], CONTROL)
        self.assertIn("B2:test:value_miss=0", r["vetoes"])

    def test_silent_fallback_or_changed_config_is_unreportable(self):
        for error in ("fallback", "different", "compile", "inactive"):

            def corrupt(tag, arm, stage, error=error):
                r = trial(tag, arm, stage)
                if tag == "B1":
                    if error == "fallback":
                        r["effective"]["mode"] = CONTROL
                    if error == "different":
                        r["effective"]["max_num_seqs"] = 8
                    if error == "compile":
                        r["effective"]["compilation"] = 3
                    if error == "inactive":
                        r["workloads"]["main"]["dispatch"]["FULL"] = 0
                return r

            with self.subTest(error=error), self.assertRaises(ValueError):
                compare_modes(corrupt, "x")
