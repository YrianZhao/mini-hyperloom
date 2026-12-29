import re
import unittest
from collections import Counter

from test_goodput import fake

from mini_hyperloom.field_check.design import cases, protocol, requests, variants
from mini_hyperloom.field_check.judge import campaign
from mini_hyperloom.goodput.design import cases as discovery
from mini_hyperloom.spec import digest


def simulated(tag):
    raw = fake(tag)
    data = {}
    for idx, v in enumerate(variants(tag)):
        samples = [
            [i, 49, 7, i // 16 * 30000, (i // 16 + 1) * 30000, q["target"]]
            for i, q in enumerate(cases())
        ]
        if v == "X":
            samples[5][-1] = cases()[5]["other"]
        else:
            samples[7][-1] = cases()[7]["other"]
        data[v] = {
            "hash": digest(requests(v)),
            "warm_hash": digest(requests(v, True)),
            "warm_n": 32,
            "preemptions": [0, 0],
            "queue_before": [32 + idx * 544, 0.0],
            "queue_after": [544 + idx * 544, 0.1],
            "elapsed_us": 960000,
            "samples": samples,
            "dispatch": {"FULL": 100, "PIECEWISE": int(tag[0] == "D"), "NONE": 1},
        }
    raw["variants"] = data
    return raw


class FieldTest(unittest.TestCase):
    def test_denominator_and_pair_orientation(self):
        result = campaign(simulated, "x")
        self.assertEqual(result["completed"], 4096)
        self.assertEqual(result["warm_requests"], 256)
        for row in result["rounds"]:
            self.assertEqual(row["new_errors"], [7])
            self.assertEqual(row["fixes"], [5])
            self.assertEqual(row["ratio"], 1)

    def test_disjoint_ids_and_template_balance(self):
        old = {q[k] for q in discovery() + discovery(True) for k in ("other", "target")}
        new = {q[k] for q in cases() + cases(True) for k in ("other", "target")}
        self.assertFalse(old & new)
        self.assertEqual(len(new), 1088)
        groups = Counter(
            (q["lang"], q["kind"], q["first"], q["template"]) for q in cases()
        )
        self.assertEqual(len(groups), 16)
        self.assertEqual(set(groups.values()), {32})
        for q in cases():
            keys = [q["target"], q["other"]]
            if not q["first"]:
                keys.reverse()
            for prompt in "XY":
                self.assertEqual(re.findall(r"[0-9]+", q[prompt]), keys)
            self.assertNotEqual(q["X"], q["Y"])
        self.assertEqual(protocol()["within_visit"]["B2"], ["Y", "X"])

    def test_reject_variant_swaps(self):
        def invert(tag):
            r = simulated(tag)
            r["variants"] = dict(reversed(list(r["variants"].items())))
            return r

        with self.assertRaises(ValueError):
            campaign(invert, "x")

    def test_reject_context_change(self):
        def bad(tag):
            r = simulated(tag)
            if tag == "D2":
                r["variants"]["X"]["samples"][0][1] += 1
            return r

        with self.assertRaises(ValueError):
            campaign(bad, "x")
