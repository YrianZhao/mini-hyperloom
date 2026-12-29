"""CPU fixtures for the five-size transfer protocol, never included in measurements."""

import json
import re
import unittest
from unittest.mock import patch

from test_graphs import trial

from mini_hyperloom.scale.design import (
    KV,
    MODES,
    SPLITS,
    arguments,
    arm,
    probes,
    protocol,
    quality_order,
    score,
)
from mini_hyperloom.scale.guard import check_usage
from mini_hyperloom.scale.judge import compare, measure
from mini_hyperloom.scale.models import CATALOG, SIZES, kv_bytes_per_token
from mini_hyperloom.scale.runner import preemptions
from mini_hyperloom.serving.protocol import WARM, N


def visit(tag):
    group = arm(tag)
    cal = tag.startswith("cal")
    r = trial(tag, MODES[group], "baseline" if cal else "final")
    r.update(
        size="0.5",
        config=group,
        shutdown_warning=False,
        group_released=True,
        wall_s=100,
    )
    r["effective"].update(
        kv_bytes=KV,
        max_num_seqs=16 if group == "C" else 256,
        torch="2.11.0+cu130",
        cuda="13.0",
        layers=24,
        kv_heads=2,
        hidden_size=896,
    )
    if not cal:
        for k in ("plain", "answers"):
            del r[k]["dev"]
            r[k]["unseen"] = [q["target"] for q in probes("unseen")]
    r["quality_us"] = {
        s: dict.fromkeys(quality_order(tag), 10000) for s in r["answers"]
    }
    for i, w in enumerate(r["workloads"].values()):
        w["preemptions"] = [0, 0]
        w["queue_before"][0] += i * (N + WARM)
        w["queue_after"][0] += i * (N + WARM)
    return r


class ScaleTests(unittest.TestCase):
    def test_budget_and_controls(self):
        self.assertEqual(tuple(CATALOG), SIZES)
        self.assertEqual(
            [kv_bytes_per_token(s) // 1024 for s in SIZES], [12, 28, 36, 56, 192]
        )
        for s in SIZES:
            self.assertEqual(
                protocol(s)["model"]["repository"], f"Qwen/Qwen2.5-{s}B-Instruct"
            )
            self.assertLessEqual(kv_bytes_per_token(s) * 16 * 288, KV)
        a, b, c = (arguments(g) for g in "ABC")
        self.assertEqual(a[:-1], b[:-1])
        self.assertEqual(json.loads(b[-1])["mode"], 0)
        self.assertEqual(c, a + ["--max-num-seqs", "16"])
        self.assertEqual(len(SPLITS), 3)

    def test_semantic_gate_and_order(self):
        items = probes("unseen")
        self.assertEqual(len(items), 32)
        self.assertEqual(
            len({x for i in items for x in re.findall(r"[0-9]{6}", i["prompt"])}), 64
        )
        self.assertEqual(
            sum(q["target"] == re.search(r"[0-9]{6}", q["prompt"])[0] for q in items),
            16,
        )
        answers = [q["target"] for q in items]
        answers[0] = "123"
        self.assertEqual(score("unseen", answers)["value_miss"], [0])
        with self.assertRaises(ValueError):
            score("unseen", answers[1:])

    def test_decide_independently(self):
        r = compare(visit, "0.5", "x")
        self.assertEqual(
            (r["completed"], r["warm_requests"], r["quality_checks"]), (3456, 432, 1344)
        )
        self.assertTrue(r["contrasts"]["B"]["passed"])
        self.assertFalse(r["contrasts"]["C"]["passed"])

        def regressed(tag):
            row = visit(tag)
            if tag == "B2":
                row["answers"]["unseen"][0] = "123"
            return row

        c = compare(regressed, "0.5", "x")["contrasts"]["B"]
        self.assertFalse(c["passed"])
        self.assertIn("B2:unseen:value_miss=0", c["vetoes"])

    def test_refuse_bad_evidence(self):
        for mutate in (
            lambda r: r["effective"].update(layers=28),
            lambda r: r["workloads"]["main"].update(preemptions=[0, 1]),
            lambda r: r["workloads"]["long"]["samples"].pop(),
            lambda r: r["workloads"]["long"]["dispatch"].update(FULL=0),
            lambda r: r.update(peak_mib=8192),
            lambda r: r.update(port_released=False),
            lambda r: r.update(surface="y"),
            lambda r: r.update(tag="B2"),
        ):
            raw = visit("B1")
            mutate(raw)
            with self.assertRaises(ValueError):
                measure(raw, "B1", "0.5", "x")

    def test_preemption_and_memory_monitor(self):
        self.assertEqual(preemptions('vllm:num_preemptions_total{engine="0"} 2.0\n'), 2)
        for text in (
            "",
            "vllm:num_preemptions_total -1",
            "vllm:num_preemptions_total 1.5",
        ):
            with self.assertRaises(ValueError):
                preemptions(text)
        with patch("os.getpgid", return_value=12), patch("os.getsid", return_value=12):
            check_usage(12, 26000, {14}, "14")
            with self.assertRaises(RuntimeError):
                check_usage(12, 26000, {14}, "7")
            with self.assertRaises(RuntimeError):
                check_usage(11, 100, {14}, "0.5")
