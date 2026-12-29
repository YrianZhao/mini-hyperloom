"""Small, deterministic CPU scenarios. These are never used as measured evidence."""

import unittest
from functools import lru_cache

from mini_hyperloom.serving.judge import campaign, quality_errors, summarize
from mini_hyperloom.serving.protocol import (
    DEFAULT,
    FACTORIAL,
    KV_BYTES,
    LOADS,
    OUTPUT,
    WARM,
    N,
    cases,
    grade,
    inputs,
    knobs,
)
from mini_hyperloom.spec import digest


@lru_cache(None)
def prompt_hash(name):
    return digest(inputs(name))


def timed(name, tps=1000):
    c, length = LOADS[name]
    elapsed = int(1e6 * N * OUTPUT / tps * 16 / c)
    step = elapsed // (N // c)
    rows = []
    for i in range(N):
        t = step * (i // c)
        rows.append([i, length or 97, OUTPUT, t, t + 15000, t + 325000, t + 329000])
    return {
        "hash": prompt_hash(name),
        "warm_n": WARM,
        "elapsed_us": elapsed,
        "samples": rows,
        "queue_before": [WARM, 0.100],
        "queue_after": [WARM + N, 0.228],
    }


def answers(split):
    return [
        c["target"] if c["kind"] == "ticket" else '{"id":"' + c["target"] + '"}'
        for c in cases(split)
    ]


def fake(tag, config, mode, *, accelerate=True):
    speed = 1000
    if config == "16x512" and accelerate:
        speed = 1100
    if config.startswith("4x"):
        speed = 400
    if config == "8x512":
        speed = 650
    effective = {
        "kv_bytes": KV_BYTES,
        "tp": 1,
        "dtype": "torch.bfloat16",
        "max_model_len": 512,
        "prefix": False,
        "chunked": True,
        "eager": True,
        "torch": "torch",
        "cuda": "cuda",
        "max_num_seqs": 256,
        "max_num_batched_tokens": 2048,
        **knobs(config),
    }
    return {
        "tag": tag,
        "config": config,
        "mode": mode,
        "surface": "x",
        "effective": effective,
        "peak_mib": 2500,
        "pre_mib": 1,
        "post_mib": 1,
        "port_released": True,
        "ready_s": 20,
        "wall_s": 100,
        "max_gpu_processes": 1,
        "monitor_samples": 300,
        "answers": {
            k: answers(k) for k in (["dev", "test"] if mode == "final" else ["dev"])
        },
        "workloads": {
            n: timed(n, speed) for n in (LOADS if mode == "final" else ["main"])
        },
    }


class JudgeTests(unittest.TestCase):
    def test_metric_denominators(self):
        r = summarize("main", timed("main"))
        self.assertEqual(r["tps"], 1000)
        self.assertEqual(r["ttft_ms"], 15)
        self.assertEqual(r["tpot_ms"], 10)
        self.assertEqual(r["e2e_ms"], 329)
        self.assertEqual(r["mean_queue_ms"], 1)
        self.assertEqual(r["concurrency"], 16)

    def test_invalid_observations(self):
        for field, val in (
            (0, 10),
            (1, 200),
            (2, 36),
            (3, -1),
            (4, 0),
            (5, 9000000),
            (6, 10),
        ):
            r = timed("main")
            r["samples"][1][field] = val
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize("main", r)
        for field, val in (
            ("elapsed_us", float("nan")),
            ("warm_n", 0),
            ("hash", "!"),
            ("queue_after", [WARM + N + 1, 1.2]),
        ):
            r = timed("main")
            r[field] = val
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize("main", r)

    def test_winner_and_paired_retest(self):
        r = campaign(fake, "x")
        self.assertEqual(r["recommendation"], "16x512")
        self.assertEqual(len(r["trials"]), 4)
        self.assertEqual(len(r["trials"][1]["tags"]), 2)
        self.assertEqual(r["noise_pct"], 0.6)
        self.assertEqual(r["completed"], r["timed"])
        self.assertAlmostEqual(r["gain_pct"]["main"], 10, places=4)
        self.assertFalse(r["vetoes"])
        self.assertEqual(
            [x["config"] for x in r["rounds"][-4:]], list(reversed(FACTORIAL))
        )

    def test_no_winner_cannot_promote_diagnostic(self):
        def run(tag, label, mode):
            return fake(tag, label, mode, accelerate=mode == "final")

        r = campaign(run, "x")
        self.assertEqual(r["locked"], DEFAULT)
        self.assertEqual(r["trials"][-1]["config"], "8x512")
        self.assertIn("no_eligible_candidate", r["vetoes"])
        self.assertGreater(r["gain_pct"]["main"], 1)
        self.assertEqual(r["recommendation"], DEFAULT)

    def test_same_score_different_wrong_answers(self):
        a, b = answers("test"), answers("test")
        a[0], b[3] = "0", "0"
        qa, qb = grade("test", a), grade("test", b)
        self.assertEqual(qa["score"], qb["score"])
        self.assertEqual(quality_errors(qa, qb), ["strict_miss=3", "value_miss=3"])

    def test_heldout_veto_never_retries_second_best(self):
        def run(tag, label, mode):
            r = fake(tag, label, mode)
            if tag == "B2":
                r["workloads"]["mixed"]["samples"].pop()
                r["workloads"]["c8"]["elapsed_us"] *= 2
                r["answers"]["test"][2] = "?"
            return r

        r = campaign(run, "x")
        self.assertEqual(r["locked"], "16x512")
        self.assertEqual(r["recommendation"], DEFAULT)
        self.assertIn("B2:mixed:dropped_or_short", r["vetoes"])
        self.assertIn("B2:test:value_miss=2", r["vetoes"])
        self.assertIn("B2:c8:throughput", r["vetoes"])
        self.assertEqual(sum(x["mode"] == "final" for x in r["rounds"]), 4)

    def test_unpaired_latency_violation(self):
        def run(tag, label, mode):
            r = fake(tag, label, mode)
            if tag == "B1":
                for sample in r["workloads"]["main"]["samples"]:
                    sample[4] += 3000
                    sample[5] += 40000
                    sample[6] += 40000
            return r

        r = campaign(run, "x")
        self.assertIn("B1:main:ttft_p95", r["vetoes"])
        self.assertIn("B1:main:tpot_p95", r["vetoes"])

    def test_invalid_default_or_surface(self):
        for problem in (
            "surface",
            "effective",
            "mode",
            "split",
            "memory",
            "dropped",
            "port",
        ):

            def run(tag, label, mode, problem=problem):
                r = fake(tag, label, mode)
                if tag == "default-2":
                    if problem == "surface":
                        r["surface"] = "wrong"
                    if problem == "effective":
                        r["effective"]["max_num_seqs"] = 4
                    if problem == "mode":
                        r["mode"] = "final"
                    if problem == "split":
                        r["answers"]["test"] = answers("test")
                    if problem == "memory":
                        r["peak_mib"] = 8192
                    if problem == "dropped":
                        r["workloads"]["main"]["samples"].pop()
                    if problem == "port":
                        r["port_released"] = False
                return r

            with self.subTest(problem=problem), self.assertRaises(ValueError):
                campaign(run, "x")
