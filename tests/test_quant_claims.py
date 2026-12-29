"""Recompute the 4/8-bit comparison directly from the trace, without the report's evaluator."""

import csv
import json
import math
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean, median

from mini_hyperloom.quant.long_inputs import cases
from mini_hyperloom.quant.runner import replay
from mini_hyperloom.quant.workloads import bank

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts" / "rtx4090-quant"


def raw(key):
    return [
        json.loads(s) for s in (BASE / key / "rounds.jsonl").read_text().splitlines()
    ]


def table(file):
    with (BASE / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def route(rec, split):
    job = rec["batches"]["route"]
    answers = bank(split, "route")
    us = []
    right = []
    for i, (idx, _, _, s, e, a) in enumerate(job["samples"]):
        if idx != i:
            raise ValueError("ID")
        us.append(e - s)
        if a == answers[i]["target"]:
            right.append(e - s)
    return (
        len(right) / len(answers),
        sorted(us)[math.ceil(0.95 * len(us)) - 1] / 1000,
        sum(t <= 500000 for t in right) * 1e6 / job["elapsed_us"],
    )


class IndependentTraceAudit(unittest.TestCase):
    def test_rebuild_screening_and_held_pairs(self):
        passed = {}
        for key in ("32-awq", "32-g4"):
            visits = raw(key)
            scores = [route(rec, "pilot") for rec in visits]
            worst = max(s[1] for s in scores)
            low = min(s[2] for s in scores)
            peak = max(r["peak_mib"] for r in visits)
            if (
                peak < 24 * 1024
                and worst <= 500
                and low > 0
                and min(s[0] for s in scores) >= 0.97
            ):
                passed[key] = (-low, worst, peak, key)
        winner = min(passed, key=passed.get, default=None)
        self.assertEqual((BASE / "confirm").exists(), bool(winner))
        if not winner:
            return
        s = json.loads((BASE / "confirm" / "summary.json").read_text())
        self.assertEqual(s["selection"]["winner"], winner)
        seq = raw("confirm")
        self.assertEqual(
            [(r["tag"], r["key"]) for r in seq],
            [("A1", "32-g8"), ("B1", winner), ("B2", winner), ("A2", "32-g8")],
        )
        outcomes = []
        gains = []
        for i, (a, b) in enumerate(((seq[0], seq[1]), (seq[3], seq[2]))):
            x, _, ax = route(a, "hold")
            y, lat, by = route(b, "hold")
            delta = by / ax - 1 if ax else None
            gains.append(delta)
            pair = s["pairs"][i]
            if delta is None:
                self.assertIsNone(pair["gain"])
            else:
                self.assertAlmostEqual(delta, pair["gain"], places=10)
            outcomes.append(
                delta is not None
                and delta >= 0.05
                and lat <= 500
                and y >= 0.97
                and x - y <= 0.01
                and b["peak_mib"] < 24576
            )
            self.assertAlmostEqual(
                pair["peak_reduction"], 1 - b["peak_mib"] / a["peak_mib"]
            )
            for kind, field in (("stock", "stock_"), ("route", "")):
                wrong = []
                for group in (a, b):
                    samples = group["batches"][kind]["samples"]
                    wrong.append(
                        {
                            t[0]
                            for t, q in zip(samples, bank("hold", kind))
                            if t[-1] != q["target"]
                        }
                    )
                self.assertEqual(sorted(wrong[1] - wrong[0]), pair[field + "lost"])
                self.assertEqual(sorted(wrong[0] - wrong[1]), pair[field + "fixed"])
        self.assertEqual(all(outcomes), s["passed"])
        if None not in gains:
            self.assertAlmostEqual(mean(gains), s["mean_gain"])

    def test_card_probe_counts_and_nominal_vs_real_bits(self):
        hardware = json.loads(
            (BASE.parent / "rtx4090-scale" / "14" / "manifest.json").read_text()
        )
        timed = warm = tokens = starts = 0
        for file in sorted(BASE.glob("*/manifest.json")):
            if file.parent.name.startswith("proof-"):
                continue
            m = json.loads(file.read_text())
            self.assertEqual(m["device_tag"], hardware["device_tag"])
            self.assertEqual(m["environment"], hardware["environment"])
            self.assertEqual([p["util_pct"] for p in m["preflight"]], [0] * 3)
            for r in raw(file.parent.name):
                starts += 1
                k = r["key"]
                profile = k.split("-")
                n = {"14": 48, "32": 64, "72": 80}[profile[0]]
                w = r["effective"]["worker"]
                self.assertEqual(
                    w["bits"], {"g8": 8, "g4": 4, "awq": 4, "fp16": 16}[profile[1]]
                )
                self.assertEqual(sum(w["projections"].values()), n * 4)
                self.assertEqual(
                    w["kernel"], None if profile[1] == "fp16" else "MarlinLinearKernel"
                )
                self.assertEqual(w["kv_dtype"], "torch.float16")
                self.assertEqual(w["devices"], ["cuda:0"])
                self.assertEqual(r["effective"]["cpu_offload_gb"], 0)
                self.assertTrue(r["port_released"] and r["group_released"])
                self.assertLessEqual(r["post_mib"], 16)
                for name, g in r["batches"].items():
                    timed += len(g["samples"])
                    warm += g["warm_n"]
                    tokens += sum(row[2] for row in g["samples"])
                    self.assertEqual(g["preemptions"], [0, 0])
                    if name in ("batch", "serial"):
                        self.assertTrue(
                            all(row[1:3] == [128, 32] for row in g["samples"])
                        )
        with (BASE.parent / "experiments.csv").open(newline="") as f:
            records = [
                r for r in csv.DictReader(f) if r["trace"].startswith("rtx4090-quant/")
            ]
        for k, s in [
            ("starts", starts),
            ("timed", timed),
            ("warmup", warm),
            ("timed_output_tokens", tokens),
        ]:
            self.assertEqual(sum(int(r[k]) for r in records), s)
        self.assertEqual(
            timed,
            len(table("requests.csv"))
            + len(table("documents.csv"))
            + len(table("arrivals.csv"))
            + sum(r["phase"] == "timed" for r in table("pacing_requests.csv")),
        )

    def test_long_documents_match_both_visit_orders(self):
        for s in table("document_summary.csv"):
            key = s["profile"]
            span = s["probe"]
            subset = raw("context-" + key.split("-")[0])
            self.assertEqual(
                list(subset[1]["batches"]), list(subset[0]["batches"])[::-1]
            )
            latencies = []
            correct = Counter()
            for rec in subset:
                self.assertEqual(rec["effective"]["max_model_len"], int(s["window"]))
                last = 0
                for sample, q in zip(
                    rec["batches"][span]["samples"], cases("probe", int(span))
                ):
                    _, nt, ng, start, stop, answer = sample
                    self.assertLessEqual(nt + ng, int(span))
                    self.assertGreaterEqual(start, last)
                    last = stop
                    latencies.append((stop - start) / 1000)
                    if answer == q["target"]:
                        correct[q["position"]] += 1
            self.assertEqual(len(latencies), 24)
            self.assertEqual(sum(correct.values()), int(s["right"]))
            self.assertAlmostEqual(median(latencies), float(s["median_ms"]))
            for p in ("start", "middle", "end"):
                self.assertEqual(correct[p], int(s[p + "_right"]))

    def test_replay_rejects_mutation_or_spliced_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "32-awq"
            shutil.copytree(BASE / "32-awq", dest)
            src = dest / "rounds.jsonl"
            original = src.read_bytes()
            for field, value in (
                ("bits", 8),
                ("devices", ["cpu"]),
                ("blocks", 2),
                ("kernel", None),
            ):
                samples = raw("32-awq")
                samples[0]["effective"]["worker"][field] = value
                src.write_text("".join(json.dumps(r) + "\n" for r in samples))
                with self.assertRaises(ValueError):
                    replay(dest.parent, "32-awq")
            src.write_bytes(original)
            with (dest / "aborted.json").open("x") as f:
                f.write("{}")
            with self.assertRaises(ValueError):
                replay(dest.parent, "32-awq")


class PublishedComparisons(unittest.TestCase):
    """Recompute the headline claims for this release without the normal report code."""

    @staticmethod
    def speed_and_peak(key):
        rows = raw(key)
        batches = [s["batches"]["batch"] for s in rows]
        return (
            mean(
                sum(x[2] for x in b["samples"]) * 1e6 / b["elapsed_us"] for b in batches
            ),
            max(s["peak_mib"] for s in rows),
        )

    def test_published_gptq_costs_and_new_errors(self):
        article = (ROOT / "docs/quantization.md").read_text()
        slow, high = self.speed_and_peak("32-g8")
        fast, low = self.speed_and_peak("32-g4")
        self.assertIn(f"{fast / slow - 1:.2%}", article)
        self.assertIn(f"{1 - low / high:.2%}", article)
        target = bank("pilot", "stock")

        def errors(rec):
            return {
                i
                for i, _, _, _, _, reply in rec["batches"]["stock"]["samples"]
                if reply != target[i]["target"]
            }

        for a, b in zip(raw("32-g8"), raw("32-g4")):
            old, new = errors(a), errors(b)
            self.assertEqual((len(new - old), len(old - new)), (7, 4))
            self.assertIn(
                f"新增 {len(new - old)} 道错误、纠正 {len(old - new)} 道", article
            )

    def test_same_route_questions_and_very_different_deadline_counts(self):
        targets = bank("pilot", "route")
        for key, expected in (("14-awq", 256), ("32-awq", 208), ("repack-72", 0)):
            with self.subTest(profile=key):
                times = []
                for rec in raw(key):
                    values = rec["batches"]["route"]["samples"]
                    self.assertEqual(
                        [v[5] for v in values], [t["target"] for t in targets]
                    )
                    times.extend(end - start for _, _, _, start, end, _ in values)
                self.assertEqual(len(times), 256)
                self.assertEqual(sum(t <= 500_000 for t in times), expected)

    def test_no_original_72b_or_longer_context_claim(self):
        self.assertFalse((BASE / "72-awq").exists())
        tps, peak = self.speed_and_peak("repack-72")
        self.assertEqual(f"{tps:.2f}", "104.42")
        self.assertEqual(f"{peak / 1024:.2f}", "40.94")
        # 80 layers, K and V, eight KV heads, 128 dimensions, FP16.
        per_token = 80 * 2 * 8 * 128 * 2

        def budget(n):
            new = max(512, per_token * n / 2**20 + 64)
            return peak + new - 512 + 768

        self.assertEqual(budget(4096) - 42.5 * 1024, 5.125)
        self.assertLess(budget(2048), 42.5 * 1024)
        for study in ("repack-72", "context-72", "arrivals-72"):
            for rec in raw(study):
                self.assertEqual(rec["load"]["impl"], "triton")
                self.assertEqual(
                    rec["load"]["calls"],
                    {
                        "8192x10240": 80,
                        "8192x8192": 80,
                        "8192x59392": 80,
                        "29696x8192": 80,
                    },
                )
                self.assertTrue(rec["load"]["restored"])
                self.assertTrue(0 <= rec["post_mib"] <= 16)
                self.assertLess(rec["peak_mib"], 42.5 * 1024)
                if study == "context-72":
                    self.assertEqual(rec["effective"]["max_model_len"], 2048)
                    self.assertEqual(rec["effective"]["kv_bytes"], 704 * 2**20)
                    self.assertNotIn("4096", rec["batches"])
