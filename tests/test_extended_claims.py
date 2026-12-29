"""Recompute task counts and per-request indicators from the release on a CPU."""

import csv
import json
import math
import unittest
from pathlib import Path
from statistics import mean

ART = Path(__file__).resolve().parents[1] / "artifacts"
FIELD = ART / "rtx4090-field"
CURVE = ART / "rtx4090-curve"
GP = ART / "rtx4090-goodput"
SIZES = ("0.5", "1.5", "3", "7", "14")


def rows(directory):
    return list(map(json.loads, (directory / "rounds.jsonl").read_text().splitlines()))


def table(directory, filename="requests.csv"):
    with (directory / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def calc(samples, elapsed_us, targets):
    timely = sum(
        answer == targets[i] and t1 - t0 <= 200000
        for i, _, _, t0, t1, answer in samples
    )
    return timely * 1e6 / elapsed_us


class MeasuredService(unittest.TestCase):
    def test_discovery_problem_holds_across_engines(self):
        samples = table(GP)
        relevant = [
            v
            for v in samples
            if v["lang"] == "en" and v["kind"] == "closed" and v["first"] == "False"
        ]
        self.assertEqual(len(relevant), 6 * 64)
        self.assertTrue(all(v["answer"] == v["other"] for v in relevant))
        d = [v for v in samples if v["visit"].startswith("D")]
        self.assertEqual(sum(r["timely_200ms"] == "False" for r in d), 32)
        self.assertEqual(sum(r["good_200ms"] == "True" for r in d), 864)

    def test_field_holdout_uses_fresh_ids(self):
        old = {r[k] for r in table(GP) for k in ("target", "other")}
        sample = table(FIELD)
        self.assertEqual(len(sample), 2048)
        fresh = {r[k] for r in sample for k in ("target", "other")}
        self.assertEqual(len(fresh), 1024)
        self.assertFalse(old & fresh)
        for tag in ("D1", "D2", "B1", "B2"):
            visits = [r for r in sample if r["visit"] == tag]
            self.assertEqual(len(visits), 512)
            self.assertEqual(sum(r["template"] == "novel" for r in visits), 256)
            self.assertTrue(
                all(r["target"] in r["X"] and r["target"] in r["Y"] for r in visits)
            )

    def test_prompt_regressions_really_are_new(self):
        sample = table(FIELD)
        targets = {int(v["item"]): v["target"] for v in sample}
        raw = rows(FIELD)
        self.assertEqual([r["tag"] for r in raw], ["D1", "B1", "B2", "D2"])
        self.assertEqual(
            sum(len(v["samples"]) for r in raw for v in r["variants"].values()), 4096
        )
        for r in raw:
            x, y = [r["variants"][s]["samples"] for s in "XY"]
            wx, wy = [
                {i for i, _, _, _, _, a in seq if a != targets[i]} for seq in (x, y)
            ]
            self.assertEqual(len(wy - wx), 70)
            self.assertIn(len(wx - wy), (18, 19, 20))
            self.assertEqual(len(wx), 36)
            self.assertEqual(
                list(r["variants"]), list("XY" if r["tag"].endswith("1") else "YX")
            )

    def test_five_size_curve_is_a_matched_workload(self):
        reference = json.loads((GP / "manifest.json").read_text())["contract"]
        source = table(GP)
        targets = {int(x["item"]): x["target"] for x in source}
        all_rows = table(CURVE)
        self.assertEqual(len(all_rows), 5120)
        self.assertEqual({v["prompt"] for v in all_rows}, {v["prompt"] for v in source})
        overall = {x["size"]: x for x in table(CURVE, "summary.csv")}
        for size in SIZES:
            dest = CURVE / size
            m = json.loads((dest / "manifest.json").read_text())["contract"]
            self.assertEqual(m["arms"]["D"], reference["arms"]["D"])
            self.assertEqual(m["timed_hash"], reference["timed_hash"])
            self.assertEqual(m["model"]["repository"], f"Qwen/Qwen2.5-{size}B-Instruct")
            records = rows(dest)
            self.assertEqual([r["tag"] for r in records], ["D1", "D2"])
            speeds = []
            for r in records:
                self.assertEqual(r["effective"]["mode"], "FULL_AND_PIECEWISE")
                self.assertEqual(len(r["samples"]), 512)
                speeds.append(calc(r["samples"], r["elapsed_us"], targets))
            with self.subTest(size=size):
                self.assertAlmostEqual(mean(speeds), float(overall[size]["goodput"]))
                self.assertAlmostEqual(mean(speeds), float(overall[size]["ms_200"]))
                self.assertLessEqual(mean(speeds), float(overall[size]["rps"]) + 1e-7)
                self.assertEqual(
                    sorted(
                        float(overall[size]["ms_" + str(t)])
                        for t in (50, 100, 150, 200, 250, 400)
                    ),
                    [
                        float(overall[size]["ms_" + str(t)])
                        for t in (50, 100, 150, 200, 250, 400)
                    ],
                )

    def test_service_selection_is_recoverable_from_raw_responses(self):
        targets = {int(x["item"]): x["target"] for x in table(GP)}
        options = table(CURVE, "selection.csv")
        self.assertEqual(len(options), 48)
        self.assertEqual(
            {(x["limit_ms"], x["min_accuracy_pct"], x["require_p95"]) for x in options},
            {
                (str(t), str(a), str(p))
                for t in (50, 100, 150, 200, 250, 400)
                for a in (0, 85, 95, 99)
                for p in (True, False)
            },
        )
        stats = {}
        for size in SIZES:
            batch = rows(CURVE / size)
            peak = max(r["peak_mib"] for r in batch)
            for limit in (50, 100, 150, 200, 250, 400):
                values = []
                for visit in batch:
                    sample = visit["samples"]
                    times = sorted(end - start for _, _, _, start, end, _ in sample)
                    p95 = times[math.ceil(len(times) * 0.95) - 1]
                    correct = [
                        end - start
                        for i, _, _, start, end, a in sample
                        if a == targets[i]
                    ]
                    good = sum(us <= limit * 1000 for us in correct)
                    values.append(
                        (
                            100 * len(correct) / len(times),
                            p95,
                            good * 1e6 / visit["elapsed_us"],
                        )
                    )
                accuracy, latency, useful = zip(*values)
                stats[size, limit] = (min(accuracy), max(latency), mean(useful), peak)
        for row in options:
            cap = int(row["limit_ms"])
            matches = []
            for size in SIZES:
                acc, p95, rate, peak = stats[size, cap]
                usable = (
                    acc >= int(row["min_accuracy_pct"])
                    and (row["require_p95"] == "False" or p95 <= cap * 1000)
                    and rate > 0
                )
                self.assertEqual(usable, row[size + "B"] == "eligible")
                if usable:
                    matches.append((-rate, peak, float(size), size))
            self.assertEqual(int(row["eligible"]), len(matches))
            if matches:
                best = min(matches)
                self.assertEqual(row["selected_b"], best[-1])
                self.assertAlmostEqual(float(row["mean_goodput"]), -best[0])
            else:
                self.assertEqual((row["selected_b"], row["mean_goodput"]), ("", ""))

    def test_overall_count_omits_smokes_and_warmup(self):
        hard = [ART / "rtx4090-http", ART / "rtx4090-graphs"]
        hard += [ART / "rtx4090-scale" / s for s in SIZES]
        hard += [ART / "rtx4090-replica" / s for s in ("1.5", "7")]
        short = [GP, FIELD, *[CURVE / s for s in SIZES]]
        engine = rows(ART / "rtx4090")
        n = sum(len(w["samples"]) for r in engine for w in r["workloads"].values())
        total = len(engine)
        for folder in hard:
            raw = rows(folder)
            n += sum(len(x["samples"]) for r in raw for x in r["workloads"].values())
            total += len(raw)
        self.assertEqual(n, 31296)
        for folder in short:
            raw = rows(folder)
            total += len(raw)
            for r in raw:
                n += (
                    len(r["samples"])
                    if "samples" in r
                    else sum(len(v["samples"]) for v in r["variants"].values())
                )
        self.assertEqual((total, n), (119, 43584))
        for size in ("3", "7"):
            raw = rows(ART / "rtx4090-prefix" / size)
            total += len(raw)
            n += sum(len(r["samples"]) for r in raw)
        self.assertEqual((total, n), (135, 51776))
        client = rows(ART / "rtx4090-concurrency")
        total += len(client)
        n += sum(len(b["samples"]) for r in client for b in r["batches"].values())
        self.assertEqual((total, n), (139, 55360))
        replica = rows(ART / "rtx4090-concurrency/host1")
        total += len(replica)
        n += sum(len(b["samples"]) for r in replica for b in r["batches"].values())
        self.assertEqual((total, n), (143, 58944))
