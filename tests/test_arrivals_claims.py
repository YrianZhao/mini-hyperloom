"""Independently rebuild all offered-rate P95s and the two warm-up comparisons."""

import csv
import json
import math
import unittest
from pathlib import Path
from statistics import mean

from mini_hyperloom.arrivals.inputs import prompts

BASE = Path(__file__).resolve().parents[1] / "artifacts" / "rtx4090-quant"


def raw(study):
    return [
        json.loads(line)
        for line in (BASE / study / "rounds.jsonl").read_text().splitlines()
    ]


def table(file):
    with (BASE / file).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def p95(rows):
    return sorted(rows)[math.ceil(0.95 * len(rows)) - 1] / 1000


def metrics(batch):
    rows = batch["samples"]
    questions = prompts()[batch["bank"]]
    if len(questions) != len(rows):
        raise ValueError("missing observation")
    official = []
    only_http = []
    wait = []
    correct = timely = would_pass = 0
    for j, (_, _, _, s, e, a, t, wake) in enumerate(rows):
        if t != j * 10**6 // batch["rate"] or not t <= wake <= s < e:
            raise ValueError("schedule changed")
        ok = questions[j]["target"] == a
        correct += ok
        official.append(e - t)
        only_http.append(e - s)
        wait.append(s - t)
        timely += ok and e - t <= 500000
        would_pass += ok and e - s <= 500000
    return {
        "p95_ms": p95(official),
        "http_p95_ms": p95(only_http),
        "wait_p95_ms": p95(wait),
        "n_right": correct,
        "on_time": timely,
        "http_only_on_time": would_pass,
        "passed": p95(official) <= 500
        and correct / len(rows) >= 0.97
        and timely / len(rows) >= 0.95,
    }


class ArrivalClaims(unittest.TestCase):
    def test_schedule_and_holdouts(self):
        rows = table("arrival_summary.csv")
        observed = 0
        for path in sorted(BASE.glob("arrivals-*/rounds.jsonl")):
            study = path.parent.name
            first, second = raw(study)
            records = {}
            for rec in (first, second):
                for label, b in rec["batches"].items():
                    obs = metrics(b)
                    observed += len(b["samples"])
                    records[label] = obs
                    (row,) = (
                        s for s in rows if s["study"] == study and s["batch"] == label
                    )
                    self.assertEqual(row["passed"], str(obs["passed"]))
                    for k, v in obs.items():
                        if k != "passed":
                            self.assertAlmostEqual(float(row[k]), v)
            rates = sorted({x["rate"] for x in first["batches"].values()})
            chosen = None
            for rate in rates:
                if not all(records[f"fit{i}-{rate}"]["passed"] for i in (1, 2)):
                    break
                chosen = rate
            self.assertEqual(chosen, second["selection"]["selected"])
            verdict = (
                chosen
                if chosen
                and all(records[f"test{i}-{chosen}"]["passed"] for i in (1, 2))
                else None
            )
            self.assertEqual(
                verdict,
                json.loads((path.parent / "summary.json").read_text())["confirmed"],
            )
            if study == "arrivals-32":
                high = [records[f"fit{i}-19"] for i in (1, 2)]
                self.assertEqual(sum(x["http_only_on_time"] for x in high), 128)
                self.assertEqual(sum(x["on_time"] for x in high), 24)
                self.assertIsNone(chosen)
        self.assertEqual(observed, len(table("arrivals.csv")))

    def test_first_batch_pacing_does_not_change_work(self):
        regs = raw("warmup-32")
        claims = json.loads((BASE / "warmup-32" / "summary.json").read_text())
        self.assertEqual([r["visit"] for r in regs], ["A1", "B1", "B2", "A2"])
        rows = table("pacing.csv")
        all_rows = table("pacing_requests.csv")
        self.assertEqual(len(rows), 16)
        self.assertEqual(sum(x["phase"] == "timed" for x in all_rows), 1536)
        self.assertEqual(sum(x["phase"] == "warm" for x in all_rows), 256)
        cuts = []
        extra = []
        for i, (a, b) in enumerate(((regs[0], regs[1]), (regs[3], regs[2]))):
            self.assertEqual(a["effective"], b["effective"])
            for rate in ("6", "10", "13", "16"):
                x, y = a["batches"][rate], b["batches"][rate]
                for field in ("encoded", "warm_encoded", "bank", "rate", "warm_n"):
                    self.assertEqual(x[field], y[field])
                self.assertEqual((len(x["warm_rows"]), len(y["warm_rows"])), (16, 16))
                self.assertEqual(
                    [r[6] for r in y["warm_rows"]],
                    [i * 10**6 // int(rate) for i in range(16)],
                )
                self.assertEqual(
                    [r[6] for r in x["samples"]], [r[6] for r in y["samples"]]
                )
                left, right = metrics(x), metrics(y)
                for tag, z in ((a["visit"], left), (b["visit"], right)):
                    (row,) = (
                        t for t in rows if t["visit"] == tag and t["rate"] == rate
                    )
                    self.assertAlmostEqual(float(row["p95_ms"]), z["p95_ms"])
                    self.assertEqual(int(row["on_time"]), z["on_time"])
                if rate == "6":
                    change = 1 - right["p95_ms"] / left["p95_ms"]
                    delta = (y["warm_us"] - x["warm_us"]) / 1e6
                    self.assertAlmostEqual(claims["pairs"][i]["saving"], change)
                    cuts.append(change)
                    extra.append(delta)
        self.assertAlmostEqual(claims["mean_cut"], mean(cuts))
        self.assertAlmostEqual(claims["mean_warm_delta_s"], mean(extra))
