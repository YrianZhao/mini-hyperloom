"""Read individual 7B responses to recompute the winner and its holdout outcomes."""

import csv
import json
import math
import unittest
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[1] / "artifacts"
ROOT = BASE / "rtx4090-concurrency"


class ClientEvidence(unittest.TestCase):
    folder = ROOT
    reference = BASE / "rtx4090-replica/7"

    @classmethod
    def setUpClass(cls):
        cls.records = list(
            map(json.loads, (cls.folder / "rounds.jsonl").read_text().splitlines())
        )
        cls.summary = json.loads((cls.folder / "summary.json").read_text())
        with (cls.folder / "requests.csv").open(newline="") as stream:
            cls.requests = list(csv.DictReader(stream))
        with (cls.folder / "measurements.csv").open(newline="") as stream:
            cls.visits = list(csv.DictReader(stream))

    def test_independent_data_and_same_device(self):
        meta = json.loads((self.folder / "manifest.json").read_text())
        other = json.loads((self.reference / "manifest.json").read_text())
        self.assertEqual(meta["device_tag"], other["device_tag"])
        self.assertEqual(meta["contract"]["slo_us"], 200000)
        self.assertEqual([r["tag"] for r in self.records], ["S1", "S2", "H1", "H2"])
        self.assertEqual(len(self.requests), 3584)
        self.assertEqual(len(self.visits), 10)
        prior = set()
        for name in ("rtx4090-field", "rtx4090-goodput"):
            with (BASE / name / "requests.csv").open(newline="") as stream:
                prior.update(
                    r[k] for r in csv.DictReader(stream) for k in ("target", "other")
                )
        for key, n in (("search", 256), ("holdout", 512)):
            pool = [r for r in self.requests if r["phase"] == key]
            unique = {r[t] for r in pool for t in ("target", "other")}
            self.assertFalse(unique & prior)
            self.assertEqual(len(unique), 2 * n)
            self.assertEqual(len({r["prompt"] for r in pool}), n)
            prior |= unique

    def test_search_and_validation_by_timestamp(self):
        values = {}
        for raw in self.records:
            tag = raw["tag"]
            cfg = raw["effective"]
            self.assertEqual(
                (cfg["max_num_seqs"], cfg["mode"], cfg["prefix"]),
                (256, "FULL_AND_PIECEWISE", False),
            )
            self.assertTrue(raw["port_released"] and raw["group_released"])
            for key, b in raw["batches"].items():
                known = {
                    int(s["item"]): s
                    for s in self.requests
                    if s["visit"] == tag and s["limit"] == key
                }
                count = 256 if tag.startswith("S") else 512
                self.assertEqual(len(known), count)
                self.assertEqual(len(b["samples"]), count)
                lat = []
                wrong = set()
                late = set()
                for idx, _, _, t0, t1, answer in b["samples"]:
                    record = known[idx]
                    self.assertEqual(answer, record["answer"])
                    self.assertEqual(
                        (t0, t1), (int(record["start_us"]), int(record["end_us"]))
                    )
                    self.assertIn(record["target"], record["prompt"])
                    if answer != record["target"]:
                        wrong.add(idx)
                    if t1 - t0 > 200000:
                        late.add(idx)
                    lat.append((t1 - t0) / 1000)
                met = count - len(late | wrong)
                p95 = sorted(lat)[math.ceil(count * 0.95) - 1]
                good = met * 1e6 / b["elapsed_us"]
                v = next(
                    s for s in self.visits if s["visit"] == tag and s["limit"] == key
                )
                self.assertEqual(int(v["on_time_right"]), met)
                self.assertEqual(int(v["late"]), len(late))
                self.assertAlmostEqual(float(v["goodput"]), good)
                self.assertAlmostEqual(float(v["p95_ms"]), p95)
                values[tag, key] = (good, p95, wrong)

        def rank(key):
            a, b = (values[t, key] for t in ("S1", "S2"))
            return (
                max(len(a[2]), len(b[2])) > 5,
                -min(a[0], b[0]),
                max(a[1], b[1]),
                int(key),
            )

        choice = min(("4", "8"), key=rank)
        self.assertEqual(int(choice), self.summary["winner"])
        self.assertEqual(list(self.records[2]["batches"]), ["16", choice])
        self.assertEqual(list(self.records[3]["batches"]), [choice, "16"])
        valid = not rank(choice)[0] and rank(choice)[1] < rank("16")[1]
        for tag, pair in zip(("H1", "H2"), self.summary["pairs"]):
            x, y = values[tag, "16"], values[tag, choice]
            self.assertEqual(pair["lost"], sorted(y[2] - x[2]))
            self.assertEqual(pair["fixed"], sorted(x[2] - y[2]))
            self.assertAlmostEqual(y[0] - x[0], pair["added"])
            valid = valid and (
                y[0] - x[0] >= 5
                and y[1] <= 200
                and len(y[2]) <= 10
                and len(y[2]) - len(x[2]) <= 5
            )
        self.assertEqual(valid, self.summary["passed"])
        for cap in ("16", choice):
            stats = self.summary["validation"][cap]
            for col, metric in enumerate(("goodput", "p95_ms")):
                self.assertAlmostEqual(
                    stats[metric], mean(values[tag, cap][col] for tag in ("H1", "H2"))
                )


class RepeatedClientEvidence(ClientEvidence):
    folder = ROOT / "host1"
    reference = BASE / "rtx4090-scale/7"

    def test_matching_protocol_separate_hardware(self):
        host1, host2 = [
            json.loads((d / "manifest.json").read_text()) for d in (self.folder, ROOT)
        ]
        self.assertEqual(host1["contract"], host2["contract"])
        self.assertNotEqual(host1["device_tag"], host2["device_tag"])
        self.assertGreater(host1["start"], host2["start"])
        with (ROOT / "across_devices.csv").open(newline="") as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual([x["host"] for x in table], ["2", "1"])
        for row, directory in zip(table, (ROOT, self.folder)):
            summary = json.loads((directory / "summary.json").read_text())
            chosen = str(summary["winner"])
            a, b = (summary["validation"][k] for k in ("16", chosen))
            self.assertEqual(chosen, row["winner"])
            self.assertAlmostEqual(
                b["goodput"] - a["goodput"], float(row["added_per_s"])
            )
            self.assertEqual(row["passed"] == "True", summary["passed"])
            self.assertEqual(int(row["b_on_time_right"]), b["on_time_right"])
