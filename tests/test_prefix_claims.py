"""Compute the queue experiment slide numbers independently of its estimator."""

import csv
import json
import math
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ART = Path(__file__).resolve().parents[1] / "artifacts"
DIR = ART / "rtx4090-prefix"


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class PrefixEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.visits = table(DIR / "measurements.csv")
        cls.pairs = table(DIR / "pairs.csv")
        cls.requests = table(DIR / "requests.csv")
        cls.targets = {
            int(row["item"]): row["target"]
            for row in table(ART / "rtx4090-goodput" / "requests.csv")
        }

    def test_sizes_and_sources(self):
        self.assertEqual(len(self.visits), 16)
        self.assertEqual(len(self.requests), 8192)
        self.assertEqual(len(self.pairs), 4)
        self.assertEqual(len(self.targets), 512)
        labels = set()
        for size in ("3", "7"):
            meta = json.loads((DIR / size / "manifest.json").read_text())
            other = json.loads(
                (ART / "rtx4090-scale" / size / "manifest.json").read_text()
            )
            self.assertEqual(meta["device_tag"], other["device_tag"])
            a = meta["contract"]["arms"]
            self.assertEqual(a["X"], a["Y"])
            self.assertEqual(a["R"], a["G"])
            self.assertIn("--enable-prefix-caching", a["R"])
            self.assertEqual(
                a["R"],
                [
                    "--enable-prefix-caching"
                    if s == "--no-enable-prefix-caching"
                    else s
                    for s in a["X"]
                ],
            )
            self.assertNotIn("--compilation-config", a["X"])
            labels.add(meta["contract"]["timed_hash"])
        self.assertEqual(len(labels), 1)

    def test_exactly_one_answer_and_a_matching_length_per_job(self):
        lengths = defaultdict(set)
        for size in ("3", "7"):
            order = {}
            for tag in ("R1", "G1", "X1", "Y1", "Y2", "X2", "G2", "R2"):
                rows = [
                    x
                    for x in self.requests
                    if x["size_b"] == size and x["visit"] == tag
                ]
                self.assertEqual([int(v["slot"]) for v in rows], list(range(512)))
                order[tag] = [int(v["item"]) for v in rows]
                self.assertEqual(sorted(order[tag]), list(range(512)))
                docs = Counter(int(v["doc"]) for v in rows)
                self.assertEqual(docs, Counter(dict.fromkeys(range(128), 4)))
                for v in rows:
                    key = int(v["item"])
                    self.assertEqual(int(v["doc"]), key % 128)
                    self.assertEqual(v["target"], self.targets[key])
                    self.assertEqual(
                        v["correct"], str(v["answer"] == self.targets[key])
                    )
                    lengths[key].add(v["input_tokens"])
            for i in ("1", "2"):
                self.assertEqual(order["R" + i], order["X" + i])
                self.assertEqual(order["G" + i], order["Y" + i])
                for off in range(0, 512, 64):
                    chunk = order["G" + i][off : off + 64]
                    self.assertEqual(len({k % 128 for k in chunk}), 16)
        self.assertEqual({len(v) for v in lengths.values()}, {1})

    def test_pairs_from_wall_clock_and_server_counters(self):
        for size in ("3", "7"):
            root = DIR / size
            summary = json.loads((root / "summary.json").read_text())
            estimates = {}
            for line in (root / "rounds.jsonl").read_text().splitlines():
                row = json.loads(line)
                tag = row["tag"]
                case = next(
                    v for v in self.visits if (v["size_b"], v["visit"]) == (size, tag)
                )
                raw = row["samples"]
                times = sorted((end - start) / 1000 for _, _, _, start, end, _ in raw)
                misses = {i for i, _, _, _, _, a in raw if a != self.targets[i]}
                elapsed = (
                    row["order_us"] + row["elapsed_us"] + row["restore_us"]
                ) / 1e6
                rps = (512 - len(misses)) / elapsed
                used = sum(s[1] for s in raw)
                hits = row["cache_after"]["hits"] - row["cache_before"]["hits"]
                queries = row["cache_after"]["queries"] - row["cache_before"]["queries"]
                self.assertEqual(queries, used if tag[0] in "RG" else 0)
                self.assertEqual(hits, int(case["hits"]))
                self.assertTrue(0 <= hits <= queries)
                self.assertEqual(row["preemptions"], [0, 0])
                p95 = times[math.ceil(0.95 * 512) - 1]
                self.assertAlmostEqual(float(case["p95_ms"]), p95)
                self.assertAlmostEqual(float(case["correct_rps"]), rps)
                estimates[tag] = (rps, hits / used, p95, misses)
            gains = []
            valid = True
            for i in ("1", "2"):
                a, b, x, y = [estimates[k + i] for k in "RGXY"]
                paired = next(
                    v for v in self.pairs if (v["size_b"], v["pair"]) == (size, i)
                )
                on = b[0] / a[0] - 1
                off = y[0] / x[0] - 1
                gains.append(on)
                valid = valid and all(
                    (
                        on >= 0.05,
                        b[1] - a[1] >= 0.10,
                        on - off >= 0.05,
                        b[2] / a[2] <= 1.10,
                        not b[3] - a[3],
                        1 - max(len(a[3]), len(b[3])) / 512 >= 0.95,
                    )
                )
                for k, val in (
                    ("on_gain", on),
                    ("off_gain", off),
                    ("hit_delta", b[1] - a[1]),
                    ("gain_difference", on - off),
                ):
                    self.assertAlmostEqual(float(paired[k]), val)
            self.assertEqual(summary["passed"], valid)
            self.assertAlmostEqual(
                mean(gains), mean(p["enabled"]["gain"] for p in summary["pairs"])
            )
