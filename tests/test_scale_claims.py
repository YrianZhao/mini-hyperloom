"""Independent arithmetic on real HTTP records. No imports from the tuner or renderer."""

import json
import math
import re
import unittest
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
SIZES = ("0.5", "1.5", "3", "7", "14")
MIRROR = ("1.5", "7")
SETS = {"rtx4090-scale": SIZES, "rtx4090-replica": MIRROR}
ORDER = ("cal1", "cal2", "cal3", "A1", "B1", "C1", "C2", "B2", "A2")


def evidence(folder, size):
    path = ROOT / folder / size
    meta = json.loads((path / "manifest.json").read_text())
    raw = [json.loads(v) for v in (path / "rounds.jsonl").read_text().splitlines()]
    summary = json.loads((path / "summary.json").read_text())
    return meta, raw, summary


def metric(row, name):
    load = row["workloads"][name]
    samples = load["samples"]

    def percentile(values):
        return sorted(values)[math.ceil(len(samples) * 0.95) - 1] / 1000

    return (
        sum(s[2] for s in samples) * 1_000_000 / load["elapsed_us"],
        percentile(s[4] - s[3] for s in samples),
        percentile((s[5] - s[4]) / (s[2] - 1) for s in samples),
    )


def mistakes(questions, replies):
    misses = set()
    for i, (q, reply) in enumerate(zip(questions, replies)):
        wanted = q["target"]
        if q["kind"] == "json":
            wanted = '{"id":"' + wanted + '"}'
        if reply != wanted:
            misses.add(i)
    return misses


class ScaleEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = {
            (d, s): evidence(d, s) for d, sizes in SETS.items() for s in sizes
        }

    def test_same_protocol_and_separate_cards(self):
        tags = {}
        for (d, s), (m, rows, r) in self.records.items():
            self.assertEqual(
                m["contract"]["model"]["repository"], f"Qwen/Qwen2.5-{s}B-Instruct"
            )
            self.assertEqual(len(m["preflight"]), 3)
            self.assertEqual(m["device_tag"], tags.setdefault(d, m["device_tag"]))
            self.assertEqual(tuple(t["tag"] for t in rows), ORDER)
            self.assertEqual(len({x["surface"] for x in rows} | {r["surface"]}), 1)
            for row in rows:
                config = row["effective"]
                self.assertEqual(config["tp"], 1)
                self.assertEqual(config["kv_bytes"], 1 << 30)
                self.assertEqual(
                    config["max_num_seqs"], 16 if row["config"] == "C" else 256
                )
                self.assertEqual(config["max_num_batched_tokens"], 2048)
                self.assertEqual(config["compilation"], 0)
                self.assertTrue(row["group_released"] and row["port_released"])
                self.assertFalse(row["shutdown_warning"])
                self.assertLess(row["peak_mib"], m["contract"]["limits"]["stop_mib"])
                self.assertLessEqual(row["post_mib"], 16)
        self.assertEqual(len(set(tags.values())), 2)
        for size in MIRROR:
            left, right = (self.records[d, size][0] for d in SETS)
            for k in ("contract", "environment", "versions"):
                self.assertEqual(left[k], right[k])

    def test_request_accounting_and_percentiles(self):
        n = warm = quality = boots = 0
        for _, rows, r in self.records.values():
            boots += len(rows)
            for raw, summary in zip(rows, r["rounds"]):
                self.assertEqual(raw["tag"], summary["tag"])
                quality += sum(
                    len(v) for k in ("plain", "answers") for v in raw[k].values()
                )
                for name, w in raw["workloads"].items():
                    n += len(w["samples"])
                    warm += w["warm_n"]
                    self.assertEqual(w["queue_after"][0] - w["queue_before"][0], 128)
                    self.assertEqual(w["preemptions"], [0, 0])
                    self.assertEqual(
                        sorted(x[0] for x in w["samples"]), list(range(128))
                    )
                    self.assertEqual({x[2] for x in w["samples"]}, {32})
                    self.assertEqual(w["dispatch"]["FULL"] > 0, raw["config"] == "B")
                    values = metric(raw, name)
                    for key, calc in zip(("tps", "ttft_ms", "tpot_ms"), values):
                        self.assertAlmostEqual(calc, summary["loads"][name][key])
        self.assertEqual((boots, n, warm, quality), (63, 24192, 3024, 9408))

    def test_two_sided_evidence_and_gates(self):
        for m, rows, r in self.records.values():
            qs = m["contract"]["quality"]["final"]
            calibrated = [metric(row, "main")[0] for row in rows[:3]]
            middle = sorted(calibrated)[1]
            far = max(
                range(3), key=lambda i, mid=middle, xs=calibrated: abs(xs[i] - mid)
            )
            pair = calibrated[:far] + calibrated[far + 1 :]
            skip = abs(calibrated[far] - middle) / middle >= max(
                0.05, 4 * stdev(pair) / mean(pair)
            )
            retained = pair if skip else calibrated
            self.assertEqual(retained, r["kept"])
            threshold = max(0.6, 200 * stdev(retained) / mean(retained))
            self.assertAlmostEqual(threshold, r["noise_pct"])
            by_name = {row["tag"]: row for row in rows[3:]}
            for group in "BC":
                result = r["contrasts"][group]
                allowed = True
                pairs = []
                for i in ("1", "2"):
                    a, b = by_name["A" + i], by_name[group + i]
                    for name in ("main", "c8", "long", "mixed"):
                        ta, fa, pa = metric(a, name)
                        tb, fb, pb = metric(b, name)
                        if name == "main":
                            pairs.append(tb / ta)
                            allowed &= tb > ta
                        else:
                            allowed &= tb / ta >= 0.95
                        allowed &= fb <= 1.15 * fa and pb <= 1.1 * pa
                    for split in ("test", "fresh", "unseen"):
                        base, candidate = (
                            mistakes(qs[split], row["answers"][split]) for row in (a, b)
                        )
                        allowed &= not (candidate - base)
                        allowed &= max(len(base), len(candidate)) <= 16
                gain = 100 * (mean(pairs) - 1)
                self.assertAlmostEqual(gain, result["gain_pct"]["main"])
                self.assertEqual(allowed and gain > threshold, result["passed"])

    def test_half_b_counterexample(self):
        m, rows, _ = self.records["rtx4090-scale", "0.5"]
        questions = m["contract"]["quality"]["final"]
        by_tag = {r["tag"]: r for r in rows}
        lost = fixed = 0
        for i in ("1", "2"):
            for split, q in questions.items():
                ma, mb = (mistakes(q, by_tag[g + i]["answers"][split]) for g in "AB")
                lost += len(mb - ma)
                fixed += len(ma - mb)
                if (i, split) == ("1", "fresh"):
                    self.assertEqual((len(q) - len(ma), len(q) - len(mb)), (20, 20))
                    self.assertEqual(mb - ma, {2, 8})
                    self.assertEqual(ma - mb, {4, 9})
        self.assertEqual((lost, fixed), (10, 3))
        self.assertEqual(questions["unseen"][27]["target"], "241302")
        for tag in ("B1", "B2"):
            answer = by_tag[tag]["answers"]["unseen"][27]
            self.assertTrue(re.fullmatch("[0-9]{1,8}", answer))
            self.assertEqual(answer, "24130235")
