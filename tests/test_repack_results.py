"""Audit the raw traces behind the memory claim, independently of the campaign scorer."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from shutil import copytree
from statistics import mean

from mini_hyperloom.quant.workloads import bank
from mini_hyperloom.repack import proof, runner
from mini_hyperloom.repack.design import project

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "rtx4090-quant"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def traces(key):
    return [
        json.loads(r) for r in (ROOT / key / "rounds.jsonl").read_text().splitlines()
    ]


def phase_peaks(rec):
    start, end = rec["load"]["start_us"], rec["load"]["end_us"]
    ready = rec["ready_s"] * 1e6
    samples = rec["device"]
    return (
        max(v for t, v in samples if start <= t <= end),
        max(v for t, v in samples if t >= ready),
        max(v for _, v in samples),
    )


def misses(trace, group):
    replies = trace["batches"][group]["samples"]
    expected = bank("pilot", group)
    if len(replies) != len(expected):
        raise ValueError("missing reply")
    return {k for k, *_, actual in replies if actual != expected[k]["target"]}


class LayoutEvidence(unittest.TestCase):
    def test_real_fused_modules_are_equal_and_counted_once(self):
        for size, layers in ((32, 64), (72, 80)):
            folder = ROOT / f"proof-{size}"
            if not folder.is_dir() and size == 72:
                continue
            proof.verify(ROOT, f"{size}-awq")
            raw = read(folder / "proof.json")
            self.assertTrue(raw["group_released"] and raw["released"])
            self.assertLess(raw["peak_mib"], 8192)
            self.assertEqual(len(raw["tiny"]), 4)
            records = raw["rows"]
            self.assertTrue(
                all(w is True and z is True for *_, w, z in records + raw["tiny"])
            )
            self.assertEqual(
                Counter(r[0] for r in records), dict.fromkeys(range(layers), 4)
            )
            self.assertEqual(len({tuple(r[:2]) for r in records}), 4 * layers)
            sizes = read(f"storage/{size}-awq.json")["sizes"]
            bytes_checked = sum((k + k // 128) * n // 2 for _, _, k, n, *_ in records)
            self.assertEqual(
                bytes_checked, sizes["projection.qweight/I32"] + sizes["qzeros/I32"]
            )
            reference = max(r[4] for r in records)
            tiled = max(r[5] for r in records)
            self.assertLess(tiled, reference)
            if size == 32:
                self.assertEqual(bytes_checked, 15724707840)
                self.assertEqual(
                    (round(reference / 2**20), round(tiled / 2**20)), (2296, 136)
                )
                self.assertEqual(f"{1 - tiled / reference:.2%}", "94.07%")

    def test_pairwise_savings_and_unchanged_business_errors(self):
        reports = read("repack-32/summary.json")
        records = traces("repack-32")
        self.assertEqual([r["visit"] for r in records], ["A1", "B1", "B2", "A2"])
        for row, score in zip(records, reports["rounds"]):
            self.assertEqual(sum(row["load"]["calls"].values()), 256)
            self.assertTrue(row["load"]["restored"])
            self.assertEqual(
                phase_peaks(row),
                tuple(score[f] for f in ("load_peak_mib", "serving_mib", "peak_mib")),
            )
            self.assertEqual(row["effective"], records[0]["effective"])
        gains, changes, saved = [], [], []
        for a, b in ((records[0], records[1]), (records[3], records[2])):
            old, new = phase_peaks(a), phase_peaks(b)
            self.assertEqual(old[0], old[-1])
            self.assertEqual(new[1], new[-1])
            self.assertEqual((a["load"]["impl"], b["load"]["impl"]), ("vllm", "triton"))
            for group in ("route", "stock"):
                self.assertEqual(misses(a, group), misses(b, group))
            saved.append(old[-1] - new[-1])
            changes.append(1 - new[-1] / old[-1])
            # The two batches produce the same number of output tokens.
            x, y = (r["batches"]["batch"] for r in (a, b))
            self.assertEqual(sum(i[2] for i in x["samples"]), 64 * 32)
            self.assertEqual(sum(i[2] for i in y["samples"]), 64 * 32)
            gains.append(x["elapsed_us"] / y["elapsed_us"] - 1)
        self.assertEqual(saved, [1576, 1438])
        self.assertEqual(f"{mean(changes):.2%}", "6.78%")
        self.assertEqual(f"{mean(gains):.2%}", "-0.06%")
        self.assertAlmostEqual(reports["mean_reduction"], mean(changes), places=11)
        self.assertTrue(reports["passed"])

    def test_cannot_replace_timing_or_bitcheck(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for key in ("32-awq", "proof-32", "repack-32"):
                copytree(ROOT / key, tmp / key)
            result = runner.replay(tmp, "repack-32")
            self.assertTrue(project(result)["eligible"])
            file = tmp / "repack-32/rounds.jsonl"
            original = file.read_bytes()
            recs = traces("repack-32")
            recs[1]["device"].pop()
            file.write_text("".join(json.dumps(r) + "\n" for r in recs))
            with self.assertRaises(ValueError):
                runner.replay(tmp, "repack-32")
            file.write_bytes(original)
            parity = tmp / "proof-32/proof.json"
            altered = read(parity)
            altered["rows"][126][-1] = False
            parity.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                runner.replay(tmp, "repack-32")
