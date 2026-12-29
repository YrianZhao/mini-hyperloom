"""The serial trial must exercise real long prompts with C=1 and the same answers."""

import copy
import json
import re
import unittest
from collections import Counter
from io import BytesIO

from mini_hyperloom.quant.evidence import PREFLIGHT, ROOT, check_smoke, storage
from mini_hyperloom.quant.long_inputs import LINES, LOCATIONS, WINDOWS, cases
from mini_hyperloom.quant.long_trial import PINS, order, summarize, window_plan
from mini_hyperloom.quant.storage import describe, validate


def fixture(span="4096"):
    spec = PINS["probe"][span]
    rows = [
        [i, n, 7, i * 1000, i * 1000 + 999, q["target"]]
        for i, (n, q) in enumerate(zip(spec["lengths"], cases("probe", int(span))))
    ]
    return {
        "warm_n": 2,
        "warm_encoded": PINS["warm"][span]["ids"],
        "encoded": spec["ids"],
        "concurrency": 1,
        "queue_before": [2, 0.0],
        "queue_after": [14, 0.02],
        "dispatch": {"NONE": 48, "FULL": 72, "PIECEWISE": 0},
        "preemptions": [0, 0],
        "samples": rows,
        "elapsed_us": 12000,
    }


class DocumentTrial(unittest.TestCase):
    def test_prompt_rows_answer_and_stable_target(self):
        ref = None
        for w in WINDOWS:
            group = cases("probe", w)
            self.assertEqual(len(group), 12)
            self.assertEqual(
                set(Counter((q["position"], q["lang"]) for q in group).values()), {2}
            )
            self.assertTrue(
                all(w - 55 <= n <= w - 32 for n in PINS["probe"][str(w)]["lengths"])
            )
            pairs = set()
            for q in group:
                query, *rows = (
                    q["text"]
                    .split("<|im_start|>user\n")[1]
                    .split("<|im_end|>")[0]
                    .splitlines()
                )
                (number,) = re.findall(r"\d{6}", query)
                self.assertNotIn(q["target"], query)
                self.assertEqual(len(rows), LINES[w])
                table = dict(line.split(" | ") for line in rows)
                self.assertEqual(len(table), len(rows))
                self.assertEqual(table[number], q["target"])
                self.assertEqual(rows[q["slot"]], number + " | " + q["target"])
                self.assertEqual(
                    q["slot"],
                    (0, len(rows) // 2, len(rows) - 1)[LOCATIONS.index(q["position"])],
                )
                pairs.add((number, q["target"], q["position"], q["lang"]))
            if ref is not None:
                self.assertEqual(ref, pairs)
            ref = pairs
            self.assertFalse(
                {q["target"] for q in group} & {q["target"] for q in cases("warm", w)}
            )
        self.assertEqual(order("L1", 4096), order("L2", 4096)[::-1])
        self.assertEqual(order("L2", 2048), ["2048", "1024", "192"])

    def test_one_order_is_wrong_and_never_parallel(self):
        work = fixture()
        good = summarize(work, "4096", 0)
        self.assertEqual(good["right"], 12)
        self.assertEqual(good["positions"], dict.fromkeys(LOCATIONS, 4))
        work["samples"][1][-1] = "0"
        bad = summarize(work, "4096", 0)
        self.assertEqual(bad["wrong"], [1])
        self.assertEqual(bad["right"], 11)
        for idx, value in ((1, 3072), (2, 33), (3, 1), (4, 12001), (5, "abc")):
            w = copy.deepcopy(work)
            w["samples"][2][idx] = value
            with self.assertRaises(ValueError):
                summarize(w, "4096", 0)
        for k, v in (
            ("concurrency", 2),
            ("preemptions", [0, 1]),
            ("queue_before", [1, 0]),
            ("encoded", ""),
        ):
            with self.assertRaises(ValueError):
                summarize(dict(work, **{k: v}), "4096", 0)

    def test_safe_window_ladder(self):
        def project(peak):
            return window_plan(
                {
                    "study": "72-awq",
                    "peak_mib": peak,
                    "rounds": [
                        {"key": "72-awq", "tag": tag, "sha256": tag, "peak_mib": peak}
                        for tag in ("S1", "S2")
                    ],
                },
                "72-awq",
            )

        self.assertEqual(project(41000)["window"], 4096)
        self.assertEqual(project(42000)["window"], 2048)
        self.assertEqual(project(42600)["window"], 1024)
        self.assertIsNone(project(42752)["window"])


class ModelFiles(unittest.TestCase):
    def test_storage_from_real_headers(self):
        data = storage(ROOT, PREFLIGHT)
        a, g = (data[k] for k in PREFLIGHT)
        self.assertEqual(a["output_head"], 272269312)
        self.assertEqual(g["output_head"], 0)
        self.assertEqual(a["projections"] * 2, g["projections"])
        self.assertGreater(a["safetensors"], g["safetensors"])
        for k in PREFLIGHT:
            row = check_smoke(ROOT / "preflight" / k, k)
            self.assertTrue(row["group_released"])
            self.assertEqual(row["batches"], {"batch": 2, "route": 2})
            rec = json.loads((ROOT / "storage" / (k + ".json")).read_text())
            rec["sizes"]["scales/F16"] += 2
            with self.assertRaises(ValueError):
                validate(k, rec)

    def test_no_fake_shape_duplicate_offsets_or_short_payload(self):
        def make(off=(0, 4), shape=(2,), payload=b"XXXX"):
            desc = {"a": {"data_offsets": off, "dtype": "F16", "shape": shape}}
            raw = json.dumps(desc).encode()
            return BytesIO(len(raw).to_bytes(8, "little") + raw + payload)

        self.assertEqual(describe(make())[1]["a"], ("F16", 4))
        for bad in (
            make(off=(2, 6)),
            make(shape=(1,)),
            make(payload=b"X"),
            make(shape=(-2,)),
            BytesIO(b"bad"),
        ):
            with self.assertRaises(ValueError):
                describe(bad)
