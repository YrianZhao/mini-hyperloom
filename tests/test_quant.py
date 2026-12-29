"""CPU checks for the quantization study. All dummy rows are test-only fixtures."""

import copy
import unittest
from collections import Counter
from unittest.mock import patch

from mini_hyperloom.quant.design import (
    BASELINE,
    OPTIONS,
    SCREEN,
    SLO_US,
    TOKENS,
    budget,
    loads,
)
from mini_hyperloom.quant.judge import compare, schedule, select, summarize
from mini_hyperloom.quant.models import (
    LIMIT_MIB,
    PROFILES,
    kv_bytes,
    validate_config,
    weight_bytes,
)
from mini_hyperloom.quant.runner import check_usage
from mini_hyperloom.quant.workloads import FIXED, LIMITS, N, bank, fingerprint


def fixture(name="route", pool="pilot"):
    c = LIMITS[name]
    count = N[pool][name]
    spec = TOKENS[pool][name]
    samples = []
    for i, x in enumerate(spec["lengths"]):
        sent = i // c * 600000 + i % c
        if name in FIXED:
            samples.append([i, x, 32, sent, sent + 20000, sent + 450000, sent + 460000])
        else:
            samples.append(
                [i, x, 7, sent, sent + SLO_US, bank(pool, name)[i]["target"]]
            )
    return {
        "load": name,
        "concurrency": c,
        "encoded": spec["ids"],
        "warm_encoded": TOKENS["warm"][name]["ids"],
        "warm_n": N["warm"][name],
        "preemptions": [0, 0],
        "queue_before": [N["warm"][name], 0.0],
        "queue_after": [N["warm"][name] + count, 0.2],
        "dispatch": {"NONE": 20, "FULL": 10, "PIECEWISE": 0},
        "samples": samples,
        "elapsed_us": count // c * 600000,
    }


def pilots():
    def start(key, tag, score):
        return {
            "key": key,
            "tag": tag,
            "batches": {"route": {"goodput": score, "accuracy": 1, "p95_ms": 340}},
            "sha256": tag,
            "peak_mib": 35000 if key == BASELINE else 21500,
        }

    return {k: {"rounds": [start(k, "S1", 21), start(k, "S2", 19)]} for k in SCREEN}


class QuantDesign(unittest.TestCase):
    def test_pinned_files_and_memory(self):
        self.assertEqual(set(PROFILES), set(LIMIT_MIB))
        for key, m in PROFILES.items():
            self.assertEqual(len(m["revision"]), 40)
            self.assertTrue(
                all(
                    len(r["sha256"]) == 64 and r["bytes"] > 0
                    for r in m["files"].values()
                )
            )
            self.assertGreater(
                budget(key)["max_blocks"], budget(key)["required_blocks"]
            )
            self.assertLess(weight_bytes(key) + 512 * 2**20, LIMIT_MIB[key] * 2**20)
        self.assertEqual({kv_bytes(k) for k in SCREEN}, {256 * 1024})
        self.assertEqual(kv_bytes("72-awq"), 320 * 1024)
        self.assertGreater(weight_bytes("32-g8"), weight_bytes("32-g4"))
        self.assertGreater(PROFILES["32-awq"]["parameters"] * 2, 49140 * 2**20)

    def test_changed_precision_rejected(self):
        config = {
            "architectures": ["Qwen2ForCausalLM"],
            "num_hidden_layers": 64,
            "hidden_size": 5120,
            "num_key_value_heads": 8,
            "num_attention_heads": 40,
            "torch_dtype": "float16",
            "quantization_config": {
                "quant_method": "gptq",
                "bits": 8,
                "group_size": 128,
                "desc_act": False,
                "sym": True,
            },
        }
        validate_config("32-g8", config)
        for key in ("32-awq", "32-g4", "72-awq", "14-fp16"):
            with self.assertRaises(ValueError):
                validate_config(key, config)
        config["quantization_config"]["desc_act"] = True
        with self.assertRaises(ValueError):
            validate_config("32-g8", config)

    def test_bank_balance_and_isolation(self):
        import re

        ids = set()
        for pool in N:
            for name, n in N[pool].items():
                data = bank(pool, name)
                self.assertEqual(len(data), n)
                self.assertEqual(len(TOKENS[pool][name]["lengths"]), n)
                if name in FIXED:
                    self.assertEqual(TOKENS[pool][name], fingerprint(data))
                    continue
                groups = Counter((r["lang"], r["kind"]) for r in data)
                self.assertEqual(len(groups), 4)
                self.assertEqual(set(groups.values()), {n // 4})
                if name == "route":
                    self.assertEqual(
                        set(Counter(r["slot"] for r in data).values()), {n // 4}
                    )
                    for row in data:
                        values = re.findall(r"[0-9]{6}", row["text"])
                        self.assertEqual(len(values), 4)
                        self.assertEqual(values[row["slot"]], row["target"])
                        self.assertFalse(ids & set(values))
                        ids.update(values)
                        lines = [
                            line for line in row["text"].splitlines() if " | " in line
                        ]
                        if row["kind"] == "team":
                            self.assertIn(
                                lines[row["slot"]].split(" | ")[0],
                                row["text"].split(lines[0])[0],
                            )
                        self.assertRegex(lines[row["slot"]], r"(pending|待处理)")
                else:
                    for row in data:
                        a, b, c = map(int, re.findall(r"\d+", row["text"]))
                        self.assertEqual(
                            int(row["target"]),
                            a - b + (c if row["kind"] == "return" else -c),
                        )

    def test_realistic_counters_and_dropped_requests(self):
        for pool in ("pilot", "hold"):
            for name, count in N[pool].items():
                w = fixture(name, pool)
                obs = summarize(w, pool, name, 0)
                self.assertEqual(obs["n"], count)
                self.assertEqual(obs["peak_concurrency"], LIMITS[name])
                w["samples"].pop()
                with self.assertRaises(ValueError):
                    summarize(w, pool, name, 0)

    def test_timeout_and_mistake_deducted_once(self):
        w = fixture()
        first = w["samples"][0]
        first[-2] += 1
        first[-1] = "0"
        m = summarize(w, "pilot", "route", 0)
        self.assertEqual(m["wrong"], [0])
        self.assertEqual(m["late"], [0])
        self.assertEqual(m["on_time"], 127)
        self.assertEqual(m["goodput"], 127e6 / w["elapsed_us"])

    def test_refuse_counter_token_timing_drift(self):
        w = fixture()
        for k, v in {
            "warm_n": 0,
            "elapsed_us": 10,
            "encoded": "bad",
            "preemptions": [0, 1],
            "queue_before": [20, 0.0],
            "concurrency": 7,
            "dispatch": {"FULL": 0, "NONE": 1, "PIECEWISE": 0},
        }.items():
            with self.assertRaises(ValueError):
                summarize(dict(w, **{k: v}), "pilot", "route", 0)
        for i, v in ((0, 3), (1, 1), (2, 0), (3, -1), (4, 0), (5, "oops")):
            bad = copy.deepcopy(w)
            bad["samples"][0][i] = v
            with self.assertRaises(ValueError):
                summarize(bad, "pilot", "route", 0)
        fixed = fixture("batch")
        fixed["samples"][7][2] = 31
        with self.assertRaises(ValueError):
            summarize(fixed, "pilot", "batch", 0)

    def test_no_foreign_pid_or_memory_overshoot(self):
        check_usage(1, 5, set(), "72-awq")
        with self.assertRaises(RuntimeError):
            check_usage(1, 43520, set(), "72-awq")
        with self.assertRaises(RuntimeError):
            check_usage(1, float("nan"), set(), "32-awq")
        with patch("os.getpgid", return_value=2):
            with self.assertRaises(RuntimeError):
                check_usage(1, 5, {2}, "14-awq")
        with patch("os.getpgid", side_effect=ProcessLookupError):
            with self.assertRaises(RuntimeError):
                check_usage(1, 5, {2}, "14-awq")

    def test_pilot_uses_worst_and_empty_is_allowed(self):
        screens = pilots()
        screens[OPTIONS[0]]["rounds"][0]["batches"]["route"]["goodput"] = 200
        screens[OPTIONS[0]]["rounds"][1]["batches"]["route"]["goodput"] = 18
        selected = select(screens)
        self.assertEqual(selected["winner"], OPTIONS[1])
        self.assertEqual(
            [p for _, p in schedule("confirm", selected)],
            [BASELINE, OPTIONS[1], OPTIONS[1], BASELINE],
        )
        for key in OPTIONS:
            screens[key]["rounds"][0]["batches"]["route"]["accuracy"] = 0.96
        self.assertIsNone(select(screens)["winner"])
        with self.assertRaises(ValueError):
            schedule("confirm", select(screens))
        screens[OPTIONS[0]]["rounds"][1]["tag"] = "B2"
        with self.assertRaises(ValueError):
            select(screens)

    def test_heldout_has_independent_checks(self):
        def mock_arm():
            return {
                "peak_mib": 20736,
                "batches": {
                    load: summarize(fixture(load, "hold"), "hold", load, 0)
                    for load in N["hold"]
                },
            }

        a, b = mock_arm(), mock_arm()
        a["peak_mib"] = 35 * 1024
        a["batches"]["route"]["goodput"] *= 0.80
        self.assertFalse(compare(a, b)["errors"])
        b["batches"]["route"]["n_right"] -= 3
        self.assertIn("drop", compare(a, b)["errors"])
        b["batches"]["route"]["p95_ms"] = 501
        self.assertIn("latency", compare(a, b)["errors"])
        a["batches"]["route"]["goodput"] = 0
        self.assertIsNone(compare(a, b)["gain"])
        self.assertIn("speed", compare(a, b)["errors"])
        self.assertEqual(loads("B1"), loads("A2")[::-1])

    def test_kv_is_not_four_bit(self):
        from mini_hyperloom.quant.capacity import account

        self.assertEqual({account(k, 4096, 8)["kv"] for k in SCREEN}, {8 * 2**30})
        self.assertEqual(account("72-awq", 4096, 8)["kv"], 10 * 2**30)
        self.assertGreater(account("72-awq", 4096, 8)["subtotal"], 49140 * 2**20)
        self.assertEqual(account("32-g8", 161, 1)["kv"], 176 * 256 * 1024)
        self.assertGreater(account("32-bf16", 4096, 1)["weights"], 49140 * 2**20)
        for bad in (-1, 0, True, 0.1):
            with self.assertRaises(ValueError):
                account("32-awq", bad, 1)

    def test_large_projection_cannot_skip_or_shrink_a_prior_result(self):
        from mini_hyperloom.quant.capacity import estimate_large

        data = pilots()
        for k in SCREEN:
            data[k]["study"] = k
            for r in data[k]["rounds"]:
                r["peak_mib"] = weight_bytes(k) / 2**20 + 2000
        self.assertTrue(estimate_large(data)["eligible"])
        data[BASELINE]["rounds"][1]["peak_mib"] += 2000
        self.assertFalse(estimate_large(data)["eligible"])
        data[BASELINE]["rounds"].pop()
        with self.assertRaises(ValueError):
            estimate_large(data)

    def test_selection_requires_all_limits(self):
        for k, v in (("p95_ms", 500.01), ("accuracy", 0.95), ("goodput", 0.0)):
            p = pilots()
            for option in OPTIONS:
                p[option]["rounds"][1]["batches"]["route"][k] = v
            self.assertIsNone(select(p)["winner"])
        p = pilots()
        p[OPTIONS[0]]["rounds"][1]["peak_mib"] = 24 * 1024
        self.assertEqual(select(p)["winner"], OPTIONS[1])
