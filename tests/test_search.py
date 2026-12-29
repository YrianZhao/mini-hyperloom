import copy
import unittest

from mini_hyperloom.search import campaign, summarize
from mini_hyperloom.spec import LOADS, ROOT, answers, prompt_hash


def fake(tag, config, final, *, tps=1000, p95=100, score=20):
    data = {}
    for name, work in LOADS.items():
        if not final and name != "tune":
            continue
        n = work.requests
        data[name] = {
            "prompt_hash": prompt_hash(name),
            "elapsed_s": n * work.output_len / tps,
            "samples": [[i, work.output_len, p95, p95 + 60] for i in range(n)],
        }
    return {
        "tag": tag,
        "config": config,
        "surface": "a" * 64,
        "workloads": data,
        "answers": answers()[:score] + ["?"] * (20 - score),
    }


class SearchTests(unittest.TestCase):
    def simulate(self, change=None):
        trace = []

        def run(tag, config, final):
            trace.append((tag, config, final))
            tps = {
                ROOT: 1000,
                "8x512": 1200,
                "2x512": 800,
                "16x512": 1400,
                "16x2048": 1399,
            }[config]
            raw = fake(tag, config, final, tps=tps)
            if change:
                change(raw)
            return raw

        return campaign(run), trace

    def test_independent_confirm_then_abba(self):
        report, trace = self.simulate()
        self.assertEqual(report["recommendation"], "16x512")
        self.assertEqual(
            [c for _, c, f in trace if f], [ROOT, "16x512", "16x512", ROOT]
        )
        self.assertFalse(any(f for _, _, f in trace[:-4]))

    def test_slow_retest_steers_next_search(self):
        def regress(r):
            if r["tag"] == "try1-confirm":
                r["workloads"]["tune"]["elapsed_s"] *= 1.25

        report, trace = self.simulate(regress)
        self.assertIn(("try2", "2x512", False), trace)
        self.assertIn("gain_not_confirmed", report["trials"][0]["reasons"])

    def test_no_real_gain_no_recommendation(self):
        def flat(r):
            r["workloads"]["tune"]["elapsed_s"] = 2.048

        report, trace = self.simulate(flat)
        self.assertEqual(report["recommendation"], ROOT)
        self.assertFalse(any(f for _, _, f in trace))

    def test_veto_on_single_bad_round(self):
        for field in ("latency", "quality", "missing", "short"):

            def corrupt(r, field=field):
                if r["tag"] != "try1-confirm":
                    return
                rows = r["workloads"]["tune"]["samples"]
                if field == "latency":
                    for row in rows:
                        row[2:] = [121, 170]
                if field == "quality":
                    r["answers"][0] = "?"
                if field == "missing":
                    rows.pop()
                if field == "short":
                    rows[0][1] -= 1

            with self.subTest(field=field):
                report, _ = self.simulate(corrupt)
                self.assertFalse(report["trials"][0]["eligible"])

    def test_holdout_cannot_trigger_reselection(self):
        def corrupt(r):
            if "holdout" in r["workloads"] and r["config"] != ROOT:
                r["workloads"]["holdout"]["elapsed_s"] *= 2

        report, _ = self.simulate(corrupt)
        self.assertEqual(report["locked"], "16x512")
        self.assertEqual(report["recommendation"], ROOT)
        self.assertIn("holdout", str(report["vetoes"]))

    def test_changed_engine_or_workload_aborts(self):
        for field in ("surface", "config", "prompt_hash"):

            def corrupt(r, field=field):
                if r["tag"] == "try1":
                    if field == "prompt_hash":
                        r["workloads"]["tune"][field] = "x"
                    else:
                        r[field] = "x"

            with self.subTest(field=field), self.assertRaises(ValueError):
                self.simulate(corrupt)

    def test_bad_metrics_fail_closed(self):
        raw = fake("base", ROOT, False)["workloads"]["tune"]
        for value in (float("nan"), float("inf"), 0, -1, None, True):
            case = copy.deepcopy(raw)
            case["samples"][0][2] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize("tune", case)
        raw["samples"][1][0] = 0
        with self.assertRaises(ValueError):
            summarize("tune", raw)

    def test_rank_only_clearly_better_candidates(self):
        def extra(r):
            if r["config"] == "16x2048":
                r["workloads"]["tune"]["elapsed_s"] = 2048 / 1405

        report, _ = self.simulate(extra)
        self.assertTrue(report["trials"][2]["eligible"])
        self.assertEqual(report["locked"], "16x512")

    def test_new_wrong_answer_veto_even_when_gate_passes(self):
        def miss(r):
            if r["tag"] == "try1":
                r["answers"][2] = "wrong"

        report, _ = self.simulate(miss)
        self.assertIn("try1:new_wrong_answer", report["trials"][0]["reasons"])

    def test_final_latency_and_quality_both_checked(self):
        for mode in ("new_wrong_answer", "ttft_p95", "tpot_p95", "dropped_or_short"):

            def bad(r, mode=mode):
                if r["tag"] != "final-b2":
                    return
                samples = r["workloads"]["holdout"]["samples"]
                if mode == "new_wrong_answer":
                    r["answers"][1] = "?"
                if mode == "ttft_p95":
                    for row in samples:
                        row[2:] = [116, 200]
                if mode == "tpot_p95":
                    for row in samples:
                        row[3] = 800
                if mode == "dropped_or_short":
                    samples.pop()

            report, _ = self.simulate(bad)
            self.assertEqual(report["recommendation"], ROOT)
            self.assertIn("holdout:final-b2:" + mode, report["vetoes"])

    def test_invalid_root_stops_before_search(self):
        def lose(r):
            r["workloads"]["tune"]["samples"].pop()

        with self.assertRaisesRegex(ValueError, "baseline"):
            self.simulate(lose)

    def test_unapproved_configuration(self):
        from mini_hyperloom.spec import knobs

        with self.assertRaises(ValueError):
            knobs("16x2048 --dtype float16")
