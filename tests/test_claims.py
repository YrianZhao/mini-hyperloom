"""Independent arithmetic for the figures quoted in the portfolio, using the shipped raw rows.

These tests intentionally do not import the controller or report generator.
The constants are assertions about this campaign, never gates for a new run.
"""

import json
import math
import unittest
from pathlib import Path
from statistics import mean

ART = Path(__file__).resolve().parents[1] / "artifacts"


def raw(name):
    return [
        json.loads(line)
        for line in (ART / name / "rounds.jsonl").read_text().splitlines()
    ]


def speed(row, workload="main"):
    load = row["workloads"][workload]
    return sum(s[2] for s in load["samples"]) * 1e6 / load["elapsed_us"]


def paired(rows, name="main"):
    rounds = {r["tag"]: speed(r, name) for r in rows if r.get("mode") == "final"}
    return [rounds["B" + n] / rounds["A" + n] for n in ("1", "2")]


def p95(items):
    return sorted(items)[math.ceil(len(items) * 0.95) - 1]


class PublishedMeasurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = raw("rtx4090")
        cls.scheduler = raw("rtx4090-http")
        cls.graphs = raw("rtx4090-graphs")

    def test_complete_runs_and_cost(self):
        all_rows = self.engine + self.scheduler + self.graphs
        counts = []
        for r in all_rows:
            http = "mode" in r
            for w in r["workloads"].values():
                expected = 128 if http else 64
                self.assertEqual(
                    sorted(s[0] for s in w["samples"]), list(range(expected))
                )
                counts.extend(s[2 if http else 1] for s in w["samples"])
        self.assertEqual((len(all_rows), len(counts), set(counts)), (36, 7104, {32}))
        self.assertEqual(round(max(r["peak_mib"] for r in all_rows) / 1024, 2), 3.06)
        self.assertEqual({r["post_mib"] for r in all_rows}, {1})
        self.assertEqual(
            {r["port_released"] for r in self.scheduler + self.graphs}, {True}
        )
        self.assertEqual(round(sum(r["wall_s"] for r in all_rows), 3), 1535.949)

    def test_scheduler_abba_and_candidate_budget(self):
        candidates = [r for r in self.scheduler if r["mode"] in ("search", "confirm")]
        self.assertEqual(
            (len({r["config"] for r in candidates}), len(candidates)), (4, 5)
        )
        self.assertEqual(round(100 * (mean(paired(self.scheduler)) - 1), 2), 7.83)
        self.assertEqual(
            [round(100 * (x - 1), 2) for x in paired(self.scheduler, "mixed")],
            [5.09, -5.32],
        )

    def test_queue_latency_and_throughput(self):
        def metrics(config):
            group = [
                r
                for r in self.scheduler
                if r["mode"] in ("search", "diagnostic") and r["config"] == config
            ]
            self.assertEqual(len(group), 2)
            queue, first, later = [], [], []
            for row in group:
                work = row["workloads"]["main"]
                start, end = work["queue_before"], work["queue_after"]
                self.assertEqual(end[0] - start[0], 128)
                queue.append(1000 * (end[1] - start[1]) / (end[0] - start[0]))
                first.append(p95([(s[4] - s[3]) / 1000 for s in work["samples"]]))
                later.append(
                    p95([(s[5] - s[4]) / (s[2] - 1) / 1000 for s in work["samples"]])
                )
            return [
                round(mean(v), 2)
                for v in (queue, first, later, list(map(speed, group)))
            ]

        self.assertEqual(metrics("4x512"), [1570.19, 1796.71, 18.09, 227.65])
        self.assertEqual(metrics("16x512"), [2.62, 98.07, 18.38, 865.14])

    def test_graph_speed_and_execution_mode(self):
        self.assertEqual(round(mean(paired(self.graphs)), 2), 4.79)
        for arm, expected, steps in (("A", 879.64, 0), ("B", 4206.64, 248)):
            rows = [r for r in self.graphs if r["tag"].startswith(arm)]
            self.assertEqual(len(rows), 2)
            self.assertEqual(round(mean(map(speed, rows)), 2), expected)
            for r in rows:
                cfg = r["effective"]
                self.assertEqual(
                    (
                        cfg["compilation"],
                        cfg["max_num_seqs"],
                        cfg["max_num_batched_tokens"],
                    ),
                    (0, 256, 2048),
                )
                self.assertEqual(r["workloads"]["main"]["dispatch"]["FULL"], steps)

    def test_item_level_claims_from_text(self):
        folder = ART / "rtx4090-graphs"
        contract = json.loads((folder / "manifest.json").read_text())["contract"]
        answers = [c["target"] for c in contract["output_contract"]["fresh"]]
        final = {r["tag"]: r for r in self.graphs if r["mode"] == "final"}

        def hits(tag, method):
            return {
                i
                for i, text in enumerate(final[tag][method]["fresh"])
                if text.strip() == answers[i]
            }

        a, b = [hits(tag, "answers") for tag in ("A1", "B1")]
        self.assertEqual((len(a), len(b)), (19, 19))
        self.assertEqual((a - b, b - a), ({1, 20, 26}, {4, 7, 8}))
        self.assertEqual(
            [
                sum(len(hits(tag, method)) for tag in final)
                for method in ("plain", "answers")
            ],
            [74, 75],
        )
        self.assertEqual(
            (answers[1], final["B1"]["answers"]["fresh"][1]), ("57250", "88790572")
        )

    def test_strict_recovery_is_limited_to_the_old_questions(self):
        file = ART / "rtx4090-graphs" / "manifest.json"
        cases = json.loads(file.read_text())["contract"]["quality"]["test"]

        def matches(item, reply):
            if item["kind"] == "ticket":
                return reply.strip() == item["target"]
            try:
                return json.loads(reply, object_pairs_hook=list) == [
                    ("id", item["target"])
                ]
            except ValueError:
                return False

        final = [r for r in self.graphs if r["mode"] == "final"]
        for method, expected in (("plain", 12), ("answers", 32)):
            scores = [
                sum(matches(item, text) for item, text in zip(cases, r[method]["test"]))
                for r in final
            ]
            self.assertEqual(scores, [expected] * 4)

    def test_decode_p95_timing_is_per_trial(self):
        for arm, expected in (("A", 17.18), ("B", 2.22)):
            per_trial = []
            for r in self.graphs:
                if not r["tag"].startswith(arm):
                    continue
                samples = r["workloads"]["main"]["samples"]
                per_trial.append(
                    p95([(s[5] - s[4]) / (s[2] - 1) / 1000 for s in samples])
                )
            self.assertEqual(round(mean(per_trial), 2), expected)
