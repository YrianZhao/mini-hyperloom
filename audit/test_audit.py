"""Local tests for the archival layer, including negative controls, no GPU."""

from __future__ import annotations

import csv
import json
import re
import tempfile
import unittest
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from statistics import mean

# review puts the release root on sys.path before loading archived input generators.
from review import HERE, ROOT, check_manifest, check_sources, read, sha

# isort: split
from checks import budget, infer_target, monotone_choice, overlap, overview
from events import bank_info, event, grade_probes, p95
from guide import cards
from integrity import BASE, check_coverage
from outputs import as_csv
from package import ALLOWED
from reconcile import compare_ledger, read_experiments, release_check


def archive_rows(fn):
    with (HERE / "data" / fn).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class NegativeControls(unittest.TestCase):
    def test_dropped_checksum_entry(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "sample").write_bytes(b"original")
            data = f"{sha(b'original')}  sample\n".encode()
            (p / "SUM").write_bytes(data)
            self.assertEqual(len(check_manifest(p, "SUM", sha(data))), 1)
            (p / "SUM").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "unexpected inventory"):
                check_manifest(p, "SUM", sha(data))

    def test_altered_byte(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "sample").write_bytes(b"after")
            (p / "SUM").write_text(sha(b"before") + "  sample\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                check_manifest(p, "SUM")

    def test_incomplete_studies(self):
        with self.assertRaisesRegex(ValueError, "study count"):
            check_coverage(["x"] * 33)

    def test_extra_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "rounds.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "unexplained"):
                check_coverage([str(i) for i in range(33)], p)

    def test_csv_formula(self):
        with self.assertRaisesRegex(ValueError, "formula"):
            as_csv([{"reply": " =1+1"}])

    def test_missing_and_repeated_id(self):
        folder = BASE / "rtx4090-http"
        row = json.loads((folder / "rounds.jsonl").read_text().splitlines()[0])
        c = read(folder / "manifest.json")["contract"]
        b = row["workloads"]["main"]
        for bad in (b["samples"][1:], b["samples"][:-1] + [b["samples"][0]]):
            with self.assertRaisesRegex(ValueError, "duplicated sample"):
                bank_info(2, "main", row, dict(b, samples=bad), c)

    def test_wrong_answer(self):
        folder = BASE / "rtx4090"
        r = json.loads((folder / "rounds.jsonl").read_text().splitlines()[0])
        s = read(folder / "summary.json")["rounds"][0]
        r["answers"][0] = "000"
        with self.assertRaisesRegex(ValueError, "misses"):
            grade_probes(1, r, s, "x", {})

    def test_leaked_port(self):
        row = json.loads(
            (BASE / "rtx4090-http/rounds.jsonl").read_text().splitlines()[0]
        )
        with self.assertRaisesRegex(ValueError, "exit"):
            release_check(dict(row, port_released=False), 2, "x")

    def test_bad_pacing(self):
        case = {"prompt": "synthetic", "target": "623114"}
        for value in (
            [1, 8, 7, 510000, 550000, "623114", 500001, 500002],
            [1, 8, 7, 510000, 550000, "623114"],
        ):
            with self.assertRaises(ValueError):
                event("test", 1, value, case, 500, 1, 2, "x")

    def test_one_microsecond_past_deadline(self):
        a = {"prompt": "case", "target": "100"}
        for end, ok in [(500000, 1), (500001, 0)]:
            e = event("test", 0, [0, 8, 7, 300000, end, "100", 0, 4], a, 500, 1, 2, "x")
            self.assertLess(e["http_ms"], 500)
            self.assertEqual(e["timely_correct"], ok)

    def test_rank_boundary(self):
        self.assertEqual(p95([450] * 92 + [650] * 4), 450)
        self.assertEqual(p95([450] * 91 + [650] * 5), 650)

    def test_non_contiguous_rate(self):
        rows = [{"rate": v, "rate_pass": v != 4} for v in (2, 4, 6, 6, 4, 2)]
        self.assertEqual(monotone_choice(rows), 2)
        rows[0]["rate_pass"] = False
        self.assertIsNone(monotone_choice(rows))

    def test_ambiguous_or_wrong_ground_truth(self):
        self.assertEqual(
            infer_target("Pending ticket 883757. Previously closed ticket 989173."),
            "883757",
        )
        self.assertEqual(
            infer_target(
                "仓库原有 500000 件，先出库 50000 件，然后再次出库 10000 件。"
            ),
            "440000",
        )
        with self.assertRaises(ValueError):
            infer_target("Pending ticket 123456. Pending ticket 987654.")


class LocalEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check_sources()
        cls.data, cls.catalog, cls.cases, cls.sums, cls.aux = read_experiments()
        cls.outcomes, cls.grid = overview(cls.data, cls.sums)
        cards(cls.data, cls.outcomes)

    def test_ledger_drift(self):
        g = self.data["studies"][0]
        with (BASE / "experiments.csv").open() as f:
            r = next(csv.DictReader(f))
        with self.assertRaisesRegex(ValueError, "ledger timed"):
            compare_ledger(g, dict(r, timed="1087"))

    def test_unknown_label_attribution(self):
        counts = Counter(r["device"] for r in self.data["runs"])
        self.assertEqual(counts, {"主机 1": 103, "主机 2": 32, "未标记": 36})
        self.assertEqual(sum(r["curve_n"] for r in self.data["runs"]), 18059)
        self.assertTrue(all(r["post_mib"] == 1 for r in self.data["runs"]))

    def test_distinct_inputs(self):
        u = overlap(self.catalog, self.cases, self.data)
        self.assertEqual(
            (
                u["unique_timed"],
                u["unique_timed_labeled"],
                u["unique_probes"],
                u["unique_warm"],
            ),
            (3824, 3376, 128, 272),
        )
        self.assertEqual(len(self.catalog), 4224)

    def test_probe_vs_timing(self):
        self.assertEqual(len(self.data["probes"]), 11268)
        self.assertEqual(len(self.data["requests"]), 66856)
        self.assertEqual(len(self.data["warm_rows"]), 256)
        self.assertEqual(len(self.aux), 14)
        self.assertEqual(
            sum(x["observations"] for x in self.aux if x["unit"] == "真实投影"), 576
        )
        self.assertEqual(
            sum(x["observations"] for x in self.aux if x["unit"] == "分片"), 43
        )

    def test_calibration_and_decisions(self):
        winners = {
            (s, c)
            for s in [f"E{i:02}" for i in range(4, 11)]
            for c, r in self.outcomes[s].items()
            if r["passed"]
        }
        self.assertEqual(winners, {("E05", "B"), ("E09", "B"), ("E10", "B")})
        self.assertFalse(self.outcomes["E16"]["passed"])
        self.assertTrue(self.outcomes["E17"]["passed"])
        self.assertEqual(
            round(100 * mean(t["on"] for t in self.outcomes["E17"]["pairs"]), 2), 66.43
        )
        self.assertEqual(
            round(100 * mean(t["off"] for t in self.outcomes["E17"]["pairs"]), 2), 0.31
        )

    def test_no_duplicate_join(self):
        rows = [r for r in self.data["runs"] if r["study"] == "E29"]
        self.assertEqual([x["visit"] for x in rows], ["A1", "B1", "B2", "A2"])
        self.assertEqual([x["tag"] for x in rows], ["S1", "S1", "S2", "S2"])
        self.assertEqual(
            [x["saved_mib"] for x in self.outcomes["E29"]["pairs"]], [1576, 1438]
        )

    def test_no_claim_for_unmeasured_72b(self):
        x = budget(self.data)
        self.assertLess(x["tiled_mib"], x["stop_mib"])
        self.assertGreater(x["stock_mib"], x["stop_mib"])
        self.assertAlmostEqual(
            x["windows"]["72-awq"]["projected_mib"][4096] - 43520, 5.125
        )
        rows = [dict(t) for t in self.data["runs"]]
        next(t for t in rows if t["study"] == "E30")["loader"] = "vllm"
        with self.assertRaisesRegex(ValueError, "unreported"):
            budget(dict(self.data, runs=rows))

    def test_deadline_and_queue(self):
        tests = [
            t
            for t in self.grid
            if t["study"] == "E32" and t["visit"] == "test" and t["original"]
        ]
        self.assertEqual(
            [x["timely_margin"] for x in tests if x["offered_rps"] == 2], [0, 4]
        )
        self.assertEqual(
            [
                sum(t["timely_correct"] for t in tests if t["offered_rps"] == v)
                for v in (2, 4)
            ],
            [188, 4],
        )
        high = [
            t
            for t in self.data["batches"]
            if t["run"].startswith("E31") and t["rate"] == 19
        ]
        self.assertEqual(
            [sum(t[k] for t in high) for k in ("http_only_timely", "timely_correct")],
            [128, 24],
        )
        self.assertIsNone(self.outcomes["E31"]["confirmed"])
        self.assertEqual(self.outcomes["E32"]["confirmed"], 2)

    def test_tradeoff(self):
        for sid in ("E20", "E21"):
            for d, win in ((200, "8"), (250, "16")):
                rows = [
                    t
                    for t in self.grid
                    if t["study"] == sid
                    and t["deadline_ms"] == d
                    and t["visit"].startswith("H")
                ]
                scores = {
                    key: mean(x["goodput"] for x in rows if x["load"] == key)
                    for key in ("8", "16")
                }
                self.assertEqual(max(scores, key=scores.get), win)
        self.assertTrue(
            all(t["combined_delta_s"] > 0 for t in self.outcomes["E33"]["pairs"])
        )

    def test_flat_exports(self):
        for table, pk in (
            ("studies", ("study",)),
            ("runs", ("run",)),
            ("batches", ("batch",)),
            ("requests", ("batch", "idx")),
            ("probes", ("run", "field", "split", "idx")),
            ("warm_rows", ("batch", "idx")),
        ):
            rows = archive_rows(table + ".csv")
            self.assertEqual(len(rows), len(self.data[table]))
            self.assertEqual(len({tuple(r[k] for k in pk) for r in rows}), len(rows))
        self.assertEqual(len(archive_rows("sensitivity.csv")), 900)

    def test_all_memory_traces(self):
        mem = archive_rows("memory.csv")
        self.assertEqual(len(mem), 18059)
        self.assertEqual(len({(r["run"], r["point"]) for r in mem}), len(mem))
        self.assertEqual(sum(x["study"] in ("E31", "E32", "E33") for x in mem), 9978)
        for row in self.data["runs"]:
            points = [v for v in mem if v["run"] == row["run"]]
            self.assertEqual(len(points), row["curve_n"])
            if points:
                self.assertEqual(
                    max(float(x["device_mib"]) for x in points), row["peak_mib"]
                )

    def test_trace_line_lookup(self):
        rows = archive_rows("runs.csv")
        for r in rows:
            line = (ROOT / r["raw"]).read_bytes().splitlines()[int(r["line"]) - 1]
            self.assertEqual(sha(line), r["line_sha256"])
            raw = json.loads(line)
            self.assertEqual(raw.get("visit", raw["tag"]), r["visit"])

    def test_offline_payload(self):
        text = (HERE / "data/reader.js").read_text()
        self.assertTrue(text.startswith("window.MH=") and text.endswith(";\n"))
        data = json.loads(text[len("window.MH=") : -2])
        self.assertEqual(len(data["prompts"]), 4224)
        self.assertEqual(sum(map(len, data["memory"].values())), 18059)
        for table in ("requests", "probes", "warm_rows"):
            self.assertEqual(
                sum(map(len, data[table]["by"].values())), len(self.data[table])
            )
        self.assertNotIn("fetch(", (HERE / "reader.js").read_text())
        self.assertTrue(
            all((ROOT / x["raw"]).is_file() for x in data["aux"] + data["studies"])
        )

    def test_offline_links_and_inventory(self):
        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.paths = []

            def handle_starttag(self, tag, attrs):
                for k, v in attrs:
                    if k in ("src", "href") and not v.startswith(("data:", "#")):
                        self.paths.append(v)

        html = Links()
        html.feed((HERE / "index.html").read_text())
        for filename in ("README.md", "catalogue.md", "fields.md"):
            html.paths += re.findall(
                r"\]\(([^)#]+)(?:#[^)]*)?\)", (HERE / filename).read_text()
            )
        for path in html.paths:
            file = (HERE / path).resolve()
            self.assertTrue(file.is_relative_to(ROOT) and file.is_file(), path)
        self.assertEqual(sorted(check_manifest(HERE, "SHA256SUMS")), ALLOWED)
        self.assertTrue(all((ROOT / g["doc"]).is_file() for g in self.data["studies"]))


if __name__ == "__main__":
    unittest.main()
