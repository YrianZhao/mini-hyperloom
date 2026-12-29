"""CPU-only trace reconstruction, mutation and offline report tests."""

import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from test_graphs import trial
from test_http_judge import fake

from mini_hyperloom.graphs import design as graphs
from mini_hyperloom.graphs import report as graph_report
from mini_hyperloom.graphs import run as graph_run
from mini_hyperloom.serving import judge, protocol, report, runner
from mini_hyperloom.spec import digest


class Controls(HTMLParser):
    def __init__(self):
        super().__init__()
        self.panels = []
        self.targets = []
        self.remote = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "article":
            self.panels.append(attrs["id"])
        if tag == "button":
            self.targets.append(attrs["aria-controls"])
        if "src" in attrs or attrs.get("href", "").startswith("http"):
            self.remote.append(tag)


class OfflineTraces(unittest.TestCase):
    def write(self, graphs_on=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        contract = graphs.protocol() if graphs_on else protocol.contract()
        surface = digest(contract)
        device = {
            "name": "test",
            "total_mib": 49140,
            "driver": "test",
            "util_pct": 0,
            "used_mib": 1,
        }
        runner.dump(
            folder / "manifest.json",
            {
                "start": "2026-01-01",
                "mode": "validate" if graphs_on else "tune",
                "contract": contract,
                "versions": contract["versions"],
                "preflight": [device] * 3,
            },
        )
        records = []

        def record(tag, label, mode):
            obj = (trial if graphs_on else fake)(tag, label, mode)
            obj["surface"] = surface
            records.append(json.dumps(obj))
            return obj

        summary = (graphs.compare_modes if graphs_on else judge.campaign)(
            record, surface
        )
        runner.dump(folder / "summary.json", summary)
        (folder / "rounds.jsonl").write_text("\n".join(records) + "\n")
        return folder

    def test_roundtrip_and_self_contained_reports(self):
        for graph in (False, True):
            out = self.write(graph)
            mod = graph_report if graph else report
            result = (graph_run if graph else runner).replay(out)
            mod.render(out, result)
            doc = (out / "report.html").read_text()
            parser = Controls()
            parser.feed(doc)
            self.assertFalse(parser.remote)
            self.assertEqual(parser.targets, parser.panels)
            self.assertEqual(len(set(parser.panels)), 4)
            self.assertIn("首个内容", doc)
            csv = (out / "measurements.csv").read_text().splitlines()
            self.assertEqual(
                len(csv) - 1, sum(len(r["loads"]) for r in result["rounds"])
            )
            if graph:
                self.assertIn("原失败题集", doc)
                self.assertTrue((out / "answers.csv").is_file())

    def test_injection_is_in_memory_only(self):
        out = self.write()
        original = (out / "rounds.jsonl").read_bytes()
        for failure in ("drop", "quality"):
            result = runner.replay(out, failure)
            self.assertEqual(result["recommendation"], "default")
            self.assertTrue(result["vetoes"])
        with self.assertRaises(ValueError):
            runner.replay(out, "drift")
        self.assertEqual((out / "rounds.jsonl").read_bytes(), original)
        self.assertEqual(runner.replay(out)["recommendation"], "16x512")

    def test_mutations_rejected(self):
        out = self.write()
        log = out / "rounds.jsonl"
        lines = log.read_text().splitlines()
        row = json.loads(lines[1])
        row["answers"]["dev"][0] += " "  # same grade, different evidence
        for altered in (
            lines[:-1],
            lines + [lines[-1]],
            lines[::-1],
            [lines[0], json.dumps(row), *lines[2:]],
        ):
            log.write_text("\n".join(altered))
            with self.assertRaises(ValueError):
                runner.replay(out)

    def test_measurement_code_fingerprint_and_final_summary(self):
        out = self.write(True)
        path = out / "manifest.json"
        original = runner.read(path)
        bad = runner.read(path)
        bad["contract"]["source"]["server"] = "drift"
        runner.dump(path, bad)
        with self.assertRaises(ValueError):
            graph_run.replay(out)
        runner.dump(path, original)
        runner.dump(out / "summary.json", {})
        with self.assertRaises(ValueError):
            graph_run.replay(out)
