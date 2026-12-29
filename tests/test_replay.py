import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from test_search import fake

from mini_hyperloom.__main__ import dump, replay
from mini_hyperloom.search import campaign
from mini_hyperloom.spec import ROOT, WEIGHTS_SHA256, contract, digest


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        exp = contract({"model.safetensors": WEIGHTS_SHA256})
        dump(
            self.path / "manifest.json",
            {"contract": exp, "start": "test", "preflight": [{"name": "test"}]},
        )
        self.trace = self.path / "rounds.jsonl"

        def run(tag, config, final):
            row = fake(tag, config, final, tps=1000 if config == ROOT else 1500)
            row.update(surface=digest(exp), peak_mib=1024)
            with self.trace.open("a") as f:
                print(json.dumps(row), file=f)
            return row

        dump(self.path / "summary.json", campaign(run))

    def test_simulation_does_not_change_evidence(self):
        saved = self.trace.read_bytes()
        with redirect_stdout(io.StringIO()):
            self.assertNotEqual(replay(self.path, html=True)["recommendation"], ROOT)
            for fault in ("drop", "quality"):
                changed = replay(self.path, fault)
                self.assertEqual(changed["recommendation"], ROOT)
                self.assertIn("final-b2", str(changed["vetoes"]))
        self.assertEqual(self.trace.read_bytes(), saved)
        self.assertIn("留出负载", (self.path / "report.html").read_text())

    def test_wrong_summary(self):
        dump(self.path / "summary.json", {})
        with self.assertRaisesRegex(ValueError, "summary"):
            replay(self.path)

    def test_duplicate_or_missing_round(self):
        original = self.trace.read_text()
        self.trace.write_text(original + original)
        with self.assertRaisesRegex(ValueError, "extra"):
            replay(self.path)
        self.trace.write_text(original.splitlines()[0])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            replay(self.path)
