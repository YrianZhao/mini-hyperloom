"""Verify that a portable copy can reproduce the full published study with no devices."""

import csv
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mini_hyperloom.arrivals import runner as traffic
from mini_hyperloom.arrivals import warmup
from mini_hyperloom.quant import suite
from mini_hyperloom.quant.report import assets_for
from mini_hyperloom.repack import proof, runner

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts" / "rtx4090-quant"


class Delivery(unittest.TestCase):
    def test_private_resume_never_downloads_or_leases(self):
        before = os.umask(0o077)
        self.addCleanup(os.umask, before)
        with tempfile.TemporaryDirectory() as d, ExitStack() as ctx:
            parent = Path(d)
            copy = parent / "results"
            shutil.copytree(BASE, copy)
            copy.chmod(0o700)
            for module, func in (
                (suite, "run"),
                (suite, "prepare_file"),
                (suite.long_trial, "run"),
                (proof, "run"),
                (runner, "run"),
                (traffic, "run"),
                (warmup, "run"),
            ):
                ctx.enter_context(
                    patch.object(
                        module,
                        func,
                        side_effect=AssertionError("unexpected external work"),
                    )
                )
            files = [copy / f.name for f in BASE.iterdir() if f.is_file()]
            for f in files:
                f.unlink()
            with redirect_stdout(io.StringIO()):
                result = suite.execute(
                    copy,
                    parent / "no-weights",
                    0,
                    resume=True,
                    tiled=True,
                    arrivals=True,
                )
            self.assertEqual(len(result), len(list(BASE.glob("*/summary.json"))))
            self.assertTrue(
                all(f.read_bytes() == (BASE / f.name).read_bytes() for f in files)
            )

    def test_timeline_and_dataset(self):
        _, files, v = assets_for()
        rows = list(csv.DictReader(io.StringIO(files["timeline.csv"])))
        summaries = list(csv.DictReader(io.StringIO(files["loading.csv"])))
        for r in summaries:
            chosen = [
                t for t in rows if (t["study"], t["visit"]) == (r["study"], r["visit"])
            ]
            for phase, col in (
                ("load", "load_peak_gib"),
                ("serve", "serving_peak_gib"),
                (None, "peak_gib"),
            ):
                peak = max(
                    float(t["device_mib"])
                    for t in chosen
                    if not phase or t["phase"] == phase
                )
                self.assertAlmostEqual(peak / 1024, float(r[col]))
        html = files["report.html"]
        embedded = json.loads(
            html.split('<script id="data" type="application/json">')[1].split(
                "</script>"
            )[0]
        )
        self.assertEqual(embedded["totals"]["timed"], v["totals"]["timed"])
        self.assertEqual(embedded["packing"]["example"]["output"][3], 0x852FC963)
        self.assertNotIn("@@", html)

    def test_report_and_raw_claims(self):
        loader = (ROOT / "docs/awq-loader.md").read_text()
        public = (ROOT / "README.md").read_text()
        with (BASE / "layout_checks.csv").open(newline="") as f:
            modules = list(csv.DictReader(f))
        self.assertTrue(
            all(k["qweight_equal"] == k["qzeros_equal"] == "True" for k in modules)
        )
        self.assertEqual(len(modules), 576)
        self.assertIn(str(len(modules)), public)
        trace = json.loads((BASE / "repack-32/summary.json").read_text())
        reduction = trace["mean_reduction"]
        saved = sum(r["saved_mib"] for r in trace["pairs"]) / 2048
        self.assertIn(f"{reduction:.2%}", loader)
        self.assertIn(f"{saved:.2f} GiB", loader)
        self.assertIn("66.43%", public)
        self.assertIn("0.31%", public)
