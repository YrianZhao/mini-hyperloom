"""Check the portable, offline portfolio and both simulated incident views."""

import csv
import json
import re
import tempfile
import unittest
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

from mini_hyperloom import verify
from mini_hyperloom.showcase import page
from mini_hyperloom.spec import file_hash
from mini_hyperloom.verify import ROOT


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()
        self.controls = []
        self.duplicates = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])
        if "id" in attrs:
            key = attrs["id"]
            if key in self.ids:
                self.duplicates.append(key)
            self.ids.add(key)
        if "aria-controls" in attrs:
            self.controls.append(attrs["aria-controls"])


@lru_cache(None)
def audit_routes():
    # The reader builds these destinations from data rather than static element IDs.
    allowed = set()
    for table, column in (("studies", "study"), ("batches", "batch")):
        path = ROOT / "audit/data" / (table + ".csv")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            allowed.update(row[column] for row in csv.DictReader(stream))
    return allowed


class PortfolioTests(unittest.TestCase):
    def test_readme_figure_matches_paired_records(self):
        from tools.plot_prefix import TARGET, figure

        self.assertEqual(TARGET.read_text(encoding="utf-8"), figure())

    def test_only_local_content_and_valid_anchors(self):
        for src in [
            ROOT / "index.html",
            ROOT / "audit/index.html",
            *(ROOT / "artifacts").rglob("report.html"),
        ]:
            parser = Links()
            parser.feed(src.read_text())
            self.assertFalse(parser.duplicates)
            self.assertTrue(set(parser.controls) <= parser.ids)
            self.assertEqual(len(set(parser.controls)), len(parser.controls))
            for link in parser.links:
                if link == "data:,":
                    continue
                self.assertFalse(link.startswith(("/", "http", "file:", "javascript:")))
                self.check_link(src, link)

    def check_link(self, source, link):
        local, _, anchor = link.partition("#")
        dest = (source.parent / local).resolve() if local else source
        self.assertIn(ROOT, dest.parents, link)
        self.assertTrue(dest.exists(), link)
        if anchor and dest.suffix == ".html":
            parser = Links()
            parser.feed(dest.read_text())
            if dest == ROOT / "audit/index.html" and anchor.startswith("E"):
                self.assertIn(anchor, audit_routes(), link)
            else:
                self.assertIn(anchor, parser.ids)
        if anchor and dest == ROOT / "audit/catalogue.md":
            self.assertIn(f'<a id="{anchor}">', dest.read_text())

    def test_rejects_broken_reader_deep_links(self):
        for bad in ("E00", "E34", "E32-R02-test1-999", "E17-typo"):
            with self.assertRaises(AssertionError):
                self.check_link(ROOT / "README.md", "audit/index.html#" + bad)

    def test_readme_and_document_links(self):
        for src in ROOT.rglob("*.md"):
            if (
                src.relative_to(ROOT).parts[0] not in {"audit", "examples", "docs"}
                and src.parent != ROOT
            ):
                continue
            for link in re.findall(r"\]\(([^)\n]+)\)", src.read_text()):
                if not link.startswith("https://"):
                    self.check_link(src, link)

    def test_simulations_are_labelled_and_preserve_evidence(self):
        folders = [
            ROOT / "artifacts" / d
            for d in ("rtx4090", "rtx4090-http", "rtx4090-graphs")
        ]
        before = [file_hash(f / "rounds.jsonl") for f in folders]
        engine = verify.engine_replay(folders[0])
        doc = page(
            engine, *[json.loads((p / "summary.json").read_text()) for p in folders[1:]]
        )
        self.assertEqual(doc, (ROOT / "index.html").read_text())
        self.assertIn('id="case-actual"', doc)
        self.assertEqual(doc.count("模拟故障"), 2)
        self.assertIn("63 / 64", doc)
        self.assertIn("0 / 20", doc)
        self.assertIn("holdout:final-b2:dropped_or_short", doc)
        self.assertIn("tune:final-b2:new_wrong_answer", doc)
        self.assertEqual(before, [file_hash(f / "rounds.jsonl") for f in folders])

    def test_missing_changed_and_duplicate_files_detected(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(verify, "ROOT", Path(temp).resolve()),
        ):
            target = verify.ROOT / "sample.txt"
            sums = verify.ROOT / "SHA256SUMS"
            target.write_text("data")
            line = file_hash(target) + "  sample.txt\n"
            sums.write_text(line)
            self.assertEqual(verify.check_hashes(), 1)
            for text in ("", line + line, line.replace("sample", "missing")):
                sums.write_text(text)
                with self.assertRaises(ValueError):
                    verify.check_hashes()
            sums.write_text(line)
            target.write_text("changed")
            with self.assertRaises(ValueError):
                verify.check_hashes()
