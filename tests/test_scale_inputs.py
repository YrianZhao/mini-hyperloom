"""No external requests. Check fail-closed pinned files and retry behavior."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_hyperloom.scale.models import (
    CATALOG,
    SIZES,
    fetch,
    identity,
    transfer,
    verify_weights,
)
from mini_hyperloom.spec import file_hash


class Response(io.BytesIO):
    def __init__(self, data, status=200, content_range=""):
        super().__init__(data)
        self.status = status
        self.headers = {
            "Content-Length": str(len(data)),
            "Content-Range": content_range,
        }


class InputTests(unittest.TestCase):
    def test_shards_and_hash_format(self):
        for size, count in zip(SIZES, [1, 1, 2, 4, 8]):
            m = CATALOG[size]
            self.assertRegex(m["revision"], r"^[a-f0-9]{40}$")
            self.assertEqual(
                len([n for n in m["files"] if n.endswith(".safetensors")]), count
            )
            self.assertEqual("model.safetensors.index.json" in m["files"], count > 1)
            for name, record in m["files"].items():
                self.assertRegex(record["sha256"], r"^[a-f0-9]{64}$")
                self.assertGreater(record["bytes"], 0)
                self.assertEqual(Path(name).name, name)
            self.assertEqual(
                m["files"]["tokenizer.json"]["sha256"],
                CATALOG["0.5"]["files"]["tokenizer.json"]["sha256"],
            )

    def test_resume_only_matching_range(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mini_hyperloom.scale.models.urlopen") as url,
        ):
            p = Path(tmp) / "partial"
            p.write_bytes(b"abc")
            url.return_value = Response(b"def", 206, "bytes 3-5/6")
            transfer("https://example.invalid/", p, 6)
            self.assertEqual(url.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(p.read_bytes(), b"abcdef")
            p.write_bytes(b"abc")
            url.return_value = Response(b"xyz", 206, "bytes 2-4/6")
            with self.assertRaises(ValueError):
                transfer("https://example.invalid/", p, 6)
            self.assertEqual(p.read_bytes(), b"abc")
            url.return_value = Response(b"123456")
            transfer("https://example.invalid/", p, 6)
            self.assertEqual(p.read_bytes(), b"123456")
            with self.assertRaises(ValueError):
                transfer("https://example.invalid/", p, 2)

    def test_incomplete_or_oversized_response(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mini_hyperloom.scale.models.urlopen") as url,
        ):
            p = Path(tmp) / "partial"
            url.return_value = Response(b"a")
            with self.assertRaises(OSError):
                transfer("https://example.invalid/", p, 2)
            url.return_value = Response(b"abc")
            with self.assertRaises(ValueError):
                transfer("https://example.invalid/", p, 2)
            self.assertEqual(p.read_bytes(), b"a")

    def test_identity_and_verified_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(
                json.dumps(
                    {"architectures": ["Qwen2ForCausalLM"], "torch_dtype": "bfloat16"}
                )
            )
            (path / "model.safetensors").write_bytes(b"small")
            files = {
                p.name: {"sha256": file_hash(p), "bytes": p.stat().st_size}
                for p in path.iterdir()
            }
            with patch.dict(CATALOG, {"unit": {"files": files}}):
                before = verify_weights("unit", path)
                (path / "model.safetensors").write_bytes(b"SMALL")
                self.assertNotEqual(before, identity(path))
                with self.assertRaises(ValueError):
                    verify_weights("unit", path)
                (path / "link").symlink_to(path / "config.json")
                with self.assertRaises(ValueError):
                    identity(path)

    def test_no_download_through_a_symbolic_link(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mini_hyperloom.scale.models.urlopen") as url,
        ):
            dest = Path(tmp)
            (dest / "other").write_bytes(b"keep")
            (dest / "config.json.part").symlink_to(dest / "other")
            with self.assertRaises(ValueError):
                fetch("1.5", dest, "hf")
            self.assertEqual((dest / "other").read_bytes(), b"keep")
            url.assert_not_called()
