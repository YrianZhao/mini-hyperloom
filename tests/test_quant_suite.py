"""Exercise the unattended LLM benchmark sequence without running binaries or opening a port."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_hyperloom.quant import suite


class QuantSequence(unittest.TestCase):
    def test_selection_and_capacity_are_independent(self):
        for winner, allowed, windows in (
            (None, True, [None, 4096]),
            ("32-g4", False, [4096]),
            ("32-awq", True, [4096, 2048]),
            (None, False, [None]),
        ):
            history = []
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(suite, "prepare_file") as files,
                patch.object(suite, "host", return_value="card"),
                patch.object(suite, "check_smoke"),
                patch.object(suite, "read", return_value={}),
                patch.object(suite, "validate"),
                patch.object(
                    suite, "screening", return_value=({"winner": winner}, "card")
                ),
                patch.object(
                    suite,
                    "headroom",
                    return_value=({"eligible": allowed, "projected_mib": 111}, "card"),
                ),
                patch.object(
                    suite, "window_plan", side_effect=[{"window": s} for s in windows]
                ),
                patch.object(
                    suite,
                    "run",
                    side_effect=lambda root, k, *args, seen=history: seen.append(k),
                ),
                patch.object(
                    suite.long_trial,
                    "run",
                    side_effect=lambda root, k, *args, seen=history: seen.append(
                        "doc-" + k
                    ),
                ),
                patch.object(suite, "verify_quant", return_value=[]) as verify,
                patch("builtins.print"),
                patch.object(suite.os, "umask"),
            ):
                root = Path(tmp) / "out"
                result = suite.execute(root, Path(tmp) / "models", 0)
                self.assertEqual(result, [])
                verify.assert_called_once_with(root, write=True)
                expected = ["0.5-awq", "0.5-g8", "14-fp16", "14-awq", "32-awq"]
                if windows[0]:
                    expected.append("doc-32-awq")
                expected.extend(["32-g4", "32-g8"])
                if winner:
                    expected.append("confirm")
                if allowed:
                    expected.append("72-awq")
                    if windows[1]:
                        expected.append("doc-72-awq")
                self.assertEqual(history, expected)
                self.assertEqual(files.call_count, 7 + int(allowed))

    def test_never_resume_failed_smoke_or_write_into_weights(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(suite.os, "umask"),
            patch.object(suite, "run") as launch,
        ):
            out = Path(tmp) / "out"
            path = out / "preflight" / "0.5-awq"
            out.mkdir(mode=0o700)
            path.mkdir(parents=True)
            (path / "aborted.json").touch()
            with self.assertRaises(ValueError):
                suite.execute(out, out / "models", 0)
            with self.assertRaises(FileExistsError):
                suite.execute(out, Path(tmp) / "models", 0)
            with self.assertRaisesRegex(ValueError, "failed"):
                suite.execute(out, Path(tmp) / "models", 0, resume=True)
            launch.assert_not_called()
