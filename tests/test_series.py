import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from mini_hyperloom.scale.series import execute, ordered


class SeriesTest(unittest.TestCase):
    def test_validation_before_side_effects(self):
        for sizes in ([], ["3", "1.5"], ["7", "7"], ["0.6"]):
            with self.assertRaises(ValueError):
                ordered(sizes)
        self.assertEqual(ordered(["1.5", "7"]), ("1.5", "7"))

    def test_resume_only_verified_prefix(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mini_hyperloom.scale.series.run") as train,
        ):
            root = Path(tmp) / "trials"
            weights = Path(tmp) / "weights"
            src = (
                Path(__file__).resolve().parents[1]
                / "artifacts"
                / "rtx4090-scale"
                / "0.5"
            )
            shutil.copytree(src, root / "0.5")
            with self.assertRaises(FileExistsError):
                execute(("0.5",), root, weights, 0)
            self.assertEqual(
                execute(("0.5",), root, weights, 0, resume=True)["0.5"]["completed"],
                3456,
            )
            (root / "1.5").mkdir()
            with self.assertRaises(ValueError):
                execute(("0.5", "1.5"), root, weights, 0, resume=True)
            (root / "0.5" / "rounds.jsonl").write_text("")
            with self.assertRaises(ValueError):
                execute(("0.5",), root, weights, 0, resume=True)
            train.assert_not_called()

    def test_failed_download_never_leases_the_device(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("mini_hyperloom.scale.series.run") as run,
            patch("mini_hyperloom.scale.series.fetch", side_effect=OSError) as fetch,
        ):
            folder = Path(tmp)
            with self.assertRaises(OSError):
                execute(("3", "7"), folder / "runs", folder / "models", 0, source="hf")
            run.assert_not_called()
            self.assertEqual(
                fetch.call_args_list, [call("3", folder / "models" / "3", "hf")]
            )

    def test_incomplete_run_blocks_the_next_size(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "mini_hyperloom.scale.series.run", side_effect=RuntimeError("busy")
            ) as run,
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "busy"):
                execute(("0.5", "7"), root / "trials", root / "models", 0)
            self.assertEqual(run.call_count, 1)
