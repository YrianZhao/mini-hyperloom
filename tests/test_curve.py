import unittest

from test_goodput import fake

from mini_hyperloom.curve import campaign, protocol
from mini_hyperloom.goodput.design import protocol as task
from mini_hyperloom.scale.models import SIZES


class CurveTests(unittest.TestCase):
    def test_match_original_load(self):
        base = task()
        for size in SIZES:
            spec = protocol(size)
            for key in (
                "warm_hash",
                "timed_hash",
                "temperature",
                "max_tokens",
                "regex",
                "concurrency",
                "slo_us",
            ):
                self.assertEqual(spec[key], base[key])
            self.assertEqual(spec["arms"], {"D": base["arms"]["D"]})
            self.assertEqual(
                spec["model"]["repository"], f"Qwen/Qwen2.5-{size}B-Instruct"
            )
        self.assertEqual(campaign(fake, "1.5", "x")["completed"], 1024)

    def test_missing_dispatch(self):
        def broken(tag):
            r = fake(tag)
            r["dispatch"]["FULL"] = 0
            return r

        with self.assertRaises(ValueError):
            campaign(broken, "1.5", "x")

    def test_silent_mismatch(self):
        with self.assertRaises(ValueError):
            campaign(fake, "7", "x")
        with self.assertRaises(ValueError):
            campaign(fake, "1.5", "different")
