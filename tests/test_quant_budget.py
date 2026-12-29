"""Tests for long-window settings before requesting a GPU."""

import unittest

from mini_hyperloom.quant.design import CONTEXT, arguments, cache_for
from mini_hyperloom.quant.models import kv_bytes


class ContextBudget(unittest.TestCase):
    def test_fixed_512_mib_for_short(self):
        for key in ("14-awq", "32-g4", "32-g8", "32-awq", "72-awq"):
            self.assertEqual(cache_for(key), 512 * 2**20)
            self.assertEqual(arguments(key), arguments(key, CONTEXT))

    def test_serial_one_window_plus_slack(self):
        for key in ("32-awq", "72-awq"):
            for length in (1024, 2048, 4096):
                cache = cache_for(key, length)
                self.assertGreaterEqual(cache, kv_bytes(key) * length + 64 * 2**20)
                self.assertLessEqual(cache, 1344 * 2**20)
                flags = arguments(key, length)
                for arg, n in {
                    "--kv-cache-memory-bytes": cache,
                    "--max-model-len": length,
                    "--max-num-seqs": 8,
                    "--max-num-batched-tokens": 1024,
                }.items():
                    self.assertEqual(flags.count(arg), 1)
                    self.assertEqual(int(flags[flags.index(arg) + 1]), n)
        self.assertEqual(cache_for("72-awq", 4096) // 2**20, 1344)
        self.assertEqual(cache_for("32-awq", 4096) // 2**20, 1088)

    def test_avoid_oversized_or_wrong_format(self):
        for key, n in (
            ("32-g4", 1024),
            ("14-awq", 4096),
            ("72-awq", 8192),
            ("32-awq", 4096.0),
        ):
            with self.assertRaises(ValueError):
                arguments(key, n)
