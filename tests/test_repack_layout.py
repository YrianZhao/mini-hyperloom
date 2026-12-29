"""CPU checks, including signed and mixed patterns without a GPU or external packages."""

import random
import unittest

from mini_hyperloom.quant.models import PROFILES
from mini_hyperloom.repack.layout import (
    SUPPORTED,
    awq_word,
    matrix_count,
    packed_bytes,
    read_word,
    shapes,
    tile_reference,
    word,
)
from mini_hyperloom.repack.proof import TINY, evaluate


class PackLayout(unittest.TestCase):
    def test_element_order_and_sign_bit(self):
        rng = random.Random(1011)
        for _ in range(100):
            a = [[rng.randrange(16) for j in range(8)] for i in range(8)]
            a[-1][-1] = 15

            def signed(x):
                return x if x < 2**31 else x - 2**32

            packed = [signed(awq_word(r)) for r in a]
            self.assertEqual([read_word(x) for x in packed], a)
            expected = [word(list(r)) for r in zip(*a)]
            self.assertEqual(tile_reference(packed), expected)
            # Independent scalar transcription of Triton's new address calculation.
            actual = []
            for j in range(8):
                shift = (j & 1) * 16 + ((j & 7) // 2) * 4
                actual.append(
                    sum(
                        (((x & 0xFFFFFFFF) >> shift) & 15) << (4 * k)
                        for k, x in enumerate(packed)
                    )
                )
            self.assertEqual(actual, expected)
        self.assertEqual(read_word(-1), [15] * 8)
        with self.assertRaises(ValueError):
            word([16] * 8)

    def test_model_bytes_and_coverage(self):
        for key, expected in (("32-awq", 15724707840), ("72-awq", 35507404800)):
            self.assertIn(key, SUPPORTED)
            self.assertEqual(packed_bytes(key), expected)
            self.assertEqual(matrix_count(key), PROFILES[key]["layers"] * 4)
            self.assertEqual(
                [(k % 128, n % 8) for k, n in shapes(key).values()], [(0, 0)] * 4
            )

    def test_missing_layer_or_one_wrong_word_rejects(self):
        k = "32-awq"

        def record(m, n):
            return [m, n, m * n * 8, m * n, True, True]

        result = {
            "pre_mib": 1,
            "post_mib": 1,
            "peak_mib": 3800,
            "monitor_samples": 10,
            "wall_s": 42.1,
            "released": True,
            "group_released": True,
            "tiny": [record(m, n) for m, n in TINY],
            "rows": [
                [i, g, *record(m, n)]
                for i in range(64)
                for g, (m, n) in shapes(k).items()
            ],
        }
        self.assertEqual(evaluate(k, result)["n"], 256)
        for col in (-1, -2):
            result["rows"][-1][col] = False
            with self.assertRaises(ValueError):
                evaluate(k, result)
            result["rows"][-1][col] = True
        result["rows"].pop(0)
        with self.assertRaises(ValueError):
            evaluate(k, result)
