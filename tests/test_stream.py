import unittest
from types import SimpleNamespace as Object
from unittest.mock import patch

from mini_hyperloom.worker import stream


class Engine:
    def __init__(self):
        self.active = {}
        self.peak = 0

    def add_request(self, key, prompt, params):
        self.active[key] = 0
        self.peak = max(self.peak, len(self.active))

    def has_unfinished_requests(self):
        return bool(self.active)

    def step(self):
        out = []
        for key in list(self.active):
            self.active[key] += 1
            n = self.active[key]
            out.append(
                Object(
                    request_id=key, finished=n == 3, outputs=[Object(token_ids=[1] * n)]
                )
            )
            if n == 3:
                del self.active[key]
        return out


class StreamTests(unittest.TestCase):
    def test_token_count_and_timing(self):
        engine = Engine()
        with patch("mini_hyperloom.worker.perf_counter", side_effect=range(30)):
            data = stream(engine, [[4], [3], [2]], 2, None)
        self.assertEqual(engine.peak, 2)
        self.assertEqual(data["elapsed_s"], 10)
        self.assertEqual(
            data["samples"],
            [[0, 3, 2000, 4000], [1, 3, 1000, 3000], [2, 3, 1000, 3000]],
        )

    def test_missing_request_aborts(self):
        engine = Engine()
        engine.has_unfinished_requests = lambda: False
        with self.assertRaisesRegex(RuntimeError, "lost"):
            stream(engine, [[4]], 1, None)
