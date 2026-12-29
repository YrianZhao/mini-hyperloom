import unittest

from mini_hyperloom.serving.client import Stream, counters
from mini_hyperloom.serving.protocol import (
    DEFAULT,
    N,
    cases,
    grade,
    inputs,
    knobs,
    server_args,
)


def event(text, reason=None):
    return {"choices": [{"index": 0, "text": text, "finish_reason": reason}]}


class ProtocolTests(unittest.TestCase):
    def test_baseline_is_actually_omitted(self):
        default = server_args(DEFAULT)
        self.assertFalse(knobs(DEFAULT))
        self.assertNotIn("--max-num-seqs", default)
        self.assertNotIn("--max-num-batched-tokens", default)
        self.assertEqual(
            server_args("4x2048"),
            default + ["--max-num-seqs", "4", "--max-num-batched-tokens", "2048"],
        )
        with self.assertRaises(ValueError):
            server_args("1024x65536")

    def test_same_prompts_for_concurrency_only_and_nested_lengths(self):
        self.assertEqual(inputs("main"), inputs("c8"))
        self.assertEqual(inputs("main"), [x[:128] for x in inputs("long")])
        self.assertEqual(len(set(inputs("mixed"))), N)
        self.assertFalse(set(inputs("mixed", warm=True)) & set(inputs("mixed")))
        for name in ("main", "mixed", "long", "c8"):
            self.assertEqual(len(inputs(name)), N)

    def test_distinct_cases_and_equal_score_different_failures(self):
        cases_a, cases_b = cases("dev"), cases("test")
        self.assertFalse(
            {c["target"] for c in cases_a} & {c["target"] for c in cases_b}
        )
        ok = [
            c["target"] if c["kind"] == "ticket" else '{"id":"' + c["target"] + '"}'
            for c in cases_a
        ]
        a = ok.copy()
        a[0] = "Ticket " + ok[0]
        b = ok.copy()
        b[1] = "0"
        b[-1] = '{"id":"' + cases_a[-1]["target"] + '","extra":true}'
        qa, qb = grade("dev", a), grade("dev", b)
        self.assertEqual(qa["value_miss"], [])
        self.assertEqual(qa["strict_miss"], [0])
        self.assertEqual(qb["value_miss"], [1])
        self.assertEqual(qb["strict_miss"], [1, len(ok) - 1])
        with self.assertRaises(ValueError):
            grade("test", ok[:-1])

    def test_first_nonempty_and_actual_token_count(self):
        s = Stream()
        s.push(event(""), 1)
        s.push(event("first"), 7)
        s.push(event("rest"), 21)
        s.push(event("", "length"), 22)
        s.push(
            {"choices": [], "usage": {"completion_tokens": 32, "prompt_tokens": 128}},
            23,
        )
        s.push("[DONE]", 24)
        self.assertEqual(s.sample(3, 0, 25), [3, 128, 32, 0, 7, 21, 25])

    def test_not_done_or_no_usage_fails_closed(self):
        s = Stream()
        s.push(event("hi", "length"), 1)
        with self.assertRaises(ValueError):
            s.sample(0, 0, 2)
        s.push("[DONE]", 3)
        with self.assertRaises(ValueError):
            s.sample(0, 0, 4)
        with self.assertRaises(ValueError):
            s.push(event("extra"), 5)

    def test_prometheus_counter_labels(self):
        self.assertEqual(
            counters(
                "# HELP vllm:request_queue_time_seconds\n"
                'vllm:request_queue_time_seconds_sum{model_name="m",engine="0"} 1.2e-3\n'
                'vllm:request_queue_time_seconds_count{model_name="m",engine="0"} 3.0\n'
                'vllm:request_queue_time_seconds_bucket{le="1.0"} 3.0\n'
            ),
            [3, 0.0012],
        )
        with self.assertRaises(ValueError):
            counters("missing")
