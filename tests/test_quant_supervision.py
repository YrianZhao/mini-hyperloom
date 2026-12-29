"""Exercise cancellation and resource guards without a server or GPU."""

import asyncio
import unittest
from unittest.mock import Mock, patch

from mini_hyperloom.quant.runner import supervise


class TestSupervisor(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.proc = Mock(pid=190, returncode=4)
        self.proc.poll.return_value = None

    async def test_observe_until_completion_and_record_peak(self):
        observed = Mock(side_effect=[(70, set()), (14, {191, 192})])
        with (
            patch("os.getpgid", return_value=190),
            patch("os.getsid", return_value=190),
        ):
            record = await supervise(
                self.proc, observed, asyncio.sleep(0, result={"done": True}), "32-g4"
            )
        self.assertEqual(
            record,
            {
                "done": True,
                "monitor_samples": 2,
                "max_gpu_processes": 2,
                "peak_mib": 70,
            },
        )

    async def test_conflict_even_on_last_sample_cancels_success(self):
        observed = Mock(side_effect=[(12, set()), (21200, {191})])
        with (
            patch("os.getpgid", return_value=190),
            patch("os.getsid", return_value=180),
        ):
            with self.assertRaisesRegex(RuntimeError, "other GPU process"):
                await supervise(
                    self.proc, observed, asyncio.sleep(0, result={}), "32-awq"
                )

    async def test_premature_exit(self):
        self.proc.poll.return_value = 4
        never = Mock()
        with self.assertRaisesRegex(RuntimeError, "server exited 4"):
            await supervise(self.proc, never, asyncio.sleep(60), "72-awq")
        never.assert_not_called()

    async def test_timeout_is_not_a_partial_success(self):
        with patch("mini_hyperloom.quant.runner.MAX_S", 0):
            with self.assertRaises(TimeoutError):
                await supervise(
                    self.proc, lambda: (20, set()), asyncio.sleep(60), "14-fp16"
                )

    async def test_allocation_at_limit_cancels_live_measurement(self):
        finished = asyncio.Event()

        async def work():
            try:
                await asyncio.sleep(60)
            finally:
                finished.set()

        observed = Mock(side_effect=[(1024, set()), (43520, set())])
        with self.assertRaisesRegex(RuntimeError, "sampling stop"):
            await supervise(self.proc, observed, work(), "72-awq")
        self.assertTrue(finished.is_set())

    async def test_missing_worker_receipt_propagates(self):
        async def bad_load():
            raise FileNotFoundError("missing receipt")

        with self.assertRaisesRegex(FileNotFoundError, "missing receipt"):
            await supervise(self.proc, lambda: (1, set()), bad_load(), "32-g8")
