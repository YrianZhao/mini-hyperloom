import asyncio
import os
import unittest
from unittest.mock import Mock, patch

from mini_hyperloom.serving.launch import check_usage, supervise


class ServiceMonitorTests(unittest.IsolatedAsyncioTestCase):
    def test_children_in_own_session_only(self):
        with (
            patch("os.getpgid", return_value=900),
            patch("os.getsid", return_value=900),
        ):
            check_usage(900, 14, {900, 901})
            with self.assertRaises(RuntimeError):
                check_usage(900, 8192, {900})
        with (
            patch("os.getpgid", return_value=900),
            patch("os.getsid", return_value=901),
        ):
            with self.assertRaises(RuntimeError):
                check_usage(900, 14, {901})
        with patch("os.getpgid", side_effect=ProcessLookupError):
            with self.assertRaises(RuntimeError):
                check_usage(900, 14, {901})

    async def test_supervisor_cancels_request_on_budget_conflict_death_or_timeout(self):
        proc = Mock(pid=1234)

        async def blocked():
            await asyncio.sleep(20)

        for code, obs, limit, exc in [
            (None, (8192, set()), 3, RuntimeError),
            (None, (1, {os.getpid()}), 3, RuntimeError),
            (None, (1, set()), 0, TimeoutError),
            (1, (1, set()), 3, RuntimeError),
        ]:
            proc.poll.return_value = code
            with self.assertRaises(exc):
                await supervise(proc, lambda obs=obs: obs, blocked(), limit)
        self.assertEqual(asyncio.all_tasks(), {asyncio.current_task()})
