import os
import signal
import subprocess
import sys
import unittest
from unittest.mock import patch

from mini_hyperloom.guard import idle, supervise


class GuardTests(unittest.TestCase):
    def test_idle_including_graphics(self):
        with patch(
            "mini_hyperloom.guard.smi",
            side_effect=["g, 4090, 49140, 4, 0, d", "", "Xorg"],
        ):
            with self.assertRaises(RuntimeError):
                idle("g")

    def test_no_takeover(self):
        for used, util, pids in [(17, 0, ""), (1, 0, "888"), (1, 1, "")]:
            with patch(
                "mini_hyperloom.guard.smi",
                side_effect=[
                    f"g, 4090, 49140, {used}, {util}, d",
                    pids,
                    "No running processes found",
                ],
            ):
                with self.assertRaises(RuntimeError):
                    idle("g")

    def test_stop_only_our_group(self):
        for obs, exc in [
            ((1, set()), TimeoutError),
            ((1, {os.getpid()}), RuntimeError),
            ((9000, set()), RuntimeError),
        ]:
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time;time.sleep(10)"],
                start_new_session=True,
            )
            with self.assertRaises(exc):
                supervise(proc, lambda obs=obs: obs, 0.01)
            self.assertIsNotNone(proc.poll())

    def test_sigterm_ignored(self):
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print(1);time.sleep(15)",
            ],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        with proc.stdout:
            self.assertEqual(proc.stdout.readline(), b"1\n")
        with self.assertRaises(TimeoutError):
            supervise(proc, lambda: (0, set()), 0.01)
        self.assertEqual(proc.returncode, -signal.SIGKILL)
