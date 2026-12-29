"""Apply the pinned budget for this checkpoint to every NVML sample."""

import asyncio
import os
import time

from .models import CATALOG


def check_usage(leader, used, pids, size):
    if not 0 <= used < CATALOG[size]["stop_mib"]:
        raise RuntimeError("GPU memory limit reached or unknown")
    for pid in pids:
        try:
            if os.getpgid(pid) != leader or os.getsid(pid) != leader:
                raise RuntimeError("other GPU process detected, yielding")
        except OSError as exc:
            raise RuntimeError("cannot verify GPU process ownership") from exc


async def supervise(proc, observe, work, timeout_s, size):
    """The monitor runs separately from request slots, including during startup."""
    task = asyncio.create_task(work)
    end = time.monotonic() + timeout_s
    peak, checks, max_procs = 0, 0, 0
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM server exited {proc.returncode}, see local log"
                )
            used, pids = observe()
            check_usage(proc.pid, used, pids, size)
            checks += 1
            peak, max_procs = max(peak, used), max(max_procs, len(pids))
            if time.monotonic() >= end:
                raise TimeoutError("HTTP trial deadline reached")
            if task.done():
                return dict(
                    task.result(),
                    peak_mib=round(peak, 3),
                    monitor_samples=checks,
                    max_gpu_processes=max_procs,
                )
            await asyncio.wait([task], timeout=0.20)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
