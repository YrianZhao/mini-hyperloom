"""Linux bare-metal guard. Never reset devices or signal an unrelated process."""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

IDLE_MIB = 16
MAX_MIB = 8192
TIMEOUT_S = 120


def smi(*args):
    return subprocess.check_output(
        ["nvidia-smi", *args], text=True, timeout=5, env={**os.environ, "LC_ALL": "C"}
    ).strip()


def idle(uuid):
    info = smi(
        "-i",
        uuid,
        "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
        "--format=csv,noheader,nounits",
    ).split(", ")
    device, name, total, used, util, driver = info
    pids = smi("-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader")
    empty = "No running processes found" in smi("-i", uuid)
    if device != uuid or pids or not empty or int(used) > IDLE_MIB or int(util) != 0:
        raise RuntimeError(
            f"GPU busy or uncertain ({used} MiB, {util}%, empty={empty}); skipping"
        )
    return {
        "name": name,
        "total_mib": int(total),
        "used_mib": int(used),
        "util_pct": int(util),
        "driver": driver,
    }


def stop_group(proc):
    # The worker was created with its own session. Also handle a dead leader with live children.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        for _ in range(20):
            time.sleep(0.1)
            proc.poll()
            os.killpg(proc.pid, 0)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        proc.wait(timeout=5)


def supervise(proc, observe, timeout_s):
    end = time.monotonic() + timeout_s
    peak = 0
    try:
        while proc.poll() is None:
            used, pids = observe()
            if pids - {proc.pid}:
                raise RuntimeError("another GPU user appeared; yielding")
            peak = max(peak, used)
            if used > MAX_MIB:
                raise RuntimeError("GPU memory exceeded monitoring budget")
            if time.monotonic() >= end:
                raise TimeoutError("engine deadline exceeded")
            time.sleep(0.25)
        if proc.returncode:
            raise RuntimeError(f"worker exited {proc.returncode}; see its local log")
        return peak
    finally:
        stop_group(proc)


class Card:
    def __init__(self, uuid):
        self.uuid = uuid
        self.snapshots = []

    def check(self):
        state = idle(self.uuid)
        self.snapshots.append(state)
        return state

    def released(self):
        for i in range(8):
            try:
                return self.check()
            except RuntimeError:
                if i == 7:
                    raise
                time.sleep(0.5)

    def worker(self, job, out):
        import pynvml as nv

        handle = nv.nvmlDeviceGetHandleByUUID(self.uuid)

        def observe():
            procs = nv.nvmlDeviceGetComputeRunningProcesses(
                handle
            ) + nv.nvmlDeviceGetGraphicsRunningProcesses(handle)
            return nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20, {
                p.pid for p in procs
            }

        tag = job["tag"]
        result = out / (tag + ".json")
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=self.uuid,
            MINI_PARENT=str(os.getpid()),
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
            VLLM_NO_USAGE_STATS="1",
            VLLM_USE_FLASHINFER_SAMPLER="0",
            VLLM_LOGGING_LEVEL="WARNING",
            HF_HUB_OFFLINE="1",
            DO_NOT_TRACK="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            XDG_CACHE_HOME=str(out / ".cache"),
            TRITON_CACHE_DIR=str(out / ".cache/triton"),
            VLLM_CACHE_ROOT=str(out / ".cache/vllm"),
            PYTHONNOUSERSITE="1",
        )
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.worker",
            json.dumps(dict(job, result=str(result))),
        ]
        with (out / (tag + ".log")).open("x") as log:
            self.check()
            start = time.monotonic()
            proc = subprocess.Popen(
                args,
                start_new_session=True,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            try:
                peak = supervise(proc, observe, TIMEOUT_S)
            finally:
                post = self.released()
        raw = json.loads(result.read_text())
        result.unlink()
        raw.update(
            peak_mib=round(peak, 2),
            post_mib=post["used_mib"],
            wall_s=round(time.monotonic() - start, 3),
        )
        return raw


@contextmanager
def lease(index):
    if any(
        k in os.environ
        for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_ID")
    ):
        raise RuntimeError(
            "bare metal only; keep any pre-existing device allocation intact"
        )
    uuid = smi("-i", str(index), "--query-gpu=uuid", "--format=csv,noheader")
    if not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid):
        raise RuntimeError("cannot identify one physical device")
    path = Path.home() / ".cache" / f"infra-guide-{uuid}.lock"
    path.parent.mkdir(exist_ok=True)
    import pynvml as nv

    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        card = Card(uuid)
        for check in range(3):
            if check:
                time.sleep(10)
            print("idle", check + 1, card.check(), flush=True)
        nv.nvmlInit()
        try:
            yield card
        finally:
            nv.nvmlShutdown()
            print("postflight", card.released(), flush=True)
