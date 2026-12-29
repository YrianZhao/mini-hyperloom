"""One disposable, guarded HTTP server per trial. Linux bare metal only."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import subprocess
import sys
import time

from ..guard import MAX_MIB, stop_group
from ..spec import digest, model_files
from .client import smoke, workloads
from .protocol import KV_BYTES, REQUEST_TIMEOUT, ROUND_TIMEOUT, contract, knobs


def check_effective(label, cfg):
    expected = {
        "kv_bytes": KV_BYTES,
        "tp": 1,
        "dtype": "torch.bfloat16",
        "eager": True,
        "prefix": False,
        "chunked": True,
        "max_model_len": 512,
        **knobs(label),
    }
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("scheduler or fixed engine settings drifted")
    for k in ("max_num_seqs", "max_num_batched_tokens"):
        if type(cfg[k]) is not int or cfg[k] <= 0:
            raise ValueError("unresolved scheduler setting")
    if not cfg.get("cuda") or not cfg.get("torch"):
        raise ValueError("missing CUDA runtime details")


def check_usage(leader, used, pids):
    if not 0 <= used < MAX_MIB:
        raise RuntimeError("GPU memory limit reached or unknown")
    for pid in pids:
        try:
            if os.getpgid(pid) != leader or os.getsid(pid) != leader:
                raise RuntimeError("other GPU process detected, yielding")
        except OSError as exc:
            raise RuntimeError("cannot verify GPU process ownership") from exc


def observer(uuid):
    import pynvml as nv

    handle = nv.nvmlDeviceGetHandleByUUID(uuid)

    def observe():
        processes = nv.nvmlDeviceGetComputeRunningProcesses(
            handle
        ) + nv.nvmlDeviceGetGraphicsRunningProcesses(handle)
        return nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20, {
            p.pid for p in processes
        }

    return observe


async def supervise(proc, observe, work, timeout_s):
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
            check_usage(proc.pid, used, pids)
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


async def client(port, token, mode, receipt, label, start):
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
    async with aiohttp.ClientSession(
        base_url=f"http://127.0.0.1:{port}",
        headers={"Authorization": "Bearer " + token},
        timeout=timeout,
        trust_env=False,
    ) as session:
        while True:
            try:
                async with session.get("/health") as response:
                    if response.status == 200:
                        break
            except aiohttp.ClientConnectorError:
                pass
            await asyncio.sleep(0.2)
        ready = round(time.monotonic() - start, 3)
        cfg = json.loads(receipt.read_text())
        check_effective(label, cfg)
        result = (
            await smoke(session) if mode == "smoke" else await workloads(session, mode)
        )
        return dict(result, effective=cfg, ready_s=ready)


def environment(card, out, token):
    cache = out / ".cache"
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=card.uuid,
        MINI_PARENT=str(os.getpid()),
        VLLM_API_KEY=token,
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_LOGGING_LEVEL="WARNING",
        HF_HUB_OFFLINE="1",
        DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        XDG_CACHE_HOME=str(cache),
        TRITON_CACHE_DIR=str(cache / "triton"),
        VLLM_CACHE_ROOT=str(cache / "vllm"),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )


def run_server(card, out, model, tag, label, mode, surface):
    exp = contract()
    if digest(exp) != surface or model_files(model) != exp["files"]:
        raise ValueError("code, workload or model changed")
    knobs(label)
    observe = observer(card.uuid)
    token = secrets.token_urlsafe(32)
    receipt = out / (tag + ".effective.json")
    job = {"config": label, "model": str(model), "receipt": str(receipt)}
    with socket.socket() as sock, (out / (tag + ".log")).open("x") as log:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        fd = sock.fileno()
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.serving.server",
            json.dumps(dict(job, fd=fd)),
        ]
        before = card.check()
        start = time.monotonic()
        proc = subprocess.Popen(
            args,
            start_new_session=True,
            pass_fds=(fd,),
            env=environment(card, out, token),
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            sock.close()
            work = client(port, token, mode, receipt, label, start)
            raw = asyncio.run(supervise(proc, observe, work, ROUND_TIMEOUT))
            # Let the API server close its own engine before reaping the process group.
            proc.terminate()
            proc.wait(timeout=10)
        finally:
            try:
                stop_group(proc)
            finally:
                post = card.released()
        with socket.socket() as check:
            check.settimeout(0.5)
            if check.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError("port still serving after shutdown")
        receipt.unlink()
        return dict(
            raw,
            tag=tag,
            config=label,
            mode=mode,
            surface=surface,
            wall_s=round(time.monotonic() - start, 3),
            pre_mib=before["used_mib"],
            post_mib=post["used_mib"],
            port_released=True,
        )
