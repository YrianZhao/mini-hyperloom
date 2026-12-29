"""One private OpenAI-compatible service per measurement, with distinct compiler caches."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

from ..__main__ import dump, stable
from ..graphs.design import dispatch_counts
from ..guard import lease, stop_group
from ..scale.guard import supervise
from ..scale.models import identity, verify_weights
from ..scale.runner import check_card, pins, preemptions
from ..serving.client import batch, counters
from ..serving.launch import environment, observer
from ..serving.protocol import MODEL_ALIAS
from ..serving.runner import read
from ..spec import digest
from .design import LIMIT_S, REGEX, SIZE, C, cases, protocol, validate
from .judge import campaign, measurements


async def snapshot(session):
    async with session.get("/metrics") as res:
        res.raise_for_status()
        text = await res.text()
    counts = dispatch_counts(text)
    vals = re.findall(r"^mh_piecewise_steps_total[ \t]+(\S+)", text, re.MULTILINE)
    if len(vals) != 1 or not float(vals[0]).is_integer() or float(vals[0]) < 0:
        raise ValueError("invalid PIECEWISE counter")
    counts["PIECEWISE"] = int(float(vals[0]))
    return counters(text), counts, preemptions(text)


async def extract(session, i, q, clock):
    payload = {
        "model": MODEL_ALIAS,
        "temperature": 0,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": q["prompt"]}],
        "structured_outputs": {"regex": REGEX},
    }
    start = clock()
    async with session.post("/v1/chat/completions", json=payload) as res:
        res.raise_for_status()
        obj = await res.json()
    end = clock()
    (choice,) = obj["choices"]
    usage = obj["usage"]
    answer = choice["message"]["content"]
    if choice["finish_reason"] != "stop" or not re.fullmatch(REGEX, answer):
        raise ValueError("incomplete output or missing format enforcement")
    return [i, usage["prompt_tokens"], usage["completion_tokens"], start, end, answer]


async def request_run(port, token, receipt, start, tag):
    import aiohttp

    async with aiohttp.ClientSession(
        base_url=f"http://127.0.0.1:{port}",
        headers={"Authorization": "Bearer " + token},
        trust_env=False,
        timeout=aiohttp.ClientTimeout(total=35),
    ) as session:
        while True:
            try:
                async with session.get("/health") as res:
                    if res.status == 200:
                        break
            except aiohttp.ClientConnectorError:
                pass
            await asyncio.sleep(0.2)
        ready = round(time.monotonic() - start, 3)
        cfg = read(receipt)
        validate(tag[0], cfg)
        warm, _ = await batch(session, extract, cases(True), C)
        before, c0, n0 = await snapshot(session)
        if tag == "Dcheck":
            return {
                "ready_s": ready,
                "effective": cfg,
                "warm_n": len(warm),
                "dispatch": c0,
            }
        rows, elapsed = await batch(session, extract, cases(), C)
        after, c1, n1 = await snapshot(session)
        return {
            "ready_s": ready,
            "effective": cfg,
            "warm_n": len(warm),
            "hash": digest(cases()),
            "warm_hash": digest(cases(True)),
            "samples": rows,
            "elapsed_us": elapsed,
            "queue_before": before,
            "queue_after": after,
            "dispatch": {k: c1[k] - c0[k] for k in c0},
            "preemptions": [n0, n1],
        }


def private_env(card, out, token, tag):
    root = out / ("private-" + tag)
    return dict(
        environment(card, root, token),
        TORCHINDUCTOR_COMPILE_THREADS="1",
        MAX_JOBS="2",
        TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"),
        CUDA_CACHE_PATH=str(root / "cuda"),
    )


def run_arm(card, out, model, surface, tag, size, initial):
    spec = protocol()
    if digest(spec) != surface or identity(model) != initial:
        raise ValueError("protocol or weights drift")
    receipt = out / (tag + ".effective.json")
    token = secrets.token_urlsafe(32)
    observe = observer(card.uuid)
    with socket.socket() as sock, (out / (tag + ".log")).open("x") as log:
        sock.bind(("127.0.0.1", 0))
        fd, port = sock.fileno(), sock.getsockname()[1]
        job = {
            "size": size,
            "arm": tag[0],
            "fd": fd,
            "model": str(model),
            "receipt": str(receipt),
        }
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.goodput.server",
            json.dumps(job),
        ]
        before = card.check()
        start = time.monotonic()
        proc = subprocess.Popen(
            args,
            start_new_session=True,
            pass_fds=(fd,),
            env=private_env(card, out, token, tag),
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            sock.close()
            work = request_run(port, token, receipt, start, tag)
            raw = asyncio.run(supervise(proc, observe, work, LIMIT_S, size))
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
        if identity(model) != initial or digest(protocol()) != surface:
            raise ValueError("model or sources changed during visit")
        receipt.unlink()
        logged = (out / (tag + ".log")).read_text(errors="replace")
        warning = (
            "destroy_process_group" in logged or "WARNING: process group" in logged
        )
        return dict(
            raw,
            tag=tag,
            config=tag[0],
            shutdown_warning=warning,
            group_released="MH_SINGLE_CARD_GROUP_RELEASED" in logged,
            size=size,
            surface=surface,
            wall_s=round(time.monotonic() - start, 3),
            pre_mib=before["used_mib"],
            post_mib=post["used_mib"],
            port_released=True,
        )


def replay(out):
    spec = protocol()
    meta = read(out / "manifest.json")
    if (
        meta["contract"] != spec
        or meta["mode"] != "goodput"
        or (out / "aborted.json").exists()
    ):
        raise ValueError("unexpected protocol, source, model or run status")
    check_card(meta)
    records = iter((out / "rounds.jsonl").read_text().splitlines())

    def recorded(tag):
        line = next(records, None)
        if line is None:
            raise ValueError("incomplete trace at " + tag)
        return json.loads(line)

    result = campaign(recorded, digest(spec))
    if next(records, None) is not None or stable(result) != stable(
        read(out / "summary.json")
    ):
        raise ValueError("extra visits or inconsistent goodput evidence")
    return result


def run(out, model, gpu, smoke):
    size = SIZE
    spec = protocol()
    environment_versions = {k: version(k) for k in pins()}
    if environment_versions != pins() or sys.version_info[:2] != (3, 10):
        raise ValueError("use the pinned Python 3.10 environment")
    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        raise RuntimeError("requires one private API process")
    initial = verify_weights(size, model)
    surface = digest(spec)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    with lease(gpu) as card:
        meta = {
            "contract": spec,
            "mode": "smoke" if smoke else "goodput",
            "start": datetime.now(timezone.utc).isoformat(),
            "versions": {k: version(k) for k in spec["versions"]},
            "environment": environment_versions,
            "python": platform.python_version(),
            "preflight": list(card.snapshots),
            "device_tag": digest(["mini-hyperloom-size-v1", card.uuid])[:16],
        }
        check_card(meta)
        dump(out / "manifest.json", meta)
        current = None

        def live(tag):
            nonlocal current
            current = tag
            print("starting", size, tag, flush=True)
            raw = run_arm(card, out, model, surface, tag, size, initial)
            with (out / "rounds.jsonl").open("a") as log:
                print(json.dumps(raw, allow_nan=False, separators=(",", ":")), file=log)
                log.flush()
                os.fsync(log.fileno())
            if not smoke:
                x = measurements(raw["samples"], raw["elapsed_us"])
                print(
                    tag,
                    round(x["goodput"], 2),
                    "timely & correct/s",
                    x["right"],
                    "correct",
                    x["late"],
                    "late",
                    raw["dispatch"],
                    raw["peak_mib"],
                    "MiB",
                    flush=True,
                )
            return raw

        try:
            if smoke:
                print(live("Dcheck"), flush=True)
                return
            result = campaign(live, surface)
        except BaseException as exc:
            dump(out / "aborted.json", {"tag": current, "reason": type(exc).__name__})
            raise
    dump(out / "summary.json", result)
    return replay(out)
