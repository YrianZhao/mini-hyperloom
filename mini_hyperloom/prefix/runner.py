"""Run an authenticated, fresh vLLM process for each arm of the offline order study."""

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
from ..goodput.design import LIMIT_S, C
from ..goodput.runner import extract, private_env, snapshot
from ..guard import lease, stop_group
from ..scale.guard import supervise
from ..scale.models import identity, verify_weights
from ..scale.runner import check_card, pins
from ..serving.client import batch
from ..serving.launch import observer
from ..serving.runner import read
from ..spec import digest
from .design import arrival, jobs, order, protocol, restore, validate
from .judge import campaign, measure


def parse_counters(text):
    data = {}
    for key in ("queries", "hits"):
        metric = "vllm:prefix_cache_" + key + "_total"
        vals = re.findall(
            "^" + metric + r"(?:[{][^}]*[}])?[ \t]+(\S+)", text, re.MULTILINE
        )
        if len(vals) != 1 or not float(vals[0]).is_integer() or float(vals[0]) < 0:
            raise ValueError("unexpected counter " + key)
        data[key] = int(float(vals[0]))
    return data


async def cache_stats(session):
    async with session.get("/metrics") as res:
        res.raise_for_status()
        return parse_counters(await res.text())


async def request_run(port, token, receipt, start, size, tag):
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
        validate(size, tag[0], cfg)
        warm, _ = await batch(session, extract, jobs(True), C)
        before, c0, n0 = await snapshot(session)
        cache0 = await cache_stats(session)
        ready_queue = arrival(int(tag[1]))
        t = time.perf_counter_ns()
        queue = order(ready_queue, tag[0] in ("G", "Y"))
        cost = (time.perf_counter_ns() - t) // 1000
        rows, elapsed = await batch(session, extract, queue, C)
        t = time.perf_counter_ns()
        replies = restore(queue, rows)
        restored_us = (time.perf_counter_ns() - t) // 1000
        after, c1, n1 = await snapshot(session)
        cache1 = await cache_stats(session)
        # Preserve actual send order and restore the original ticket identity.
        for row in rows:
            row[0] = queue[row[0]]["index"]
        return {
            "ready_s": ready,
            "effective": cfg,
            "warm_n": len(warm),
            "hash": digest(queue),
            "cache_before": cache0,
            "cache_after": cache1,
            "order_us": cost,
            "restore_us": restored_us,
            "reply_hash": digest(replies),
            "warm_hash": digest(jobs(True)),
            "samples": rows,
            "elapsed_us": elapsed,
            "queue_before": before,
            "queue_after": after,
            "dispatch": {k: c1[k] - c0[k] for k in c0},
            "preemptions": [n0, n1],
        }


def run_arm(card, out, model, surface, tag, size, initial):
    spec = protocol(size)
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
            "mini_hyperloom.prefix.server",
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
            work = request_run(port, token, receipt, start, size, tag)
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
        if identity(model) != initial or digest(protocol(size)) != surface:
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


def replay(out, size):
    spec = protocol(size)
    meta = read(out / "manifest.json")
    if (
        meta["contract"] != spec
        or meta["mode"] != "prefix"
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

    result = campaign(recorded, size, digest(spec))
    if next(records, None) is not None or stable(result) != stable(
        read(out / "summary.json")
    ):
        raise ValueError("extra visits or inconsistent prefix evidence")
    return result


def run(out, model, gpu, size):
    spec = protocol(size)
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
            "mode": "prefix",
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
            m = measure(raw, tag, size, surface)
            print(
                tag,
                round(m["correct_rps"], 2),
                "correct/s",
                m["right"],
                "correct",
                round(100 * m["hit_share"], 2),
                "pct hits",
                m["peak_mib"],
                "MiB",
                flush=True,
            )
            return raw

        try:
            result = campaign(live, size, surface)
        except BaseException as exc:
            dump(out / "aborted.json", {"tag": current, "reason": type(exc).__name__})
            raise
    dump(out / "summary.json", result)
    return replay(out, size)
