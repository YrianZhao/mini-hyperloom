"""Use two search starts, freeze an alternative, then use two new validation starts."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import secrets
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

from ..__main__ import dump, stable
from ..curve import validate_auto
from ..goodput.design import LIMIT_S, WARM
from ..goodput.runner import extract, private_env, snapshot
from ..guard import lease, stop_group
from ..scale.guard import supervise
from ..scale.models import identity, verify_weights
from ..scale.runner import check_card, pins
from ..serving.client import batch
from ..serving.launch import observer
from ..serving.runner import read
from ..spec import digest
from .design import SIZE, bank, limits, protocol, split
from .judge import campaign, summarize


async def request_run(port, token, receipt, start, size, tag, winner):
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
        validate_auto(size, cfg)
        pool = bank()[split(tag)]
        records = {}
        for c in limits(tag, winner):
            warm, _ = await batch(session, extract, bank()["warm"], c)
            before, c0, n0 = await snapshot(session)
            rows, elapsed = await batch(session, extract, pool, c)
            after, c1, n1 = await snapshot(session)
            records[str(c)] = {
                "limit": c,
                "warm_n": len(warm),
                "hash": digest(pool),
                "warm_hash": digest(bank()["warm"]),
                "samples": rows,
                "elapsed_us": elapsed,
                "queue_before": before,
                "queue_after": after,
                "dispatch": {k: c1[k] - c0[k] for k in c0},
                "preemptions": [n0, n1],
            }
        return {
            "ready_s": ready,
            "effective": cfg,
            "batches": records,
            "winner": winner,
        }


def run_arm(card, out, model, surface, tag, size, initial, winner):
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
            "arm": "D",
            "fd": fd,
            "model": str(model),
            "receipt": str(receipt),
        }
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.curve_server",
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
            work = request_run(port, token, receipt, start, size, tag, winner)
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
            config="D",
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
        or meta["mode"] != "concurrency"
        or (out / "aborted.json").exists()
    ):
        raise ValueError("unexpected protocol, source, model or run status")
    check_card(meta)
    records = iter((out / "rounds.jsonl").read_text().splitlines())

    def recorded(tag, winner):
        line = next(records, None)
        if line is None:
            raise ValueError("incomplete trace at " + tag)
        return json.loads(line)

    result = campaign(recorded, digest(spec))
    if next(records, None) is not None or stable(result) != stable(
        read(out / "summary.json")
    ):
        raise ValueError("extra visits or inconsistent concurrency evidence")
    return result


def run(out, model, gpu):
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
            "mode": "concurrency",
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

        def live(tag, winner):
            nonlocal current
            current = tag
            print("starting", size, tag, limits(tag, winner), flush=True)
            raw = run_arm(card, out, model, surface, tag, size, initial, winner)
            with (out / "rounds.jsonl").open("a") as log:
                print(json.dumps(raw, allow_nan=False, separators=(",", ":")), file=log)
                log.flush()
                os.fsync(log.fileno())
            pool = split(tag)
            for j, c in enumerate(limits(tag, winner)):
                m = summarize(
                    raw["batches"][str(c)], pool, j * (WARM + len(bank()[pool])), c
                )
                print(
                    tag,
                    c,
                    round(m["goodput"], 2),
                    "timely and correct/s",
                    m["correct"],
                    "right",
                    len(m["late"]),
                    "late",
                    round(m["p95_ms"], 2),
                    "ms",
                    flush=True,
                )
            return raw

        try:
            result = campaign(live, surface)
        except BaseException as exc:
            dump(out / "aborted.json", {"tag": current, "reason": type(exc).__name__})
            raise
    dump(out / "summary.json", result)
    return replay(out)
