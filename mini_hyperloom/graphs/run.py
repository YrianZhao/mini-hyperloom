"""Matched graph experiment with bounded, sequential servers and offline replay."""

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
from ..guard import lease, stop_group
from ..serving.client import batch, completion, counters, quality
from ..serving.launch import environment, observer, supervise
from ..serving.protocol import LOADS, REQUEST_TIMEOUT, ROUND_TIMEOUT, inputs
from ..serving.runner import check_meta, read
from ..spec import digest, model_files
from .design import GRAPH, check_config, compare_modes, dispatch_counts, protocol
from .quality import questions, structured


async def snapshot(session):
    async with session.get("/metrics") as response:
        response.raise_for_status()
        text = await response.text()
        return counters(text), dispatch_counts(text)


async def request_run(port, token, arm, mode, receipt, start, tag):
    import aiohttp

    async with aiohttp.ClientSession(
        base_url=f"http://127.0.0.1:{port}",
        headers={"Authorization": "Bearer " + token},
        trust_env=False,
        timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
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
        cfg = read(receipt)
        check_config(cfg, arm)
        loads, answers = {}, {}
        for name in LOADS if mode == "final" else ["main"]:
            c = LOADS[name][0]
            warm = inputs(name, True)
            if mode == "smoke":
                rows, _ = await batch(session, completion, warm[:2], 2)
                queue, counts = await snapshot(session)
                if counts["FULL"] <= 0 or queue[0] != 2:
                    raise ValueError("no observed graph dispatch or missing request")
                probes = questions("dev")
                test, _ = await batch(session, structured, [probes[0], probes[-1]], 2)
                return {
                    "format_smoke": test,
                    "ready_s": ready,
                    "effective": cfg,
                    "counts": counts,
                    "completed": len(rows),
                }
            await batch(session, completion, warm, c)
            before, counts0 = await snapshot(session)
            prompts = inputs(name)
            rows, elapsed = await batch(session, completion, prompts, c)
            after, counts1 = await snapshot(session)
            loads[name] = {
                "hash": digest(prompts),
                "elapsed_us": elapsed,
                "samples": rows,
                "queue_before": before,
                "queue_after": after,
                "warm_n": len(warm),
                "dispatch": {k: counts1[k] - counts0[k] for k in counts0},
            }
        plain, quality_us = {}, {}
        methods = [("plain", quality, plain), ("structured", structured, answers)]
        if tag in ("B1", "A2"):
            methods.reverse()
        for split in ("dev", "test", "fresh") if mode == "final" else ("dev",):
            quality_us[split] = {}
            for name, fn, store in methods:
                store[split], quality_us[split][name] = await batch(
                    session, fn, questions(split), 16
                )
        return {
            "effective": cfg,
            "ready_s": ready,
            "workloads": loads,
            "answers": answers,
            "plain": plain,
            "quality_us": quality_us,
        }


def run_arm(card, out, model, surface, tag, arm, mode):
    spec = protocol()
    if digest(spec) != surface or model_files(model) != spec["files"]:
        raise ValueError("protocol or weights drift")
    receipt = out / (tag + ".effective.json")
    token = secrets.token_urlsafe(32)
    observe = observer(card.uuid)
    with socket.socket() as sock, (out / (tag + ".log")).open("x") as log:
        sock.bind(("127.0.0.1", 0))
        fd, port = sock.fileno(), sock.getsockname()[1]
        job = {"arm": arm, "fd": fd, "model": str(model), "receipt": str(receipt)}
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.graphs.server",
            json.dumps(job),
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
            work = request_run(port, token, arm, mode, receipt, start, tag)
            raw = asyncio.run(supervise(proc, observe, work, ROUND_TIMEOUT))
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
            config=arm,
            mode=mode,
            surface=surface,
            wall_s=round(time.monotonic() - start, 3),
            pre_mib=before["used_mib"],
            post_mib=post["used_mib"],
            port_released=True,
        )


def replay(out):
    spec = protocol()
    meta = read(out / "manifest.json")
    if meta["contract"] != spec or meta["mode"] != "validate":
        raise ValueError("unexpected graph protocol")
    check_meta(meta)
    lines = iter((out / "rounds.jsonl").read_text().splitlines())

    def recorded(tag, arm, mode):
        line = next(lines, None)
        if line is None:
            raise ValueError("incomplete trace at " + tag)
        return json.loads(line)

    result = compare_modes(recorded, digest(spec))
    if next(lines, None) is not None or stable(result) != stable(
        read(out / "summary.json")
    ):
        raise ValueError("extra records or inconsistent graph evidence")
    return result


def run(out, model, gpu, smoke):
    spec = protocol()
    versions = {k: version(k) for k in spec["versions"]}
    if versions != spec["versions"] or model_files(model) != spec["files"]:
        raise ValueError("unexpected software, model or tokenizer")
    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        raise RuntimeError("use a private single-API-process environment")
    surface = digest(spec)
    out.mkdir(parents=True, exist_ok=False)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    with lease(gpu) as card:
        meta = {
            "contract": spec,
            "start": datetime.now(timezone.utc).isoformat(),
            "mode": "smoke" if smoke else "validate",
            "versions": versions,
            "python": platform.python_version(),
            "preflight": list(card.snapshots),
        }
        check_meta(meta)
        dump(out / "manifest.json", meta)

        def live(tag, arm, mode):
            print("starting", tag, arm, mode, flush=True)
            try:
                raw = run_arm(card, out, model, surface, tag, arm, mode)
                with (out / "rounds.jsonl").open("a") as log:
                    print(
                        json.dumps(raw, allow_nan=False, separators=(",", ":")),
                        file=log,
                    )
                    log.flush()
                    os.fsync(log.fileno())
                if mode != "smoke":
                    r = raw["workloads"]["main"]
                    tps = sum(s[2] for s in r["samples"]) * 1e6 / r["elapsed_us"]
                    print(
                        tag,
                        round(tps, 2),
                        "tok/s",
                        r["dispatch"],
                        raw["peak_mib"],
                        "MiB",
                        flush=True,
                    )
                return raw
            except BaseException as exc:
                dump(out / "aborted.json", {"tag": tag, "reason": type(exc).__name__})
                raise

        if smoke:
            print(live("smoke", GRAPH, "smoke"), flush=True)
            return
        result = compare_modes(live, surface)
    dump(out / "summary.json", result)
    return replay(out)
