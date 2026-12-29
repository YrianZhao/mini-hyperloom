"""Matched graph experiment with bounded, sequential servers and offline replay."""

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
from ..graphs.quality import structured
from ..guard import lease, stop_group
from ..serving.client import batch, completion, counters, quality
from ..serving.launch import environment, observer
from ..serving.protocol import LOADS, inputs
from ..serving.runner import check_meta, read
from ..spec import digest
from .design import (
    BASE,
    BOOT_LIMIT,
    QUALITY_C,
    SPLITS,
    TIMEOUT,
    arm,
    probes,
    protocol,
    quality_order,
    validate_runtime,
)
from .guard import supervise
from .judge import compare
from .models import identity, verify_weights


def preemptions(text):
    vals = re.findall(
        r"^vllm:num_preemptions_total(?:\{[^}\n]*\})?[ \t]+(\S+)", text, re.MULTILINE
    )
    if len(vals) != 1 or not float(vals[0]).is_integer() or float(vals[0]) < 0:
        raise ValueError("missing or invalid KV preemption count")
    return int(float(vals[0]))


async def snapshot(session):
    async with session.get("/metrics") as response:
        response.raise_for_status()
        text = await response.text()
        return counters(text), dispatch_counts(text), preemptions(text)


async def request_run(port, token, size, receipt, start, tag):
    import aiohttp

    async with aiohttp.ClientSession(
        base_url=f"http://127.0.0.1:{port}",
        headers={"Authorization": "Bearer " + token},
        trust_env=False,
        timeout=aiohttp.ClientTimeout(total=TIMEOUT),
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
        validate_runtime(arm(tag), size, cfg)
        final = tag != "smoke" and not tag.startswith("cal")
        loads, answers = {}, {}
        for name in LOADS if final else ["main"]:
            c = LOADS[name][0]
            warm = inputs(name, True)
            if tag == "smoke":
                rows, _ = await batch(session, completion, warm[:2], 2)
                queue, counts, count_kv = await snapshot(session)
                if count_kv or counts["FULL"] <= 0 or queue[0] != 2:
                    raise ValueError("no observed graph dispatch or missing request")
                examples = probes("dev")
                test, _ = await batch(
                    session, structured, [examples[0], examples[-1]], 2
                )
                return {
                    "format_smoke": test,
                    "ready_s": ready,
                    "effective": cfg,
                    "counts": counts,
                    "completed": len(rows),
                }
            await batch(session, completion, warm, c)
            before, counts0, n0 = await snapshot(session)
            prompts = inputs(name)
            rows, elapsed = await batch(session, completion, prompts, c)
            after, counts1, n1 = await snapshot(session)
            loads[name] = {
                "hash": digest(prompts),
                "elapsed_us": elapsed,
                "samples": rows,
                "queue_before": before,
                "queue_after": after,
                "warm_n": len(warm),
                "preemptions": [n0, n1],
                "dispatch": {k: counts1[k] - counts0[k] for k in counts0},
            }
        plain, quality_us = {}, {}
        methods = {"plain": (quality, plain), "structured": (structured, answers)}
        for split in SPLITS if final else ("dev",):
            quality_us[split] = {}
            for name in quality_order(tag):
                fn, store = methods[name]
                store[split], quality_us[split][name] = await batch(
                    session, fn, probes(split), QUALITY_C
                )
        return {
            "effective": cfg,
            "ready_s": ready,
            "workloads": loads,
            "answers": answers,
            "plain": plain,
            "quality_us": quality_us,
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
            "arm": arm(tag),
            "fd": fd,
            "model": str(model),
            "receipt": str(receipt),
        }
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.scale.server",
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
            work = request_run(port, token, size, receipt, start, tag)
            raw = asyncio.run(supervise(proc, observe, work, BOOT_LIMIT, size))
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
            config=arm(tag),
            shutdown_warning=warning,
            group_released="MH_SINGLE_CARD_GROUP_RELEASED" in logged,
            size=size,
            surface=surface,
            wall_s=round(time.monotonic() - start, 3),
            pre_mib=before["used_mib"],
            post_mib=post["used_mib"],
            port_released=True,
        )


def pins():
    return dict(
        s.split("==")
        for s in (BASE.parent / "constraints-linux-py310.txt").read_text().splitlines()
        if s.strip() and not s.startswith("#")
    )


def check_card(meta):
    check_meta(meta)
    first = meta["preflight"][0]
    if (
        first["name"] != "NVIDIA GeForce RTX 4090"
        or first["total_mib"] != 49140
        or not re.fullmatch(r"[0-9a-f]{16}", meta["device_tag"])
    ):
        raise ValueError("this protocol requires the verified 48 GB 4090")
    if meta["environment"] != pins() or not meta["python"].startswith("3.10."):
        raise ValueError("environment lock mismatch")
    if datetime.fromisoformat(meta["start"]).tzinfo != timezone.utc:
        raise ValueError("expected UTC campaign time")


def replay(out, size):
    spec = protocol(size)
    meta = read(out / "manifest.json")
    if (
        meta["contract"] != spec
        or meta["mode"] != "scale"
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

    result = compare(recorded, size, digest(spec))
    if next(records, None) is not None or stable(result) != stable(
        read(out / "summary.json")
    ):
        raise ValueError("extra visits or inconsistent size-study evidence")
    return result


def run(out, model, gpu, size, smoke):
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
            "mode": "smoke" if smoke else "scale",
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
                w = raw["workloads"]["main"]
                tps = sum(s[2] for s in w["samples"]) * 1e6 / w["elapsed_us"]
                print(
                    size,
                    tag,
                    round(tps, 2),
                    "tok/s",
                    w["dispatch"],
                    raw["peak_mib"],
                    "MiB",
                    raw["wall_s"],
                    "s",
                    flush=True,
                )
            return raw

        try:
            if smoke:
                print(live("smoke"), flush=True)
                return
            result = compare(live, size, surface)
        except BaseException as exc:
            dump(out / "aborted.json", {"tag": current, "reason": type(exc).__name__})
            raise
    dump(out / "summary.json", result)
    return replay(out, size)
