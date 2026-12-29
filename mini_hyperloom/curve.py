"""Replicate the automatic-policy ticket workload for every size on one physical card."""

from __future__ import annotations

import argparse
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
from pathlib import Path

from .__main__ import dump, stable
from .goodput.design import COUNT, LIMIT_S, WARM, C, arguments, cases
from .goodput.design import protocol as task
from .goodput.judge import measurements
from .goodput.runner import extract, private_env, snapshot
from .guard import lease, stop_group
from .scale.design import BASE, validate_runtime
from .scale.design import protocol as size_design
from .scale.guard import supervise
from .scale.models import CATALOG, SIZES, identity, verify_weights
from .scale.runner import check_card, pins
from .serving.client import batch
from .serving.launch import observer
from .serving.runner import read
from .spec import digest, file_hash

TAGS = ("D1", "D2")


def protocol(size):
    prior = task()
    source = {**prior["source"]}
    for path in ("curve.py", "curve_server.py"):
        source[path] = file_hash(BASE / path)
    return {
        **prior,
        "schema": "mh-task-size-v1",
        "size": size,
        "model": CATALOG[size],
        "size_protocol": digest(size_design(size)),
        "source": source,
        "order": list(TAGS),
        "arms": {"D": arguments("D")},
        "stop_mib": CATALOG[size]["stop_mib"],
    }


def validate_auto(size, cfg):
    validate_runtime("A", size, dict(cfg, mode="NONE", compilation=0, sizes=[]))
    if (
        cfg["mode"] != "FULL_AND_PIECEWISE"
        or cfg["compilation"] != 3
        or not cfg["sizes"]
    ):
        raise ValueError("unmatched automatic policy")


def campaign(run, size, surface):
    rows = []
    for tag in TAGS:
        raw = run(tag)
        if (raw["tag"], raw["size"], raw["config"], raw["surface"]) != (
            tag,
            size,
            "D",
            surface,
        ):
            raise ValueError("wrong automatic policy or model")
        validate_auto(size, raw["effective"])
        if (
            raw["hash"] != digest(cases())
            or raw["warm_hash"] != digest(cases(True))
            or raw["warm_n"] != WARM
        ):
            raise ValueError("prompt drift")
        if not (
            0 < raw["peak_mib"] < CATALOG[size]["stop_mib"]
            and raw["port_released"] is True
            and raw["group_released"] is True
            and raw["shutdown_warning"] is False
            and 0 <= raw["pre_mib"] <= 16
            and 0 <= raw["post_mib"] <= 16
            and 0 < raw["ready_s"] < raw["wall_s"] <= LIMIT_S + 20
            and raw["monitor_samples"] >= 2
            and raw["max_gpu_processes"] >= 1
        ):
            raise ValueError("unverified lifecycle")
        if (
            raw["queue_before"][0] != WARM
            or raw["queue_after"][0] != WARM + COUNT
            or raw["preemptions"] != [0, 0]
        ):
            raise ValueError("server counters changed")
        steps = raw["dispatch"]
        if (
            set(steps) != {"NONE", "PIECEWISE", "FULL"}
            or not steps["FULL"]
            or any(type(x) is not int or x < 0 for x in steps.values())
        ):
            raise ValueError("missing actual dispatch")
        values = measurements(raw["samples"], raw["elapsed_us"])
        if values["elapsed_s"] > raw["wall_s"] - raw["ready_s"] + 0.002:
            raise ValueError("inconsistent server lifetime")
        rows.append(
            {
                **values,
                **{
                    k: raw[k]
                    for k in (
                        "tag",
                        "effective",
                        "wall_s",
                        "ready_s",
                        "peak_mib",
                        "dispatch",
                    )
                },
                "sha256": digest(raw),
            }
        )
    if (
        rows[0]["effective"] != rows[1]["effective"]
        or rows[0]["prompt_token_hash"] != rows[1]["prompt_token_hash"]
    ):
        raise ValueError("between-visit drift")
    return {
        "surface": surface,
        "size": size,
        "rounds": rows,
        "completed": 2 * COUNT,
        "warm_requests": 2 * WARM,
        "trial_seconds": sum(x["wall_s"] for x in rows),
        "peak_mib": max(x["peak_mib"] for x in rows),
    }


async def request_run(port, token, receipt, start, size):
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
        warm, _ = await batch(session, extract, cases(True), C)
        before, c0, n0 = await snapshot(session)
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
            work = request_run(port, token, receipt, start, size)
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
        or meta["mode"] != "curve"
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
        raise ValueError("extra visits or inconsistent automatic-policy evidence")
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
            "mode": "curve",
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
            result = campaign(live, size, surface)
        except BaseException as exc:
            dump(out / "aborted.json", {"tag": current, "reason": type(exc).__name__})
            raise
    dump(out / "summary.json", result)
    return replay(out, size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    for name in ("run", "replay"):
        args = actions.add_parser(name)
        args.add_argument("--sizes", nargs="+", choices=SIZES, required=True)
        args.add_argument("--out", type=Path, required=True)
        if name == "run":
            args.add_argument("--gpu", type=int, required=True)
            args.add_argument("--models", type=Path, required=True)
    opts = p.parse_args()
    if [s for s in SIZES if s in opts.sizes] != opts.sizes:
        p.error("use distinct ascending sizes")
    devices = set()
    for size in opts.sizes:
        out = opts.out.absolute() / size
        if opts.action == "run":
            result = run(out, opts.models.absolute() / size, opts.gpu, size)
        else:
            result = replay(out, size)
        devices.add(read(out / "manifest.json")["device_tag"])
        if len(devices) != 1:
            raise ValueError("different cards in series")
        print("verified", size, "B", result["completed"], "timed requests", flush=True)


if __name__ == "__main__":
    main()
