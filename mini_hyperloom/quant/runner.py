"""A bounded local endpoint, per-visit measurement, and exact replay without a GPU."""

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
from ..goodput.runner import private_env, snapshot
from ..guard import lease, stop_group
from ..scale.models import identity
from ..scale.runner import check_card, pins
from ..serving.client import batch, completion
from ..serving.launch import observer
from ..serving.protocol import MODEL_ALIAS
from ..serving.runner import read
from ..spec import digest
from .capacity import BIG_KEY, estimate_large
from .design import (
    CONTEXT,
    MAX_S,
    SCREEN,
    TOKENS,
    loads,
    protocol,
    split,
    validate_runtime,
)
from .judge import campaign, schedule, select
from .models import LIMIT_MIB, verify_weights
from .workloads import FIXED, LIMITS, REGEX, fingerprint, tokens


async def numeric(session, i, ids, clock):
    payload = {
        "model": MODEL_ALIAS,
        "prompt": ids,
        "add_special_tokens": False,
        "temperature": 0,
        "max_tokens": 32,
        "structured_outputs": {"regex": REGEX},
    }
    start = clock()
    async with session.post("/v1/completions", json=payload) as resp:
        resp.raise_for_status()
        obj = await resp.json()
    end = clock()
    (choice,) = obj["choices"]
    answer = choice["text"]
    if (
        choice["finish_reason"] != "stop"
        or not re.fullmatch(REGEX, answer)
        or obj["usage"]["prompt_tokens"] != len(ids)
    ):
        raise ValueError("invalid stop, answer or input length")
    return [i, len(ids), obj["usage"]["completion_tokens"], start, end, answer]


def prepare_inputs(model, phase):
    data = {}
    for pool in ("warm", phase):
        data[pool] = {}
        for name in TOKENS[pool]:
            rows = tokens(model, pool, name)
            if fingerprint(rows) != TOKENS[pool][name]:
                raise ValueError("tokenizer produced different input IDs")
            data[pool][name] = rows
    return data


async def measure(
    addr, token, receipt, start, tag, key, prepared, smoke, context, client
):
    import aiohttp

    async with aiohttp.ClientSession(
        base_url=addr,
        headers={"Authorization": "Bearer " + token},
        trust_env=False,
        timeout=aiohttp.ClientTimeout(total=40),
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
        effective = read(receipt)
        validate_runtime(key, effective, context)
        if client is not None:
            if context == CONTEXT or smoke:
                raise ValueError("unexpected client in short-request trial")
            results = await client(session, tag, prepared)
            return {"ready_s": ready, "effective": effective, "batches": results}
        if context != CONTEXT:
            raise ValueError("long contexts require the serial client")
        results = {}
        for name in ("batch", "route") if smoke else loads(tag):
            c = LIMITS[name]
            fn = completion if name in FIXED else numeric
            warm = prepared["warm"][name]
            if smoke:
                rows, _ = await batch(session, fn, warm[:2], 2)
                results[name] = len(rows)
                continue
            prompts = prepared[split(tag)][name]
            await batch(session, fn, warm, c)
            before, d0, p0 = await snapshot(session)
            rows, elapsed = await batch(session, fn, prompts, c)
            after, d1, p1 = await snapshot(session)
            results[name] = {
                "load": name,
                "concurrency": c,
                "warm_n": len(warm),
                "warm_encoded": digest(warm),
                "encoded": digest(prompts),
                "elapsed_us": elapsed,
                "samples": rows,
                "queue_before": before,
                "queue_after": after,
                "preemptions": [p0, p1],
                "dispatch": {k: d1[k] - d0[k] for k in d0},
            }
        return {"ready_s": ready, "effective": effective, "batches": results}


def check_usage(leader, used, pids, key):
    if not 0 <= used < LIMIT_MIB[key]:
        raise RuntimeError("sampling stop reached or unknown GPU memory")
    for pid in pids:
        try:
            if os.getpgid(pid) != leader or os.getsid(pid) != leader:
                raise RuntimeError("other GPU process, releasing this job")
        except OSError as err:
            raise RuntimeError("GPU process ownership uncertain") from err


async def supervise(proc, observe, work, key):
    task = asyncio.create_task(work)
    end = time.monotonic() + MAX_S
    peak = checks = jobs = 0
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}, see private log")
            used, pids = observe()
            check_usage(proc.pid, used, pids, key)
            peak = max(peak, used)
            jobs = max(jobs, len(pids))
            checks += 1
            if time.monotonic() >= end:
                raise TimeoutError("local quantization experiment timed out")
            if task.done():
                return dict(
                    task.result(),
                    peak_mib=round(peak, 3),
                    monitor_samples=checks,
                    max_gpu_processes=jobs,
                )
            await asyncio.wait([task], timeout=0.1)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def run_visit(
    card,
    out,
    profile,
    folder,
    initial,
    surface,
    tag,
    encoded,
    smoke,
    *,
    context=CONTEXT,
    client=None,
    contract=protocol,
):
    def check_source():
        if identity(folder) != initial or digest(contract()) != surface:
            raise ValueError("unexpected file or code change")

    check_source()
    token = secrets.token_urlsafe(32)
    observe = observer(card.uuid)
    receipt = out / (tag + ".effective.json")
    worker = out / (tag + ".worker.json")
    logpath = out / (tag + ".log")
    with socket.socket() as sock, logpath.open("x") as log:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
        fd = sock.fileno()
        job = {
            "model": str(folder),
            "fd": fd,
            "key": profile,
            "receipt": str(receipt),
            "context": context,
        }
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.quant.server",
            json.dumps(job),
        ]
        env = dict(private_env(card, out, token, tag), MH_QUANT_RECEIPT=str(worker))
        pre = card.check()
        start = time.monotonic()
        proc = subprocess.Popen(
            args,
            start_new_session=True,
            pass_fds=(fd,),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            sock.close()
            work = measure(
                f"http://{host}:{port}",
                token,
                receipt,
                start,
                tag,
                profile,
                encoded,
                smoke,
                context,
                client,
            )
            record = asyncio.run(supervise(proc, observe, work, profile))
            proc.terminate()
            proc.wait(timeout=15)
        finally:
            try:
                stop_group(proc)
            finally:
                post = card.released()
        with socket.socket() as check:
            check.settimeout(0.5)
            if check.connect_ex((host, port)) == 0:
                raise RuntimeError("local port still serving")
        check_source()
        if read(worker) != record["effective"]["worker"]:
            raise ValueError("worker receipt and controller disagree")
        logged = logpath.read_text(errors="replace")
        peaks = re.findall(r"MH_TORCH_PEAK_RESERVED\s+(\d+)", logged)
        if len(peaks) != 1:
            raise RuntimeError("worker peak-reservation receipt missing")
        return dict(
            record,
            tag=tag,
            key=profile,
            surface=surface,
            torch_peak_bytes=int(peaks[0]),
            pre_mib=pre["used_mib"],
            post_mib=post["used_mib"],
            port_released=True,
            group_released="MH_SINGLE_CARD_GROUP_RELEASED" in logged,
            shutdown_warning="destroy_process_group" in logged
            or "WARNING: process group" in logged,
            wall_s=round(time.monotonic() - start, 3),
        )


def host(meta):
    check_card(meta)
    return (meta["device_tag"], meta["python"], meta["preflight"][0]["driver"])


def pilots_on_one_device(root):
    studies = {k: replay(root, k) for k in SCREEN}
    hosts = {host(read(root / k / "manifest.json")) for k in SCREEN}
    if len(hosts) != 1:
        raise ValueError("32B pilots did not run on the same card and software")
    return studies, hosts.pop()


def screening(root):
    studies, machine = pilots_on_one_device(root)
    return select(studies), machine


def headroom(root):
    studies, machine = pilots_on_one_device(root)
    return estimate_large(studies), machine


def replay(root, key):
    folder = root / key
    spec = protocol()
    meta = read(folder / "manifest.json")
    if (
        meta["contract"] != spec
        or meta["mode"] != "quant"
        or meta["study"] != key
        or (folder / "aborted.json").exists()
    ):
        raise ValueError("wrong study, protocol or source")
    card = host(meta)
    choice = None
    if key == "confirm":
        choice, expected = screening(root)
        if card != expected:
            raise ValueError("confirmation device differs from pilot")
    forecast = None
    if key == BIG_KEY:
        forecast, expected = headroom(root)
        if card != expected or not forecast["eligible"]:
            raise ValueError("large checkpoint not cleared for this device")
    if meta["capacity"] != forecast:
        raise ValueError("capacity projection mismatch")
    if meta["selection"] != choice:
        raise ValueError("candidate changed after screening")
    lines = iter((folder / "rounds.jsonl").read_text().splitlines())

    def recorded(tag, profile):
        line = next(lines, None)
        if not line:
            raise ValueError("incomplete measurement")
        return json.loads(line)

    result = campaign(recorded, key, digest(spec), choice)
    if next(lines, None) is not None or stable(result) != stable(
        read(folder / "summary.json")
    ):
        raise ValueError("extra visit or inconsistent evidence")
    return result


def run(root, key, models, gpu, smoke=False):
    os.umask(0o077)
    root, models = root.absolute(), models.absolute()
    if root == models or root.is_symlink() or models.is_symlink():
        raise ValueError("use two distinct private directories")
    study = root / key
    if study.exists() or study.is_symlink():
        raise FileExistsError(study)
    versions = {k: version(k) for k in pins()}
    if (
        versions != pins()
        or sys.version_info[:2] != (3, 10)
        or "PROMETHEUS_MULTIPROC_DIR" in os.environ
    ):
        raise ValueError("need clean, pinned Python 3.10 environment")
    choice = expected = forecast = None
    if key == BIG_KEY:
        forecast, expected = headroom(root)
        if not forecast["eligible"]:
            raise ValueError("insufficient measured headroom for 72B")
    if key == "confirm":
        if smoke:
            raise ValueError("smoke only supports one profile")
        choice, expected = screening(root)
    spec = protocol()
    surface = digest(spec)
    phase = "hold" if choice else "pilot"
    checked = {}
    prepared = {}
    for profile in dict.fromkeys(p for t, p in schedule(key, choice)):
        print("Verifying", profile, "before GPU lease", flush=True)
        checked[profile] = verify_weights(profile, models / profile)
        prepared[profile] = prepare_inputs(models / profile, phase)
    study.mkdir(parents=True, mode=0o700)

    def interrupt(sig, frame):
        raise KeyboardInterrupt(f"interrupted: {sig}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    with lease(gpu) as card:
        meta = {
            "contract": spec,
            "study": key,
            "mode": "smoke" if smoke else "quant",
            "selection": choice,
            "capacity": forecast,
            "versions": {k: versions[k] for k in spec["versions"]},
            "environment": versions,
            "start": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "preflight": list(card.snapshots),
            "device_tag": digest(["mini-hyperloom-size-v1", card.uuid])[:16],
        }
        actual = host(meta)
        if expected is not None and expected != actual:
            raise ValueError("confirmation must be on the pilot card")
        dump(study / "manifest.json", meta)

        def live(tag, profile):
            print("Starting", tag, profile, flush=True)
            row = run_visit(
                card,
                study,
                profile,
                models / profile,
                checked[profile],
                surface,
                tag,
                prepared[profile],
                smoke,
            )
            with (study / "rounds.jsonl").open("a") as f:
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
                f.flush()
                os.fsync(f.fileno())
            print(
                "Finished",
                tag,
                profile,
                round(row["peak_mib"] / 1024, 3),
                "GiB",
                row["wall_s"],
                "s",
                row["effective"]["worker"]["kernel"],
                "post",
                row["post_mib"],
                flush=True,
            )
            return row

        try:
            if smoke:
                raw = live("S1", key)
                if (
                    raw["batches"] != {"batch": 2, "route": 2}
                    or not raw["group_released"]
                    or raw["shutdown_warning"]
                ):
                    raise ValueError("smoke verification failed")
                print("Smoke passed; omitted from timed totals")
                return None
            result = campaign(live, key, surface, choice)
        except BaseException as exc:
            dump(study / "aborted.json", {"reason": type(exc).__name__})
            raise
    dump(study / "summary.json", result)
    return replay(root, key)
