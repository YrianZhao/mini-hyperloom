"""Fail closed if conversion disagrees for any fused projection or packed zero point."""

from __future__ import annotations

import argparse
import os
import platform
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from ..__main__ import dump
from ..goodput.runner import private_env
from ..guard import lease, stop_group
from ..quant.design import protocol
from ..quant.models import PROFILES, verify_weights
from ..quant.runner import check_usage, host
from ..scale.models import identity
from ..scale.runner import pins
from ..serving.launch import observer
from ..serving.runner import read
from ..spec import digest, file_hash
from .layout import MODULE_SHA, SUPPORTED, packed_bytes, shapes
from .oracle import TINY

LIMIT = 8192
TIMEOUT = 420
HERE = Path(__file__).resolve().parent


def spec(key):
    base = protocol()
    return {
        "schema": "mh-pack-check-v1",
        "key": key,
        "vllm_converter": MODULE_SHA,
        "quant": digest(base),
        "versions": {**base["versions"], "triton": pins()["triton"]},
        "sources": {
            f: file_hash(HERE / f)
            for f in ("__init__.py", "kernels.py", "layout.py", "oracle.py", "proof.py")
        },
        "stop_mib": LIMIT,
        "timeout_s": TIMEOUT,
        "columns": [
            "layer",
            "group",
            "k",
            "n",
            "reference_peak_extra_bytes",
            "tiled_peak_extra_bytes",
            "qweight_equal",
            "qzeros_equal",
        ],
    }


def machine(card, contract, study, mode):
    versions = {k: version(k) for k in pins()}
    if (
        versions != pins()
        or sys.version_info[:2] != (3, 10)
        or "PROMETHEUS_MULTIPROC_DIR" in os.environ
    ):
        raise ValueError("device run requires the pinned environment")
    result = {
        "mode": mode,
        "contract": contract,
        "study": study,
        "environment": versions,
        "versions": {k: versions[k] for k in contract["versions"]},
        "start": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "preflight": list(card.snapshots),
        "device_tag": digest(["mini-hyperloom-size-v1", card.uuid])[:16],
    }
    host(result)
    return result


def handlers():
    def stop(sig, frame):
        raise KeyboardInterrupt(f"interrupted: {sig}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)


def location(root, key):
    if key not in SUPPORTED:
        raise ValueError("unsupported model")
    return root / ("proof-" + key.split("-")[0])


def evaluate(key, result):
    expected = [
        (i, g, k, n)
        for i in range(PROFILES[key]["layers"])
        for g, (k, n) in shapes(key).items()
    ]
    tests = result["tiny"]
    rows = result["rows"]
    if (
        [tuple(r[:2]) for r in tests] != list(TINY)
        or [tuple(r[:4]) for r in rows] != expected
        or any(len(r) != 6 for r in tests)
        or any(len(r) != 8 for r in rows)
    ):
        raise ValueError("incomplete coverage of the model")
    for row in tests + rows:
        k, n, x, y, e1, e2 = row[-6:]
        if (
            e1 is not True
            or e2 is not True
            or any(type(v) is not int for v in (k, n, x, y))
            or min(x, y) < (k + k // 128) * n // 2
            or max(x, y) >= LIMIT * 2**20
        ):
            raise ValueError("layout mismatch or incorrect allocator receipt")
    if sum((r[2] + r[2] // 128) * r[3] // 2 for r in rows) != packed_bytes(key):
        raise ValueError("missing packed data")
    if (
        not 0 <= result["pre_mib"] <= 16
        or not 0 <= result["post_mib"] <= 16
        or not 0 < result["peak_mib"] < LIMIT
        or result["monitor_samples"] < 2
        or not 0 < result["wall_s"] <= TIMEOUT + 15
        or result["group_released"] is not True
        or result["released"] is not True
    ):
        raise ValueError("unsafe or incomplete oracle run")
    return {
        "n": len(rows),
        "tiny": len(tests),
        "bytes": packed_bytes(key),
        "reference_max": max(r[4] for r in rows),
        "tiled_max": max(r[5] for r in rows),
        "trace": digest(result),
    }


def verify(root, key):
    p = location(root, key)
    meta = read(p / "manifest.json")
    if (
        meta["contract"] != spec(key)
        or meta["mode"] != "bitcheck"
        or meta["study"] != p.name
        or (p / "aborted.json").exists()
    ):
        raise ValueError("bad parity manifest")
    raw = read(p / "proof.json")
    if raw["surface"] != digest(meta["contract"]):
        raise ValueError("changed parity inputs")
    return evaluate(key, raw), host(meta)


def run(root, key, models, gpu):
    os.umask(0o077)
    if root.is_symlink() or models.is_symlink() or root.resolve() == models.resolve():
        raise ValueError("private folders required")
    path = location(root.absolute(), key)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    folder = models.absolute() / key
    contract = spec(key)
    print("Verifying pinned checkpoint before oracle", key, flush=True)
    checked = verify_weights(key, folder)
    path.mkdir(mode=0o700, parents=True)
    handlers()
    with lease(gpu) as card:
        meta = machine(card, contract, path.name, "bitcheck")
        dump(path / "manifest.json", meta)
        receipt = path / "raw.json"
        env = private_env(card, path, secrets.token_urlsafe(32), "parity")
        observe = observer(card.uuid)
        start = time.monotonic()
        peak = checks = 0
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.repack.oracle",
            key,
            str(folder),
            str(receipt),
        ]
        try:
            with (path / "parity.log").open("x") as output:
                before = card.check()
                proc = subprocess.Popen(
                    args,
                    start_new_session=True,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                )
                try:
                    while proc.poll() is None:
                        used, pids = observe()
                        check_usage(proc.pid, used, pids, key)
                        if used >= LIMIT:
                            raise RuntimeError("oracle memory limit")
                        if time.monotonic() - start > TIMEOUT:
                            raise TimeoutError("oracle timeout")
                        peak = max(peak, used)
                        checks += 1
                        time.sleep(0.10)
                    if proc.returncode:
                        raise RuntimeError("oracle failed, see private log")
                finally:
                    try:
                        stop_group(proc)
                    finally:
                        after = card.released()
            if identity(folder) != checked or spec(key) != contract:
                raise ValueError("checkpoint or code change")
            raw = dict(
                read(receipt),
                pre_mib=before["used_mib"],
                post_mib=after["used_mib"],
                peak_mib=peak,
                monitor_samples=checks,
                wall_s=round(time.monotonic() - start, 3),
                surface=digest(contract),
                released=True,
            )
            evaluate(key, raw)
            dump(path / "proof.json", raw)
        except BaseException as exc:
            dump(path / "aborted.json", {"reason": type(exc).__name__})
            raise
    return verify(root, key)[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=SUPPORTED)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--gpu", type=int)
    args = p.parse_args()
    if args.models is None and args.gpu is None:
        print(verify(args.out, args.key)[0])
    elif args.models is not None and args.gpu is not None:
        print(run(args.out, args.key, args.models, args.gpu))
    else:
        p.error("use both --models and --gpu to run the parity check")
