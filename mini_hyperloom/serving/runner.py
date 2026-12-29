"""Persist append-only episodes, expose only complete releases, and replay on a CPU."""

from __future__ import annotations

import json
import os
import platform
import signal
from datetime import datetime, timezone
from importlib.metadata import version

from ..__main__ import dump, stable
from ..spec import digest, model_files
from .protocol import DEFAULT, contract


def read(path):
    return json.loads(path.read_text())


def replay(out, fault=None):
    from .judge import campaign

    meta = read(out / "manifest.json")
    spec = contract()
    if meta["contract"] != spec or meta["mode"] != "tune":
        raise ValueError("different protocol, source, or model")
    check_meta(meta)
    lines = iter((out / "rounds.jsonl").read_text().splitlines())

    def recorded(tag, label, mode):
        line = next(lines, None)
        if line is None:
            raise ValueError("missing trial " + tag)
        row = json.loads(line)
        if tag == "B2":
            if fault == "drop":
                row["workloads"]["mixed"]["samples"].pop()
            elif fault == "quality":
                row["answers"]["test"] = ["?"] * len(row["answers"]["test"])
            elif fault == "drift":
                row["surface"] = "changed"
        return row

    result = campaign(recorded, digest(spec))
    if next(lines, None) is not None:
        raise ValueError("extra trial")
    if not fault and stable(result) != stable(read(out / "summary.json")):
        raise ValueError("summary differs from replay")
    return result


def check_meta(meta):
    if any(
        meta["versions"].get(k) != v for k, v in meta["contract"]["versions"].items()
    ):
        raise ValueError("runtime differs from pinned versions")
    checks = meta["preflight"]
    if len(checks) != 3 or any(
        x["util_pct"] != 0 or not 0 <= x["used_mib"] <= 16 for x in checks
    ):
        raise ValueError("unverified preflight")
    if len({(x["name"], x["total_mib"], x["driver"]) for x in checks}) != 1:
        raise ValueError("device drift")


def run(out, model, gpu, smoke):
    from ..guard import lease
    from .launch import run_server

    spec = contract()
    if model_files(model) != spec["files"]:
        raise ValueError("unexpected model/tokenizer files")
    versions = {name: version(name) for name in spec["versions"]}
    if versions != spec["versions"]:
        raise ValueError("wrong environment: " + str(versions))
    out.mkdir(parents=True, exist_ok=False)
    surface = digest(spec)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    with lease(gpu) as card:
        meta = {
            "start": datetime.now(timezone.utc).isoformat(),
            "contract": spec,
            "mode": "smoke" if smoke else "tune",
            "versions": versions,
            "python": platform.python_version(),
            "preflight": list(card.snapshots),
        }
        check_meta(meta)
        dump(out / "manifest.json", meta)

        def live(tag, label, mode):
            print("starting", tag, label, mode, flush=True)
            try:
                raw = run_server(card, out, model, tag, label, mode, surface)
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
                        raw["peak_mib"],
                        "MiB",
                        raw["wall_s"],
                        "s",
                        flush=True,
                    )
                return raw
            except BaseException as exc:
                dump(out / "aborted.json", {"tag": tag, "reason": type(exc).__name__})
                raise

        if smoke:
            print(live("smoke", DEFAULT, "smoke"), flush=True)
            return
        from .judge import campaign

        result = campaign(live, surface)
    # No publication if the postflight check or an earlier trial failed.
    dump(out / "summary.json", result)
    return replay(out)
