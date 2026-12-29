"""Run, smoke-test or replay an experiment."""

from __future__ import annotations

import argparse
import json
import signal
from datetime import datetime, timezone
from pathlib import Path

from .report import render
from .search import campaign, measure
from .spec import LOADS, ROOT, WEIGHTS_SHA256, contract, digest, knobs, model_files


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def reconstruct(out, fault=None):
    meta = json.loads((out / "manifest.json").read_text())
    exp = meta["contract"]
    if exp["files"]["model.safetensors"] != WEIGHTS_SHA256 or exp != contract(
        exp["files"]
    ):
        raise ValueError("unknown experiment contract")
    surface = digest(exp)
    records = iter((out / "rounds.jsonl").read_text().splitlines())

    def recorded(tag, config, final):
        line = next(records, None)
        if not line:
            raise ValueError("incomplete trace at " + tag)
        raw = json.loads(line)
        if raw["surface"] != surface:
            raise ValueError("inconsistent surface fingerprint")
        if tag == "final-b2" and fault == "drop":
            raw["workloads"]["holdout"]["samples"].pop()
        if tag == "final-b2" and fault == "quality":
            raw["answers"] = ["?"] * 20
        return raw

    result = campaign(recorded)
    if next(records, None) is not None:
        raise ValueError("extra records")
    return result


def stable(obj):
    # Allow last-bit differences in statistics.stdev across Python minor versions.
    if isinstance(obj, float):
        return round(obj, 10)
    if isinstance(obj, dict):
        return {k: stable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [stable(x) for x in obj]
    return obj


def replay(out, fault=None, html=False):
    result = reconstruct(out)
    if stable(result) != stable(json.loads((out / "summary.json").read_text())):
        raise ValueError("summary does not match recomputed decisions")
    print(
        "Replay OK:",
        result["recommendation"],
        "gains (%)",
        result["gain_pct"],
        "vetoes",
        result["vetoes"],
    )
    if fault:
        if result["locked"] == ROOT:
            raise ValueError("no final evaluation to perturb")
        changed = reconstruct(out, fault)
        print(
            "SIMULATION ONLY", fault, "=>", changed["recommendation"], changed["vetoes"]
        )
        return changed
    if html:
        render(out, result)
        print(out / "report.html")
    return result


def run(out, model, gpu, smoke):
    from .guard import lease

    exp = contract(model_files(model))
    surface = digest(exp)
    out.mkdir(parents=True, exist_ok=False)

    def stop(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    with lease(gpu) as card:
        dump(
            out / "manifest.json",
            {
                "start": datetime.now(timezone.utc).isoformat(),
                "contract": exp,
                "preflight": card.snapshots,
                "mode": "smoke" if smoke else "tune",
            },
        )

        def live(tag, config, final):
            knobs(config)
            print(tag, config, "starting", flush=True)
            job = {
                "tag": tag,
                "config": config,
                "model": str(model),
                "surface": surface,
                "loads": list(LOADS) if final else ["tune"],
            }
            raw = card.worker(job, out)
            with (out / "rounds.jsonl").open("a") as f:
                print(json.dumps(raw, allow_nan=False, separators=(",", ":")), file=f)
            row = measure(raw, final)
            print(
                tag,
                row["tune"],
                "quality",
                row["score"],
                "MiB",
                raw["peak_mib"],
                flush=True,
            )
            return raw

        if smoke:
            live("smoke", ROOT, False)
            return
        result = campaign(live)
    dump(out / "summary.json", result)
    replay(out, html=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="command", required=True)
    offline = modes.add_parser("replay")
    offline.add_argument("out", type=Path)
    extra = offline.add_mutually_exclusive_group()
    extra.add_argument("--html", action="store_true", help="write offline report.html")
    extra.add_argument(
        "--inject",
        choices=("drop", "quality"),
        help="simulate a final-round failure in memory",
    )
    for name in ("smoke", "tune"):
        sub = modes.add_parser(name)
        sub.add_argument("--gpu", type=int, required=True)
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "replay":
        replay(args.out, args.inject, args.html)
    else:
        run(args.out.resolve(), args.model.resolve(), args.gpu, args.command == "smoke")


if __name__ == "__main__":
    main()
