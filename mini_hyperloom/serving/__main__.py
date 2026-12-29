"""Run or replay an NVIDIA vLLM HTTP campaign."""

from __future__ import annotations

import argparse
from pathlib import Path

from .runner import replay, run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="command", required=True)
    for name in ("smoke", "tune"):
        p = modes.add_parser(name)
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--gpu", type=int, required=True)
        p.add_argument("--out", type=Path, required=True)
    off = modes.add_parser("replay")
    off.add_argument("out", type=Path)
    extra = off.add_mutually_exclusive_group()
    extra.add_argument("--inject", choices=("drop", "quality", "drift"))
    extra.add_argument("--html", action="store_true")
    args = cli.parse_args()
    out = args.out.resolve()
    if args.command != "replay":
        result = run(out, args.model.resolve(), args.gpu, args.command == "smoke")
        if not result:
            return
    else:
        result = replay(out)
    print(
        "Verified", len(result["rounds"]), "trials; timed requests", result["completed"]
    )
    print(
        "Recommendation",
        result["recommendation"],
        "vs default | paired gains (%)",
        {k: round(v, 2) for k, v in result["gain_pct"].items()},
    )
    print("Decision basis", result["vetoes"] or ["passed all gates"])
    if getattr(args, "inject", None):
        print("SIMULATION ONLY", args.inject)
        changed = replay(out, args.inject)
        print(changed["recommendation"], changed["vetoes"])
    if getattr(args, "html", False):
        from .report import render

        render(out, result)
        print(out / "report.html")


if __name__ == "__main__":
    main()
