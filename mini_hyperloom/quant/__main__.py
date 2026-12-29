"""Mini-Hyperloom. Single-card W4A16 / W8A16 deployment and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .design import budget
from .models import PROFILES, weight_bytes
from .runner import headroom, replay, run, screening


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("plan")
    commands.add_parser("select").add_argument("--out", type=Path, required=True)
    commands.add_parser("headroom").add_argument("--out", type=Path, required=True)
    for action in ("smoke", "run", "replay"):
        cli = commands.add_parser(action)
        keys = (
            tuple(PROFILES)
            if action == "smoke"
            else tuple(k for k in PROFILES if not k.startswith("0.5-")) + ("confirm",)
        )
        cli.add_argument("key", choices=keys)
        cli.add_argument("--out", type=Path, required=True)
        if action != "replay":
            cli.add_argument("--models", type=Path, required=True)
            cli.add_argument("--gpu", type=int, required=True)
    opt = p.parse_args()
    if opt.action == "plan":
        print("     key  files GiB   KV KiB/token   stop GiB   smoke only")
        for k in PROFILES:
            info = budget(k)
            print(
                f"{k:>8}  {weight_bytes(k) / 2**30:>9.3f}   {info['kv_bytes_per_token'] // 1024:>12}   {info['stop_mib'] / 1024:>8.1f}   {k.startswith('0.5-')}"
            )
        return
    if opt.action == "headroom":
        print(json.dumps(headroom(opt.out)[0], indent=2))
        return
    if opt.action == "select":
        print(json.dumps(screening(opt.out)[0], indent=2))
        return
    if opt.action == "replay":
        r = replay(opt.out, opt.key)
    else:
        r = run(opt.out, opt.key, opt.models, opt.gpu, opt.action == "smoke")
    if r:
        print(opt.key, r["completed"], "timed requests,", len(r["rounds"]), "starts")
        for row in r["rounds"]:
            jobs = row["batches"]
            print(
                row["tag"],
                row["key"],
                round(jobs["batch"]["tps"], 2),
                "tok/s",
                jobs["route"]["n_right"],
                "/",
                jobs["route"]["n"],
                "routes",
                round(jobs["route"]["goodput"], 2),
                "on-time/s",
                jobs["stock"]["n_right"],
                "/",
                jobs["stock"]["n"],
                "inventory",
            )
        if "passed" in r:
            print(
                "Routing recommendation",
                r["selection"]["winner"] if r["passed"] else "keep reference",
            )


if __name__ == "__main__":
    main()
