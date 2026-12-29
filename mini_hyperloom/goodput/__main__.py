"""Run an independent 1.5B ticket goodput experiment, or replay the measured records."""

import argparse
from pathlib import Path

from .runner import replay, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    for k in ("smoke", "run", "replay"):
        a = actions.add_parser(k)
        a.add_argument("--out", required=True, type=Path)
        if k != "replay":
            a.add_argument("--model", required=True, type=Path)
            a.add_argument("--gpu", required=True, type=int)
    args = p.parse_args()
    out = args.out.absolute()
    if args.action == "replay":
        r = replay(out)
    else:
        r = run(out, args.model.absolute(), args.gpu, args.action == "smoke")
    if r:
        for name, arm in r["arms"].items():
            print(
                name,
                f"{arm['goodput']:.2f} correct & timely per second, {arm['p95_ms']:.2f} ms P95, {arm['right']}/{arm['n']} correct",
            )


if __name__ == "__main__":
    main()
