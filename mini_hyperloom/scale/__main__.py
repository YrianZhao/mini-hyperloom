"""Run one cold-start scale experiment or replay it on a CPU."""

import argparse
from pathlib import Path

from .models import SIZES
from .runner import replay, run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for name in ("smoke", "run", "replay"):
        action = actions.add_parser(name)
        action.add_argument("size", choices=SIZES)
        action.add_argument("--out", type=Path, required=True)
        if name != "replay":
            action.add_argument("--model", type=Path, required=True)
            action.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    out = args.out.absolute()
    if args.action == "replay":
        r = replay(out, args.size)
    else:
        r = run(out, args.model.absolute(), args.gpu, args.size, args.action == "smoke")
    if r:
        print("Verified", r["size"], "B", r["completed"], "timed requests")
        for k, v in r["contrasts"].items():
            print(
                k,
                "vs A",
                f"{v['gain_pct']['main']:+.2f}%",
                "PASS" if v["passed"] else v["vetoes"],
            )


if __name__ == "__main__":
    main()
