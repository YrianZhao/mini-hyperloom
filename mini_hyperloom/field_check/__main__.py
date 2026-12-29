"""Run X/Y on unseen records or replay the archived records, without re-fitting."""

import argparse
from pathlib import Path

from .runner import replay, run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for command in ("run", "replay"):
        arg = actions.add_parser(command)
        arg.add_argument("--out", type=Path, required=True)
        if command == "run":
            arg.add_argument("--gpu", type=int, required=True)
            arg.add_argument("--model", type=Path, required=True)
    args = cli.parse_args()
    out = args.out.absolute()
    r = (
        replay(out)
        if args.action == "replay"
        else run(out, args.model.absolute(), args.gpu)
    )
    for row in r["rounds"]:
        x, y = row["variants"]["X"], row["variants"]["Y"]
        print(
            row["tag"],
            "correct",
            x["correct"],
            "->",
            y["correct"],
            "goodput",
            round(x["goodput"], 2),
            "->",
            round(y["goodput"], 2),
            "fixes",
            len(row["fixes"]),
            "regressions",
            len(row["new_errors"]),
        )


if __name__ == "__main__":
    main()
