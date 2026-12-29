"""Search and verify client concurrency for 7B at a fixed service budget."""

import argparse
from pathlib import Path

from .runner import replay, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    for name in ("run", "replay"):
        cmd = actions.add_parser(name)
        cmd.add_argument("--out", type=Path, required=True)
        if name == "run":
            cmd.add_argument("--gpu", type=int, required=True)
            cmd.add_argument("--model", type=Path, required=True)
    opts = p.parse_args()
    if opts.action == "run":
        r = run(opts.out.absolute(), opts.model.absolute(), opts.gpu)
    else:
        r = replay(opts.out.absolute())
    print("Verified", r["completed"], "timed", r["winner"], r["vetoes"] or "passed")
    for c, obs in r["validation"].items():
        print(
            c,
            "concurrent",
            round(obs["goodput"], 3),
            "timely and correct/s",
            round(obs["p95_ms"], 2),
            "ms P95",
            obs["correct"],
            "correct",
        )


if __name__ == "__main__":
    main()
