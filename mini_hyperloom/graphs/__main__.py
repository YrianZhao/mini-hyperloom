"""Independent CUDA Graph ablation with fixed scheduler defaults."""

import argparse
from pathlib import Path

from .run import replay, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "validate"):
        cli = sub.add_parser(name)
        cli.add_argument("--gpu", type=int, required=True)
        cli.add_argument("--out", type=Path, required=True)
        cli.add_argument("--model", type=Path, required=True)
    offline = sub.add_parser("replay")
    offline.add_argument("out", type=Path)
    offline.add_argument("--html", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command == "replay":
        result = replay(out)
        if args.html:
            from .report import render

            render(out, result)
    else:
        result = run(out, args.model.resolve(), args.gpu, args.command == "smoke")
    if result:
        print(
            "Verified",
            len(result["rounds"]),
            "trials,",
            result["completed"],
            "timed completions",
        )
        print(
            "Recommendation",
            result["recommendation"],
            "paired gains (%)",
            {k: round(v, 2) for k, v in result["gain_pct"].items()},
            "vetoes",
            result["vetoes"],
        )


if __name__ == "__main__":
    main()
