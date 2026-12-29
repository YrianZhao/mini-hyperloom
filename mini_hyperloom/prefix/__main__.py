"""Offline ticket ordering. Every visit uses a separate private vLLM server."""

import argparse
from pathlib import Path

from ..serving.runner import read
from .design import SIZES
from .runner import replay, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "replay"):
        sub = actions.add_parser(name)
        sub.add_argument("--sizes", nargs="+", choices=SIZES, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if name == "run":
            sub.add_argument("--gpu", type=int, required=True)
            sub.add_argument("--models", type=Path, required=True)
    opts = parser.parse_args()
    if [s for s in SIZES if s in opts.sizes] != opts.sizes:
        parser.error("require distinct ascending model sizes")
    devices = set()
    for size in opts.sizes:
        out = opts.out.absolute() / size
        if opts.action == "run":
            result = run(out, opts.models.absolute() / size, opts.gpu, size)
        else:
            result = replay(out, size)
        devices.add(read(out / "manifest.json")["device_tag"])
        if len(devices) != 1:
            raise ValueError("changed physical GPU")
        print(
            "verified",
            size,
            "B",
            result["completed"],
            "timed",
            result["vetoes"] or "passed",
            flush=True,
        )


if __name__ == "__main__":
    main()
