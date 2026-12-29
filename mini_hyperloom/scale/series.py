"""Run an ordered list of independent one-card studies, never hold a GPU for downloading."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..serving.runner import read
from .models import CATALOG, SIZES, SOURCES, fetch, kv_bytes_per_token
from .runner import replay, run
from .tables import read_series


def ordered(sizes):
    picked = tuple(sizes)
    if not picked or picked != tuple(s for s in SIZES if s in picked):
        raise ValueError("use a nonempty, ascending list of distinct sizes")
    return picked


def show(sizes):
    for s in ordered(sizes):
        model = CATALOG[s]
        total = sum(item["bytes"] for item in model["files"].values())
        print(
            f"{s:>3}B  {total / 2**30:6.2f} GiB files  "
            f"{kv_bytes_per_token(s) // 1024:3} KiB KV/token  "
            f"{model['stop_mib'] / 1024:2.0f} GiB stop  {model['repository']}"
        )
    print(len(sizes) * 9, "fresh starts,", len(sizes) * 3456, "timed requests")


def execute(sizes, root, models, gpu, source=None, resume=False):
    sizes = ordered(sizes)
    if root.is_symlink() or models.is_symlink() or root.resolve() == models.resolve():
        raise ValueError("use distinct, dedicated model and run folders")
    existing = []
    for s in sizes:
        location = root / s
        if location.is_symlink():
            raise ValueError("linked run folder")
        if location.exists():
            if not resume:
                raise FileExistsError(location)
            if sizes[len(existing)] != s or not (location / "summary.json").is_file():
                raise ValueError("cannot resume a partial or out-of-order study")
            replay(location, s)
            existing.append(s)
    if existing:
        read_series(root, tuple(existing))
    for i, s in enumerate(sizes):
        if s in existing:
            print(s, "B already verified")
            continue
        if source:
            fetch(s, models / s, source)
        run(root / s, models / s, gpu, s, False)
        if (
            i
            and read(root / s / "manifest.json")["device_tag"]
            != read(root / sizes[0] / "manifest.json")["device_tag"]
        ):
            raise ValueError("device changed during the study")
    return read_series(root, sizes)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for command in ("plan", "run", "check"):
        parser = actions.add_parser(command)
        parser.add_argument("--sizes", nargs="+", choices=SIZES, required=True)
        if command != "plan":
            parser.add_argument("--out", type=Path, required=True)
        if command == "run":
            parser.add_argument("--gpu", type=int, required=True)
            parser.add_argument("--models", type=Path, required=True)
            parser.add_argument(
                "--source",
                choices=SOURCES,
                help="fetch and verify public files if absent",
            )
            parser.add_argument(
                "--resume", action="store_true", help="allow a verified prefix only"
            )
    args = cli.parse_args()
    sizes = ordered(args.sizes)
    show(sizes)
    if args.action == "run":
        execute(
            sizes,
            args.out.absolute(),
            args.models.absolute(),
            args.gpu,
            args.source,
            args.resume,
        )
    if args.action == "check":
        result = read_series(args.out, sizes)
        print(
            "Verified", sum(r["completed"] for r in result.values()), "timed requests"
        )


if __name__ == "__main__":
    main()
