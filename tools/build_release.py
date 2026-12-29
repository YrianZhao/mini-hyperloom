"""Package the files listed in the two reviewed manifests, without crawling the worktree."""

# ruff: noqa: E402  # The standalone entry point loads the sibling audit module.

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))

from integrity import require, sha, validate_evidence
from package import package, seal
from review import review


def refresh(additions):
    """Re-hash listed files after review. Never re-baseline frozen measurements."""
    source = ROOT / "SHA256SUMS"
    pointer = ROOT / "audit/source.sha256"
    for path in (source, pointer):
        require(path.resolve() == path, "linked inventory path")
    names = [row.split("  ", 1)[1] for row in source.read_text().splitlines()]
    names.extend(additions)
    entries = {}
    for name in sorted(names):
        path = ROOT / name
        require(
            name not in entries
            and path == path.resolve()
            and path.is_file()
            and path.is_relative_to(ROOT)
            and path.relative_to(ROOT).as_posix() == name
            and name != "SHA256SUMS"
            and not name.startswith(("audit/", ".git/", "runs/", "models/"))
            and not any(c in name for c in "\r\n\\"),
            f"invalid or repeated path: {name}",
        )
        entries[name] = sha(path.read_bytes())
    validate_evidence(entries)
    data = "".join(f"{value}  {name}\n" for name, value in entries.items()).encode()
    source.write_bytes(data)
    pointer.write_text(sha(data) + "\n")
    review(write=True)
    seal()
    review()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", nargs="?", type=Path, help="a new ZIP outside the repository"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="refresh metadata in place"
    )
    parser.add_argument(
        "--add", action="append", default=[], help="explicit repo-relative file"
    )
    args = parser.parse_args()
    if args.refresh == bool(args.output) or (args.add and not args.refresh):
        parser.error("give an output path or --refresh [--add PATH]")
    subprocess.run(
        [sys.executable, "-B", "-S", "-m", "mini_hyperloom.verify"],
        cwd=ROOT,
        check=True,
    )
    if args.refresh:
        refresh(args.add)
    else:
        dest = args.output.absolute()
        if dest.suffix != ".zip" or dest.resolve().is_relative_to(ROOT):
            parser.error("choose a new .zip outside the repository")
        package(dest)


if __name__ == "__main__":
    main()
