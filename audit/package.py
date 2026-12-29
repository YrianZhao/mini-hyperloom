"""Whitelist the new audit layer and the frozen source release. Never package a working tree."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from integrity import HERE, ROOT, check_manifest, check_sources, require, sha

STATIC = """README.md fields.md index.html reader.css reader.js history.json source.sha256
integrity.py events.py reconcile.py checks.py guide.py outputs.py review.py package.py test_audit.py""".split()
DERIVED = ["catalogue.md"] + [
    "data/" + n
    for n in """studies.csv runs.csv batches.csv requests.csv probes.csv warm_rows.csv
memory.csv overlap.csv sensitivity.csv auxiliary.csv prompts.jsonl review.json reader.js""".split()
]
ALLOWED = sorted(STATIC + DERIVED)
TOP = "mini-hyperloom/"


def seal():
    """For generating a NEW edition only, after reviewing the source and generated changes."""
    check_sources()
    lines = []
    for name in ALLOWED:
        path = HERE / name
        require(
            path.resolve().is_relative_to(HERE)
            and path.is_file()
            and not path.is_symlink(),
            name + " absent or unsafe",
        )
        lines.append(f"{sha(path.read_bytes())}  {name}\n")
    path = HERE / "SHA256SUMS"
    require(not path.is_symlink(), "audit checksum path")
    path.write_text("".join(lines), encoding="utf-8")


def package(destination):
    original = check_sources()
    additions = check_manifest(HERE, "SHA256SUMS")
    require(
        sorted(additions) == ALLOWED, "audit manifest does not match the allowed files"
    )
    files = sorted(
        [
            *original,
            "SHA256SUMS",
            "audit/SHA256SUMS",
            *("audit/" + key for key in ALLOWED),
        ]
    )
    from review import review

    review()
    require(not destination.exists(), "use a new ZIP path")
    with zipfile.ZipFile(
        destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as z:
        for key in files:
            entry = zipfile.ZipInfo(TOP + key, (2026, 12, 28, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(
                entry,
                (ROOT / key).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    with zipfile.ZipFile(destination) as z:
        require(
            z.testzip() is None and z.namelist() == [TOP + key for key in files],
            "bad ZIP inventory",
        )
        for key in files:
            require(
                z.read(TOP + key) == (ROOT / key).read_bytes(),
                "archive mismatch " + key,
            )
    print(len(files), "members", sha(destination.read_bytes()), destination.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--seal", action="store_true", help="generate a new audit/SHA256SUMS"
    )
    action.add_argument(
        "--output", type=Path, help="new archive path, must not already exist"
    )
    args = p.parse_args()
    if args.seal:
        seal()
    else:
        package(args.output)
