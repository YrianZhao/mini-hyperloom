"""Build a two-phase archive from reviewed inventories only."""

from __future__ import annotations

import argparse
import os
import tempfile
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


# Covers every measured file and derived report in the original Phase II export.
# These four newly published protocols are reviewed source documents.
PROTOCOLS = {
    "night/plans/30-本轮登记.md",
    "night/plans/32-模型决策与交叉复验.md",
    "night/plans/33-同卡对照与规模.md",
    "night/plans/35-难度与稳健性.md",
}
PHASE2_EVIDENCE = "98358fec35eca8081b2e41e7609e6525d84f6e332487d8ee3cbbb225f864e525"


def validate_phase2(entries):
    frozen = "".join(
        f"{entries[name]}  {name}\n"
        for name in sorted(entries)
        if name.startswith(("night/", "pilot/night/")) and name not in PROTOCOLS
    )
    require(sha(frozen.encode()) == PHASE2_EVIDENCE, "Phase II measurements changed")
    require(PROTOCOLS <= entries.keys(), "missing collection protocol")
    for name in entries:
        if name in PROTOCOLS or name.startswith(("night/", "pilot/night/")):
            continue
        path = Path(name)
        require(
            path.parent.as_posix() in (".", "mh2", "tests", "pilot/tests")
            and not path.name.startswith(".")
            and path.suffix in (".md", ".py", ".cjs", ".html", ".sh"),
            "unexpected Phase II source " + name,
        )


def inventory():
    original = check_sources()
    additions = check_manifest(HERE, "SHA256SUMS")
    require(sorted(additions) == ALLOWED, "unexpected audit inventory")
    pin = original.get("v2/SHA256SUMS")
    require(pin and ".github/workflows/phase2.yml" in original, "missing Phase II pin or workflow")
    for path in (ROOT / "SHA256SUMS", HERE / "SHA256SUMS", ROOT / "v2/SHA256SUMS"):
        require(path.resolve() == path, "linked inventory")
    phase2 = check_manifest(ROOT / "v2", "SHA256SUMS", pin)
    validate_phase2(phase2)
    files = dict(original)
    for key, digest in [
        ("SHA256SUMS", sha((ROOT / "SHA256SUMS").read_bytes())),
        ("audit/SHA256SUMS", sha((HERE / "SHA256SUMS").read_bytes())),
        *(("audit/" + k, h) for k, h in additions.items()),
        *(("v2/" + k, h) for k, h in phase2.items()),
    ]:
        require(key not in files, "duplicate archive path " + key)
        files[key] = digest
    return dict(sorted(files.items()))


def package(destination):
    from review import review

    destination = Path(destination).absolute()
    require(destination.suffix == ".zip" and not destination.resolve().is_relative_to(ROOT),
            "choose a new ZIP outside the repository")
    require(not destination.exists() and not destination.is_symlink(), "use a new ZIP path")
    files = inventory()
    review()
    # Link only a complete, verified archive. Never replace a pre-existing path.
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temp = Path(folder) / "release.zip"
        with zipfile.ZipFile(temp, "x") as z:
            for key, digest in files.items():
                path = ROOT / key
                require(path.resolve() == path, "linked archive input " + key)
                body = path.read_bytes()
                require(sha(body) == digest, "changed during packaging " + key)
                entry = zipfile.ZipInfo(TOP + key, (2026, 12, 28, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                z.writestr(entry, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        with zipfile.ZipFile(temp) as z:
            require(z.namelist() == [TOP + key for key in files], "bad ZIP inventory")
            for key, digest in files.items():
                require(sha(z.read(TOP + key)) == digest, "archive mismatch " + key)
        os.link(temp, destination)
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
