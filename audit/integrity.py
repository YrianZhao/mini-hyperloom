"""Check immutable inputs before importing any of the archived project modules."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "artifacts"
# The 155 experiment CSV, JSON and JSONL files are independent of the public documentation.
EVIDENCE_SHA = "d0349a89bd0fd033c111bfaaa8a758974b0f8577efc4c762f6fdb342aeabe705"
# SHA-256 of the four releases measured during the local audit.
HISTORY = {
    "rtx4090": ("7864406ef0574a8d14f81409c62629ba9e748a845575343b5c6f14873595eec5", 2),
    "final": ("e0217ffe9235956bf27fe6b579cafacdfd7814a71d21d40abf5b09b2795e6808", 6),
    "scale": ("ffda33eed015b49554cec1dc56740bc5ab47b7419178427abd9172c011466818", 43),
    "quant": ("1b7988261b77f8e6330f9518e7d3f6c90a3821db390e537fb3d5313c0e3a836a", 75),
}
PREFLIGHT = {"rtx4090-quant/preflight/0.5-" + key for key in ("awq", "g8")}
PROOFS = {"rtx4090-quant/proof-" + key for key in ("32", "72")}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stable(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return sha(stable(obj).encode())


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_manifest(folder, name, pinned=None):
    folder = folder.resolve()  # macOS aliases /var to /private/var.
    data = (folder / name).read_bytes()
    if pinned:
        require(
            sha(data) == pinned,
            f"{name}: unexpected inventory (missing line or altered file)",
        )
    entries = {}
    for row in data.decode().splitlines():
        expected, fn = row.split("  ", 1)
        file = folder / fn
        require(
            fn not in entries
            and Path(fn).as_posix() == fn
            and "\\" not in fn
            and not Path(fn).is_absolute()
            and ".." not in Path(fn).parts
            and file.resolve().is_relative_to(folder)
            and file.resolve() == file.absolute()
            and file.is_file(),
            f"{fn}: unsafe or duplicate",
        )
        require(sha(file.read_bytes()) == expected, f"{fn}: checksum mismatch")
        entries[fn] = expected
    return entries


def validate_evidence(entries):
    manifest = "".join(
        f"{entries[key]}  {key}\n"
        for key in sorted(entries)
        if key.startswith("artifacts/") and key.endswith((".csv", ".json", ".jsonl"))
    )
    require(sha(manifest.encode()) == EVIDENCE_SHA, "original measurements changed")


def check_sources(folder=ROOT):
    pinned = (folder / "audit/source.sha256").read_text().strip()
    require(len(pinned) == 64, "missing release inventory digest")
    entries = check_manifest(folder, "SHA256SUMS", pinned)
    validate_evidence(entries)
    return entries


def historical_files(entries, directory=None, mandatory=False):
    """Only compare the raw inputs in old releases. Derived reports can evolve."""
    checked = {}
    for name, (expected, count) in HISTORY.items():
        fn = f"mini-hyperloom-{name}.zip"
        zpath = (directory or ROOT.parent) / fn
        if not zpath.is_file() and not mandatory:
            continue
        require(sha(zpath.read_bytes()) == expected, fn + ": archive digest")
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
            require(
                len(set(names)) == len(names) and z.testzip() is None,
                fn + ": duplicate member or CRC",
            )
            traces = [
                n
                for n in names
                if "/artifacts/" in n
                and n.endswith(
                    (".jsonl", "/proof.json", "/manifest.json", "/shutdown.json")
                )
            ]
            require(len(traces) == count, fn + ": incomplete raw history")
            # Reports and documentation change in the open source edition.
            # Compare only original observations and their experiment contracts.
            for member in traces:
                rel = member.partition("/")[2]
                require(
                    member.startswith("mini-hyperloom/")
                    and rel in {*entries, "SHA256SUMS"}
                    and z.read(member) == (ROOT / rel).read_bytes(),
                    f"{fn}: {rel} changed",
                )
            checked[fn] = {
                "sha256": expected,
                "raw_files": count,
                "members": len(names),
                "raw_names": [n.partition("/")[2] for n in sorted(traces)],
            }
    return checked


def check_coverage(paths, base=BASE):
    require(len(paths) == len(set(paths)) == 33, "study count or duplicate")
    for name, extras in (
        ("rounds.jsonl", PREFLIGHT),
        ("manifest.json", PREFLIGHT | PROOFS),
        ("summary.json", set()),
    ):
        found = {p.parent.relative_to(base).as_posix() for p in base.rglob(name)}
        want = set(paths) | extras
        require(
            found == want,
            f"{name}: unexplained or missing directories {sorted(found ^ want)}",
        )
    require(
        {p.relative_to(base).as_posix() for p in base.rglob("*.jsonl")}
        == {k + "/rounds.jsonl" for k in set(paths) | PREFLIGHT},
        "unclassified JSONL",
    )
    require(
        {p.parent.relative_to(base).as_posix() for p in base.rglob("proof.json")}
        == PROOFS,
        "projection proof coverage",
    )
