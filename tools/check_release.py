"""Check a release ZIP against the checkout and exercise the extracted copy."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))

from integrity import require, sha
from package import TOP, inventory


def extract(archive, destination):
    entries = inventory()
    if (ROOT / ".git").exists():
        raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        tracked = {s.decode() for s in raw.split(b"\0") if s}
        require(tracked == entries.keys(), "ZIP inventory differs from tracked files")
    with zipfile.ZipFile(archive) as z:
        require(z.namelist() == [TOP + name for name in entries], "unexpected archive contents")
        for name, expected in entries.items():
            item = z.getinfo(TOP + name)
            require(item.external_attr >> 16 == 0o100644, "unexpected entry mode")
            body = z.read(item)
            require(sha(body) == expected, f"archive changed: {name}")
            dest = destination / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out:
                out.write(body)
    print(f"Verified and extracted {len(entries)} files from both phases", flush=True)


def refusal_checks(folder):
    """Only the disposable extracted copy is modified, after positive tests."""
    def rejected(reason, *args):
        outcome = subprocess.run([sys.executable, "-BS", "tools/build_release.py", *args],
                                 cwd=folder, capture_output=True, text=True)
        require(outcome.returncode != 0 and reason in outcome.stderr,
                "expected packaging refusal: " + reason)

    output = folder.parent / "test.zip"
    output.write_bytes(b"keep")
    rejected("use a new ZIP path", output)
    require(output.read_bytes() == b"keep", "existing ZIP changed")
    output.unlink()
    sums = folder / "v2/SHA256SUMS"
    initial = sums.read_bytes()
    payload = folder / "v2/night/report/final/results.json"
    payload.write_bytes(payload.read_bytes() + b" ")
    rejected("checksum mismatch", output)
    rejected("Phase II measurements changed", "--refresh")
    require(not output.exists() and sums.read_bytes() == initial, "failed test changed release")
    payload.unlink()
    payload.symlink_to(sums)
    rejected("unsafe or duplicate", output)
    print("Refused overwrite, modified evidence, re-baselining and a symlink", flush=True)


def main():
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use CPython 3.12 with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve() / "extracted"
        extract(args.archive, folder)
        for cmd in (
            ["make", "check", "PYTHON=" + sys.executable],
            [sys.executable, "-BS", "tools/check_collection.py"],
            [sys.executable, "-BS", "v2/replay.py"],
        ):
            subprocess.run(cmd, cwd=folder, check=True)
        subprocess.run(["node", "tests/check_view.cjs"], cwd=folder / "v2", check=True)
        refusal_checks(folder)


if __name__ == "__main__":
    main()
