"""Verify the distributed experiment pack on a CPU. Never connects to a host or a GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .__main__ import reconstruct, stable
from .graphs import report as graph_report
from .graphs.run import replay as graph_replay
from .report import render as engine_render
from .serving import report as http_report
from .serving.runner import replay as http_replay
from .spec import file_hash

ROOT = Path(__file__).resolve().parents[1]


def engine_replay(path):
    result = reconstruct(path)
    if stable(result) != stable(json.loads((path / "summary.json").read_text())):
        raise ValueError("engine summary changed")
    result["completed"] = sum(
        r[k]["completed"]
        for r in result["rounds"]
        for k in ("tune", "holdout")
        if k in r
    )
    return result


def check_hashes():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    checked = set()
    for line in lines:
        expected, entry = line.split("  ", 1)
        p = (ROOT / entry).resolve()
        if (
            ROOT not in p.parents
            or p in checked
            or not p.is_file()
            or file_hash(p) != expected
        ):
            raise ValueError("unexpected, changed or missing file: " + entry)
        checked.add(p)
    if not checked:
        raise ValueError("empty checksums")
    return len(checked)


def replay_studies(assets=True):
    entries = [
        ("rtx4090", engine_replay, engine_render),
        ("rtx4090-http", http_replay, http_report.render),
        ("rtx4090-graphs", graph_replay, graph_report.render),
    ]
    total = boots = 0
    results = []
    for name, replay, render in entries:
        path = ROOT / "artifacts" / name
        result = replay(path)
        results.append(result)
        n = len(result["rounds"])
        count = result["completed"]
        total += count
        boots += n
        print(
            f"{name:<18} {n:2d} starts   {count:4d} timed completions   decision = {result['recommendation']}"
        )
        if assets:
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / name
                folder.mkdir()
                for neighbour, _, _ in entries:
                    if neighbour != name:
                        other = Path(tmp) / neighbour
                        other.mkdir()
                        (other / "report.html").touch()
                for filename in ("manifest.json", "rounds.jsonl", "summary.json"):
                    (folder / filename).write_bytes((path / filename).read_bytes())
                # Feed the recorded, just-verified summary to normalize differences in
                # low-order floating point digits across Python versions.
                render(folder, json.loads((folder / "summary.json").read_text()))
                expected = {"report.html"}
                if name != "rtx4090":
                    expected.add("measurements.csv")
                if name == "rtx4090-graphs":
                    expected.add("answers.csv")
                for filename in expected:
                    if (folder / filename).read_bytes() != (
                        path / filename
                    ).read_bytes():
                        raise ValueError(
                            "rendered output changed: " + name + "/" + filename
                        )
    print("Verified", boots, "independent starts and", total, "timed completions")
    return results


def verify(assets=True):
    from .concurrency.report import verify_concurrency
    from .curve_report import verify_curve
    from .field_check.report import verify_field
    from .goodput.report import verify_goodput
    from .ledger import verify_ledger
    from .prefix.report import verify_prefix
    from .quant.report import verify_quant
    from .scale.report import verify_scale

    studies = replay_studies(assets)
    wide = verify_curve(assets=assets)
    extra = verify_scale(assets=assets)
    field = verify_field(assets=assets)
    gp = verify_goodput(assets=assets)
    ordering = verify_prefix(assets=assets)
    limits = verify_concurrency(assets=assets)
    quant = verify_quant(assets=assets)
    root = ROOT / "artifacts"

    def metadata(folder):
        return json.loads((root / folder / "manifest.json").read_text())

    service = metadata("rtx4090-goodput")
    replica = metadata("rtx4090-replica/1.5")
    if (
        service["device_tag"] != replica["device_tag"]
        or service["environment"] != replica["environment"]
    ):
        raise ValueError(
            "task-specific validation ran on a different device or software stack"
        )
    awq = metadata("rtx4090-quant/32-awq")
    primary = metadata("rtx4090-scale/14")
    if (
        any(awq[k] != primary[k] for k in ("device_tag", "environment", "python"))
        or awq["preflight"][0]["driver"] != primary["preflight"][0]["driver"]
    ):
        raise ValueError("quantization and BF16 primary hosts differ")
    if assets:
        from .showcase import page

        if page(*studies).encode("utf-8") != (ROOT / "index.html").read_bytes():
            raise ValueError("interactive demo differs from the replays")
        print("Verified offline reports, CSV tables and interactive demo")
    all_results = [*studies, *extra, gp, field, *wide, *ordering, *limits, *quant]
    boots = sum(len(r["rounds"]) for r in all_results)
    total = sum(r["completed"] for r in all_results)
    counts = verify_ledger(assets=assets)
    if (boots, total) != (counts["starts"], counts["timed"]):
        raise ValueError("raw counts disagree with the verified studies")
    print(
        "All studies verified",
        boots,
        "independent starts,",
        f"{total:,}",
        "timed completions",
    )
    return boots, total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checksums",
        action="store_true",
        help="also check packaged source, documentation and binaries",
    )
    args = p.parse_args()
    if args.checksums:
        print("Checked", check_hashes(), "files against SHA256SUMS")
    verify()


if __name__ == "__main__":
    main()
