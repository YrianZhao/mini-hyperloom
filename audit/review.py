"""Run with python3 -B -S audit/review.py, from any working directory."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from integrity import (
    HERE,
    HISTORY,
    ROOT,
    check_manifest,
    check_sources,
    historical_files,
    read,
    require,
    sha,
)

sys.path.insert(1, str(ROOT))


def create():
    from checks import budget, overlap, overview
    from guide import cards
    from outputs import export
    from reconcile import EXPECTED, read_experiments

    data, catalog, cases, summaries, aux = read_experiments()
    unique = overlap(catalog, cases, data)
    decisions, thresholds = overview(data, summaries)
    guard = budget(data)
    cards(data, decisions)
    runs = data["runs"]
    report = {
        "schema": "mini-hyperloom-local-review-1",
        "source_inventory": sha((ROOT / "SHA256SUMS").read_bytes()),
        "counts": {
            **EXPECTED,
            "studies": len(data["studies"]),
            "warm_rows": len(data["warm_rows"]),
            **unique,
            "port_release_checks": sum(r["port_released"] is True for r in runs),
            "group_release_checks": sum(r["group_released"] is True for r in runs),
            "unattributed_starts": sum(r["device"] == "未标记" for r in runs),
            "starts_with_memory_trace": sum(r["curve_n"] > 0 for r in runs),
            "memory_samples": sum(r["curve_n"] for r in runs),
            "diagnostics": len(aux),
            "timed_batches_with_deadline": sum(
                b["slo_ms"] is not None for b in data["batches"]
            ),
            "sensitivity_rows": len(thresholds),
        },
        "decisions": decisions,
        "budget": guard,
    }
    print("Local cross-check", report["counts"])
    yield from export(data, catalog, cases, aux, report, thresholds)


def check_archives(entries, all_archives=False):
    record = read(HERE / "history.json")
    require(
        set(record) == {f"mini-hyperloom-{n}.zip" for n in HISTORY},
        "incomplete history",
    )
    for key, (expected, count) in HISTORY.items():
        rec = record[f"mini-hyperloom-{key}.zip"]
        require(
            rec["sha256"] == expected
            and count == rec["raw_files"] == len(set(rec["raw_names"]))
            and set(rec["raw_names"]) <= set(entries),
            "invalid history data",
        )
    checked = historical_files(entries, mandatory=True) if all_archives else {}
    require(
        all(v == record[k] for k, v in checked.items()), "archive member list changed"
    )
    print(
        f"{len(entries)} immutable source files OK. Original archives rechecked here: {len(checked)}/4. Historical receipts: 4/4."
    )


def atomic_write(target, body):
    target.parent.mkdir(exist_ok=True)
    require(
        target.resolve().is_relative_to(HERE) and not target.is_symlink(),
        "unsafe output file",
    )
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        f.write(body)
    try:
        os.chmod(f.name, 0o644)
        os.replace(f.name, target)
    finally:
        Path(f.name).unlink(missing_ok=True)


def review(write=False, all_archives=False):
    entries = check_sources()
    check_archives(entries, all_archives)
    if not write:
        from package import ALLOWED

        verified = check_manifest(HERE, "SHA256SUMS")
        require(sorted(verified) == ALLOWED, "incomplete audit manifest")
        print(f"{len(verified)} audit files OK")
    count = 0
    for name, body in create():
        target = HERE / name
        if write:
            atomic_write(target, body)
        else:
            require(
                name in verified and target.read_bytes() == body,
                name + " differs from regenerated audit",
            )
        print(("Wrote" if write else "Regenerated"), name, len(body), sha(body)[:12])
        count += 1
    print(f"OK. {count} derived files, no GPU or network.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-archives",
        action="store_true",
        help="require all 4 original ZIP files next to the project directory",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="replace generated audit tables and reader data only. Does not update checksums.",
    )
    args = parser.parse_args()
    review(args.write, args.all_archives)
