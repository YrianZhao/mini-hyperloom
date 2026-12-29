"""One row per experiment, for reconciling the reported totals with raw observations."""

from __future__ import annotations

import json
from pathlib import Path

from .quant.evidence import entries
from .scale.models import SIZES
from .scale.replication import REPEAT_SIZES
from .scale.tables import encode
from .spec import WARMUP

ROOT = Path(__file__).resolve().parents[1] / "artifacts"


def paths(root=ROOT):
    for group in ("rtx4090", "rtx4090-http", "rtx4090-graphs"):
        yield (group, "0.5")
    for suffix, sizes in (
        ("scale", SIZES),
        ("replica", REPEAT_SIZES),
        ("curve", SIZES),
        ("prefix", ("3", "7")),
    ):
        for size in sizes:
            yield (f"rtx4090-{suffix}/{size}", size)
    for suffix, size in (("goodput", "1.5"), ("field", "1.5"), ("concurrency", "7")):
        yield ("rtx4090-" + suffix, size)
    yield ("rtx4090-concurrency/host1", "7")
    for study, size in entries(root / "rtx4090-quant"):
        yield ("rtx4090-quant/" + study, size)


def batches(row):
    for key in ("workloads", "variants", "batches"):
        if key in row:
            return row[key].values()
    if "samples" not in row:
        raise ValueError("unexpected experiment shape")
    return [row]


def separate_quality(row):
    if isinstance(row.get("answers"), list):
        return len(row["answers"])
    return sum(len(q) for k in ("answers", "plain") for q in row.get(k, {}).values())


def tally(path, size, root=ROOT):
    src = root / path
    summary = json.loads((src / "summary.json").read_text())
    rows = [
        json.loads(line) for line in (src / "rounds.jsonl").read_text().splitlines()
    ]
    groups = [batch for row in rows for batch in batches(row)]
    internal = path == "rtx4090"
    fixed = "workloads" in rows[0]
    quant = summary.get("schema") in (
        "mh-quant-v1",
        "mh-document-v1",
        "mh-pack-v1",
        "mh-arrivals-v1",
        "mh-warmup-v1",
    )
    mixed = quant and "batch" in rows[0]["batches"]
    requests = [v for batch in groups for v in batch["samples"]]
    quality = sum(map(separate_quality, rows))
    warm = len(groups) * WARMUP if internal else sum(w["warm_n"] for w in groups)
    if len(rows) != len(summary["rounds"]) or (
        not internal
        and (
            len(requests) != summary["completed"]
            or warm != summary["warmup" if quant else "warm_requests"]
            or quality != summary.get("quality_checks", 0)
        )
    ):
        raise ValueError("disagreement with counts in " + path)
    if any(not 0 <= v["post_mib"] <= 16 for v in rows) or (
        not internal and not all(v["port_released"] is True for v in rows)
    ):
        raise ValueError("unreleased resources for " + path)
    return {
        "trace": path + "/rounds.jsonl",
        "size_b": size,
        "generation": "mixed" if mixed else "fixed" if fixed else "natural",
        "starts": len(rows),
        "batches": len(groups),
        "timed": len(requests),
        "warmup": warm,
        "separate_quality": quality,
        "timed_output_tokens": sum(v[1 if internal else 2] for v in requests),
        "request_batch_s": sum(
            w["elapsed_s"] if internal else w["elapsed_us"] / 1e6 for w in groups
        ),
        "visit_wall_s": sum(v["wall_s"] for v in rows),
        "peak_gib": max(v["peak_mib"] for v in rows) / 1024,
        "max_post_mib": max(v["post_mib"] for v in rows),
    }


def verify_ledger(root=ROOT, *, write=False, assets=True):
    totals = [tally(path, size, root) for path, size in paths(root)]
    text = encode(totals)
    dest = root / "experiments.csv"
    if write:
        dest.write_bytes(text.encode())
    elif assets and dest.read_bytes() != text.encode():
        raise ValueError("ledger does not match measured requests")
    counts = {
        key: sum(r[key] for r in totals)
        for key in (
            "starts",
            "timed",
            "warmup",
            "separate_quality",
            "timed_output_tokens",
        )
    }
    print("Trace totals", counts)
    return counts


if __name__ == "__main__":
    verify_ledger(write=True)
