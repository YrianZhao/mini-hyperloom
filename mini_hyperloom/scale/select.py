"""Offline resource planning from measured profiles. Never changes a server or a verdict."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

from ..serving.protocol import LOADS
from .design import BASE, SPLITS
from .models import SIZES
from .replication import align
from .tables import finals, read_series

ROOT = BASE.parent / "artifacts" / "rtx4090-scale"


@dataclass(frozen=True)
class Limits:
    max_gib: float
    min_tps: float
    ttft_ms: float
    tpot_ms: float
    min_strict: float
    workload: str = "main"
    replicated: bool = False

    def __post_init__(self):
        if self.workload not in LOADS or type(self.replicated) is not bool:
            raise ValueError("invalid workload or replication requirement")
        for x in (
            self.max_gib,
            self.min_tps,
            self.ttft_ms,
            self.tpot_ms,
            self.min_strict,
        ):
            if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
                raise ValueError("supply finite positive targets")
        if self.min_strict > 1:
            raise ValueError("strict score is a fraction")


def profiles(primary, replica, workload):
    """Use both observed visits from every available device. A has no relative comparison."""
    for size in SIZES:
        if size not in primary:
            continue
        results = [primary[size]]
        if size in replica:
            results.append(replica[size])
        for group in "ABC":
            rows = [row for r in results for row in finals(r, group)]
            if len(rows) != 2 * len(results):
                raise ValueError("incomplete paired evidence")
            stats = [row["loads"][workload] for row in rows]
            quality = [row["quality"][s]["score"] for row in rows for s in SPLITS]
            vetoes = {}
            if group != "A":
                for i, r in enumerate(results, 1):
                    c = r["contrasts"][group]
                    if not c["passed"]:
                        vetoes[str(i)] = c["vetoes"]
            yield {
                "size": size,
                "group": group,
                "devices": len(results),
                "visits": len(rows),
                "tps": min(x["tps"] for x in stats),
                "ttft_ms": max(x["ttft_ms"] for x in stats),
                "tpot_ms": max(x["tpot_ms"] for x in stats),
                "peak_gib": max(x["peak_mib"] for x in rows) / 1024,
                "strict": min(quality),
                "vetoes": vetoes,
                "surface": results[0]["surface"],
            }


def explain(row, target):
    blockers = []
    if row["vetoes"]:
        blockers.append("campaign_veto")
    if target.replicated and row["devices"] < 2:
        blockers.append("single_device_only")
    if row["peak_gib"] > target.max_gib:
        blockers.append("memory")
    if row["tps"] < target.min_tps:
        blockers.append("throughput")
    if row["ttft_ms"] > target.ttft_ms:
        blockers.append("ttft")
    if row["tpot_ms"] > target.tpot_ms:
        blockers.append("tpot")
    if row["strict"] < target.min_strict:
        blockers.append("strict")
    return blockers


def select(primary, replica, target):
    """Choose the least observed memory footprint, then higher minimum throughput."""
    rows = [
        dict(row, blockers=explain(row, target))
        for row in profiles(primary, replica, target.workload)
    ]
    feasible = [row for row in rows if not row["blockers"]]

    def order(row):
        return (row["peak_gib"], -row["tps"], float(row["size"]), row["group"])

    chosen = min(feasible, key=order, default=None)
    return {
        "scope": "observed fixed-length performance and separate constrained extraction probes; re-test before use",
        "limits": asdict(target),
        "selected": chosen,
        "eligible": len(feasible),
        "profiles": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-gib", type=float, required=True)
    parser.add_argument("--min-tps", type=float, required=True)
    parser.add_argument(
        "--ttft-ms",
        type=float,
        required=True,
        help="upper bound on the worst observed P95 first-content delay",
    )
    parser.add_argument(
        "--tpot-ms",
        type=float,
        required=True,
        help="upper bound on the worst observed P95 later-token delay",
    )
    parser.add_argument(
        "--min-strict",
        type=float,
        required=True,
        help="minimum strict score on every structured extraction split, (0,1]",
    )
    parser.add_argument("--workload", choices=LOADS, default="main")
    parser.add_argument(
        "--replicated", action="store_true", help="require both physical devices"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="include each original veto and evidence digest",
    )
    args = vars(parser.parse_args())
    machine = args.pop("json")
    try:
        limits = Limits(**args)
    except ValueError as exc:
        parser.error(str(exc))
    primary = read_series(ROOT)
    replica = align(ROOT, ROOT.parent / "rtx4090-replica", primary)
    result = select(primary, replica, limits)
    if machine:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print(
        "Observed bounds across paired visits. Quality probes are separate from timing."
    )
    print(" Size Arm GPUs    GiB   min tps  TTFT p95  TPOT p95   strict  Status")
    for p in result["profiles"]:
        print(
            f"{p['size']:>4}B   {p['group']}    {p['devices']} {p['peak_gib']:6.2f} {p['tps']:9.2f} {p['ttft_ms']:9.2f} {p['tpot_ms']:9.2f} {p['strict']:8.2%}  "
            + (", ".join(p["blockers"]) or "eligible")
        )
    pick = result["selected"]
    if pick:
        print(
            "Lowest sampled memory among eligible profiles. Re-test",
            pick["size"] + "B",
            pick["group"],
        )
    else:
        print("No eligible profile. No fallback or deployment.")


if __name__ == "__main__":
    main()
