"""Offline size vs accuracy and latency trade-off for the fixed automatic policy."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from statistics import fmean

from .curve import replay
from .goodput.report import BUDGETS, records, sample_table, sensitivity
from .scale.models import SIZES
from .scale.tables import encode
from .serving.runner import read

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "rtx4090-curve"


def data(folder=ROOT):
    items = []
    for size in SIZES:
        summary = read(folder / size / "summary.json")
        rows = summary["rounds"]
        raw = records(folder / size)
        curves = sensitivity(raw, "D")
        items.append(
            {
                "size": size,
                "peak_gib": summary["peak_mib"] / 1024,
                "n": sum(r["n"] for r in rows),
                "right": sum(r["right"] for r in rows),
                "late": sum(r["late"] for r in rows),
                "on_time_right": sum(r["on_time_right"] for r in rows),
                "d1": rows[0]["goodput"],
                "d2": rows[1]["goodput"],
                "min_accuracy": min(r["right"] / r["n"] for r in rows),
                "worst_p95_ms": max(r["p95_ms"] for r in rows),
                **{
                    k: fmean(r[k] for r in rows)
                    for k in ("rps", "correct_rps", "p95_ms", "goodput", "mean_output")
                },
                **{f"ms_{t}": v["D"] for t, v in curves.items()},
            }
        )
    return items


def service_options(items):
    """Post-hoc comparison on the same device, input and client concurrency only."""
    if tuple(r["size"] for r in items) != tuple(SIZES):
        raise ValueError("need a complete service curve in model order")
    for limit in BUDGETS:
        metric = "ms_" + str(limit)
        for floor in (0, 85, 95, 99):
            for require_p95 in (False, True):
                excluded = {}
                feasible = []
                for row in items:
                    reasons = []
                    if row["min_accuracy"] < floor / 100:
                        reasons.append("accuracy")
                    if require_p95 and row["worst_p95_ms"] > limit:
                        reasons.append("p95")
                    if row[metric] <= 0:
                        reasons.append("no_timely_correct")
                    if reasons:
                        excluded[row["size"]] = "+".join(reasons)
                    else:
                        feasible.append(row)
                # Ties go to the smaller sampled memory footprint, then model size.
                best = min(
                    feasible,
                    key=lambda x: (-x[metric], x["peak_gib"], float(x["size"])),
                    default=None,
                )
                yield {
                    "limit_ms": limit,
                    "min_accuracy_pct": floor,
                    "require_p95": require_p95,
                    "eligible": len(feasible),
                    "selected_b": best["size"] if best else None,
                    "mean_goodput": best[metric] if best else None,
                    **{s + "B": excluded.get(s, "eligible") for s in SIZES},
                }


def curve_rows(items):
    table = []
    for d in items:
        metrics = [
            d["size"] + "B",
            f"{100 * d['right'] / d['n']:.2f}%",
            str(d["late"]),
            f"{d['rps']:.2f}",
            f"{d['p95_ms']:.1f}",
            f"{d['d1']:.2f}",
            f"{d['d2']:.2f}",
            f"{d['goodput']:.2f}",
            f"{d['peak_gib']:.2f}",
        ]
        table.append(
            "<tr>" + "".join("<td>" + escape(s) + "</td>" for s in metrics) + "</tr>"
        )
    return "\n".join(table)


def samples(folder):
    for size in SIZES:
        for row in sample_table(records(folder / size)):
            yield {"size_b": size, **row}


def verify_curve(folder=ROOT, *, write=False, assets=True):
    results = []
    identities = set()
    times = []
    input_hashes = set()
    for size in SIZES:
        r = replay(folder / size, size)
        results.append(r)
        times.append(
            datetime.fromisoformat(read(folder / size / "manifest.json")["start"])
        )
        m = read(folder / size / "manifest.json")
        prior = read(folder.parent / "rtx4090-scale" / size / "manifest.json")
        if (
            m["device_tag"] != prior["device_tag"]
            or m["environment"] != prior["environment"]
        ):
            raise ValueError("different curve hardware or runtime")
        identities.add(m["device_tag"])
        input_hashes.add(m["contract"]["timed_hash"])
        if any(row["effective"]["mode"] != "FULL_AND_PIECEWISE" for row in r["rounds"]):
            raise ValueError("automatic execution path changed")
    if times != sorted(set(times)) or len(identities) != 1 or len(input_hashes) != 1:
        raise ValueError("invalid model order, mixed devices or prompt drift")
    if write or assets:
        items = data(folder)
        if any(abs(row["goodput"] - row["ms_200"]) > 1e-7 for row in items):
            raise ValueError("200 ms recomputation differs")
        outputs = {
            "requests.csv": encode(samples(folder)),
            "summary.csv": encode(items),
            "selection.csv": encode(service_options(items)),
        }
        for name, text in outputs.items():
            if write:
                (folder / name).write_bytes(text.encode())
            elif text.encode() != (folder / name).read_bytes():
                raise ValueError("curve asset changed " + name)
    print(
        "Service curve",
        sum(len(r["rounds"]) for r in results),
        "starts",
        sum(r["completed"] for r in results),
        "timed requests",
    )
    return results


if __name__ == "__main__":
    verify_curve(write=True)
