"""Evidence for the layout converter is kept separate from the 32B precision selection."""

from __future__ import annotations

from statistics import fmean

from ..quant.evidence import lines, storage
from ..scale.tables import encode
from ..serving.runner import read
from . import proof
from .design import BASE_KEY, BIG, BIG_KEY, LONG, PAIR, project
from .layout import awq_word, tile_reference
from .runner import replay


def illustration():
    """A small synthetic tile for the explainer. No checkpoint values are shipped."""
    words = [awq_word([(3 * r + c) % 16 for c in range(8)]) for r in range(8)]
    return {"input": words, "output": tile_reference(words)}


def layout_rows(root, keys):
    for key in keys:
        p = proof.location(root, key)
        spec = read(p / "manifest.json")["contract"]
        for row in read(p / "proof.json")["rows"]:
            yield {"profile": key, **dict(zip(spec["columns"], row))}


def startup_rows(reports):
    for name, r in reports.items():
        for row in r["rounds"]:
            yield {
                "study": name,
                "profile": row["key"],
                "visit": row["visit"],
                "impl": row["impl"],
                "peak_gib": row["peak_mib"] / 1024,
                "load_peak_gib": row["load_peak_mib"] / 1024,
                "after_load_peak_gib": row["after_load_mib"] / 1024,
                "serving_peak_gib": row["serving_mib"] / 1024,
                "torch_max_allocated_at_load_return_gib": row["allocated"] / 2**30,
                "torch_max_reserved_at_load_return_gib": row["reserved"] / 2**30,
                "end_of_load_allocated_gib": row["end_allocated"] / 2**30,
                "end_of_load_reserved_gib": row["end_reserved"] / 2**30,
                "load_s": row["load_s"],
                "server_wall_s": row["wall_s"],
                "fixed_C8_tps": row["batches"].get("batch", {}).get("tps"),
                "route_right": row["batches"].get("route", {}).get("n_right"),
                "stock_right": row["batches"].get("stock", {}).get("n_right"),
                "row_sha256": row["sha256"],
            }


def timeline(raw):
    for name, traces in raw.items():
        for r in traces:
            m = r["load"]
            for t, v in r["device"]:
                phase = (
                    "init"
                    if t < m["start_us"]
                    else "load"
                    if t <= m["end_us"]
                    else "prepare"
                    if t < r["ready_s"] * 1e6
                    else "serve"
                )
                yield {
                    "study": name,
                    "key": r["key"],
                    "visit": r["visit"],
                    "impl": m["impl"],
                    "elapsed_us": t,
                    "phase": phase,
                    "device_mib": v,
                }


def integrate(root, data, raw, counters, forecast):
    """Join physically distinct trials only after checking their prerequisites."""
    paired = replay(root, PAIR)
    alt = project(paired)
    pairrows = lines(root / PAIR)
    reports = {PAIR: paired}
    traces = {PAIR: pairrows}
    keys = [BASE_KEY]
    if not forecast["eligible"] and alt["eligible"]:
        big = replay(root, BIG)
        reports[BIG] = big
        traces[BIG] = lines(root / BIG)
        data[BIG_KEY] = big
        raw[BIG_KEY] = traces[BIG]
        counters.update(storage(root, [BIG_KEY]))
        keys.append(BIG_KEY)
    proofs = {}
    for k in keys:
        info, _ = proof.verify(root, k)
        sums = counters[k]
        z = read(root / "storage" / (k + ".json"))["sizes"]["qzeros/I32"]
        if sums["projections"] + z != info["bytes"]:
            raise ValueError("actual packed tensor sizes differ from parity evidence")
        proofs[k] = info
    records = {}
    for r, row in zip(pairrows, paired["rounds"]):
        records[row["visit"]] = {
            "samples": [
                [round((t - r["load"]["start_us"]) / 1e6, 3), round(v / 1024, 4)]
                for t, v in r["device"]
            ],
            "load_s": row["load_s"],
            "ready_s": r["ready_s"] - r["load"]["start_us"] / 1e6,
            "peak": row["peak_mib"] / 1024,
            "load_peak": row["load_peak_mib"] / 1024,
            "serving_peak": row["serving_mib"] / 1024,
            "tps": row["batches"]["batch"]["tps"],
            "impl": row["impl"],
        }
    view = {
        "visits": records,
        "example": illustration(),
        "pairs": paired["pairs"],
        "proofs": proofs,
        "passed": paired["passed"],
        "projected": alt,
        "mean_mib": fmean(p["saved_mib"] for p in paired["pairs"]),
        "mean_reduction": paired["mean_reduction"],
        "mean_fixed_change": fmean(p["fixed_gain"] for p in paired["pairs"]),
    }
    return paired, pairrows, view, reports, traces


def tables(root, view, reports, traces, longs):
    if LONG in longs and longs[LONG].get("campaign") == LONG:
        reports = {**reports, LONG: longs[LONG]}
        traces = {**traces, LONG: lines(root / LONG)}
    return {
        "loading.csv": encode(startup_rows(reports)),
        "timeline.csv": encode(timeline(traces)),
        "layout_checks.csv": encode(layout_rows(root, view["proofs"])),
    }
