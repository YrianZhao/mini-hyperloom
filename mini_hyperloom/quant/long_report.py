"""Audit the short-to-long decision and preserve each document ID and observed response."""

from __future__ import annotations

from datetime import datetime, timedelta
from statistics import median

from ..scale.tables import encode
from ..serving.runner import read
from .evidence import ROOT, lines
from .long_inputs import LOCATIONS, cases
from .long_trial import KEYS, name, order, replay_long, window_plan


def documents(pilots, root=ROOT):
    trials = {}
    samples = []
    summary = []
    plans = {}
    for key in KEYS:
        if key not in pilots:
            continue
        study = name(key)
        plans[key] = window_plan(pilots[key], key)
        if not plans[key]["window"]:
            if (root / study).exists():
                raise ValueError("unapproved long-context study")
            continue
        origin = pilots[key].get("campaign", key)
        if origin == "repack-72":
            from ..repack.runner import replay

            r = replay(root, study)
        else:
            r = replay_long(root, key)
        trials[study] = r
        before, after = (
            datetime.fromisoformat(read(root / d / "manifest.json")["start"])
            for d in (origin, study)
        )
        if after < before + timedelta(
            seconds=sum(x["wall_s"] for x in pilots[key]["rounds"])
        ):
            raise ValueError("long document study overlaps pilot")
        rows = lines(root / study)
        for span in order("L1", r["window"]):
            latencies = []
            right = dict.fromkeys(LOCATIONS, 0)
            for rec in rows:
                batch = rec["batches"][span]
                for row, q in zip(batch["samples"], cases("probe", int(span))):
                    i, ni, no, start, end, ans = row
                    right[q["position"]] += int(ans == q["target"])
                    latencies.append((end - start) / 1000)
                    samples.append(
                        {
                            "study": study,
                            "profile": key,
                            "visit": rec["tag"],
                            "window": r["window"],
                            "probe": int(span),
                            "id": i,
                            "lang": q["lang"],
                            "position": q["position"],
                            "slot": q["slot"],
                            "input": ni,
                            "output": no,
                            "start_us": start,
                            "end_us": end,
                            "elapsed_us": end - start,
                            "target": q["target"],
                            "answer": ans,
                            "right": int(ans == q["target"]),
                        }
                    )
            first = r["rounds"][0]["batches"][span]
            summary.append(
                {
                    "profile": key,
                    "window": r["window"],
                    "probe": int(span),
                    "min_input": first["min_input"],
                    "max_input": first["max_input"],
                    "document_rows": first["document_rows"],
                    "n": len(latencies),
                    "right": sum(right.values()),
                    **{p + "_right": v for p, v in right.items()},
                    "median_ms": median(latencies),
                    "max_ms": max(latencies),
                    "visit_peak_gib": r["peak_mib"] / 1024,
                    "kv_mib": r["rounds"][0]["effective"]["kv_bytes"] // 2**20,
                }
            )
    assets = (
        {"documents.csv": encode(samples), "document_summary.csv": encode(summary)}
        if samples
        else {}
    )
    return trials, summary, plans, assets
