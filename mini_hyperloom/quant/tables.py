"""Machine-readable views built from the same per-request records as the gate."""

from __future__ import annotations

from statistics import fmean

from ..scale.tables import encode
from .capacity import BIG_KEY
from .design import BASELINE, SLO_US, split
from .models import LIMIT_MIB, PROFILES, kv_bytes, weight_bytes
from .workloads import FIXED, LIMITS, bank


def visits(data, raw):
    for study, result in data.items():
        for summary, trace in zip(result["rounds"], raw[study]):
            labels = {
                "study": result.get("campaign", study),
                "profile": trace["key"],
                "visit": trace.get("visit", trace["tag"]),
                "bank": split(trace["tag"]),
            }
            yield labels, summary, trace


def measurements(data, raw):
    for labels, summary, trace in visits(data, raw):
        key = trace["key"]
        worker = trace["effective"]["worker"]
        for name, m in summary["batches"].items():
            yield {
                **labels,
                "load": name,
                "concurrent": LIMITS[name],
                "warmup": trace["batches"][name]["warm_n"],
                "timed": m["n"],
                "output_tokens": m["output_tokens"],
                "elapsed_us": m["elapsed_us"],
                "tokens_s": m["tps"],
                "requests_s": m["rps"],
                "p95_ms": m["p95_ms"],
                "ttft_p95_ms": m.get("ttft_ms"),
                "tpot_p95_ms": m.get("tpot_ms"),
                "mean_queue_ms": m["queue_ms"],
                "right": m.get("n_right"),
                "within_500ms_right": m.get("on_time"),
                "within_500ms_right_s": m.get("goodput"),
                "weight_gib": weight_bytes(key) / 2**30,
                "device_peak_gib": trace["peak_mib"] / 1024,
                "torch_peak_reserved_gib": trace["torch_peak_bytes"] / 2**30,
                "stop_gib": LIMIT_MIB[key] / 1024,
                "kv_slots": worker["blocks"] * worker["block_size"],
                "method": worker["method"],
                "kernel": worker["kernel"],
                "projections": sum(worker["projections"].values()),
                "full_dispatch": m["full"],
                "ready_s": trace["ready_s"],
                "visit_wall_s": trace["wall_s"],
                "post_mib": trace["post_mib"],
                "row_sha256": summary["sha256"],
            }


def requests(data, raw):
    for labels, _, trace in visits(data, raw):
        for name, batch in trace["batches"].items():
            fixed = name in FIXED
            problems = bank(labels["bank"], name)
            for row in batch["samples"]:
                i, length, n, start = row[:4]
                end = row[-1 if fixed else -2]
                q = {} if fixed else problems[i]
                ans = None if fixed else row[-1]
                yield {
                    **labels,
                    "load": name,
                    "id": i,
                    "input": length,
                    "output": n,
                    "start_us": start,
                    "first_us": row[4] if fixed else None,
                    "last_us": row[5] if fixed else None,
                    "end_us": end,
                    "elapsed_us": end - start,
                    "lang": q.get("lang"),
                    "kind": q.get("kind"),
                    "target": q.get("target"),
                    "answer": ans,
                    "right": None if fixed else int(ans == q["target"]),
                    "timely_right": None
                    if fixed
                    else int(ans == q["target"] and end - start <= SLO_US),
                }


def pilot_pairs(data):
    pairs = [
        ("14-fp16", "14-awq"),
        (BASELINE, "32-g4"),
        (BASELINE, "32-awq"),
        ("32-g4", "32-awq"),
    ]
    if BIG_KEY in data:
        pairs.append(("32-awq", BIG_KEY))
    return pairs


def contrasts(data):
    for a, b in pilot_pairs(data):
        for i in range(2):
            yield data[a]["rounds"][i], data[b]["rounds"][i]
    if "confirm" in data:
        a1, b1, b2, a2 = data["confirm"]["rounds"]
        yield a1, b1
        yield a2, b2


def comparison_rows(data):
    for a, b in contrasts(data):
        for name, x in a["batches"].items():
            y = b["batches"][name]
            if x["n"] != y["n"]:
                raise ValueError("different workloads")
            fixed = name in FIXED
            rate = x.get("goodput")
            lost = set(y.get("wrong", ())) - set(x.get("wrong", ()))
            recovered = set(x.get("wrong", ())) - set(y.get("wrong", ()))
            yield {
                "bank": split(a["tag"]),
                "left": a["key"],
                "right": b["key"],
                "left_visit": a["tag"],
                "right_visit": b["tag"],
                "load": name,
                "n_each": x["n"],
                "peak_reduction": 1 - b["peak_mib"] / a["peak_mib"],
                "fixed_relative_gain": y["tps"] / x["tps"] - 1 if fixed else None,
                "p95_change_ms": y["p95_ms"] - x["p95_ms"],
                "accuracy_delta_pp": None
                if fixed
                else (y["n_right"] - x["n_right"]) * 100 / x["n"],
                "timely_right_relative_gain": y["goodput"] / rate - 1 if rate else None,
                "lost_n": None if fixed else len(lost),
                "recovered_n": None if fixed else len(recovered),
                "lost_ids": " ".join(map(str, sorted(lost))),
                "recovered_ids": " ".join(map(str, sorted(recovered))),
            }


def memory_rows(counters):
    for key, rec in counters.items():
        yield {
            "profile": key,
            "params_in_files": PROFILES[key]["parameters"],
            "projection_bits": PROFILES[key]["bits"],
            **{k + "_bytes": v for k, v in rec.items()},
            "effective_file_bits_per_param": rec["safetensors"]
            * 8
            / PROFILES[key]["parameters"],
            "kv_bytes_per_token": kv_bytes(key),
        }


def aggregate(rounds):
    if len(rounds) != 2 or len({r["key"] for r in rounds}) != 1:
        raise ValueError("need two independent starts of the same profile")
    output = {
        "key": rounds[0]["key"],
        "peak": max(r["peak_mib"] for r in rounds) / 1024,
        "weights": weight_bytes(rounds[0]["key"]) / 2**30,
    }
    for name in rounds[0]["batches"]:
        stats = [r["batches"][name] for r in rounds]
        metrics = (
            ["tps", "p95_ms", "ttft_ms", "tpot_ms"]
            if name in FIXED
            else ["goodput", "p95_ms", "accuracy"]
        )
        output[name] = {m: fmean(r[m] for r in stats) for m in metrics}
        output[name]["n"] = sum(r["n"] for r in stats)
        if name not in FIXED:
            for col in ("on_time", "n_right"):
                output[name][col] = sum(r[col] for r in stats)
    return output


def tables(data, raw, counters):
    return {
        "measurements.csv": encode(measurements(data, raw)),
        "requests.csv": encode(requests(data, raw)),
        "comparisons.csv": encode(comparison_rows(data)),
        "storage.csv": encode(memory_rows(counters)),
    }
