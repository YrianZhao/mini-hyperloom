"""Auditable, tidy tables derived only from verified per-request evidence."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from statistics import fmean, stdev

from ..serving.protocol import LOADS
from ..serving.runner import read
from .design import ORDER, SPLITS, probes
from .models import SIZES
from .runner import replay

METRICS = ("tps", "ttft_ms", "tpot_ms", "e2e_ms", "mean_queue_ms")


def read_series(folder, sizes=SIZES):
    """Never pool devices or runtimes silently. Each size gets its own paired contrasts."""
    series = {}
    devices = set()
    starts = []
    mixed = set()
    for size in sizes:
        path = folder / size
        replay(path, size)
        r = read(path / "summary.json")
        m = read(path / "manifest.json")
        g = m["preflight"][0]
        devices.add((m["device_tag"], g["driver"], m["python"]))
        starts.append(datetime.fromisoformat(m["start"]))
        for row in r["rounds"]:
            if "mixed" in row["loads"]:
                mixed.add(row["loads"]["mixed"]["length_hash"])
        series[size] = r
    if not series or len(devices) != 1 or len(mixed) != 1:
        raise ValueError(
            "cannot aggregate mixed devices, environments or tokenizations"
        )
    if starts != sorted(set(starts)):
        raise ValueError("models were not visited in the registered order")
    return series


def finals(result, group):
    return [r for r in result["rounds"] if r["tag"] in (group + "1", group + "2")]


def summarize_arm(result, group):
    arm = finals(result, group)
    if len(arm) != 2:
        raise ValueError("two held-out visits required")
    metrics = {}
    for load in LOADS:
        data = [r["loads"][load] for r in arm]
        metrics[load] = {key: fmean(m[key] for m in data) for key in METRICS}
        metrics[load]["full"] = sum(m["dispatch"]["FULL"] for m in data)
        metrics[load]["none"] = sum(m["dispatch"]["NONE"] for m in data)
    checks = {}
    for split in SPLITS:
        checks[split] = {}
        for key in ("plain", "quality"):
            q = [r[key][split] for r in arm]
            checks[split][key] = [x["n"] - len(x["strict_miss"]) for x in q]
            checks[split][key + "_value"] = [x["n"] - len(x["value_miss"]) for x in q]
        checks[split]["n"] = arm[0]["quality"][split]["n"]
    return {
        "loads": metrics,
        "peak_mib": max(r["peak_mib"] for r in arm),
        "mean_ready_s": fmean(r["ready_s"] for r in arm),
        "scores": checks,
    }


def compare_table(series):
    for size, r in series.items():
        summary = {k: summarize_arm(r, k) for k in "ABC"}
        for key, comp in r["contrasts"].items():
            for name in LOADS:
                a, b = summary["A"]["loads"][name], summary[key]["loads"][name]
                yield {
                    "size_b": size,
                    "arm": key,
                    "workload": name,
                    "a_mean_tps": a["tps"],
                    "candidate_mean_tps": b["tps"],
                    "pair_1_x": comp["pairs"][0]["ratios"][name],
                    "pair_2_x": comp["pairs"][1]["ratios"][name],
                    "mean_pair_gain_pct": comp["gain_pct"][name],
                    "a_mean_p95_ttft_ms": a["ttft_ms"],
                    "candidate_mean_p95_ttft_ms": b["ttft_ms"],
                    "a_mean_p95_tpot_ms": a["tpot_ms"],
                    "candidate_mean_p95_tpot_ms": b["tpot_ms"],
                    "a_mean_p95_e2e_ms": a["e2e_ms"],
                    "candidate_mean_p95_e2e_ms": b["e2e_ms"],
                    "a_max_sampled_mib": summary["A"]["peak_mib"],
                    "candidate_max_sampled_mib": summary[key]["peak_mib"],
                    "main_noise_pct": r["noise_pct"],
                    "overall_pass": comp["passed"],
                    "overall_vetoes": " | ".join(comp["vetoes"]),
                    "free_generation_regressions": " | ".join(
                        comp["plain_regressions"]
                    ),
                }


def observations(series):
    for size, r in series.items():
        for row in r["rounds"]:
            for load, x in row["loads"].items():
                yield {
                    "size_b": size,
                    "visit": row["tag"],
                    "arm": row["config"],
                    "workload": load,
                    "phase": "calibration"
                    if row["tag"].startswith("cal")
                    else "paired",
                    "max_num_seqs": row["effective"]["max_num_seqs"],
                    "max_num_batched_tokens": row["effective"][
                        "max_num_batched_tokens"
                    ],
                    "cudagraph_mode": row["effective"]["mode"],
                    "ready_s": row["ready_s"],
                    "visit_wall_s": row["wall_s"],
                    "visit_peak_mib": row["peak_mib"],
                    **{
                        k: x[k]
                        for k in (
                            "concurrency",
                            "mean_input",
                            "completed",
                            "dropped",
                            "elapsed_s",
                            *METRICS,
                        )
                    },
                    "observed_none": x["dispatch"]["NONE"],
                    "observed_full": x["dispatch"]["FULL"],
                    "raw_sha256": row["raw_sha256"],
                }


def answer_table(folder, series):
    for size, r in series.items():
        lines = (folder / size / "rounds.jsonl").read_text().splitlines()
        if len(lines) != len(ORDER):
            raise ValueError("unexpected trace size")
        for row, line in zip(r["rounds"], lines):
            raw = json.loads(line)
            for split in row["quality"]:
                free, constrained = row["plain"][split], row["quality"][split]
                for idx, q in enumerate(probes(split)):
                    yield {
                        "size_b": size,
                        "visit": row["tag"],
                        "split": split,
                        "item": idx,
                        "kind": q["kind"],
                        "expected_id": q["target"],
                        "plain": raw["plain"][split][idx],
                        "structured": raw["answers"][split][idx],
                        "plain_strict": idx not in free["strict_miss"],
                        "structured_strict": idx not in constrained["strict_miss"],
                        "plain_value": idx not in free["value_miss"],
                        "structured_value": idx not in constrained["value_miss"],
                        "prompt": q["prompt"],
                    }


def encode(rows):
    """Protect spreadsheet viewers from formula interpretation in generated text."""

    def cell(value):
        if type(value) is float:
            return f"{value:.9f}"
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    rows = iter(rows)
    first = next(rows)
    file = io.StringIO(newline="")
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(first)
    writer.writerow(map(cell, first.values()))
    for row in rows:
        if tuple(row) != tuple(first):
            raise ValueError("inconsistent columns")
        writer.writerow(map(cell, row.values()))
    return file.getvalue()


def gate_sensitivity(series):
    """Compare the frozen rule with an all-three sensitivity check, without retuning."""
    for size, result in series.items():
        all_three = [x["loads"]["main"]["tps"] for x in result["rounds"][:3]]
        alt = max(0.6, 200 * stdev(all_three) / fmean(all_three))
        for group, contrast in result["contrasts"].items():
            passed_if_all = (
                not any(row["errors"] for row in contrast["pairs"])
                and contrast["gain_pct"]["main"] > alt
            )
            yield {
                "size_b": size,
                "candidate": group,
                "cal_1_tps": all_three[0],
                "cal_2_tps": all_three[1],
                "cal_3_tps": all_three[2],
                "n_retained": len(result["kept"]),
                "registered_bar_pct": result["noise_pct"],
                "all_three_bar_pct": alt,
                "main_gain_pct": contrast["gain_pct"]["main"],
                "registered_pass": contrast["passed"],
                "pass_with_all_three": passed_if_all,
                "decision_flips": passed_if_all != contrast["passed"],
            }


def tables(folder, series):
    return {
        "measurements.csv": encode(observations(series)),
        "sensitivity.csv": encode(gate_sensitivity(series)),
        "comparisons.csv": encode(compare_table(series)),
        "answers.csv": encode(answer_table(folder, series)),
    }
