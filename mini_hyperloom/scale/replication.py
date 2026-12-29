"""Evaluate prespecified repeats on a second physical GPU without pooling raw speeds."""

from __future__ import annotations

from html import escape

from ..serving.protocol import LOADS
from ..serving.runner import read
from .tables import encode, read_series, summarize_arm, tables

REPEAT_SIZES = ("1.5", "7")


def align(main_dir, repeat_dir, primary):
    replica = read_series(repeat_dir, REPEAT_SIZES)
    for size, repeat in replica.items():
        m, n = (
            read(folder / size / "manifest.json") for folder in (main_dir, repeat_dir)
        )
        if m["device_tag"] == n["device_tag"]:
            raise ValueError("second run must be on a different physical GPU")
        if any(m[k] != n[k] for k in ("contract", "environment", "versions")):
            raise ValueError("different study or dependency lock on second machine")
        if repeat["surface"] != primary[size]["surface"]:
            raise ValueError("different protocol on repeat")
        a, b = (
            s["rounds"][3]["loads"]["mixed"]["length_hash"]
            for s in (primary[size], repeat)
        )
        if a != b:
            raise ValueError("different tokenization on repeat")
    return replica


def comparison(primary, replica):
    for size in REPEAT_SIZES:
        left, right = primary[size], replica[size]
        for k in "BC":
            first, second = left["contrasts"][k], right["contrasts"][k]
            for name in LOADS:
                rg = [r["gain_pct"][name] for r in (first, second)]
                yield {
                    "size_b": size,
                    "arm": k,
                    "workload": name,
                    "primary_gain_pct": rg[0],
                    "replica_gain_pct": rg[1],
                    "both_positive": min(rg) > 0,
                    "both_negative": max(rg) < 0,
                    "pass_primary": first["passed"],
                    "pass_replica": second["passed"],
                    "pass_both": first["passed"] and second["passed"],
                    "errors_primary": " | ".join(first["vetoes"]),
                    "errors_replica": " | ".join(second["vetoes"]),
                }


def paired_html(primary, replica):
    lines = []
    for row in comparison(primary, replica):
        if row["workload"] != "main":
            continue

        def label(gain, ok):
            return f"{1 + gain / 100:.3f}×　" + ("通过" if ok else "未通过")

        size = row["size_b"]
        baselines = [
            summarize_arm(s[size], "A")["loads"]["main"]["tps"]
            for s in (primary, replica)
        ]
        cells = [
            size + "B",
            row["arm"],
            f"{baselines[0]:,.1f}",
            label(row["primary_gain_pct"], row["pass_primary"]),
            f"{baselines[1]:,.1f}",
            label(row["replica_gain_pct"], row["pass_replica"]),
            "两台均通过" if row["pass_both"] else "暂不推广",
        ]
        lines.append(
            "<tr>" + "".join("<td>" + escape(c) + "</td>" for c in cells) + "</tr>"
        )
    return "\n".join(lines)


def replica_assets(folder, primary, replica):
    return {
        **tables(folder, replica),
        "across_devices.csv": encode(comparison(primary, replica)),
    }
