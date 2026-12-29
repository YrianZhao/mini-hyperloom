"""Build or verify a self-contained, offline scale report from the frozen traces."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from statistics import fmean, stdev

from ..curve_report import curve_rows, service_options
from ..curve_report import data as curve_data
from ..serving.runner import read
from .design import BASE, ORDER, SPLITS, probes
from .models import SIZES, kv_bytes_per_token
from .replication import align, paired_html, replica_assets
from .select import Limits, select
from .tables import finals, read_series, summarize_arm, tables

ROOT = BASE.parent / "artifacts" / "rtx4090-scale"
TEMPLATE = Path(__file__).with_name("dashboard.html")


def smoke_checks(folder, series):
    before, after = read(folder / "shutdown.json")
    if not (
        before["shutdown_warning"] is True
        and after["shutdown_warning"] is False
        and before["effective"] == after["effective"]
        and after["group_released"] is True
        and after["surface"] == series["0.5"]["surface"]
        and all(
            row["tag"] == "smoke"
            and row["size"] == "0.5"
            and row["completed"] == 2
            and row["counts"]["FULL"] > 0
            and row["port_released"] is True
            and row["post_mib"] <= 16
            and row["pre_mib"] <= 16
            for row in (before, after)
        )
    ):
        raise ValueError("shutdown comparison missing or wrong scope")


def quality_deltas(result, raw, group):
    """Keep paired regressions and repairs separate even when totals match."""
    items = []
    for a, b in zip(finals(result, "A"), finals(result, group)):
        for split in SPLITS:
            baseline = set(a["quality"][split]["strict_miss"])
            candidate = set(b["quality"][split]["strict_miss"])
            for outcome, ids in (
                ("lost", candidate - baseline),
                ("fixed", baseline - candidate),
                ("both", baseline & candidate),
            ):
                for index in sorted(ids):
                    question = probes(split)[index]
                    items.append(
                        {
                            "visit": b["tag"],
                            "split": split,
                            "id": index,
                            "outcome": outcome,
                            "expected": question["target"],
                            "prompt": question["prompt"],
                            "a": raw[a["tag"]]["answers"][split][index],
                            "b": raw[b["tag"]]["answers"][split][index],
                        }
                    )
    return items


def details(folder, series):
    data = []
    for size, r in series.items():
        raw = {
            row["tag"]: row
            for row in map(
                json.loads, (folder / size / "rounds.jsonl").read_text().splitlines()
            )
        }
        cal = [x["loads"]["main"]["tps"] for x in r["rounds"][:3]]
        data.append(
            {
                "size": size,
                "peak": r["peak_mib"],
                "noise": r["noise_pct"],
                "cal": cal,
                "baseline": r["kept"],
                "unfiltered": max(0.6, 200 * stdev(cal) / fmean(cal)),
                "format_example": {
                    "free": raw["A1"]["plain"]["test"][20],
                    "constrained": raw["A1"]["answers"]["test"][20],
                    "expected": probes("test")[20]["target"],
                },
                "kv_kib": kv_bytes_per_token(size) // 1024,
                "arms": {k: summarize_arm(r, k) for k in "ABC"},
                "visits": {
                    row["tag"]: {
                        "peak": row["peak_mib"],
                        "loads": {
                            n: {
                                metric: metrics[metric]
                                for metric in ("tps", "ttft_ms", "tpot_ms")
                            }
                            for n, metrics in row["loads"].items()
                        },
                    }
                    for row in r["rounds"]
                    if not row["tag"].startswith("cal")
                },
                "contrasts": r["contrasts"],
                "changes": {k: quality_deltas(r, raw, k) for k in "BC"},
            }
        )
    return data


def static_rows(data):
    for d in data:
        a, b, c = (d["arms"][k]["loads"]["main"]["tps"] for k in "ABC")

        def verdict(group, d=d):
            return "通过" if d["contrasts"][group]["passed"] else "未通过"

        yield (
            "<tr>"
            + "".join(
                "<td>" + escape(x) + "</td>"
                for x in [
                    d["size"] + "B",
                    f"{a:,.2f}",
                    f"{b:,.2f}",
                    f"{c:,.2f}",
                    f"{1 + d['contrasts']['B']['gain_pct']['main'] / 100:.3f}×",
                    f"{d['contrasts']['C']['gain_pct']['main']:+.2f}%",
                    f"{d['peak'] / 1024:.2f}",
                    verdict("B"),
                    verdict("C"),
                ]
            )
            + "</tr>"
        )


def policies(series, replica):
    result = []
    for title, target in (
        ("4 GiB · 低显存", Limits(4, 1000, 120, 20, 0.90)),
        ("8 GiB · 高吞吐", Limits(8, 1000, 120, 20, 0.90)),
        ("16 GiB · 高匹配", Limits(16, 400, 250, 40, 1.0)),
        ("双机 · 重复验证", Limits(24, 400, 250, 40, 0.90, replicated=True)),
    ):
        x = select(series, replica, target)
        result.append(
            {
                "title": title,
                "limits": x["limits"],
                "selected": x["selected"],
                "eligible": x["eligible"],
                "profiles": [
                    {
                        k: p[k]
                        for k in (
                            "size",
                            "group",
                            "blockers",
                            "peak_gib",
                            "tps",
                            "ttft_ms",
                            "tpot_ms",
                            "strict",
                            "devices",
                        )
                    }
                    for p in x["profiles"]
                ],
            }
        )
    return result


def render(folder, series, replica):
    data = details(folder, series)
    total = sum(r["completed"] for r in series.values())
    n = sum(len(r["rounds"]) for r in series.values())
    if n != len(ORDER) * len(SIZES):
        raise ValueError("incomplete series")
    template = TEMPLATE.read_text()
    curve = curve_data(folder.parent / "rtx4090-curve")
    values = {
        "STARTS": str(n),
        "REPLICA": paired_html(series, replica),
        "CURVES": json.dumps(curve, allow_nan=False, separators=(",", ":")),
        "CURVETABLE": curve_rows(curve),
        "OPTIONS": json.dumps(
            list(service_options(curve)), allow_nan=False, separators=(",", ":")
        ),
        "POLICIES": json.dumps(
            policies(series, replica),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).replace("<", r"\u003c"),
        "TIMED": f"{total:,}",
        "PEAK": f"{max(d['peak'] for d in data) / 1024:.2f}",
        "TABLE": "\n".join(static_rows(data)),
        "DATA": json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", r"\u003c"),
    }
    for key, val in values.items():
        token = "@@" + key + "@@"
        if template.count(token) != 1:
            raise ValueError("missing or repeated template placeholder " + token)
        template = template.replace(token, val)
    return template


def verify_scale(folder=ROOT, *, write=False, assets=True):
    series = read_series(folder)
    smoke_checks(folder, series)
    other = folder.parent / "rtx4090-replica"
    replica = align(folder, other, series)
    if assets or write:
        outputs = {
            "report.html": render(folder, series, replica),
            **tables(folder, series),
        }
        files = {folder / name: text for name, text in outputs.items()}
        files.update(
            {
                other / name: text
                for name, text in replica_assets(other, series, replica).items()
            }
        )
        for dest, text in files.items():
            filename = dest.name
            if write:
                dest.write_bytes(text.encode())
            elif text.encode() != dest.read_bytes():
                raise ValueError("mismatching scale asset " + filename)
    for size, r in series.items():
        b, c = (r["contrasts"][k] for k in "BC")
        print(
            f"Qwen {size:>3}B  {len(r['rounds'])} starts  {r['completed']} timed  "
            f"B/A {1 + b['gain_pct']['main'] / 100:.3f}x ({'pass' if b['passed'] else 'reject'})  "
            f"C/A {c['gain_pct']['main']:+.2f}% ({'pass' if c['passed'] else 'reject'})"
        )
    for size, r in replica.items():
        print(
            f"Repeat {size:>3}B  {len(r['rounds'])} starts  {r['completed']} timed  "
            f"B/A {1 + r['contrasts']['B']['gain_pct']['main'] / 100:.3f}x  "
            f"C/A {r['contrasts']['C']['gain_pct']['main']:+.2f}%"
        )
    return list(series.values()) + list(replica.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="rebuild HTML and CSV after validation"
    )
    args = parser.parse_args()
    verify_scale(write=args.write)
