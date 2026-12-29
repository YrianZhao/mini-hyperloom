"""Compare an offline job list under prefix caching and a matched negative control."""

from __future__ import annotations

import json
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import fmean
from string import Template

from ..goodput.design import cases
from ..scale.tables import encode
from ..serving.runner import read
from .design import DOCUMENTS, SIZES, planned
from .runner import replay

ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "rtx4090-prefix"
LABELS = {"R": "开 · 原序", "G": "开 · 分组", "X": "关 · 原序", "Y": "关 · 分组"}
ERRORS = {
    "speed": "答对吞吐增幅低于 5%",
    "mechanism": "命中比例提升不足 10 个百分点",
    "control": "与关缓存对照的增幅相差不足 5 个百分点",
    "p95": "请求 P95 增长超过 10%",
    "new_errors": "新增错题",
    "quality": "正确率低于 95%",
}


def reason(veto):
    tag, why = veto.split(":")
    return tag + " " + ERRORS[why]


def measurements(studies):
    for size, r in studies.items():
        for row in r["rounds"]:
            yield {
                "size_b": size,
                "visit": row["tag"],
                "prefix": row["effective"]["prefix"],
                "grouped": row["tag"][0] in ("G", "Y"),
                **{
                    k: row[k]
                    for k in (
                        "n",
                        "right",
                        "seconds",
                        "rps",
                        "correct_rps",
                        "p95_ms",
                        "tokens",
                        "queries",
                        "hits",
                        "hit_share",
                        "order_us",
                        "restore_us",
                        "mean_input",
                        "mean_output",
                        "peak_mib",
                        "ready_s",
                        "wall_s",
                        "sha256",
                    )
                },
                "incorrect": " ".join(map(str, row["wrong"])),
            }


def requests(folder):
    for size in SIZES:
        for line in (folder / size / "rounds.jsonl").read_text().splitlines():
            row = json.loads(line)
            for send, (i, n, m, a, b, reply) in enumerate(row["samples"]):
                ticket = cases()[i]
                yield {
                    "size_b": size,
                    "visit": row["tag"],
                    "slot": send,
                    "item": i,
                    "doc": i % DOCUMENTS,
                    "input_tokens": n,
                    "output_tokens": m,
                    "start_us": a,
                    "end_us": b,
                    "target": ticket["target"],
                    "answer": reply,
                    "correct": reply == ticket["target"],
                }


def contrast(studies):
    for size, r in studies.items():
        for i, p in enumerate(r["pairs"], 1):
            a, b = p["enabled"], p["disabled"]
            yield {
                "size_b": size,
                "pair": i,
                "on_gain": a["gain"],
                "off_gain": b["gain"],
                "gain_difference": p["gain_difference"],
                "hit_delta": a["hit_delta"],
                "p95_ratio": a["p95_ratio"],
                "new_errors": " ".join(map(str, a["lost"])),
                "fixes": " ".join(map(str, a["fixed"])),
                "vetoes": " | ".join(x for x in r["vetoes"] if x.startswith(f"G{i}:")),
                "both_pairs_pass": r["passed"],
            }


def tr(cells):
    return "<tr>" + "".join("<td>" + escape(str(c)) + "</td>" for c in cells) + "</tr>"


def pair_mean(r, key="enabled"):
    vals = [p[key]["gain"] for p in r["pairs"]]
    if None in vals:
        return "分母为零"
    return f"{fmean(vals):+.2%}"


def percent(v, as_points=False):
    if v is None:
        return "分母为零"
    return f"{100 * v:+.2f}" if as_points else f"{v:+.2%}"


def render(studies):
    cards, main, visits, contrasts = [], [], [], []
    for size, r in studies.items():
        a, b = (r["groups"][k] for k in "RG")
        status = "两对均通过" if r["passed"] else "未通过"
        rejection = (
            "，".join(map(reason, r["vetoes"]))
            or "两对均满足速度、命中、延迟和逐题要求。"
        )
        cards.append(f"""<article class="pad">
        <div class="tag"><h3>Qwen2.5 · {size}B</h3><span class="{"ok" if r["passed"] else "fail"}">{status}</span></div>
        <div class="number">{pair_mean(r)}<small>启用缓存时，配对答对吞吐增幅</small></div>
        <p>关闭缓存时同一重排为 <b>{pair_mean(r, "disabled")}</b>。以下按所有输入 token 计算命中比例。</p>
        <div class="bar"><b>原序</b><div class="track"><i style="width:{100 * a["hit_share"]:.3f}%"></i></div><b>{a["hit_share"]:.2%}</b></div>
        <div class="bar"><b>分组</b><div class="track"><i style="background:var(--green);width:{100 * b["hit_share"]:.3f}%"></i></div><b>{b["hit_share"]:.2%}</b></div>
        <p class="why">{escape(rejection)}</p></article>""")
        for k, label in LABELS.items():
            g = r["groups"][k]
            main.append(
                tr(
                    [
                        f"{size}B · {k}",
                        label,
                        f"{g['rps']:.2f}",
                        f"{g['correct_rps']:.2f}",
                        f"{g['right']}/{g['n']}",
                        f"{g['hit_share']:.2%}",
                        f"{g['seconds']:.3f}",
                        f"{g['p95_ms']:.1f}",
                    ]
                )
            )
        for row in r["rounds"]:
            visits.append(
                tr(
                    [
                        f"{size}B · " + row["tag"],
                        f"{row['correct_rps']:.2f}",
                        row["right"],
                        f"{row['hits']:,} / {row['tokens']:,}",
                        f"{row['p95_ms']:.1f}",
                        row["order_us"],
                        row["restore_us"],
                        f"{row['peak_mib'] / 1024:.2f}",
                    ]
                )
            )
        for i, pair in enumerate(r["pairs"], 1):
            a, b = pair["enabled"], pair["disabled"]
            contrasts.append(
                tr(
                    [
                        f"{size}B · {i}",
                        percent(a["gain"]),
                        percent(b["gain"]),
                        percent(pair["gain_difference"], True),
                        percent(a["hit_delta"], True),
                        percent(a["p95_ratio"] - 1),
                        len(a["lost"]),
                        len(a["fixed"]),
                    ]
                )
            )
    orders = {}
    for tag in ("R1", "G1", "R2", "G2"):
        ids = [q["index"] % DOCUMENTS for q in planned(tag)[:64]]
        orders[tag] = {"ids": ids, "count": len(set(ids))}
    return Template(Path(__file__).with_name("dashboard.html").read_text()).substitute(
        cards="".join(cards),
        rows="".join(main),
        visits="".join(visits),
        pairs="".join(contrasts),
        orders=json.dumps(orders, separators=(",", ":")),
    )


def verify_prefix(folder=ROOT, *, write=False, assets=True):
    studies = {}
    times = []
    for size in SIZES:
        root = folder / size
        replay(root, size)
        manifest = read(root / "manifest.json")
        original = read(folder.parent / "rtx4090-scale" / size / "manifest.json")
        if any(
            manifest[k] != original[k]
            for k in ("environment", "versions", "device_tag")
        ):
            raise ValueError(
                "queue experiment requires the primary GPU and environment"
            )
        times.append(datetime.fromisoformat(manifest["start"]))
        studies[size] = read(root / "summary.json")
    if times != sorted(set(times)):
        raise ValueError("mismatched queue study order")
    if assets or write:
        outputs = {
            "measurements.csv": encode(measurements(studies)),
            "requests.csv": encode(requests(folder)),
            "pairs.csv": encode(contrast(studies)),
            "report.html": render(studies),
        }
        for name, data in outputs.items():
            if write:
                (folder / name).write_bytes(data.encode())
            elif (folder / name).read_bytes() != data.encode():
                raise ValueError("changed prefix report " + name)
    for size, r in studies.items():
        print(
            "Prefix order",
            size,
            "B",
            r["completed"],
            "timed",
            pair_mean(r),
            pair_mean(r, "disabled"),
            r["vetoes"] or "pass",
        )
    return list(studies.values())


if __name__ == "__main__":
    verify_prefix(write=True)
