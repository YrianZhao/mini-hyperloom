"""Build a standalone, network-free report from a verified replay."""

from __future__ import annotations

import csv
import json
from html import escape
from pathlib import Path
from statistics import fmean
from string import Template

from ..spec import digest
from .protocol import DEFAULT, FACTORIAL, LOADS, cases

LABELS = {
    "main": "选参负载",
    "c8": "降低并发",
    "long": "加长输入",
    "mixed": "中英文混合",
}
FIELDS = [
    ("tps", "输出吞吐", "tok/s"),
    ("ttft_ms", "首个内容 P95", "ms"),
    ("tpot_ms", "后续 token P95", "ms"),
    ("e2e_ms", "端到端 P95", "ms"),
    ("mean_queue_ms", "平均排队", "ms"),
]
REASONS = {
    "gain_below_threshold": "首轮未过吞吐门槛",
    "gain_not_confirmed": "复测未确认收益",
    "accuracy": "质量分不足",
    "strict_miss": "新增格式或内容错误",
    "value_miss": "新增提取值错误",
    "ttft_p95": "首段等待超限",
    "tpot_p95": "后续输出耗时超限",
    "dropped_requests": "请求缺失",
    "dropped_or_short": "请求缺失或输出不足",
    "no_eligible_candidate": "无合格候选",
    "within_noise": "未超过噪声门槛",
    "strict_below_floor": "严格匹配率不足",
    "throughput": "吞吐未达标",
}


def label(config):
    return "默认" if config == DEFAULT else config.replace("x", " × ")


def why(reasons):
    return "、".join(
        dict.fromkeys(
            REASONS.get(x.split(":")[-1].split("=")[0], "未通过") for x in reasons
        )
    )


def head(title, unit=""):
    return f"<th>{title}<small>{unit}</small></th>"


def table(headers, rows, cls=""):
    return (
        '<div class="scroll"><table class="'
        + cls
        + '"><thead><tr>'
        + "".join(headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
        )
        + "</tbody></table></div>"
    )


def compare_panel(name, summary, by_tag, arm_names=None):
    arm_names = arm_names or {"A": "默认调度", "B": label(summary["challenger"])}
    a1, b1, b2, a2 = [by_tag[t]["loads"][name] for t in ("A1", "B1", "B2", "A2")]
    a = fmean((a1["tps"], a2["tps"]))
    b = fmean((b1["tps"], b2["tps"]))
    c, length = LOADS[name]
    low, high = a1["input_range"]
    lengths = str(length) if length else f"{low}–{high}"
    info = f"并发 {c}　/　输入 {lengths}　/　输出 32 tokens　/　每轮 128 个请求"
    ratios = [(p["ratios"][name] - 1) * 100 for p in summary["pairs"]]
    cards = (
        f"<div><span>A　{arm_names['A']}</span><strong>{a:,.2f}</strong> tok/s</div>"
        f"<div><span>B　{arm_names['B']}</span><strong>{b:,.2f}</strong> tok/s</div>"
        f"<div><span>两对吞吐增幅的均值</span><strong>{summary['gain_pct'][name]:+.2f}%</strong></div>"
    )
    rows = [
        [f"<b>{key}</b>　{arm_names[key[0]]}"]
        + [f"{m[field]:,.2f}" for field, _, _ in FIELDS]
        for key, m in zip(("A1", "B1", "B2", "A2"), (a1, b1, b2, a2))
    ]
    t = table([head("冷启顺序")] + [head(s, u) for _, s, u in FIELDS], rows)
    return (
        f'<article id="load-{name}" class="panel"><div class="hint">{info}</div>'
        f'<div class="readings">{cards}</div>{t}'
        f'<p class="note">B1 / A1　{ratios[0]:+.2f}%　　B2 / A2　{ratios[1]:+.2f}%</p></article>'
    )


def factorial(means):
    max_tps = max(r["tps"] for r in means.values())
    rows = []
    for config in FACTORIAL:
        r = means[config]
        bar = (
            f'<span class="bar"><i style="width:{r["tps"] / max_tps * 100:.2f}%"></i></span>'
            f"<b>{r['tps']:,.2f}</b>"
        )
        rows.append(
            [label(config), bar]
            + [f"{r[k]:,.2f}" for k in ("mean_queue_ms", "ttft_ms", "tpot_ms")]
        )
    return table(
        [
            head("序列 × 预算"),
            head("输出吞吐", "tok/s"),
            head("平均排队", "ms"),
            head("首段等待 P95", "ms"),
            head("后续 token P95", "ms"),
        ],
        rows,
        "factor",
    )


def timelines(raw):
    graphs = []
    batches = [
        raw["probe-" + c]["workloads"]["main"]["samples"][:16]
        for c in ("4x512", "16x512")
    ]
    scale = max(row[-1] for batch in batches for row in batch)
    for cap, rows in zip((4, 16), batches):
        right = f"{scale / 1e6:.2f} s"
        parts = [
            f"<figure><figcaption>序列上限 {cap} <span>预算 512</span></figcaption>",
            f'<svg role="img" aria-label="上限 {cap}，前十六个请求的等待和生成时间" viewBox="0 0 432 246">',
        ]
        for i in range(5):
            x = 32 + 92 * i
            parts.append(
                f'<path d="M{x} 4v213" stroke="#d8e3e6" stroke-dasharray="3 3"/>'
            )
            txt = right if i == 4 else f"{scale * i / 4e6:.2f}"
            parts.append(f'<text x="{x}" y="236" text-anchor="middle">{txt}</text>')
        for idx, _, _, start, first, _, end in rows:
            y = 6 + 13 * idx
            parts.append(f'<text x="1" y="{y + 8}">{idx:02d}</text>')
            tip = f"请求 {idx}　首段 {(first - start) / 1000:.1f} ms　完成 {(end - start) / 1000:.1f} ms"
            parts.append(f"<g><title>{tip}</title>")
            for left, right, fill in (
                (start, first, "#e7a242"),
                (first, end, "#007c73"),
            ):
                parts.append(
                    f'<rect x="{32 + 368 * left / scale:.3f}" y="{y}" width="{368 * (right - left) / scale:.3f}" height="9" fill="{fill}"/>'
                )
            parts.append("</g>")
        parts.append("</svg></figure>")
        graphs.append("".join(parts))
    return "".join(graphs)


def decisions(r, by_tag):
    rows = []
    for t in r["trials"]:
        tags = t["tags"]
        q = [by_tag[k]["quality"]["dev"] for k in tags]
        speed = " / ".join(f"{by_tag[k]['loads']['main']['tps']:.2f}" for k in tags)
        scores = " / ".join(str(v["n"] - len(v["strict_miss"])) for v in q)
        state = why(t["reasons"]) if not t["eligible"] else "通过初筛"
        if t["config"] == r["locked"]:
            state = "选入终验"
        rows.append(
            [label(t["config"]), speed, f"{t['gain_pct']:+.2f}%", scores, state]
        )
    return table(
        [
            head("配置"),
            head("首测 / 复测", "tok/s"),
            head("相对基线"),
            head("严格匹配", "正确数 / 每轮 32 题"),
            head("判定"),
        ],
        rows,
        "trials",
    )


def quality_table(by_tag):
    rows = []
    for tag in ("A1", "B1", "B2", "A2"):
        scores = [tag]
        for split in ("dev", "test"):
            q = by_tag[tag]["quality"][split]
            scores.extend(
                f"{q['n'] - len(q[k])}/{q['n']}" for k in ("strict_miss", "value_miss")
            )
        rows.append(scores)
    return table(
        [
            head("轮次"),
            head("严格", "选参题"),
            head("数值", "选参题"),
            head("严格", "未见题"),
            head("数值", "未见题"),
        ],
        rows,
    )


def quality_case(by_tag, raw):
    for split in ("test", "dev"):
        for key in ("B2", "A2", "B1", "A1"):
            q = by_tag[key]["quality"][split]
            for i in q["strict_miss"]:
                if i not in q["value_miss"]:
                    case = cases(split)[i]
                    target = (
                        case["target"]
                        if case["kind"] == "ticket"
                        else json.dumps({"id": case["target"]})
                    )
                    observed = raw[key]["answers"][split][i]
                    return (
                        f"<aside><b>实测样本　{key} / {split} / {i}</b>"
                        f"<p>要求 <code>{escape(target)}</code>，实际返回 "
                        f"<code>{escape(observed)}</code>。数值正确，严格检查未通过。</p></aside>"
                    )
    return ""


def export_csv(out, rows):
    with (out / "measurements.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(
            [
                "round",
                "stage",
                "config",
                "max_num_seqs",
                "max_num_batched_tokens",
                "load",
                "concurrency",
                "mean_prompt_tokens",
                "completed",
                "dropped",
                "elapsed_s",
            ]
            + [k for k, _, _ in FIELDS]
            + [
                "peak_mib",
                "wall_s",
                "ready_s",
                "dev_strict",
                "dev_value",
                "test_strict",
                "test_value",
            ]
        )
        for r in rows:
            cfg = r["effective"]
            for name, load in r["loads"].items():
                writer.writerow(
                    [
                        r["tag"],
                        r["mode"],
                        r["config"],
                        cfg["max_num_seqs"],
                        cfg["max_num_batched_tokens"],
                        name,
                        load["concurrency"],
                        load["mean_input"],
                        load["completed"],
                        load["dropped"],
                        load["elapsed_s"],
                    ]
                    + [load[k] for k, _, _ in FIELDS]
                    + [r["peak_mib"], r["wall_s"], r["ready_s"]]
                    + [
                        r["quality"].get(split, {}).get(kind, "")
                        for split in ("dev", "test")
                        for kind in ("score", "value_score")
                    ]
                )


def related(out, folder, title):
    """Standalone reports should only link to experiments present beside them."""
    if not (out.parent / folder / "report.html").is_file():
        return ""
    return f'<a href="../{escape(folder)}/report.html">{escape(title)}</a>'


def theme():
    root = Path(__file__).parent
    return {
        "theme": (root / "theme.css").read_text(encoding="utf-8"),
        "tabs_script": (root / "tabs_script.js").read_text(encoding="utf-8"),
    }


def render(out, summary):
    meta = json.loads((out / "manifest.json").read_text())
    raw = {
        r["tag"]: r
        for r in map(json.loads, (out / "rounds.jsonl").read_text().splitlines())
    }
    rows = summary["rounds"]
    if digest(meta["contract"]) != summary["surface"] or any(
        digest(raw[r["tag"]]) != r["raw_sha256"] for r in rows
    ):
        raise ValueError("evidence changed while rendering")
    by_tag = {r["tag"]: r for r in rows}
    default = rows[0]["effective"]
    default_name = (
        str(default["max_num_seqs"]) + " × " + str(default["max_num_batched_tokens"])
    )
    diagnostic = summary["locked"] == DEFAULT
    verdict = (
        "保留默认调度"
        if summary["recommendation"] == DEFAULT
        else "采用 " + label(summary["recommendation"])
    )
    if diagnostic:
        reason = (
            "没有配置通过选参门槛。下面的 B 是预先指定的诊断组，复验结果不能用于改选。"
        )
    elif summary["vetoes"]:
        worst = min((p["ratios"]["mixed"], p["b"]) for p in summary["pairs"])
        reason = f"主负载的配对吞吐变化为 {summary['gain_pct']['main']:+.2f}%。"
        if worst[0] < 0.95:
            reason += f"混合负载 {worst[1]} 比配对默认组慢 {(1 - worst[0]) * 100:.2f}%，超出 5% 限制。"
        if any("strict_below_floor" in v for v in summary["vetoes"]):
            reason += "严格匹配未达底线，业务上线条件仍未满足。"
        else:
            reason += "候选未通过全部验收条件。"
    else:
        reason = "候选通过选参和独立复验。建议仅限本次设备、模型与测试负载。"
    a = summary["factorial_means"]["4x512"]
    b = summary["factorial_means"]["16x512"]
    baseline = " / ".join(f"{r['loads']['main']['tps']:.2f}" for r in rows[:3])
    vetoes = escape("  ·  ".join(summary["vetoes"]) or "全部通过")
    values = {
        **theme(),
        "engine_link": related(out, "rtx4090", "引擎实验"),
        "graph_link": related(out, "rtx4090-graphs", "解码图与逐题核验"),
        "verdict": verdict,
        "reason": reason,
        "default": default_name,
        "device": escape(meta["preflight"][0]["name"]),
        "memory": f"{meta['preflight'][0]['total_mib'] / 1024:.0f}",
        "date": escape(meta["start"][:10]),
        "expt": summary["surface"][:12],
        "trials": len(rows),
        "completed": f"{summary['completed']:,}",
        "timed": f"{summary['timed']:,}",
        "peak": f"{summary['peak_mib'] / 1024:.2f}",
        "wall": f"{summary['trial_seconds'] / 60:.1f}",
        "search": f"{summary['search_seconds'] / 60:.1f}",
        "quality": summary["quality_checks"],
        "threshold": f"{summary['noise_pct']:.2f}",
        "baseline": baseline,
        "reference": f"{summary['baseline_tps']:.2f}",
        "challenger": label(summary["challenger"]),
        "mode": "诊断对照" if diagnostic else "独立复验",
        "vetoes": vetoes,
        "selected": decisions(summary, by_tag),
        "tabs": "".join(
            f'<button aria-controls="load-{n}" aria-pressed="{str(n == "main").lower()}">{s}</button>'
            for n, s in LABELS.items()
        ),
        "panels": "".join(compare_panel(name, summary, by_tag) for name in LOADS),
        "factor_table": factorial(summary["factorial_means"]),
        "factor_gain": f"{b['tps'] / a['tps']:.2f}",
        "queue_a": f"{a['mean_queue_ms']:.2f}",
        "queue_b": f"{b['mean_queue_ms']:.2f}",
        "timeline": timelines(raw),
        "quality_scores": quality_table(by_tag),
        "case": quality_case(by_tag, raw),
        "runtime": escape(
            f"vLLM {meta['versions']['vllm']}　/　PyTorch {default['torch']}　/　CUDA {default['cuda']}"
        ),
    }
    template = Template(
        Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    )
    (out / "report.html").write_text(template.substitute(values), encoding="utf-8")
    export_csv(out, rows)
