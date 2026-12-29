"""Show observed graph use and a separate constrained-output validation."""

from __future__ import annotations

import csv
import json
from html import escape
from pathlib import Path
from statistics import fmean
from string import Template

from ..serving.protocol import LOADS
from ..serving.report import (
    LABELS,
    compare_panel,
    export_csv,
    head,
    related,
    table,
    theme,
)
from ..spec import digest
from .design import GRAPH
from .quality import questions
from .stability import repeatability

ARMS = {"A": "关闭图", "B": "解码图"}
SPLITS = {"dev": "原选参题", "test": "原失败题集", "fresh": "新增检查题"}


def details(rows):
    data = []
    for name in LOADS:
        for arm in ("A", "B"):
            group = [r for r in rows if r["tag"].startswith(arm)]
            counts = [r["loads"][name]["dispatch"] for r in group]
            full = sum(v["FULL"] for v in counts)
            other = sum(v["NONE"] for v in counts)
            data.append(
                [LABELS[name], arm, full, other, f"{100 * full / (full + other):.1f}%"]
            )
    return table(
        [head(s) for s in ("负载", "组别", "整图步数", "常规步数", "整图占比")], data
    )


def grades(rows):
    data = []
    for split, label in SPLITS.items():
        for arm in ("A", "B"):
            group = [r for r in rows if r["tag"].startswith(arm)]
            scores = [label, arm]
            for key in ("strict_miss", "value_miss"):
                for method in ("plain", "quality"):
                    scores.append(
                        " / ".join(str(32 - len(r[method][split][key])) for r in group)
                    )
            data.append(scores)
    return table(
        [head("题集"), head("组别")]
        + [head(a, b) for b in ("严格匹配", "数值正确") for a in ("无约束", "有约束")],
        data,
    )


def format_csv(out, finals, raw):
    with (out / "answers.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "trial",
                "split",
                "id",
                "kind",
                "expected_id",
                "plain",
                "constrained",
                "plain_strict",
                "constrained_strict",
                "plain_value",
                "constrained_value",
            ]
        )
        for r in finals:
            tag = r["tag"]
            for split in SPLITS:
                for i, q in enumerate(questions(split)):
                    texts = [raw[tag][m][split][i] for m in ("plain", "answers")]
                    # Keep model-generated fields inert if imported into a spreadsheet.
                    safe = [
                        "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) else s
                        for s in texts
                    ]
                    writer.writerow(
                        [tag, split, i, q["kind"], q["target"], *safe]
                        + [
                            int(i not in r[method][split][key])
                            for key in ("strict_miss", "value_miss")
                            for method in ("plain", "quality")
                        ]
                    )


def graph_panel(name, summary, by_tag):
    return compare_panel(name, summary, by_tag, ARMS)


def item_diff(by_tag, raw):
    result = []
    for a, b in (("A1", "B1"), ("A2", "B2")):
        rows = []
        misses = [set(by_tag[tag]["quality"]["fresh"]["strict_miss"]) for tag in (a, b)]
        old, new = misses
        result.append(
            f"<p><b>{a} → {b}</b>　严格匹配 {32 - len(old)}/32 → {32 - len(new)}/32，"
            f"新增错误 {len(new - old)} 题，纠正 {len(old - new)} 题。</p>"
        )
        for idx in sorted(old ^ new):
            answer = questions("fresh")[idx]["target"]
            observed = [escape(raw[tag]["answers"]["fresh"][idx]) for tag in (a, b)]
            state = (
                '<b class="fail">新增错误</b>'
                if idx in new
                else '<b class="fixed">纠正</b>'
            )
            rows.append([idx, answer, *observed, state])
        if rows:
            result.append(
                table(
                    [
                        head(k)
                        for k in (
                            "题号",
                            "期望工单号",
                            a + " 关图",
                            b + " 解码图",
                            "逐题变化",
                        )
                    ],
                    rows,
                )
            )
    return "".join(result)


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
    finals = [r for r in rows if r["mode"] == "final"]
    by_tag = {r["tag"]: r for r in rows}
    a1 = by_tag["A1"]["effective"]
    gains = summary["gain_pct"]
    mode = summary["recommendation"] == GRAPH

    def milliseconds(approach):
        return fmean(r["quality_us"]["test"][approach] / 1000 for r in finals)

    def peak(arm):
        return max(r["peak_mib"] / 1024 for r in finals if r["tag"].startswith(arm))

    def speed(arm):
        return fmean(
            r["loads"]["main"]["tps"] for r in finals if r["tag"].startswith(arm)
        )

    example = next(
        (
            (r["tag"], s, i)
            for s in ("test", "fresh", "dev")
            for r in finals
            for i in r["plain"][s]["strict_miss"]
            if i not in r["quality"][s]["strict_miss"]
        ),
        None,
    )
    proof = ""
    if example:
        tag, s, i = example
        result = raw[tag]
        proof = (
            f"<aside><b>实测样本　{tag} / {s} / {i}</b><p>{escape(questions(s)[i]['prompt'])}"
            f"</p><p>无约束　<code>{escape(result['plain'][s][i])}</code>　　有约束　"
            f"<code>{escape(result['answers'][s][i])}</code></p></aside>"
        )
    changes = repeatability(rows)
    overview = "检查各对收益、延迟和逐题输出后给出建议。"
    example_question = ""
    if not mode:
        overview = "未满足全部验收条件，保留关图对照。"
        for a, b in (("A1", "B1"), ("A2", "B2")):
            qa, qb = [set(by_tag[t]["quality"]["fresh"]["strict_miss"]) for t in (a, b)]
            if qb - qa:
                overview = (
                    f"在新增检查题上，{b} 比 {a} 新增 {len(qb - qa)} 道错题。"
                    "保留关图对照，实测加速未转为发布建议。"
                )
                i = min(qb - qa)
                case = questions("fresh")[i]
                actual = escape(raw[b]["answers"]["fresh"][i])
                example_question = (
                    f"<aside><b>实测样本　{b} / fresh / {i}</b><p>{escape(case['prompt'])}</p>"
                    f"<p>要求工单号 <code>{case['target']}</code>，{b} 返回 <code>{actual}</code>。"
                    "结果符合数字格式，取值却有误。</p></aside>"
                )
                break
    values = {
        **theme(),
        "date": escape(meta["start"][:10]),
        "expt": summary["surface"][:12],
        "default": f"{a1['max_num_seqs']} × {a1['max_num_batched_tokens']}",
        "device": escape(meta["preflight"][0]["name"]),
        "verdict": "解码图通过复验" if mode else "解码图未通过全部验收",
        "overview": overview,
        "example_question": example_question,
        "http_link": related(out, "rtx4090-http", "调度实验 ↗"),
        "answer": "格式检查通过"
        if not summary["format_vetoes"]
        else "格式检查发现回归",
        "quality": summary["quality_checks"],
        "completed": f"{summary['completed']:,}",
        "timed": f"{summary['timed']:,}",
        "time": f"{summary['trial_seconds'] / 60:.1f}",
        "trials": len(rows),
        "gain": f"{gains['main']:+.2f}%",
        "ratio": f"{1 + gains['main'] / 100:.2f}",
        "speed_a": f"{speed('A'):,.2f}",
        "speed_b": f"{speed('B'):,.2f}",
        "peak_a": f"{peak('A'):.2f}",
        "peak_b": f"{peak('B'):.2f}",
        "plain_time": f"{milliseconds('plain'):.1f}",
        "regex_time": f"{milliseconds('structured'):.1f}",
        "threshold": f"{summary['noise_pct']:.2f}",
        "baseline": " / ".join(f"{r['loads']['main']['tps']:.2f}" for r in rows[:3]),
        "vetoes": escape(" · ".join(summary["vetoes"]) or "通过全部复验条件"),
        "quality_vetoes": escape(
            " · ".join(summary["format_vetoes"])
            or "未发现新增错题，原失败题集四轮严格匹配均改善。"
        ),
        "tabs": "".join(
            f'<button aria-controls="load-{n}" aria-pressed="{str(n == "main").lower()}">{s}</button>'
            for n, s in LABELS.items()
        ),
        "panels": "".join(graph_panel(name, summary, by_tag) for name in LOADS),
        "counts": details(finals),
        "scores": grades(finals),
        "changes": item_diff(by_tag, raw),
        "a_flips": len(changes["a_flips"]),
        "b_flips": len(changes["b_flips"]),
        "lost_both": len(changes["lost_both"]),
        "fixed_both": len(changes["fixed_both"]),
        "case": proof,
        "bars": "".join(
            f'<tr><td>{ARMS[arm]}</td><td><span class="bar"><i style="width:{100 * speed(arm) / max(speed("A"), speed("B")):.2f}%"></i></span>'
            f"<b>{speed(arm):,.2f}</b></td><td>{peak(arm):.2f}</td></tr>"
            for arm in ("A", "B")
        ),
    }
    page = Template(
        Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    )
    (out / "report.html").write_text(page.substitute(values), encoding="utf-8")
    export_csv(out, rows)
    format_csv(out, finals, raw)
