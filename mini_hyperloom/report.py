"""Static, offline report. Build only after a successful replay."""

import json
from html import escape
from pathlib import Path
from statistics import fmean
from string import Template

from .spec import LOADS, ROOT, answers


def why_rejected(reasons):
    labels = {
        "accuracy": "质量分低于门槛",
        "new_wrong_answer": "出现新增错题",
        "dropped_requests": "请求未完成",
        "dropped_or_short": "请求丢失或生成过短",
        "tpot_p95": "后续 token 耗时超限",
        "ttft_p95": "首 token 等待超限",
        "gain_not_confirmed": "复测未确认收益",
        "gain_below_threshold": "首测未越过噪声门槛",
    }
    keys = [r.split(":")[-1] for r in reasons]
    return " · ".join(dict.fromkeys(labels.get(key, key) for key in keys))


def comparison(report, name):
    finals = [r for r in report["rounds"] if r["tag"].startswith("final-")]
    if not finals:
        return "<p>没有候选配置通过选参，未启动独立验收。</p>"
    a, b, c, d = [row[name] for row in finals]
    work = LOADS[name]
    info = (
        f"并发 {work.concurrency}　·　输入 {work.input_len} / 输出 {work.output_len} tokens"
        f"　·　每轮 {work.requests} 个请求"
    )
    bars = []
    for metric, title, unit in [
        ("tps", "输出吞吐", "tok/s"),
        ("ttft_ms", "首个 token 等待 P95", "ms"),
        ("tpot_ms", "每个后续 token 耗时 P95", "ms"),
    ]:
        x, y = (fmean([u[metric], v[metric]]) for u, v in ((a, d), (b, c)))
        group = f"<article><h3>{title} <small>{unit}</small></h3>"
        for label, value in (("A", x), ("B", y)):
            width = 100 * value / max(x, y)
            group += (
                f'<div class="bar {label}"><b>{label}</b><i><span style="width:{width:.2f}%">'
                f"</span></i><strong>{value:,.2f}</strong></div>"
            )
        bars.append(group + "</article>")
    gain = report["gain_pct"][name]
    return f"""<div class="work"><div><b>{info}</b>
    <p>按 A₁ → B₁ → B₂ → A₂ 重启引擎。柱长表示每种配置两轮指标的均值。</p></div>
    <div class="gain">{gain:+.1f}%<small>配对吞吐增幅</small></div></div>
    <div class="bars">{"".join(bars)}</div>"""


def render(out, report):
    meta = json.loads((out / "manifest.json").read_text())
    gpu = meta["preflight"][0]
    raw = [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]
    rows = report["rounds"]
    completed = sum(row[k]["completed"] for row in rows for k in LOADS if k in row)
    sent = sum(LOADS[k].requests for row in rows for k in LOADS if k in row)
    correct = [20 - len(r["miss"]) for r in rows]
    scores = (
        str(min(correct))
        if min(correct) == max(correct)
        else f"{min(correct)}–{max(correct)}"
    )
    baseline = report["recommendation"] == ROOT
    tests = []
    for i, t in enumerate(report["trials"], 1):
        verdict = "通过" if t["eligible"] else "拒绝"
        reason = why_rejected(t["reasons"]) or (
            "更新最佳配置"
            if t["config"] == t["incumbent"]
            else "未超过当前最佳的噪声门槛"
        )
        tests.append(f"""<tr><td>{i:02}</td><td>{t["config"]}</td>
        <td>{t["gain_pct"]:+.2f}%</td><td>{t["action"]}</td><td>{verdict}</td>
        <td>{escape(reason)}</td></tr>""")
    measurements = []
    for r in rows:
        for key in LOADS:
            if key not in r:
                continue
            m = r[key]
            measurements.append(f"""<tr><td>{r["tag"]}</td><td>{r["config"]}</td>
            <td>{key}</td><td>{m["tps"]:.2f}</td><td>{m["ttft_ms"]:.2f}</td>
            <td>{m["tpot_ms"]:.2f}</td><td>{m["completed"]}</td><td>{20 - len(r["miss"])}/20</td></tr>""")
    changed = []
    for row in raw[3:]:
        for idx, (answer, output) in enumerate(zip(answers(), row["answers"])):
            if output.strip() != answer and all(
                r["answers"][idx].strip() == answer for r in raw[:3]
            ):
                changed.append(
                    f"<tr><td>{escape(row['tag'])}</td><td>{escape(row['config'])}</td>"
                    f"<td>{idx + 1}</td><td>{answer}</td><td>{escape(output)}</td></tr>"
                )
    evidence = ""
    if changed:
        evidence = (
            '<h3 class="note">三轮基线都答对、后续出现格式或内容变化的题</h3>'
            '<div class="scroll"><table><thead><tr><th>轮次</th><th>配置</th>'
            "<th>题号</th><th>期望编号</th><th>模型原文</th></tr></thead><tbody>"
            + "".join(changed)
            + "</tbody></table></div>"
        )
    template = Template(Path(__file__).with_name("report.html").read_text())
    page = template.substitute(
        status="保留基线" if baseline else "推荐候选配置",
        config=report["recommendation"],
        verdict_class="warn" if baseline else "ok",
        gpu=escape(gpu["name"]),
        date=escape(meta["start"][:10]),
        version=escape(meta["contract"]["vllm"]),
        peak=f"{max(r['peak_mib'] for r in raw) / 1024:.2f}",
        completed=f"{completed:,}/{sent:,}",
        quality=scores,
        count=len(raw),
        root=ROOT,
        locked=report["locked"],
        noise=f"{report['noise_pct']:.2f}",
        limit=f"{report['ttft_budget_ms']:.1f}",
        tune=comparison(report, "tune"),
        holdout=comparison(report, "holdout"),
        evidence=evidence,
        trials="".join(tests),
        rows="".join(measurements),
        veto=escape(
            "　".join(report["vetoes"])
            or ("未进入终验" if report["locked"] == ROOT else "两组负载均通过验收")
        ),
    )
    (out / "report.html").write_text(page)
