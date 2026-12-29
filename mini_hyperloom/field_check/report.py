"""Summaries of the prompt comparison with an explicit denominator per template."""

from __future__ import annotations

import json
from html import escape
from statistics import fmean

from ..scale.design import BASE
from ..scale.tables import encode
from ..serving.runner import read
from .design import cases
from .runner import replay

ROOT = BASE.parent / "artifacts" / "rtx4090-field"


def visits(result, g):
    return [r for r in result["rounds"] if r["tag"].startswith(g)]


def stats(result, g, v):
    data = [r["variants"][v] for r in visits(result, g)]
    counts = {
        template: sum(
            c["correct"]
            for row in data
            for name, c in row["strata"].items()
            if name.startswith(template + "_")
        )
        for template in ("same", "novel")
    }
    return {
        "counts": counts,
        **{
            k: fmean(r[k] for r in data)
            for k in ("goodput", "rps", "p95_ms", "mean_input", "mean_output")
        },
        **{k: sum(r[k] for r in data) for k in ("n", "correct", "on_time_right")},
    }


def table(raw):
    for r in raw:
        x, y = (r["variants"][v]["samples"] for v in "XY")
        for i, (first, second) in enumerate(zip(x, y)):
            q = cases()[i]
            yield {
                "visit": r["tag"],
                "item": i,
                "X_answer": first[-1],
                "Y_answer": second[-1],
                "X_ms": (first[4] - first[3]) / 1000,
                "Y_ms": (second[4] - second[3]) / 1000,
                "X_prompt_tokens": first[1],
                "Y_prompt_tokens": second[1],
                "X_correct": first[-1] == q["target"],
                "Y_correct": second[-1] == q["target"],
                **q,
            }


def tr(items):
    return "<tr>" + "".join("<td>" + escape(str(x)) + "</td>" for x in items) + "</tr>"


def block(result, folder=ROOT):
    rows = []
    for g in "DB":
        for v in "XY":
            p = stats(result, g, v)
            rows.append(
                tr(
                    [
                        g + " · " + ("原指令" if v == "X" else "点名字段"),
                        f"{100 * p['correct'] / p['n']:.2f}%",
                        p["counts"]["same"],
                        p["counts"]["novel"],
                        f"{p['mean_input']:.1f}",
                        f"{p['rps']:.2f}",
                        f"{p['goodput']:.2f}",
                        f"{p['p95_ms']:.1f}",
                    ]
                )
            )
    pairs = []
    for r in result["rounds"]:
        a, b = (r["variants"][v] for v in "XY")
        pairs.append(
            tr(
                [
                    r["tag"],
                    " → ".join(r["variants"]),
                    a["correct"],
                    b["correct"],
                    len(r["fixes"]),
                    len(r["new_errors"]),
                    f"{a['goodput']:.2f}",
                    f"{b['goodput']:.2f}",
                    f"{r['ratio']:.3f}×" if r["ratio"] is not None else "—",
                ]
            )
        )
    raw = list(map(json.loads, (folder / "rounds.jsonl").read_text().splitlines()))
    examples = []
    used = set()
    for typ, label in (
        ("fixes", "原错新对"),
        ("new_errors", "原对新错"),
        ("both", "两次都错"),
    ):
        for r, actual in zip(result["rounds"], raw):
            indices = (
                r[typ]
                if typ != "both"
                else sorted(
                    set(r["variants"]["X"]["wrong"]) & set(r["variants"]["Y"]["wrong"])
                )
            )
            if not indices:
                continue
            i = next((i for i in indices if i not in used), indices[0])
            used.add(i)
            q = cases()[i]
            a, b = (actual["variants"][v]["samples"][i][-1] for v in "XY")
            examples.append(
                f"<article><b>{r['tag']} · #{i}　{label}</b><p>X　{escape(q['X'])}</p><p>Y　{escape(q['Y'])}</p>"
                f"<p>目标 {escape(q['target'])}　X → {escape(a)}　Y → {escape(b)}</p></article>"
            )
            break
    return f"""
<h2 id="prompt"><span>06</span>用另外 512 条工单检验字段指令</h2>
<div class="card pad"><b>同一组执行策略内比较 X 和 Y</b>
<p>最初 512 题里，英文旧工单在前、待处理工单在后时，三种模式都经常返回旧编号。针对这个现象，X 仍按语义描述目标，Y 明确指出待提取的字段标签。只替换请求开头的指令，记录正文与正则不变。每次请求都只看到自己的正文，没有期望答案字段。</p>
<p>这是一项发现问题后追加的独立验证。新题全部更换编号，半数保留原模板，半数更换标签与表述。D 为自动策略，B 为仅解码开图。每个服务内依次测试两种措辞，第二轮交换先后顺序。每种措辞单独预热 32 题，表中两轮合计 1,024 次作答。两类模板各 512 次。</p></div>
<div class="card panel"><div class="scroll">
<table aria-label="独立题集表现"><thead><tr><th>策略与指令</th><th>严格正确率</th><th>原模板答对</th><th>新模板答对</th><th>平均输入 token</th><th>总条数/s</th><th>按时答对/s</th><th>P95 ms</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
</div><div class="caption">模型、调度、约束格式、工单和时间预算保持一致。指令长度可能不同，差异反映整条指令的综合影响。模板化日志也可以直接按字段解析，这里只把它用作能够逐题验收的推理负载。</div></div>
<div class="card panel"><div class="scroll">
<table aria-label="逐次错误和修复"><thead><tr><th>轮次</th><th>次序</th><th>X 答对</th><th>Y 答对</th><th>纠正</th><th>新错</th><th>X 有效/s</th><th>Y 有效/s</th><th>Y / X</th></tr></thead><tbody>{"".join(pairs)}</tbody></table>
</div><div class="caption">每轮分母均为 512。逐题核对新增和纠正的错误，保留真实答案。吞吐有顺序和预热效应，需要分别看两对。<a href="../rtx4090-field/requests.csv">逐题 X/Y 表</a>　<a href="../rtx4090-field/rounds.jsonl">原始记录</a>　<a href="../rtx4090-field/manifest.json">协议</a></div></div>
<div class="examples panel">{"".join(examples)}</div>"""


def verify_field(folder=ROOT, *, write=False, assets=True):
    replay(folder)
    result = read(folder / "summary.json")
    gp = read(folder.parent / "rtx4090-goodput" / "manifest.json")
    meta = read(folder / "manifest.json")
    if any(meta[k] != gp[k] for k in ("device_tag", "environment", "versions")):
        raise ValueError("different machine or environment in the label study")
    if assets or write:
        raw = list(map(json.loads, (folder / "rounds.jsonl").read_text().splitlines()))
        data = encode(table(raw)).encode()
        dest = folder / "requests.csv"
        if write:
            dest.write_bytes(data)
        elif dest.read_bytes() != data:
            raise ValueError("field table differs from observations")
    print(
        "Prompt check",
        len(result["rounds"]),
        "starts",
        result["completed"],
        "timed requests",
    )
    return result


if __name__ == "__main__":
    verify_field(write=True)
