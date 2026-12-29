"""Build the offline front page from real replays and explicitly labelled simulations."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from string import Template

from .__main__ import reconstruct
from .graphs.stability import repeatability
from .serving.report import label
from .spec import LOADS

ROOT = Path(__file__).resolve().parents[1]
CHANGES = (
    ("actual", "原始记录", "全部约束通过，保留候选。"),
    ("drop", "模拟漏掉 1 条请求", "少了一条留出请求，不能用未完成的批次换取更高吞吐。"),
    (
        "quality",
        "模拟 20 题全答错",
        "请求数完整，但候选在原本正确的题目上给出了错误答案。",
    ),
)


def scenario(key, explanation, result):
    b = next(r for r in result["rounds"] if r["tag"] == "final-b2")
    count = b["holdout"]["completed"]
    total = LOADS["holdout"].requests
    number = 20 - len(b["miss"])
    verdict = label(result["recommendation"])
    recorded = key == "actual"
    rejected = bool(result["vetoes"])
    state = "reject" if rejected else "accept"
    action = "退回起点" if rejected else "推荐候选"
    kind = "原始实测" if recorded else "模拟故障"
    gain = 1 + result["gain_pct"]["tune"] / 100
    trace = " · ".join(result["vetoes"]) or "无拒绝理由"
    if recorded == rejected:
        raise ValueError(
            "the demo requires a real successful trial and two real vetoes on injection"
        )
    return f"""
<article class="scenario {state}" id="case-{key}">
  <div class="decision"><span>{kind}　/　{action}</span><strong>{verdict}</strong></div>
  <div class="facts">
    <div><span>主负载配对吞吐</span><b>{gain:.2f} ×</b></div>
    <div><span>B2 留出请求</span><b>{count} / {total}</b></div>
    <div><span>B2 编号严格匹配</span><b>{number} / 20</b></div>
    <div class="outcome"><b>{explanation}</b><code>{escape(trace)}</code></div>
  </div>
</article>"""


def distribution(values):
    """First-pair correctness map. All 32 labels come directly from the held-out results."""
    a, b = [
        set(
            next(r for r in values["rounds"] if r["tag"] == k)["quality"]["fresh"][
                "strict_miss"
            ]
        )
        for k in ("A1", "B1")
    ]
    labels = []
    for idx in range(32):
        if idx in b - a:
            kind, title = "lost", "新增错误"
        elif idx in a - b:
            kind, title = "fixed", "纠正"
        elif idx in a:
            kind, title = "missed", "两组都错"
        else:
            kind, title = "ok", "两组都对"
        labels.append(
            f'<span class="{kind}" title="题号 {idx}，{title}" aria-label="题号 {idx}，{title}">{idx:02d}</span>'
        )
    return {
        "tiles": "".join(labels),
        "new_errors": len(b - a),
        "corrected": len(a - b),
        "score_a": 32 - len(a),
        "score_b": 32 - len(b),
    }


def extensions():
    from .goodput.report import format_ratio
    from .prefix.report import pair_mean
    from .quant.evidence import LABELS, entries
    from .scale.models import SIZES
    from .scale.replication import REPEAT_SIZES

    def read_result(subdir):
        return json.loads((ROOT / "artifacts" / subdir / "summary.json").read_text())

    primary = {s: read_result("rtx4090-scale/" + s) for s in SIZES}
    repeats = {s: read_result("rtx4090-replica/" + s) for s in REPEAT_SIZES}
    task = read_result("rtx4090-goodput")
    field = read_result("rtx4090-field")
    curve = [read_result("rtx4090-curve/" + s) for s in SIZES]
    prefix = [read_result("rtx4090-prefix/" + s) for s in ("3", "7")]
    limits = read_result("rtx4090-concurrency")
    first_limit = read_result("rtx4090-concurrency/host1")
    quant = {k: read_result("rtx4090-quant/" + k) for k, _ in entries()}
    big = (
        "repack-72"
        if "repack-72" in quant
        else "72-awq"
        if "72-awq" in quant
        else "32-g8"
    )
    highest = "72B" if big in ("72-awq", "repack-72") else "32B"
    quote = "短工单未达到自动替换条件，保留参考方案。"
    if "confirm" in quant:
        frozen = quant["confirm"]
        label = LABELS[frozen["selection"]["winner"]]
        if frozen["passed"]:
            quote = f"32B 新题验收通过。{label} 相对 GPTQ 8-bit 在 500 ms 内每秒答对数的配对平均增幅为 {frozen['mean_gain']:.2%}。"
        else:
            quote = f"{label} 进入新题复验，未通过全部工单约束。"
    if "repack-32" in quant:
        pack = quant["repack-32"]
        freed = sum(p["saved_mib"] for p in pack["pairs"]) / (1024 * len(pack["pairs"]))
        folders = ["proof-32"] + (["proof-72"] if big == "repack-72" else [])
        checked = sum(
            len(
                json.loads(
                    (
                        ROOT / "artifacts" / "rtx4090-quant" / f / "proof.json"
                    ).read_text()
                )["rows"]
            )
            for f in folders
        )
        quote = f"用两个 Triton 内核重排 AWQ 权重和零点，{checked} 个融合投影逐位匹配。32B 四次交错启动，整卡峰值配对平均降低 {freed:.2f} GiB（{pack['mean_reduction']:.2%}）。"
        if big == "repack-72":
            route = [v["batches"]["route"] for v in quant[big]["rounds"]]
            quote += f"72B 分块加载后，工单答对 {sum(r['n_right'] for r in route)}/{sum(r['n'] for r in route)}，其中 {sum(r['on_time'] for r in route)} 条在 500 ms 内答对。"

    top = str(limits["winner"])
    limits_metrics = limits["validation"]
    block = []
    for item in prefix:
        state = "通过" if item["passed"] else "未通过"
        block.append(
            f"<div><small>{item['size']}B　·　{state}</small><b>{pair_mean(item)}</b>"
            f"<small>关缓存 {pair_mean(item, 'disabled')}</small></div>"
        )
    maximum = max(
        1 + r["contrasts"]["B"]["gain_pct"]["main"] / 100 for r in primary.values()
    )
    rows = []
    for size, r in primary.items():
        b = r["contrasts"]["B"]
        ratio = 1 + b["gain_pct"]["main"] / 100
        decision = "通过" if b["passed"] else "未通过"
        color = "yes" if b["passed"] else "no"
        rows.append(
            f'<div class="sizer"><strong>{escape(size)}B</strong><span><i style="width:{100 * ratio / maximum:.2f}%"></i></span><b>{ratio:.3f}×</b><em class="{color}">{decision}</em></div>'
        )
    throughput = []
    for g, text in (("A", "关图"), ("B", "仅解码开图"), ("D", "框架自动选择")):
        v = task["arms"][g]
        throughput.append(
            f'<div class="serviceRow"><b>{g}　{text}</b><strong>{v["goodput"]:.2f}</strong><small>条/s</small></div>'
        )
    ratios = [
        1 + study["1.5"]["contrasts"]["B"]["gain_pct"]["main"] / 100
        for study in (primary, repeats)
    ]
    return [
        *primary.values(),
        *repeats.values(),
        task,
        field,
        *curve,
        *prefix,
        limits,
        first_limit,
        *quant.values(),
    ], {
        "max_model": highest,
        "quant_outcome": quote,
        "q_short": f"{quant['32-awq']['peak_mib'] / 1024:.2f}",
        "q_large": f"{quant[big]['peak_mib'] / 1024:.2f}",
        "q_high": LABELS["72-awq" if big == "repack-72" else big],
        "repick": str(first_limit["winner"]),
        "repick_result": "通过" if first_limit["passed"] else "未通过",
        "limit_before": f"{limits_metrics['16']['goodput']:.2f}",
        "limit_after": f"{limits_metrics[top]['goodput']:.2f}",
        "limit_chosen": top,
        "limit_decision": "通过" if limits["passed"] else "未通过",
        "prefix_cards": "".join(block),
        "size_rows": "".join(rows),
        "repeat1": f"{ratios[0]:.3f}",
        "repeat2": f"{ratios[1]:.3f}",
        "service_rows": "".join(throughput),
        "goodput_ba": format_ratio(task, "A"),
        "goodput_bd": format_ratio(task, "D"),
    }


def page(engine, http, graph):
    """Use verified records, without touching model weights or a GPU."""
    path = ROOT / "artifacts" / "rtx4090"
    extra, features = extensions()
    experiments = (engine, http, graph, *extra)
    states = [
        (
            key,
            title,
            scenario(key, info, engine if key == "actual" else reconstruct(path, key)),
        )
        for key, title, info in CHANGES
    ]
    template = Template(
        Path(__file__).with_name("showcase.html").read_text(encoding="utf-8")
    )
    controls = "".join(
        f'<button aria-controls="case-{key}" aria-pressed="{str(key == "actual").lower()}">{title}</button>'
        for key, title, _ in states
    )
    bars = []
    for i, pair in enumerate(http["pairs"], 1):
        percentage = (pair["ratios"]["mixed"] - 1) * 100
        side = "plus" if percentage >= 0 else "minus"
        bars.append(
            f'<div class="compare {side}"><span>B{i} / A{i}</span><div class="scale"><i style="width:{abs(percentage) * 5:.2f}%"></i></div><b>{percentage:+.2f}%</b></div>'
        )
    facts = repeatability(graph["rounds"])
    logs = (path / "rounds.jsonl").read_text().splitlines()
    peak = max(
        *(result["peak_mib"] for result in extra),
        http["peak_mib"],
        graph["peak_mib"],
        *(json.loads(line)["peak_mib"] for line in logs),
    )
    return template.substitute(
        starts=sum(len(exp["rounds"]) for exp in experiments),
        total=f"{sum(exp['completed'] for exp in experiments):,}",
        peak=f"{peak / 1024:.2f}",
        buttons=controls,
        stories="".join(s[2] for s in states),
        throughput=f"{http['gain_pct']['main']:+.2f}%",
        graph=f"{1 + graph['gain_pct']['main'] / 100:.2f}",
        mixed=f"{http['gain_pct']['mixed']:+.2f}%",
        bars="".join(bars),
        queue_a=f"{http['factorial_means']['4x512']['mean_queue_ms']:,.2f}",
        queue_b=f"{http['factorial_means']['16x512']['mean_queue_ms']:,.2f}",
        a_flips=len(facts["a_flips"]),
        b_flips=len(facts["b_flips"]),
        **distribution(graph),
        **features,
    )


if __name__ == "__main__":
    from .verify import replay_studies

    html = page(*replay_studies())
    (ROOT / "index.html").write_text(html, encoding="utf-8")
    print("Rebuilt index.html")
