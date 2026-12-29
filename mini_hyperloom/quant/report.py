"""Offline evidence dashboard. The only inputs are verified, local measurements."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from statistics import fmean

from .capacity import BIG_KEY, KEYS, account
from .design import BASELINE, SCREEN
from .evidence import LABELS, ROOT, entries, studies
from .long_report import documents
from .models import LIMIT_MIB
from .tables import aggregate, pilot_pairs, tables
from .workloads import bank

REASONS = {
    "memory": "峰值超预算",
    "latency": "P95 超时",
    "quality": "正确率不足",
    "empty": "按时答对数为零",
    "speed": "有效吞吐未达标",
    "drop": "答对率降幅超限",
}


def gains(pairs, field):
    values = [p[field] for p in pairs]
    return None if None in values else fmean(values)


def pct(value):
    return "无有效分母" if value is None else f"{value:+.2%}"


def attempts(data, raw):
    out = {}
    for key, records in raw.items():
        if key == "confirm":
            continue
        out[key] = []
        for row, info in zip(records, data[key]["rounds"]):
            group = row["batches"]["route"]
            correct = sorted(
                v[4] - v[3]
                for v, q in zip(group["samples"], bank("pilot", "route"))
                if v[5] == q["target"]
            )
            r = info["batches"]["route"]
            if (
                len(correct) != r["n_right"]
                or sum(t <= 500000 for t in correct) != r["on_time"]
            ):
                raise ValueError("deadline view disagrees with gate")
            out[key].append(
                {"correct": correct, "us": group["elapsed_us"], "p95": r["p95_ms"]}
            )
    return out


def changes(raw):
    """Never confuse repeated pilots with fresh held-out comparisons."""
    options = []
    for a, b in pilot_pairs(raw):
        options.append(
            {
                "bank": "pilot",
                "left": a,
                "right": b,
                "rounds": [answers_for("pilot", u, v) for u, v in zip(raw[a], raw[b])],
            }
        )
    if "confirm" in raw:
        a1, b1, b2, a2 = raw["confirm"]
        options.insert(
            0,
            {
                "bank": "hold",
                "left": a1["key"],
                "right": b1["key"],
                "rounds": [answers_for("hold", a1, b1), answers_for("hold", a2, b2)],
            },
        )
    return options


def answers_for(pool, a, b):
    info = {}
    for load in ("route", "stock"):
        examples = []
        questions = bank(pool, load)
        answers = [rec["batches"][load]["samples"] for rec in (a, b)]
        correct = [
            sum(r[-1] == q["target"] for r, q in zip(block, questions))
            for block in answers
        ]
        for j, (old, new) in enumerate(zip(*answers)):
            if old[-1] == new[-1]:
                continue
            q = questions[j]
            examples.append(
                {
                    "id": j,
                    "left": old[-1],
                    "right": new[-1],
                    "target": q["target"],
                    "prompt": q["text"]
                    .split("<|im_start|>user\n")[1]
                    .split("<|im_end|>")[0],
                    "outcome": "lost"
                    if old[-1] == q["target"]
                    else "fixed"
                    if new[-1] == q["target"]
                    else "both",
                }
            )
        lost = sum(r["outcome"] == "lost" for r in examples)
        fixed = sum(r["outcome"] == "fixed" for r in examples)
        if correct[1] - correct[0] != fixed - lost:
            raise ValueError("unexplained answer change")
        info[load] = {
            "examples": examples,
            "correct": correct,
            "n": len(questions),
            "lost": lost,
            "fixed": fixed,
        }
    return info


def held(data):
    if "confirm" not in data:
        return None
    res = data["confirm"]
    second = res["selection"]["winner"]
    a1, b1, b2, a2 = res["rounds"]
    x, y = aggregate([a1, a2]), aggregate([b1, b2])
    return {
        "left": x,
        "right": y,
        "winner": second,
        "gain": res["mean_gain"],
        "peak": gains(res["pairs"], "peak_reduction"),
        "fixed": gains(res["pairs"], "fixed_gain"),
        "passed": res["passed"],
        "pairs": res["pairs"],
    }


def payload(
    data, raw, counters, selection, forecast, longs, docs, plans, optional=None
):
    experiments = [*data.values(), *longs.values(), *(optional or {}).values()]
    main = [aggregate(r["rounds"]) for k, r in data.items() if k != "confirm"]
    totals = {
        "starts": sum(len(r["rounds"]) for r in experiments),
        "timed": sum(r["completed"] for r in experiments),
        "warmup": sum(r["warmup"] for r in experiments),
        "tokens": sum(r["output_tokens"] for r in experiments),
        "peak": max(r["peak_mib"] for r in experiments) / 1024,
        "count": len(main),
    }
    return {
        "main": main,
        "totals": totals,
        "labels": LABELS,
        "storage": counters,
        "budget": {k: account(k, 1, 1) for k in KEYS},
        "stop": {k: v / 1024 for k, v in LIMIT_MIB.items()},
        "attempts": attempts(data, raw),
        "selection": selection,
        "forecast": forecast,
        "validation": held(data),
        "comparisons": changes(raw),
        "documents": docs,
        "plans": plans,
    }


def rate(stats):
    return f"{stats['n_right']}/{stats['n']}"


def pilot_table(overview):
    return "".join(
        '<tr><th scope="row">'
        + escape(LABELS[r["key"]])
        + "</th>"
        + f"<td>{r['weights']:.2f}</td><td>{r['peak']:.2f}</td>"
        + f"<td>{r['serial']['tps']:.1f}</td><td>{r['batch']['tps']:.1f}</td>"
        + f"<td>{r['route']['p95_ms']:.1f}</td><td>{r['route']['goodput']:.2f}</td>"
        + f"<td>{rate(r['route'])}</td><td>{rate(r['stock'])}</td></tr>"
        for r in overview["main"]
    )


def document_table(overview):
    return "".join(
        f'<tr><th scope="row">{LABELS[r["profile"]]}</th>'
        f"<td>{r['min_input']:,}–{r['max_input']:,}</td><td>{r['document_rows']}</td>"
        f"<td>{r['median_ms']:.1f}</td><td>{r['max_ms']:.1f}</td>"
        f"<td>{r['start_right']}/8</td><td>{r['middle_right']}/8</td><td>{r['end_right']}/8</td>"
        f"<td>{r['right']}/{r['n']}</td></tr>"
        for r in overview["documents"]
    )


def screen_table(overview):
    selection = overview["selection"]
    rows = []
    for k in SCREEN:
        info = selection["candidates"][k]
        status = (
            "高显存参考"
            if k == BASELINE
            else "进入复验"
            if k == selection["winner"]
            else "、".join(REASONS[i] for i in info["reasons"]) or "排序靠后"
        )
        rows.append(
            f'<tr><th scope="row">{LABELS[k]}</th><td>{info["peak_mib"] / 1024:.2f}</td>'
            f"<td>{info['min_accuracy']:.2%}</td><td>{info['max_p95_ms']:.1f}</td>"
            f"<td>{info['min_goodput']:.2f}</td><td>{status}</td></tr>"
        )
    return "".join(rows)


def validation_block(overview):
    v = overview["validation"]
    if not v:
        return "<p>没有 4-bit 候选满足初筛约束，未进入新题复验。</p>"
    left, right = v["left"], v["right"]
    pairs = []
    for i, p in enumerate(v["pairs"], 1):
        outcome = "、".join(REASONS[k] for k in p["errors"]) or "通过"
        pairs.append(
            f'<tr><th scope="row">B{i} / A{i}</th><td>{pct(p["gain"])}</td><td>{pct(p["fixed_gain"])}</td>'
            f"<td>{p['peak_reduction']:.2%}</td><td>{len(p['lost'])} / {len(p['fixed'])}</td>"
            f"<td>{len(p['stock_lost'])} / {len(p['stock_fixed'])}</td><td>{outcome}</td></tr>"
        )
    cards = []
    for label, m in (
        ("500 ms 内每秒答对", lambda s: f"{s['route']['goodput']:.2f}"),
        ("整卡峰值 · GiB", lambda s: f"{s['peak']:.2f}"),
        ("工单答对数", lambda s: rate(s["route"])),
        ("库存答对数", lambda s: rate(s["stock"])),
    ):
        cards.append(
            f"<div><span>{label}</span><strong>{m(left)} <i>→</i> {m(right)}</strong></div>"
        )
    verdict = "通过工单验收" if v["passed"] else "未通过工单验收"
    return f"""
    <div class="verdict"><p>A 为 {LABELS[BASELINE]}，B 为 {LABELS[v["winner"]]}。用新题按 A1、B1、B2、A2 顺序启动。</p>
    <strong>{verdict}</strong></div>
    <div class="summary">{"".join(cards)}</div>
    <div class="scroll" tabindex="0" role="region" aria-label="新题复验配对结果"><table>
    <thead><tr><th>配对</th><th>工单有效吞吐</th><th>定长吞吐</th><th>峰值降幅</th><th>工单新错 / 纠正</th><th>库存新错 / 纠正</th><th>验收</th></tr></thead>
    <tbody>{"".join(pairs)}</tbody></table></div>
    <p class="note">两对相对变化取算术平均，工单有效吞吐 {pct(v["gain"])}，并发 8 定长吞吐 {pct(v["fixed"])}，整卡峰值平均下降 {v["peak"]:.2%}。每组两次使用同一批新题，累计 512 条工单回复和 256 条库存回复。库存题单独报告，未参与选型。</p>
    """


def pack_section(overview):
    pack = overview["packing"]
    if not pack:
        return ""
    proof = pack["proofs"]["32-awq"]
    original = proof["reference_max"] / 2**20
    current = proof["tiled_max"] / 2**20
    totals = pack["visits"]
    projection = pack["projected"]
    subtitle = "优化后通过容量检查" if projection["eligible"] else "优化后仍未放行"
    rows = []
    for k, v in totals.items():
        label = "原版" if v["impl"] == "vllm" else "分块"
        rows.append(
            f'<tr><th scope="row">{k}　{label}</th><td>{v["load_s"]:.2f}</td>'
            f"<td>{v['load_peak']:.2f}</td><td>{v['serving_peak']:.2f}</td>"
            f"<td>{v['peak']:.2f}</td><td>{v['tps']:.2f}</td></tr>"
        )
    big = pack["proofs"].get("72-awq")
    detail = (
        f"另核对 72B 的 {big['n']} 个融合模块，权重和零点均逐位一致。72B 实测只使用分块路径。"
        if big
        else ""
    )
    return f"""
    <section id="loader">
    <div class="heading"><div><span class="num">02　/　AWQ 权重加载优化</span>
    <h2>分块重排，能省下多少启动显存？</h2></div>
    <div class="toggle" role="group" aria-label="切换启动对照">
    <button type="button" data-pair="1" aria-pressed="true">第 1 对</button>
    <button type="button" data-pair="2" aria-pressed="false">第 2 对</button></div></div>
    <p>对照组使用 vLLM 原版。实验组用两个 Triton 内核重排 4-bit 权重和零点，避免整块展开。之后使用同一套 Marlin 推理实现。32B 的 {proof["n"]} 个融合投影全部逐位匹配。</p>
    <div class="summary">
      <div><span>单个投影最大增量 · MiB</span><strong>{original:,.0f} <i>→</i> {current:,.0f}</strong></div>
      <div><span>整卡峰值平均减少</span><strong>{pack["mean_mib"] / 1024:.2f} GiB</strong></div>
      <div><span>整卡峰值平均降幅</span><strong>{pack["mean_reduction"]:.2%}</strong></div>
      <div><span>定长吞吐平均变化</span><strong>{pct(pack["mean_fixed_change"])}</strong></div>
    </div>
    <div class="meter-key">
    <span><i style="background:#aa501e"></i>A　vLLM 原版</span><span><i class="fill"></i>B　Triton 分块</span>
    <span>整卡占用 GiB，横轴从加载开始计时</span></div>
    <div id="timeline" aria-live="polite"></div>
    <p id="pairCaption" class="caption"></p>
    <div class="scroll" tabindex="0" role="region" aria-label="分阶段显存与吞吐"><table>
    <thead><tr><th>启动</th><th>加载秒数</th><th>加载峰值 GiB</th><th>服务峰值 GiB</th><th>整轮峰值 GiB</th><th>8 路 tok/s</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    <p class="note">左侧第一项来自独立比对，按转换一个投影前后 PyTorch 分配增量的最大值计。其余数据来自四次完整启动，按 A1、B1、B2、A2 交错执行。独立进程每约 100 ms 采集整卡用量，可能漏掉瞬时峰值。加载秒数含权重读取与转换，服务阶段含预热。</p>
    <div class="status">{subtitle}。原版 72B 容量估计 {overview["forecast"]["projected_mib"] / 1024:.2f} GiB，切换重排实现后为 {projection["projected_mib"] / 1024:.2f} GiB，停止线始终为 42.5 GiB。{detail}</div>
    <p class="note"><a href="loading.csv">阶段数据</a>　<a href="timeline.csv">整卡时间线</a>　<a href="layout_checks.csv">逐模块比对</a>　<a href="../../mini_hyperloom/repack/kernels.py">Triton 实现</a>　<a href="../../docs/awq-loader.md">加载原理</a></p>
    <details id="layout"><summary>用 8 行示例数据，演示一个输出字怎样拼出来</summary>
    <p class="caption">示例使用合成数字。每格一个十六进制数，代表 4 个比特。每行是一个 32 位输入字，从左向右按低位到高位列出。选择列号，追踪这 8 个值。</p>
    <div class="tilePair">
      <div><h3>输入字　·　先偶数列，后奇数列</h3><div id="tileGrid"></div></div>
      <div aria-live="polite"><h3>输出字　·　同一列按行打包</h3><p id="tileExplain"></p>
        <div id="tileOut"></div><p id="tileHex"></p>
        <p class="note">上面一排左侧是最低 4 位。按日常书写习惯，下面的十六进制数最高位写在左侧。读取列时只做移位和掩码，权重值不变。</p>
      </div></div>
    </details>
    </section>
    """


def render(overview):
    from ..arrivals.report import panel
    from ..arrivals.warm_report import section

    rows = {r["key"]: r for r in overview["main"]}
    high = BIG_KEY if BIG_KEY in rows else BASELINE
    t = overview["totals"]
    headline = "32B 与 72B" if high == BIG_KEY else "32B"
    large = overview["forecast"]
    substitutions = {
        "headline": headline,
        "stats": f"{t['starts']} 次独立启动　·　{t['timed']:,} 条计时请求　·　{t['warmup']:,} 条预热",
        "main_peak": f"{rows['32-awq']['peak']:.2f}",
        "second_name": LABELS[high],
        "second_peak": f"{rows[high]['peak']:.2f}",
        "maxdoc": f"{max((d['max_input'] for d in overview['documents']), default=0):,}",
        "forecast": f"{large['projected_mib'] / 1024:.2f}",
        "forecast_result": "允许短请求测试"
        if large["eligible"]
        else "原加载路径未放行",
        "pack": pack_section(overview),
        "traffic": panel(overview["arrivals"]),
        "paced": section(overview["pacing"]),
        "packlink": '<a href="#loader">加载优化</a>' if overview["packing"] else "",
        "trafficlink": '<a href="#traffic">到达速率</a>'
        if overview["arrivals"]
        else "",
        "loadnote": "下表的 32B AWQ 使用原版加载，72B 仅实测分块版。"
        if overview["packing"] and BIG_KEY in rows
        else "",
        "table": pilot_table(overview),
        "docs": document_table(overview),
        "screen": screen_table(overview),
        "hold": validation_block(overview),
        "dataset": json.dumps(
            overview, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026"),
    }
    html = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    for key, value in substitutions.items():
        token = "@@" + key + "@@"
        if token not in html:
            raise ValueError("missing dashboard field " + key)
        html = html.replace(token, value)
    if "@@" in html:
        raise ValueError("unfilled template field")
    return "\n".join(line.rstrip() for line in html.split("\n"))


def assets_for(root=ROOT):
    data, raw, counters, choice, forecast = studies(root)
    from ..arrivals import report as traffic
    from ..arrivals import warm_report
    from ..repack import report as packing
    from ..repack.design import PAIR

    extra, extra_raw = {}, {}
    layout = None
    if (root / PAIR).exists():
        paired, recs, layout, reports, traces = packing.integrate(
            root, data, raw, counters, forecast
        )
        extra[PAIR], extra_raw[PAIR] = paired, recs
    longs, docs, plans, assets = documents(data, root)
    if layout:
        assets.update(packing.tables(root, layout, reports, traces, longs))
    arrivals, traffic_view, arrival_files = traffic.integrate(root)
    assets.update(arrival_files)
    pacing = None
    if (root / "warmup-32").exists():
        warm, pacing, wfiles = warm_report.collect(root)
        arrivals["warmup-32"] = warm
        assets.update(wfiles)
    overview = payload(
        data, raw, counters, choice, forecast, longs, docs, plans, {**extra, **arrivals}
    )
    overview["arrivals"] = traffic_view
    overview["pacing"] = pacing
    overview["packing"] = layout
    all_data = {
        r.get("campaign", k): r
        for k, r in {**data, **extra, **longs, **arrivals}.items()
    }
    if set(all_data) != {k for k, _ in entries(root)}:
        raise ValueError("unexpected or missing conditional study")
    assets.update(tables({**data, **extra}, {**raw, **extra_raw}, counters))
    assets["report.html"] = render(overview)
    return all_data, assets, overview


def verify_quant(root=ROOT, *, write=False, assets=True, explain=False):
    data, files, overview = assets_for(root)
    if write or assets:
        for filename, text in files.items():
            dest = root / filename
            if write:
                dest.write_bytes(text.encode())
            elif dest.read_bytes() != text.encode():
                raise ValueError(f"quant report mismatch: {filename}")
    t = overview["totals"]
    print(
        "Quantization and context",
        t["count"],
        "profiles,",
        t["starts"],
        "independent starts,",
        t["timed"],
        "timed",
    )
    if explain:
        walkthrough(overview)
    return list(data.values())


def walkthrough(view=None):
    section = ""
    if view is None:
        _, _, view = assets_for()
        section = "8 / "
    print(f"\n{section}大模型单卡部署，同卡短请求对照")
    for r in view["main"]:
        print(
            f"  {LABELS[r['key']]:>12}    峰值 {r['peak']:.2f} GiB，8 路定长 {r['batch']['tps']:.1f} tok/s，工单每秒按时答对 {r['route']['goodput']:.2f} 条"
        )
    if view["packing"]:
        p = view["packing"]
        print(
            f"  32B AWQ 分块加载，整卡峰值配对平均降低 {p['mean_mib'] / 1024:.2f} GiB，降幅 {p['mean_reduction']:.2%}。"
        )
    v = view["validation"]
    if v:
        print(
            f"  新题复验 {LABELS[v['winner']]} 相对 GPTQ Int8，工单有效吞吐 {pct(v['gain'])}，峰值平均降幅 {v['peak']:.2%}，验收",
            "通过" if v["passed"] else "保留原方案",
        )
        print(
            "  库存精确匹配", rate(v["left"]["stock"]), "→", rate(v["right"]["stock"])
        )
    for key, info in view["arrivals"].items():
        offered = info["confirmed"]
        message = f"新题验证每秒 {offered} 条" if offered else "没有通过独立验证的速率"
        print(f"  {LABELS[key]} 均匀到达，含客户端排队。{message}。")
        for trial in info["profiles"]:
            if trial["phase"] == "test":
                first, second = trial["p95"]
                print(
                    f"    每秒到达 {trial['rate']} 条，新题 P95 {first:.1f} / {second:.1f} ms，按时答对 {trial['timely']}/{trial['n']}。"
                )
    if view["pacing"]:
        pacing = view["pacing"]
        print(
            f"  32B 初始每秒 6 条，改用同速率预热，P95 变化 {-pacing['mean_cut']:+.2%}，首档预热平均多用 {pacing['mean_warm_delta_s']:.2f} 秒。"
        )
    for row in view["documents"]:
        if row["probe"] == row["window"]:
            print(
                "  单请求查表",
                LABELS[row["profile"]],
                row["max_input"],
                "token 输入，",
                row["right"],
                "/",
                row["n"],
                "答对，服务整卡峰值",
                round(row["visit_peak_gib"], 2),
                "GiB",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--explain",
        action="store_true",
        help="show verified peak memory, throughput and held-out service results",
    )
    opts = parser.parse_args()
    verify_quant(opts.root, write=opts.write, explain=opts.explain)
