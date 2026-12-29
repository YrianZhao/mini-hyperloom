"""Offline replay demo. Derive the numbers from the records; keep post-hoc checks separate."""

from __future__ import annotations

import json
import re

from .graphs.quality import questions
from .graphs.run import replay as graph_replay
from .graphs.stability import repeatability
from .serving.runner import replay as service_replay
from .verify import ROOT


def in_source(prompt, reply):
    """Counterexample: copying a distractor account ID also passes this diagnostic."""
    return reply.strip() in re.findall(r"[0-9]+", prompt)


def source_diagnostic(records):
    passed = correct = rejected = false_rejects = 0
    for r in records:
        if r["mode"] != "final":
            continue
        for item, reply in zip(questions("fresh"), r["answers"]["fresh"]):
            hits = in_source(item["prompt"], reply)
            right = reply.strip() == item["target"]
            if hits:
                passed += 1
                correct += right
            else:
                rejected += 1
                false_rejects += right
    return {
        "kept": passed,
        "correct_kept": correct,
        "rejected": rejected,
        "correct_rejected": false_rejects,
    }


def size_walkthrough():
    """Show a positive result and its limits using the same traces as the reports."""
    from .concurrency.report import verify_concurrency
    from .curve_report import verify_curve
    from .field_check.report import stats
    from .field_check.runner import replay as field_replay
    from .goodput.runner import replay as goodput_replay
    from .prefix.report import pair_mean, verify_prefix
    from .scale.replication import align
    from .scale.select import Limits, select
    from .scale.tables import read_series

    base = ROOT / "artifacts"
    primary = read_series(base / "rtx4090-scale")
    replica = align(base / "rtx4090-scale", base / "rtx4090-replica", primary)
    print("4 / 五档迁移，图策略能否在另一张卡重现")
    print(
        "  并发 16、128 入 32 出。均关闭编译，A 关图，B 仅解码用图，C 在 A 上限制序列数为 16。"
    )
    for device, studies in (("主测", primary), ("复验", replica)):
        for size, result in studies.items():
            b, c = (result["contrasts"][arm] for arm in "BC")
            reason = " / ".join(b["vetoes"]) or "通过"
            print(
                f"  {device} {size:>3}B   B/A {1 + b['gain_pct']['main'] / 100:.3f}×"
                f"   C/A {c['gain_pct']['main']:+.2f}%   B 验收 {reason}"
            )
    print(
        "  目标为吞吐 ≥ 1000 tok/s，首段与后续 token P95 ≤ 120、20 ms，各套约束题 ≥ 90%。"
    )
    for gb in (4, 8):
        pick = select(primary, replica, Limits(gb, 1000, 120, 20, 0.90))["selected"]
        label = (
            f"{pick['size']}B {pick['group']}，最低 {pick['tps']:.2f} tok/s"
            if pick
            else "无达标配置"
        )
        print(f"  按 {gb} GiB 筛选　{label}")
    print("\n5 / 自然停止，200 ms 内每秒能答对多少条工单")
    service = goodput_replay(base / "rtx4090-goodput")
    for g, name in (("A", "关图"), ("B", "解码图"), ("D", "框架自动选择编译和图策略")):
        arm = service["arms"][g]
        print(
            f"  复验机 1.5B {g}  {arm['goodput']:6.2f} 条/s"
            f"  {arm['right']}/{arm['n']} 答对，{arm['late']} 超时  {name}"
        )
    curve = verify_curve(assets=False)
    for r in curve:
        a, b = r["rounds"]
        print(
            f"  主测机 {r['size']:>3}B D  {(a['goodput'] + b['goodput']) / 2:6.2f} 条/s"
            f"  {a['right'] + b['right']}/{r['completed']} 答对，{a['late'] + b['late']} 超时"
        )
    field = field_replay(base / "rtx4090-field")
    x, y = (stats(field, "D", arm) for arm in "XY")
    print(
        f"  新编号验证，1.5B D。原指令 {x['correct']}/{x['n']}，"
        f"点名字段 {y['correct']}/{y['n']}。"
    )
    print("  比较每秒按时答对数时，仍要核对正确率。题目在各轮复用。")
    print("\n6 / 在两台机器分别搜索 7B 的客户端并发")
    for host, trial in zip((2, 1), verify_concurrency(assets=False)):
        print(f"  主机 {host} 选出并发 {trial['winner']}", trial["vetoes"] or "通过")
        for c, bound in trial["bounds"].items():
            print(
                f"  搜索并发 {c}，两轮中较低的按时答对数为 {bound['min_goodput']:.2f} 条/s"
            )
        for c, held in trial["validation"].items():
            print(
                f"  留出并发 {c}，总请求 {held['rps']:.2f} 条/s，按时答对 {held['goodput']:.2f} 条/s，P95 均值 {held['p95_ms']:.2f} ms"
            )
    print("\n7 / 只换离线批处理的发单顺序")
    for r in verify_prefix(assets=False):
        before, after = (r["groups"][k] for k in "RG")
        print(
            f"  {r['size']}B　开缓存的输入复用比例 {before['hit_share']:.2%} → {after['hit_share']:.2%}，"
            f"每秒正确数增幅 {pair_mean(r)}。关缓存后 {pair_mean(r, 'disabled')}。"
        )
    print("  分母含重排、整批请求与还原回复的时间。结果只适用于输入已到齐的离线任务。")


def main():
    print("早期 0.5B 调优　/　KV 256 MiB")
    http = ROOT / "artifacts" / "rtx4090-http"
    graphs = ROOT / "artifacts" / "rtx4090-graphs"
    schedule = service_replay(http)
    graph = graph_replay(graphs)
    records = [
        json.loads(s) for s in (graphs / "rounds.jsonl").read_text().splitlines()
    ]
    final = {r["tag"]: r for r in records if r["mode"] == "final"}
    print("1 / 为什么没有切换调度配置")
    print(
        f"主负载配对平均 {schedule['gain_pct']['main']:+.2f}%，混合请求平均 {schedule['gain_pct']['mixed']:+.2f}%。"
    )
    for pair in schedule["pairs"]:
        print(
            f"  {pair['b']}/{pair['a']} 混合请求 {(pair['ratios']['mixed'] - 1) * 100:+.2f}%   每对最多下降 5%"
        )
    print("  最终决定", schedule["recommendation"], "原因", schedule["vetoes"])

    print("\n2 / 图加速和逐题回归")
    print(
        f"默认调度、关闭编译，解码图相对关图的主负载配对倍率 {1 + graph['gain_pct']['main'] / 100:.2f}×。"
    )
    graded = {
        r["tag"]: r["quality"]["fresh"] for r in graph["rounds"] if r["mode"] == "final"
    }
    for a, b in (("A1", "B1"), ("A2", "B2")):
        x, y = (set(graded[t]["strict_miss"]) for t in (a, b))
        print(
            f"  {a} {32 - len(x)}/32 → {b} {32 - len(y)}/32    新错 {sorted(y - x)}    纠正 {sorted(x - y)}"
        )
        for idx in sorted(y - x):
            expected = questions("fresh")[idx]["target"]
            old, new = [final[t]["answers"]["fresh"][idx] for t in (a, b)]
            print(f"    题号 {idx}   期望 {expected}   {a} 输出 {old}   {b} 输出 {new}")
    print("  最终决定", graph["recommendation"])

    print("\n3 / 事后诊断，不参与调参或发布判定")
    audit = repeatability(graph["rounds"])
    print(
        f"  同配置重复测量，关图组对错变化 {audit['a_flips']}，解码图组对错变化 {audit['b_flips']}。"
    )
    print(
        f"  两轮关图都答对、两轮解码图都答错的有 {len(audit['lost_both'])} 道。"
        "不能由此断言图模式是根因。"
    )
    d = source_diagnostic(records)
    print(
        f"  要求输出等于原文中完整数字串，可保留 {d['kept']} 次，其中正确 {d['correct_kept']} 次，拦截 {d['rejected']} 次。"
    )
    print("  这些是同 32 题的四轮结果。此条件不能判断一串数字是不是工单号。")
    item = questions("fresh")[1]
    other = re.findall(r"[0-9]+", item["prompt"])[0]
    print(
        f"  人工反例　返回原文中的账号 {other} 会通过数字串检查，但工单号是 {item['target']}。"
    )

    print("\n多档对照　/　KV 1 GiB")
    size_walkthrough()
    from .quant.report import walkthrough

    walkthrough()


if __name__ == "__main__":
    main()
