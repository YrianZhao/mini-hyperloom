"""Chinese study cards for both the offline reader and the text catalogue."""

from __future__ import annotations

from statistics import mean, median

from integrity import require


def card(i, g, subset, events, decisions):
    sid = g["study"]
    model = g["size_b"] + "B"
    b = {(v["visit"], v["load"]): v for v in subset}
    f = decisions.get(sid, {})

    def avg(rows, key):
        return mean(x[key] for x in rows)

    def total(rows, key):
        return sum(x[key] for x in rows)

    def by(key, value):
        return [x for x in subset if x[key] == value]

    def item(title, family, decision, how, result, limit, doc):
        return {
            "title": title,
            "family": family,
            "decision": decision,
            "method": how,
            "result": result,
            "limit": limit,
            "doc": "docs/" + doc + ".md",
        }

    def yes(ok):
        return "通过" if ok else "拒绝"

    if i == 1:
        return item(
            "放宽引擎序列上限",
            "引擎与服务",
            "通过",
            "从 4×512 起步，比较 8×512、16×512、16×2048。定长主负载并发 16，128 入、32 出。冻结后另测并发 8、256 入的留出负载。",
            f"选出 16×512。主负载是起点的 {1 + f['B']['main'] / 100:.2f} 倍，留出吞吐提升 {f['B']['gains']['holdout']:.2f}%。",
            "起点人为限制为同时处理 4 条。这里用引擎内部计时，不能把增幅套给 HTTP 默认配置。",
            "results",
        )
    if i == 2:
        loss = (b["B2", "mixed"]["tps"] / b["A2", "mixed"]["tps"] - 1) * 100
        return item(
            "从 HTTP 默认配置搜索",
            "引擎与服务",
            "拒绝",
            "固定 eager 模式。默认序列与 token 上限 256×2048，对照四种组合，再用正反顺序复验两个配置。按四种负载和逐题回答共同裁决。",
            f"16×2048 主吞吐提升 {f['B']['main']:.2f}%，第二对混合负载变化 {loss:.2f}%，另有严格质量不通过。保留默认值。",
            "混合负载每对至少保留 95% 吞吐。小幅平均收益掩盖了单轮退化。",
            "results",
        )
    if i == 3:
        return item(
            "解码图与输出约束",
            "引擎与服务",
            "拒绝",
            "KV 固定 256 MiB，关闭图与只捕获解码图做 A1/B1/B2/A2 对照。分别跑自由回答与正则约束，检查具体错题。",
            f"主吞吐达到关图的 {1 + f['B']['main'] / 100:.2f} 倍，但两对受约束新题合计新增 {f['B']['new_errors']} 次错误，保留关图。",
            "有些答案格式正确但取错了编号。逐题波动也出现在同配置的重复测量中，尚不能断定图执行导致模型答错。",
            "results",
        )
    if i <= 10:
        v = f["B"]
        c = f["C"]
        reason = {
            4: "出现 10 次新增错误。",
            5: "四项负载与受约束题通过，普通生成仍有题目退化。",
            6: "第二对混合负载首段等待 P95 超过 15% 退化上限。",
            7: "低于本机波动门槛。",
            8: "增幅不足以超过本机波动。",
            9: "通过本机复验，普通生成仍有题目退化。",
            10: "在第二台上超过门槛，第一台未通过。",
        }[i]
        return item(
            "解码图与序列上限" + ("复验" if i >= 9 else "对照"),
            "五档迁移",
            yes(v["passed"]),
            "BF16、1 GiB KV、禁用编译。三次校准后按 A B C C B A 交错重启。A 关图且上限 256，B 只开解码图，C 在关图时降至 16。主负载并发 16，另测并发 8、长输入和混合输入。",
            f"B 主吞吐 {mean(b[t, 'main']['tps'] for t in ('A1', 'A2')):.2f} → {mean(b[t, 'main']['tps'] for t in ('B1', 'B2')):.2f} tok/s。配对平均 {v['main']:+.2f}%，门槛 {v['threshold']:.2f}%。"
            + reason
            + f"C 变化 {c['main']:+.2f}%，未通过。",
            "只在本机比较。通过仅限受约束回答。未拆分 CPU 调度、带宽和算力耗时，不能由规模趋势直接推定原因。",
            "scaling-results",
        )
    if i <= 15:
        return item(
            "同一批短工单的速度和正确率",
            "工单质量",
            "观察",
            "框架自动策略 D，并发 16。两次独立启动各跑相同的 512 道中英文工单，按 200 ms 内返回正确编号的条数计算每秒速率。",
            f"分别答对 {subset[0]['correct']}、{subset[1]['correct']} 道。每秒按时答对均值 {avg(subset, 'goodput'):.2f} 条。P95 分别为 {subset[0]['p95_ms']:.2f}、{subset[1]['p95_ms']:.2f} ms。",
            "五档均未做到两轮 P95 都在 200 ms 以内。需要同时给出准确率底线和时限，不能只按模型大小排名。",
            "scaling-results",
        )
    if i in (16, 17):
        pv = f["pairs"]
        a, y = ([b[k + j, "tickets"] for j in "12"] for k in "RG")
        return item(
            "按共享文档重排离线请求",
            "前缀缓存",
            yes(f["passed"]),
            "512 条工单共享 128 份文档。R 原序、G 同文档成组，均开缓存。X 原序、Y 成组，均关缓存。两对逆序复验，分母含排序和还原。要求每对增益至少 5%，命中份额增量至少 10 个百分点，净增益至少 5 个百分点，P95 增幅至多 10%，答对率至少 95% 且无新增错误。",
            f"输入 token 命中率 {avg(a, 'hit_share'):.2%} → {avg(y, 'hit_share'):.2%}。每秒答对数配对平均变化 {avg(pv, 'on'):+.2%}，关缓存 {avg(pv, 'off'):+.2%}。两对请求 P95 变化 {pv[0]['p95_delta']:+.2%}、{pv[1]['p95_delta']:+.2%}。",
            "全批提前备齐。请求 P95 从发送开始，未计入等候凑批。吞吐增幅不能当成在线用户等待的降幅。",
            "prefix",
        )
    if i == 18:
        a, d, h = (
            avg([t for t in subset if t["visit"].startswith(k)], "goodput")
            for k in "ABD"
        )
        return item(
            "执行模式与按时答对数",
            "工单质量",
            "观察",
            "在第二台上保持相同 512 道短工单和并发 16。A 关图，B 只开解码图，D 由框架自动选择，各启动两次。",
            f"200 ms 内每秒答对数均值，A 为 {a:.2f}，B 为 {d:.2f}，D 为 {h:.2f}。D 在本组最高。",
            "D 同时涉及编译与图策略。无法把全部差值归因于打开图这一个改动。",
            "scaling-results",
        )
    if i == 19:
        scores = {
            z + k: sum(
                t["correct"] for t in subset if t["visit"][0] == z and t["load"] == k
            )
            for z in "BD"
            for k in "XY"
        }
        return item(
            "改写字段提示是否能减少错答",
            "工单质量",
            "观察",
            "512 道新工单，X 保持原问题，Y 指明要复制哪个字段。每次启动内交替顺序，两种执行模式各重启两次。",
            f"D 下正确数 {scores['DX']} → {scores['DY']}/1024，B 下 {scores['BX']} → {scores['BY']}/1024。改写在两种模式下都使总正确数下降。",
            "改写也改变了输入长度。仅说明这套指令在当前模板上未解决误取编号的问题。",
            "scaling-results",
        )
    if i in (20, 21):
        x, y = ([b[v, cap] for v in ("H1", "H2")] for cap in ("16", "8"))
        return item(
            "搜索客户端并发上限",
            "并发调优",
            yes(f["passed"]),
            "固定服务配置 D。两轮各用 256 道搜索题比较并发 16、8、4。冻结 8 后两轮各用相同 512 道留出题，16 与 8 交换先后。每对要求有效吞吐至少多 5 条/s、P95 ≤ 200 ms、正确率至少 98% 且下降至多 1 个百分点。",
            f"两轮 P95 均值 {avg(x, 'p95_ms'):.2f} → {avg(y, 'p95_ms'):.2f} ms，降 {1 - avg(y, 'p95_ms') / avg(x, 'p95_ms'):.2%}。每秒按时答对 {avg(x, 'goodput'):.2f} → {avg(y, 'goodput'):.2f} 条。两边均答对 {total(y, 'correct')}/1024。",
            f"总速率 {avg(x, 'rps'):.2f} → {avg(y, 'rps'):.2f} 条/s。放宽到 250 ms 后若只比每秒按时答对数，16 反而领先。",
            "concurrency",
        )
    if i in (22, 23, 24, 25, 26, 30):
        title, decision, limit = {
            22: (
                "14B 原始权重以 FP16 运行",
                "基线",
                "和 14B AWQ 对齐激活与 KV 精度。不能直接用早期 BF16 的负载做位宽对照。",
            ),
            23: (
                "14B AWQ 对照",
                "观察",
                "相对 E22 每轮库存题新增 11 错、修复 3 错。节省显存的同时损失了数值任务质量。",
            ),
            24: (
                "32B GPTQ Int8 参考",
                "基线",
                "作为高显存参考。32B 原始 BF16 超出单卡容量，未实测。",
            ),
            25: (
                "32B GPTQ Int4 初筛",
                "拒绝",
                "相对 E24，C8 吞吐按两组均值之比提升 56.66%，库存每轮从 35/64 降为 32/64。两次工单 P95 均不合格。",
            ),
            26: (
                "32B AWQ 初筛",
                "拒绝",
                "两轮 P95 均值小于 500 ms，第一轮仍超限。两种 4-bit 都未入选，按协议没有启动新题位宽复验。",
            ),
            30: (
                "72B AWQ 分块加载与短请求",
                "可运行",
                "原始加载预估越过 42.5 GiB 停止线，未整模启动。这里证明分块版能运行，不能计算 72B 原版相对提升。",
            ),
        }[i]
        rt = by("load", "route")
        return item(
            title,
            "量化与容量",
            decision,
            "FP16 激活与 KV。两次重启，正反顺序跑 16 条串行定长、64 条并发 8 定长、128 道工单和 64 道库存题。32B 低位宽入选要求峰值低于 24 GiB，每轮工单答对率至少 97%，P95 ≤ 500 ms 且有效吞吐为正。",
            f"串行 {avg(by('load', 'serial'), 'tps'):.2f}、并发 8 为 {avg(by('load', 'batch'), 'tps'):.2f} tok/s。工单 {total(rt, 'correct')}/256 正确，{total(rt, 'timely_correct')}/256 按时答对。P95 为 {rt[0]['p95_ms']:.3f} / {rt[1]['p95_ms']:.3f} ms。库存每轮答对 {by('load', 'stock')[0]['correct']}/64。",
            limit,
            "quantization",
        )
    if i in (27, 28):
        span = max(int(t["load"]) for t in subset)
        full = by("load", str(span))
        tokens = max(t["input_max"] for t in full)
        mid = median(
            e["latency_ms"] for t in by("load", "2048") for e in events[t["batch"]]
        )
        return item(
            "长文订单检索",
            "量化与容量",
            "观察",
            "串行检索取件码，各长度 12 份文档，首中尾三个位置。两轮按长度升序和降序。窗口是服务预算，输入长度看实际 token 数。",
            f"最大服务窗口 {span:,}，最长输入 {tokens:,} token。实测共答对 {total(subset, 'correct')}/{total(subset, 'n')}。约 2,000 token 条件下合并两批 24 条的延迟中位数 {mid:.2f} ms。",
            ("4K 预估比停止线高 5.125 MiB，因此未上卡。" if i == 28 else "")
            + "不同长度复用同一组 12 个目标订单，不能声称完成通用长文评测。",
            "quantization",
        )
    if i == 29:
        p = f["pairs"]
        return item(
            "32B AWQ 原版与分块加载",
            "加载优化",
            yes(f["passed"]),
            "A 使用 vLLM 原转换，B 在加载时使用两个 Triton 内核。按 A1 B1 B2 A2 重启，逐对要求整卡峰值至少减少 1,024 MiB 且不得新增工单错误。重排后仍使用原推理路径。",
            f"两对各省 {p[0]['saved_mib']:,.0f}、{p[1]['saved_mib']:,.0f} MiB。配对平均省 {avg(p, 'saved_mib') / 1024:.2f} GiB，降幅 {avg(p, 'fraction'):.2%}。并发 8 定长吞吐变化 {avg(p, 'tps_delta'):+.3%}。",
            "只主张整卡采样峰值下降。单投影临时分配、整卡峰值和推理速度是三种不同指标。",
            "awq-loader",
        )
    if i in (31, 32):
        require(f["confirmed"] == (2 if i == 32 else None), "arrival outcome")

        def both(phase, rate, key):
            return total(
                [t for t in subset if t["visit"] == phase and t["rate"] == rate], key
            )

        if i == 31:
            desc = f"13 和 16 条/s 两个方向均过线，低档却未通过。19 条/s 只看发出后有 {both('fit', 19, 'http_only_timely')}/128 按时答对，计入发出前等待仅 {both('fit', 19, 'timely_correct')}/128。新题 6 条/s 仅 {both('test', 6, 'timely_correct')}/192。"
        else:
            desc = f"新题 2 条/s 按时答对 {both('test', 2, 'timely_correct')}/192，4 条/s 为 {both('test', 4, 'timely_correct')}/192。2 条/s 第一批仅 92/96，再迟到 1 条即不合格。"
        return item(
            model + " 定速工单搜索",
            "到达与预热",
            yes(i == 32),
            "单卡限制在途 8 条。首进程用两套 64 题升降序筛选，另起进程用两套 96 题复查。每批从计划到达起算，P95 ≤ 500 ms，正确率至少 97%，按时答对至少 95%。只选从最低档连续通过的最高档。",
            desc,
            "同一阶段两个方向共用一个进程。题目与负载为合成数据。通过的档位只适用于本协议，未测线上长期稳定容量。",
            "arrivals",
        )
    require(i == 33, "unclassified study")
    entry = by("load", "6")
    n = [
        sum(v["timely_correct"] for v in entry if v["visit"][0] == arm) for arm in "AB"
    ]
    return item(
        "32B 改变首批预热节奏",
        "到达与预热",
        yes(f["passed"]),
        "A 为并发 8 的闭环预热，B 为按目标速率预热，同样 16 条。按 A1 B1 B2 A2 重启。主验收每秒 6 条，两对 P95 各降至少 20%，额外预热至多 4 秒，无新增错误并达到时限与质量要求。",
        f"首档按时答对 {n[0]} → {n[1]}/192。配对平均 P95 降 {avg(f['pairs'], 'cut'):.2%}。首档平均多预热 {avg(f['pairs'], 'extra_warm_s'):.2f} 秒，合计预热与测量反而多用 {avg(f['pairs'], 'combined_delta_s'):.2f} 秒。",
        "沿用 E31 的 192 道诊断题，仅说明就绪后首批响应改善。没有证明端到端总耗时下降，也没有重新通过 32B 位宽选型。",
        "arrivals",
    )


def cards(data, decisions):
    events = {}
    for v in data["requests"]:
        events.setdefault(v["batch"], []).append(v)
    for i, g in enumerate(data["studies"], 1):
        subset = [x for x in data["batches"] if x["run"][:3] == g["study"]]
        g.update(card(i, g, subset, events, decisions))
