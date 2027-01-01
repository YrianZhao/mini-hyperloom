# Mini-Hyperloom 二期 · 推理调优与独立验收

[English](README.en.md) · [一期](../README.md) · [总表](night/report/final/results.json) · [逐题结果](night/report/final/agent/episodes.csv) · [组合规划](#planning) · [离线复算](#replay) · [从零准备与采集](COLLECTION.md)

使用 `python3.12 -BS v2/prepare.py` 可在空目录重建 18 条初始队列。真实采集使用仓库外的新工作区、显式授权窗口和独立接收流程。四份公开登记稿与 [扩展队列代码](extension.py) 已纳入 [两期打包工具](../tools/build_release.py)。

**在 8 道刻意设置了不利起点的题上，恢复实验默认配置通过了 8 道，三款 Agent 各通过 5 道。** 另 8 道从默认配置出发，只有 4 道存在可通过的新配置，三款 Agent 各通过 0 至 1 道。起点和任务类型同时变化，无法单独估计起点的因果效应。部署前值得先加一个简单对照，检查恢复默认设置能拿到多少收益。

## 16 道选参题

筛选[汇总表](night/report/final/agent/summary.csv)中的 `all / primary / adaptive / high`，对照[逐题表](night/report/final/agent/episodes.csv)的 `p0_keep`、`best_seen` 和 `kept`。

Qwen3-8B BF16 在 RTX 4090 上提供单卡服务。vLLM 0.20.2 与 SGLang 0.5.11 各有两组实测，每组四题。GLM 在 high 档每题最多探索 6 个候选，逐次读取搜索输入上的实测值，最后提交一次。验收用另一批输入。表中“找到”按事后检查统计，表示试过的候选里有能过验收的配置。Agent 做决定时看不到验收结果。

| 策略 | 找到可通过项 | 默认起点通过 | 不利起点通过 | 总通过 | 平均增量（条/秒） |
|---|---:|---:|---:|---:|---:|
| 固定使用实验默认 P0Q0 | 无需搜索 | 0/8 | 8/8 | 8/16 | 3.418 |
| GLM-5.3-Flash | 10/12 | 1/8 | 5/8 | 6/16 | 1.501 |
| GLM-5.3 | 12/12 | 1/8 | 5/8 | 6/16 | 2.075 |
| GLM-5.4 | 10/12 | 0/8 | 5/8 | 5/16 | 1.425 |

增量按每秒多交付多少条按时且正确的回答计算，未通过或保持原样计零，按 16 题等权平均。每类 P95、正确率和完整性必须达标。单项增量至少达到 0.5 条/秒、起点速率的 5% 和两倍校准标准差三者中的最大值。组合负载取各项门槛的均值，并限制单项速率降幅不超过 5%。P0Q0 是实验定义的服务及客户端配置。

<a id="planning"></a>

## 六批工单的组合规划

10 张实测表各有两种约束。两班共用服务档有 24,577 个计划，分班选档有 148,225 个计划。每个 Agent 可检查三次，程序在有效提案和默认计划中择优。GLM-5.4 在 **20/20** 组中主动提出过搜索表最优计划，5.3 为 **13/20**，Flash 为 **12/20**。在未见输入上穷举后，仅 4 组有机会通过，三者都通过同样的 4 组。这 4 组只来自两张 1.7B 表。

组合任务按六批按时答对总数除以总秒数计分。各批均须合格，增量至少达到 0.5 条/秒与默认速率 5% 中的较大者。部分题复用底层请求，涵盖 8B、1.7B 和先导轮 4B，未计班次切换成本。这些合成负载无法给出通用模型排名。

[逐题计划](night/report/final/agent/portfolios.csv)里的 `explicitly_optimal` 只认模型主动提案。`optimal_score` 也计入默认计划兜底。`opportunity` 表示穷举能否找到可过验收的计划。查看[逐次提案](night/report/final/agent/portfolio_actions.csv)和[穷举对照](night/report/final/agent/portfolio_oracles.csv)。

## 同卡对照与现场复验

- [框架对照](night/report/final/engine/engine_base.csv)中，8B 留出集共 28 对同卡批次。SGLang 相对 vLLM 的正确吞吐中位变化为 −4.13%，P95 延迟为 +5.77%，首字延迟为 +10.18%。对比包含框架版本和运行环境差异，无法归因到某个算子。
- [现场复验](night/report/final/live/trials.csv)中，8B 的 vLLM 场景由规则和 5.3 通过，SGLang 场景由规则、Flash 和 5.4 通过。两个 1.7B 场景无人通过。现场共 72 个探测位置，合并复用后实际测 45 次，另有 20 次验证启动。[时间线](night/report/final/live/timeline.csv)单独标注复用。
- 其余选参使用预先实测的候选表。主实验有 612 场模型选参、324 场对照和 108 场组合规划。预算、反馈时机和菜单变化会重复使用同一批观测，不能当成独立样本。可查[跨卡及换种子复核](night/report/final/agent/fixed_choice.csv)和[预算敏感性](night/report/final/agent/sensitivity.csv)。

## 数据覆盖

| 窗口 | GPU 记录 / 启动 / 完成 | 计时请求 | API 尝试 / 收到响应 |
| --- | ---: | ---: | ---: |
| [先导轮](pilot/night/report/totals.json) | 67 / 64 / 63 | 50,862 | 3,656 / 3,654 |
| [主实验](night/report/final/results.json) | 470 / 469 / 466 | 341,696，纳入 340,776 | 3,863 / 3,852 |

先导轮包括一期历史判定盲测、缓存与预算、CPU 服务路径、压力测试、交叉对照和 GPU 测量。CPU 有 147 次启动，141 次正式运行，1,692 条正式请求。[先导轮报告](pilot/night/report)保留早期判定使用的数据范围。[4B 重建](prior_bank.py)合并后来补齐的 42 份记录，仅计一次成本。

主实验共用 5 张 RTX 4090，每个服务使用单卡，累计 16.8652 卡时。465 次运行纳入分析。另有 1 次完整运行被排除、3 次失败、1 次跳过。模型返回含 142 次长度截断，11 次无用量回报。9,452,211 tokens 为可核对总量，积分为估算值。[运行清单](night/report/final/resources/runs.csv) · [调用分组](night/ops/api_costs.csv) · [中断记录](night/report/final/audit/api_interruptions.csv) · [释放核对](night/ops/release.json)

<a id="replay"></a>

## 离线复算

从仓库根目录运行。保留一期 `audit/data`，先导轮会读取它。使用 CPython 3.12 标准库，无需 GPU、账号、模型权重或网络。完整复算需要几分钟和临时磁盘空间。

```sh
python3.12 -BS v2/replay.py --quick
python3.12 -BS v2/replay.py
(cd v2 && node tests/check_view.cjs)
```

第一条核对 [SHA-256 清单](SHA256SUMS)并跑测试。第二条在临时目录从观测重建先导轮 128 份、主实验 61 份报告，逐字节校验，再跑测试。第三条用 Node.js 检查离线页面，可选。克隆后用浏览器打开本地 [compare.html](night/report/final/compare.html) 查看筛选和逐步轨迹。

## 从记录追到结论

1. [测量代码](mh2)读取[任务配置](night/jobs)与[请求包](night/packets)。[逐次运行](night/runs)保留测量、错误状态、清理和校验记录。[依赖](night/env)和[权重清单](night/weights)标明版本。
2. [先导轮入口](pilot_replay.py)与[主实验入口](analysis_round.py)读取结构化[调用记录](night/api)，复算工具动作和留出验收。按 `tag` 关联实验块，`v`、`s` 分别代表两种框架，`p4` 复用早期 4B 数据。
3. 设备、回执和工具调用使用替代编号。观测时钟统一平移，1970 年日期为相对时间，历史脚本中的固定截止值保留。公开版重新生成校验链。未分发密钥、主机连接信息、原始运维日志、模型自由文本、私有环境和模型权重。保留合成请求、评分所需输出、工具参数与用量。公开校验覆盖脱敏副本。
4. 采集脚本保留历史环境和限时条件。重新上卡或调用外部服务需要自行配置获授权的环境与预算。复算命令不会启动采集。第三方组件见[说明](../NOTICE.md)和各自许可。
