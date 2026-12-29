# 实验数据字典

[逐条查询](index.html) · [复核报告](README.md) · [全部实验](catalogue.md) · [原始账本](../artifacts/experiments.csv)

## 从一条结论追溯到原始数据

| 层 | 唯一键 | 示例 | 关联方式 |
|---|---|---|---|
| [实验](data/studies.csv) | study | E32 | E01 至 E33 使用原始账本的行序，按 start_cn 排序才能看实际先后 |
| [启动](data/runs.csv) | run | E32-R02 | study 指向实验，raw 给出相对项目根目录的源文件。line 从 1 开始，行摘要取不含换行符的原始字节 |
| [批次](data/batches.csv) | batch | E32-R02-test1-2 | run 指向启动。load 是原始批次名，不要按连字符拆分，名称可能含多个连字符 |
| [计时请求](data/requests.csv) | batch 和 idx | E32-R02-test1-2，0 | pos 是批内 samples 数组位置，从 0 开始。idx 是原始题号。重排测试两者经常不同 |
| [另计质量题](data/probes.csv) | run、field、split、idx | E03-R05，answers，fresh，0 | 同次启动下的 answers 或 plain，与计时批次分开。E01 是扁平 answers 数组，split 记作 engine |
| [详细预热](data/warm_rows.csv) | batch 和 idx | E33-R02-6，0 | 只有 E33，位置对应同批 warm_rows，计时原点和正式请求分开 |
| [输入内容](data/prompts.jsonl) | prompt_sha256 | 64 位十六进制摘要 | 按冻结的生成器重建。用计时表、预热表或质量表的同名列精确关联 |

CSV 采用带 BOM 的 UTF-8，第一行是字段名。用表格软件导入时，把题号、答案、摘要和配置名设成文本，避免误转为日期、科学计数或丢失前导零。原始 JSONL 始终是判定依据。布尔值为 True / False，**空白表示不适用、未测或无相应记录**。CSV 中的小数最多保留 12 位，复核 JSON 摘要最多保留 9 位。比较是否通过使用原始时间戳与未舍入的统计值。

### 一个不需要安装依赖的检查

在项目根目录执行。先将试验、启动、批次与源文件关联，再用原始时钟手算 E32 的第一条新题。

```python
from pathlib import Path
import csv, json, hashlib


def table(name):
    with Path("audit/data", name + ".csv").open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


batch = next(x for x in table("batches") if x["batch"] == "E32-R02-test1-2")
run = next(x for x in table("runs") if x["run"] == batch["run"])
line = Path(run["raw"]).read_bytes().splitlines()[int(run["line"]) - 1]
assert hashlib.sha256(line).hexdigest() == run["line_sha256"]
sample = json.loads(line)["batches"][batch["load"]]["samples"][0]
idx, n_in, n_out, sent, end, answer, scheduled, awake = sample
print(
    idx,
    answer,
    (end - sent) / 1000,
    (sent - scheduled) / 1000,
    (end - scheduled) / 1000,
)
```

预期输出为 `0 918940 1262.917 0.506 1263.423`。最后三列依次是发送后耗时、发送前等待和从计划到达算起的总耗时，单位均为毫秒。

## 各层的测量含义

### 实验表

- `series` 为原始实验相对 artifacts 的目录，`mode` 为启动器模式。每个正式目录都有 manifest.json、rounds.jsonl 和 summary.json，分别记录测量契约、逐次原始观测和当时的派生结论。
- `size_b` 是模型系列标称参数规模，`profile` 为部署方案。bf16 表示 BF16 执行，14-fp16 表示原 14B 权重以 FP16 执行，g8 / g4 表示 GPTQ Int8 / Int4，awq 表示 AWQ 4-bit。低位宽实验中激活和 KV 仍为 FP16。
- `repository` 和 `revision` 来自固定的[五档模型表](../mini_hyperloom/scale/models.json)和[量化模型表](../mini_hyperloom/quant/models.json)。前三组通过权重摘要对应版本，identity_source 记为 weights match，其余为 catalog。只据目录恢复版本不代表重读过原始权重。
- `start_utc` 和 `start_cn` 是组级清单的同一时刻。device 只显示匿名主机编号。记录没有每轮的绝对时刻，不把相邻启动用时拼成伪造的时间戳。
- `generation` 为 fixed、natural 或 mixed。定长输入可能是人造 token，也可能是文字，输出固定长度。natural 是允许模型自然停止，带有数字格式约束。mixed 表示组内有两种采样方式。
- `visits` 按实际文件顺序给出启动标识。request_batch_s 累加原计时段，visit_wall_s 累加进程存活用时，peak_gib 取组内最大采样值。title、method、result、limit、decision 是本次复核生成的阅读字段。观察、基线、可运行不表示通过优化门槛。

### 启动表

- `tag` 记录原始测量标签。存在 visit 时优先显示 visit。E29 的原始 tag 为 S1、S1、S2、S2，visit 才是 A1、B1、B2、A2。相同 tag 或相同配置可以多次启动。
- `setting` 是本次比较的配置名，loader 只在有专门插桩的加载实验给出。dtype、quantization、graph、prefix、tp 分别表示运算类型、实际量化路径、图模式、前缀缓存和张量并行度。max_seqs、max_tokens、model_len、kv_mib 是服务端序列上限、每批 token 上限、模型窗口和 KV 预算。E01 从协议和配置名恢复，后续来自实际配置回执。
- `batch_order` 是该启动内的计时负载顺序。quality 和 strict_ok 统计另计题数与严格答对数，不能与工单答对数直接相加来算统一准确率。
- `ready_s` 是距离启动到就绪的时长，`wall_s` 还包含加载、预热、实际任务与关停等。load_s、load_peak_mib、after_load_mib、serving_mib 只在保留加载插桩时有值。后两列分别按加载完成后、服务就绪后取最高整卡采样，时间段可以重叠。
- `pre_mib`、`peak_mib`、`post_mib` 为整卡读数。用 1,024 MiB 换算 1 GiB。monitor_n 是观察器计数，curve_n 才是留存的逐点样本数。E28–E33 可查[分阶段记录](data/memory.csv)。point 从 0 开始，指向该启动原始 device 数组位置。elapsed_us 相对本轮启动，device_mib 是采样时整卡占用。init 为加载前，load 为加载区间，prepare 为加载后至就绪前，serve 从就绪起算，也包括退出前的尾段。端口、进程组和关停警告是不同检查。
- `surface` 是测量协议的稳定摘要，`line_sha256` 是对应 JSONL 原始行的摘要。原报告的 sha256 / raw_sha256 则是对解析后规范 JSON 的摘要，两种值可能不同。

### 批次与计时请求表

| 字段 | 定义 |
|---|---|
| bank / load | bank 优先表示题库或阶段，load 表示具体工作负载。前缀实验中按题号还原后再比较 |
| cap / peak_concurrency / rate | 客户端在途上限、根据实际发送与完成事件重建的峰值、每秒计划到达数。相同时刻先计完成再计开始 |
| warmup / warm_rows / warm_s | 协议或回执中的预热条数、留存逐行数、独立预热段秒数。E33 才有后两者的详细观测 |
| elapsed_s / accounted_s | 原始计时秒数与用于计算速率的秒数。前缀对照另加 order_us 与 restore_us，两者先从微秒换为秒 |
| n / unique_inputs / output_tokens | 计时完成数、批内不同输入数、输出 token 总数。输入摘要按内容计算，跨批不能直接相加 |
| tps / rps | 输出 token 总数或完成请求数除以 accounted_s。并发吞吐不能当作每个用户的生成速率 |
| median_ms / p95_ms | 中位数与最近秩 P95。P95 对 n 个耗时由小到大排序，取从 1 开始的第 ceil(0.95×n) 个。原短工单报告中的 P50 用最近秩，偶数条时可能不同于标准中位数 |
| ttft_p95_ms / tpot_p95_ms | 首个可见内容延迟的 P95，及每请求后续单 token 平均耗时的 P95。HTTP 取末段与首段内容时间差除以输出长度减一，分段时间是客户端近似 |
| queue_mean_ms | 服务端队列累计秒数的增量除以计时请求数，再乘 1,000。与客户端等待不等同 |
| correct / timely_correct / goodput | 精确正确数、在时限内且正确的交集、交集除以 accounted_s。缺少时限的实验只报告 correct_rps。库存题时限统计仅供诊断 |
| http_only_timely / rate_pass | 定速批次仅计发送后得到的按时答对数，以及按完整到达时钟判定的单批结果。批次通过不代表整档已获推荐 |
| hits / queries / hit_share | 计时前后缓存命中、查询 token 计数器的差值及命中份额。关缓存时两数为零，审计表留空比率，原报告用命中数除以输入数显示 0 |
| preemptions / dispatch_* | 抢占计数和实际图调度计数。369 个批次带抢占计数且均为零，其余 64 批留空 |
| input_digest | 原协议的整批摘要。不同阶段可能覆盖题库对象、发送顺序或分词后 token，不与单题 prompt_sha256 混用 |

### 三种时钟与原始样本位置

| clock | JSONL 每条记录的顺序 | latency_ms |
|---|---|---|
| engine，E01 | id、输出数、首 token 毫秒、总毫秒 | 直接用总毫秒。输入长度来自固定 token 列表 |
| send，HTTP 流式 | id、输入数、输出数、发送、首次内容、末次内容、结束 | 结束减发送，除以 1,000 |
| send，自然停止 | id、输入数、输出数、发送、结束、实际回复 | 结束减发送，除以 1,000 |
| arrival，定速 | id、输入数、输出数、发送、结束、回复、计划、唤醒 | 结束减计划，除以 1,000。wait_ms 是发送减计划，含唤醒误差和等在途空位 |

HTTP 原始时间都是同一批内的相对微秒。不能跨批直接相减。TTFT 从发送至首次非空内容，流式端到端耗时取流结束而非最后内容。各列中的首末内容、发送、唤醒、计划时间只在实际测得时填写。

E01–E10 的原始数组在 workloads 下。E11–E18 在启动记录的顶层 samples，批名统一记作 tickets。E19 在 variants 下。E20–E33 在 batches 下。原始批次数组依样本位置 `pos` 可逆查找。按次序重排的场景以 `idx` 对齐答案，不能假定 pos 与 idx 相同。

## 如何判断实验边界

- [输入目录](data/prompts.jsonl)的 kind 为 text 或 ids。text 是生成器提供的用户文本，量化试验部分是完整聊天模板，ids 直接给 token 列表。摘要对内容用排序键、紧凑分隔、ASCII 转义的 JSON 编码后取 SHA-256。保留原始协议中的分词摘要与长度，但没有拿权重和分词器对全部文本重新编码。
- [输入复用表](data/overlap.csv)的 common 是两组完整输入摘要的交集，union 是并集，kind 分别算计时、预热、质量三类。工单只要增加前缀，内容就会变化。相同问题的改写和不同篇幅也可能是不同输入，不能据此推出统计独立。
- [再判分](data/probes.csv)的 strict 要求编号完全一致，或 JSON 只有一个 id 字符串字段且值正确。numeric 要求提取出的全部数字串恰好只有目标值。格式错误时两者可能不同。额外约束只指定格式，不传入答案。
- [时限复算](data/sensitivity.csv)的 original 标记原阈值，timely_margin 表示按时答对数相对每批 95% 最低整数要求的富余。只在定速实验中计算此列。放宽时限不会模拟新的队列或改变历史选择。
- [原始裁决复核](data/review.json)的 B / C 是两个定长候选。main 和 gains 使用百分点数值，pairs 中的比例字段如 on、off、fraction、cut 则用 0 到 1 标尺的变化率，可正可负。固定工作负载增益按同机配对的候选值除以基线值，再对两对比值做平均并减 1。14B、32B 量化初筛采用各版本的两轮均值，跨版本差异仅描述观察。
- [历史包记录](history.json)只保存归档名、文件清单和摘要。完整 ZIP 不再嵌套进新 ZIP。原始记录的真实性仍依赖当时的采集与隔离，校验清单负责发现之后的字节改动。
