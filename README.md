# Mini-Hyperloom

[![CPU replay](https://github.com/YrianZhao/mini-hyperloom/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/YrianZhao/mini-hyperloom/actions/workflows/replay.yml)
[English](README.en.md) · [快速开始](#quickstart) · [33 组实验](#studies) · [系统设计](#design) · [逐条验证](#trace) · [GPU 复现](#gpu) · [MIT](LICENSE)

**面向单张 NVIDIA GPU 的 vLLM 推理调优与回归验证。** Mini-Hyperloom 比较两套推理配置，检查速度、尾延迟、显存和每一道题的答案，给出保留或拒绝候选的具体原因。仓库提供实测数据、实验代码和独立复核工具。下载后，只用 Python 标准库就能重新计算全部正式实验。

| 模型 | 正式实验 | 服务或引擎启动 | 计时批次 | 计时请求 | 不同计时输入 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Instruct 0.5B 至 72B | 33 组 | 171 次 | 433 批 | 66,856 条 | 3,824 份 |

## [二期 · 推理框架对比与 Agent 调优](https://github.com/YrianZhao/mini-hyperloom/blob/main/v2/README.md)

上表是一期的 33 组实验。二期新增 Qwen3、vLLM 与 SGLang 的对照，包含先导轮、主实验和现场复验。在 16 道主选参题上，固定使用实验默认配置通过 8 道，三款 Agent 各通过 5 至 6 道。默认配置的 8 次收益全部来自人为设置的不利起点。

[查看逐题数据](https://github.com/YrianZhao/mini-hyperloom/tree/main/v2/night/report/final/agent) · [二期复算状态](https://github.com/YrianZhao/mini-hyperloom/actions/workflows/phase2.yml)。完整克隆后，在根目录运行 `python3.12 -BS v2/replay.py` 复算二期。下文和 `make check` 继续覆盖一期。

**完整发布包**包含两期代码、合成输入、公开观测与复算工具。[二期从零准备](v2/COLLECTION.md)先在 CPU 上验证任务清单。下列命令从仓库根目录运行，需 CPython 3.12、Make、Node.js 和一个未使用的 ZIP 路径。最后一条会解压到临时目录，验证两期、采集流程和看板。不会启动推理服务或调用模型。

```sh
python3.12 -BS v2/prepare.py
python3.12 -BS tools/build_release.py ../mini-hyperloom-release.zip
python3.12 -BS tools/check_release.py ../mini-hyperloom-release.zip
```

## 同样的排队策略，为什么 7B 通过，3B 被拒？

512 张工单共用 128 份处理手册。每次请求都要把相应手册放在输入开头。假如把使用同一份手册的工单排得近一些，vLLM 就有机会复用更多已经算好的输入。能省多少时间？会让谁等得更久？

![同一批离线工单按手册分组。7B 开启前缀缓存后每秒答对数提升 66.43%，关闭后仅提升 0.31%。3B 虽然提速，第一对 P95 却增加了 38.75%。](docs/assets/prefix.svg)

- **7B 通过。** 输入 token 的缓存命中比例从 29.21% 提高至 67.97%。两对实验中，每秒答对数分别提高 61.37% 和 71.50%，平均 **+66.43%**。关闭缓存再做相同重排，平均只提高 **0.31%**。
- **3B 被拒。** 每秒答对数平均提高 **25.40%**。第一对的请求 P95 却从 311.43 ms 升到 432.11 ms，增加 38.75%，超过预设的 10% 上限。第二对下降 25.73%，只看两轮均值会漏掉这次退化。

这里的吞吐计入重排和恢复答案顺序的开销。开始计时前所有工单已到齐，在线等待凑批的成本还需要单独测量。

[查看 E16](audit/catalogue.md#e16) · [查看 E17](audit/catalogue.md#e17) · [四组对照设计](docs/prefix.md) · [两对原始增幅](artifacts/rtx4090-prefix/pairs.csv) · [重排算法](mini_hyperloom/prefix/design.py) · [验收规则](mini_hyperloom/prefix/judge.py)

<a id="quickstart"></a>
## 快速开始

### 1. 在本机复算上面的结论

适用 macOS 和 Linux。离线流程使用 Python 3.9 至 3.12 的标准库。无需安装 vLLM、CUDA 或模型权重。可以[下载 ZIP](https://github.com/YrianZhao/mini-hyperloom/archive/refs/heads/main.zip) 后进入解压目录，也可以使用 Git。

```bash
git clone https://github.com/YrianZhao/mini-hyperloom.git
cd mini-hyperloom
python3 -B -S -m mini_hyperloom.prefix replay --sizes 3 7 --out artifacts/rtx4090-prefix
```

预期输出如下。

```text
verified 3 B 4096 timed ['G1:p95']
verified 7 B 4096 timed passed
```

两行 `verified` 都表示回放与记录相符。`G1:p95` 指第一对中分组队列的尾延迟越界。每个模型的 4,096 条来自 8 次启动 × 512 张工单。装有 Make 时也可执行 `make quick`，它会额外跑 9 项前缀缓存测试。

### 2. 查看报告或模拟故障

| 你想看什么 | 从这里开始 |
| --- | --- |
| 在 GitHub 直接读实验 | [按时间排列的 33 组记录](audit/catalogue.md)有输入、基线、候选、判断和局限 |
| 查看交互图表 | 在本机浏览器打开 [index.html](index.html)，切换负载、时限和故障场景 |
| 追踪到单条请求 | 在本机打开 [audit/index.html](audit/index.html)，选中 E32，展开复验批次，筛选超时记录 |
| 快速阅读 PDF | [0.5B 引擎与 HTTP](output/pdf/mini-hyperloom.pdf) · [五档对照](output/pdf/mini-hyperloom-scale.pdf) · [量化与容量](output/pdf/mini-hyperloom-quant.pdf) |

HTML 使用随仓库提供的本地脚本和数据。请保留目录结构，直接打开本地文件即可。GitHub 的文件预览页用于阅读源码。

```bash
python3 -B -S -m mini_hyperloom.demo
python3 -B -S -m mini_hyperloom replay artifacts/rtx4090 --inject drop
python3 -B -S -m mini_hyperloom replay artifacts/rtx4090 --inject quality
```

后两条命令只修改内存中的副本。第一种模拟令一批预期 64 条的请求只完成 63 条，第二种让一轮编号题全部答错。查找 `SIMULATION ONLY` 后面的拒绝原因。两次都应撤销候选配置、回到 `4x512`。这些场景不计入实测。

### 3. 验证完整仓库

下方命令单独复核一期。两期一起验证请使用上方发布包命令。

```bash
make check
```

这条命令依次检查文件摘要、从测量记录重算决策、运行项目测试、独立复核实验档案、运行档案测试，再复核前置实验。首版包含 **198 项项目测试和 27 项档案测试**。没有 Make 时可执行下面的等价命令。

<details>
<summary>展开 Python 命令</summary>

```bash
python3 -B -S -m mini_hyperloom.verify --checksums
python3 -B -S -m unittest discover -s tests -v
python3 -B -S audit/review.py
python3 -B -S audit/test_audit.py
python3 -B -S examples/early-studies/replay.py
```

`verify` 用实验自身的协议和规则重算。`audit/review.py` 从原始记录重新整理实验、启动、批次、答案和时间戳，再与发布的档案逐项核对。两套检查共用同一批观测。它们能检查回放一致性，不能替代另一次 GPU 测量。

</details>

<a id="studies"></a>
## 33 组实验地图

两台机器分别进行单卡实验，每次使用一张驱动报告约 **48 GB 显存的 RTX 4090**。主实验环境为 vLLM 0.20.2、PyTorch 2.11.0、CUDA 13.0、Python 3.10。各组在同一台机器内比较，跨机器查看结论是否重复。每组的精度、缓存预算、执行模式和输入分布见[实验目录](audit/catalogue.md)。

33 组共包含 **10 组通过、10 组拒绝、10 组观察、2 组基线和 1 组可运行**。“通过”只表示达到该实验预设的验收条件。“可运行”表示完成了指定负载的测量。

### 调度与执行模式

| 实验 | 对照和问题 | 观察与决定 |
| --- | --- | --- |
| [E01](audit/catalogue.md#e01) | 0.5B 引擎，序列上限 4 → 16，单步预算 512 | 主负载吞吐达到起点的 3.85 倍，留出负载提升 92.02%。起点为手动限制的配置。 |
| [E02](audit/catalogue.md#e02) | 0.5B HTTP，从框架默认配置出发搜索 | 主负载 +7.83%，第二对混合负载 −5.32%，另有质量回退。保留默认值。 |
| [E03](audit/catalogue.md#e03) | 0.5B 只为解码启用 CUDA Graph | 主负载达到关图时的 4.79 倍，两对受约束新题合计新增 6 次错误。拒绝切换。 |
| [E04–08](audit/catalogue.md#e04) | 0.5B、1.5B、3B、7B、14B，统一 1 GiB KV 预算 | 第一台机器仅 1.5B 通过解码图验收。其他档分别遇到错题、尾延迟或增幅未超过波动门槛。 |
| [E09–10](audit/catalogue.md#e09) | 在第二台机器独立复验 1.5B 和 7B | 1.5B 两机分别达到各自关图基线的 2.804 倍和 2.805 倍。7B 只在第二台通过。两边都关闭编译。 |

[早期协议](docs/protocol.md) · [HTTP 排队与质量分析](docs/results.md) · [跨规模设计](docs/scaling.md) · [逐机结果](docs/scaling-results.md)

### 工单质量、缓存与并发

| 实验 | 对照和问题 | 观察与决定 |
| --- | --- | --- |
| [E11–15](audit/catalogue.md#e11) | 五档模型处理同一批工单，并发 16，时限 200 ms | 14B 两轮全部答对，但没有一条按时。速度和正确率会给出不同的模型排名。 |
| [E16–17](audit/catalogue.md#e16) | 3B 与 7B，共享手册重排，缓存开启及关闭 | 7B 每秒答对数 +66.43%。3B +25.40%，第一对 P95 退化导致拒绝。 |
| [E18–19](audit/catalogue.md#e18) | 1.5B 改执行模式，再改字段提示 | 自动模式下每秒按时答对 151.93 条。改写字段后，自动模式的正确数从 952/1,024 降到 852/1,024。 |
| [E20–21](audit/catalogue.md#e20) | 两台机器分别为 7B 搜索客户端并发 | 16 → 8 后，留出集两轮 P95 均值分别降低 50.05% 和 51.23%，总吞吐下降约 30%。 |

[离线重排](docs/prefix.md) · [执行模式报告](artifacts/rtx4090-goodput/report.html) · [客户端并发](docs/concurrency.md) · [两机对照 CSV](artifacts/rtx4090-concurrency/across_devices.csv)

### 量化、加载与定速到达

| 实验 | 对照和问题 | 观察与决定 |
| --- | --- | --- |
| [E22–23](audit/catalogue.md#e22) | 14B，原权重以 FP16 加载，对比 AWQ | 定长 8 路输出从 205.86 升到 439.50 tok/s。两种配置的工单都满足时限，库存题仍需单独看。 |
| [E24–26](audit/catalogue.md#e24) | 32B，GPTQ Int8、GPTQ Int4 与 AWQ | GPTQ Int4 定长 8 路比 Int8 快 56.66%，每轮库存题净少答对 3 道。两个 4-bit 候选均未通过全部条件。 |
| [E27–28](audit/catalogue.md#e27) | 32B 与 72B 长文订单检索 | 分别测到 4,096 和 2,048 的服务窗口。72B 的 4,096 在预算检查时跳过。 |
| [E29](audit/catalogue.md#e29) | 32B AWQ，原版与 Triton 分块转换，四次交错启动 | 整卡峰值平均节省 1.47 GiB（6.78%），定长 8 路吞吐变化 −0.064%。 |
| [E30](audit/catalogue.md#e30) | 72B AWQ，分块加载整模 | 短请求实验峰值 40.94 GiB。并发 8 工单 256/256 答对，500 ms 内答对 0/256。 |
| [E31](audit/catalogue.md#e31) | 32B 按固定速率送入请求 | 每秒 19 条时，仅从发出 HTTP 计时有 128/128 条按时答对，计入发送前等待只剩 24/128。 |
| [E32](audit/catalogue.md#e32) | 72B 换新题，复验相邻两档 | 时限 500 ms，每秒 2 条时按时答对 188/192，每秒 4 条时为 4/192。 |
| [E33](audit/catalogue.md#e33) | 32B 保持 16 条预热，改变预热到达节奏 | 首档按时答对 177 → 192/192，配对平均 P95 降低 60.85%。预热与测量总用时平均多 1.09 秒。 |

[容量与位宽](docs/quantization.md) · [加载过程](docs/awq-loader.md) · [定速实验与预热](docs/arrivals.md) · [全部批次](audit/data/batches.csv)

另有[前置实验](examples/early-studies/README.md)，包括 8 组模拟裁决、双候选对照和一次独立的 SDPA 微基准。单算子约 2.359 倍的结果只适用于那组形状与计时方法。

<a id="design"></a>
## 系统如何做决定

项目把测量和复算分开。测量依赖指定的 GPU 与推理环境，复算只读取已经保存的观测。下图以选参类实验为例，纯对照和容量研究有各自的协议。

```mermaid
flowchart TD
    A["固定模型、负载、预算和通过条件"] --> B["重复测量基线"]
    B --> C["运行候选并选择复验配置"]
    C --> D["冻结候选，交错复验或换题复验"]
    B --> E["保存清单、每轮观测和请求时钟"]
    C --> E
    D --> E
    E --> F["按实验协议复算"]
    E --> G["独立核对原始记录"]
    F --> H["输出结论及拒绝原因"]
    G --> I["生成实验目录和逐请求查询表"]
```

以 [7B 并发搜索](docs/concurrency.md)为例，服务端配置固定，客户端始终维持一定数量的在途请求，一条完成后再补一条。

1. **搜索。** 用 256 道题依次测并发 16、8、4，再倒过来测。保留 16 作对照。候选 8 和 4 的两轮正确率都需达到 98%，再比较各自较差一轮的每秒按时答对数。
2. **冻结。** 第二台机器上，8 路较差一轮为 36.01 条/s，4 路为 26.80 条/s，选 8。留出题不参与排名。
3. **复验。** 换成 512 道留出题，两次独立启动分别按 16 → 8、8 → 16 测量。每对都要每秒至少多按时答对 5 条，候选 P95 ≤ 200 ms，正确率 ≥ 98%，且最多下降 1 个百分点。
4. **报告代价。** 第二台机器的总吞吐从 65.06 降为 45.52 条/s，按时答对的速率从 0.19 增到 44.98 条/s。若把时限放宽到 250 ms，只按有效吞吐排名就会反转。[时限敏感性分析](audit/README.md)保留了这项事后计算。

### 指标怎么算

| 指标 | 计算与使用场景 |
| --- | --- |
| 输出吞吐量 | 总输出 token 数 ÷ 批次时间。定长实验固定输出量，适合比较执行效率。 |
| 每秒答对数 | 严格匹配目标的请求数 ÷ 总耗时。离线重排把排列与还原时间一起算入。 |
| Goodput，有效吞吐 | 在时限内答对的请求数 ÷ 整批耗时。先逐条判断正确和按时是否同时成立，再计数。 |
| TTFT 与 TPOT | TTFT 衡量首个 token 的等待时间，TPOT 衡量首个 token 后平均每个输出 token 的时间。只在记录了相应时钟的场景比较。 |
| 请求 P95 | 按实验定义的请求时延排序，取第 95 百分位。定速实验从计划到达算起，包含客户端等候。两个阶段各自的 P95 不能直接相加。 |
| 配对增幅 | 每对先算 `候选值 / 对照值 − 1`，再取平均。用两组均值相除可能得到不同的数字。 |
| 整卡峰值 | NVML 采样得到的最大整卡占用，包含运行时开销。采样可能漏过极短的峰值。 |

通过条件由每组实验预先定义。例如早期图实验会逐题拒绝新增错误，并发搜索采用正确率预算。各实验的基线、工作负载和测量位置不同，不能把它们的加速倍数相乘。

### 深入实现 · 32B AWQ 加载为什么能省显存

AWQ 权重需要先转换布局。32B 的一个融合投影包含 5,120 × 55,296 个值，如果一次性展开成 int32，单个临时张量就需要约 1.055 GiB。[两个 Triton 内核](mini_hyperloom/repack/kernels.py)按目标位置提取 4-bit 值，直接构造打包后的权重和零点，后续 Marlin 推理沿用 vLLM。替换只在本次 worker 的加载阶段生效。

| 测量范围 | 原实现 | 分块实现 |
| --- | ---: | ---: |
| 单投影转换时最大新增分配 | 2,296.00 MiB | 136.05 MiB |
| 整模加载阶段最高采样值 | 21.71 GiB | 19.46 GiB |
| 完整服务生命周期峰值，两轮 | 21.71 / 21.71 GiB | 20.17 / 20.31 GiB |

32B 与 72B 共 **576 个融合投影**的权重和零点都与参考转换逐位相同。32B 按原版、分块、分块、原版顺序复验，分块后的整轮峰值出现在服务就绪后，平均节省 1.47 GiB。72B 原版整模路径在测量前就超过预设预算，只有分块路径的整模结果。不能据此计算 72B 的整模节省比例。

[转换细节](docs/awq-loader.md) · [逐位比对](mini_hyperloom/repack/oracle.py) · [576 行记录](artifacts/rtx4090-quant/layout_checks.csv) · [加载对照](artifacts/rtx4090-quant/loading.csv) · [单独复算的测试](tests/test_repack_results.py)

<a id="trace"></a>
## 亲手核对一条 72B 请求

[E32](audit/catalogue.md#e32) 的要求是每批 P95 ≤ 500 ms、答对率 ≥ 97%、按时答对率 ≥ 95%。每批有 96 条，至少 92 条要按时答对。每秒 2 条的两批分别为 92/96 和 96/96。第一批再多一条迟到就会失败，即使合并后的总比例仍达到 95%。

下面的程序直接读取复验启动的[原始 JSONL](artifacts/rtx4090-quant/arrivals-72/rounds.jsonl)和[逐条答案表](audit/data/requests.csv)。它按题号核对目标值，从计划到达时间算起，逐条判断能否计入有效吞吐。

```bash
python3 -B -S - <<'PY'
import csv
import json
from pathlib import Path

batch = "E32-R02-test1-2"
with Path("audit/data/requests.csv").open(encoding="utf-8-sig", newline="") as f:
    targets = {int(r["idx"]): r["target"] for r in csv.DictReader(f) if r["batch"] == batch}

path = Path("artifacts/rtx4090-quant/arrivals-72/rounds.jsonl")
run = json.loads(path.read_text(encoding="utf-8").splitlines()[1])
samples = run["batches"]["test1-2"]["samples"]
assert len(samples) == len(targets) == len({s[0] for s in samples}) == 96
on_time = 0
for idx, n_in, n_out, sent, end, answer, scheduled, awake in samples:
    elapsed_us = end - scheduled
    correct = answer == targets[idx]
    on_time += int(correct and elapsed_us <= 500_000)
    if idx == 0:
        print(f"idx={idx} correct={correct} elapsed={elapsed_us / 1000:.3f} ms")
print(f"on_time_and_correct={on_time}/{len(samples)}")
PY
```

```text
idx=0 correct=True elapsed=1263.423 ms
on_time_and_correct=92/96
```

第 0 题的发送前等待为 0.506 ms，发送后耗时 1,262.917 ms，答对但超时。这个例子只复核一项条件，完整判定还要检查另外两项。[字段说明](audit/fields.md)提供按文件摘要追溯原始行的代码。

### 数据如何关联

| 层级 | 文件 | 连接方法 |
| --- | --- | --- |
| 实验 | [studies.csv](audit/data/studies.csv) | 用 `study` 找到模型、实验协议和原始记录路径 |
| 启动 | [runs.csv](audit/data/runs.csv) | `run` 对应一次启动。`raw` 和从 1 开始的 `line` 指向原始行，`line_sha256` 校验该行 |
| 批次 | [batches.csv](audit/data/batches.csv) | 用 `run` 关联启动，`load` 给出原始批次名 |
| 请求 | [requests.csv](audit/data/requests.csv) | 用 `batch` 加 `idx` 查题号，`pos` 是原始数组位置。重排后两者可能不同 |
| 输入 | [prompts.jsonl](audit/data/prompts.jsonl) | 用 `prompt_sha256` 查重建的输入文本或 token ID 序列 |
| 质量和显存 | [probes.csv](audit/data/probes.csv) · [memory.csv](audit/data/memory.csv) | 用启动编号定位单独计分的题目或显存曲线 |

<a id="gpu"></a>
## 重新测量 GPU

### 先估算容量

这两条命令仍然只需要 CPU。第二条估算在没有共享前缀的条件下，8 路各驻留 4,096 个 token 时的权重文件与 KV 占用。

```bash
python3 -B -S -m mini_hyperloom.quant plan
python3 -B -S -m mini_hyperloom.quant.capacity --tokens 4096 --concurrent 8
```

72B AWQ 的文件约 38.74 GiB，FP16 KV 约 320 KiB/token。上面的场景还需约 10 GiB KV，两项合计约 48.74 GiB，尚未计入临时工作区和运行时。权重采用 4-bit 并不意味着 KV 按相同位宽存储。

### 以 0.5B 启停检查为例

使用 Linux x86_64、Python 3.10、支持 CUDA 13 的 NVIDIA 驱动，以及已获准使用的空闲 GPU。先阅读[复现指南](docs/reproduce.md)，确认机器符合裸机运行假设、模型使用条款和空闲检查要求。以下步骤需要网络、磁盘和 GPU，和离线测试相互独立。

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements-gpu.txt -c constraints-linux-py310.txt
.venv/bin/python -m mini_hyperloom.fetch models/qwen05
nvidia-smi
```

按实际物理设备编号设置 `GPU_ID`。只使用一个当前空闲、无预留的设备。已有调度器分配或容器设备掩码时，请先核对运行条件，不要清除已有的隔离设置。

```bash
.venv/bin/python -B -m mini_hyperloom.serving smoke \
  --model models/qwen05 --gpu "${GPU_ID:?Set GPU_ID to an authorized idle device}" \
  --out runs/http-smoke
```

启停检查通过后，可运行完整 HTTP 搜索。每次测量都要使用新的输出路径。保留仓库自带的 `artifacts/` 作为历史对照。

```bash
.venv/bin/python -B -m mini_hyperloom.serving tune \
  --model models/qwen05 --gpu "${GPU_ID:?Set GPU_ID to an authorized idle device}" \
  --out runs/http
.venv/bin/python -B -m mini_hyperloom.serving replay runs/http --html
```

典型实验目录里，`manifest.json` 保存环境和协议，`rounds.jsonl` 保存逐轮观测，`summary.json` 保存统计与决定，`report.html` 用于本地浏览。继续测量可参考[五档 BF16](docs/scaling.md)、[重排](docs/prefix.md)、[并发](docs/concurrency.md)、[量化](docs/quantization.md)和[定速请求](docs/arrivals.md)。

## 代码导航

| 任务 | 建议先看 |
| --- | --- |
| 理解选择、复测和拒绝 | [设计](docs/design.md) · [基础规则](mini_hyperloom/gate/) · [引擎搜索](mini_hyperloom/search.py) · [HTTP 判定](mini_hyperloom/serving/judge.py) |
| 理解进程及 GPU 生命周期 | [资源检查](mini_hyperloom/guard.py) · [服务启动和清理](mini_hyperloom/serving/launch.py) · [多档测量](mini_hyperloom/scale/) |
| 改变请求到达方式 | [离线重排](mini_hyperloom/prefix/) · [固定并发](mini_hyperloom/concurrency/) · [定速与预热](mini_hyperloom/arrivals/) |
| 研究量化与内存 | [容量估算](mini_hyperloom/quant/capacity.py) · [权重转换](mini_hyperloom/repack/) · [显存采样](audit/data/memory.csv) |
| 独立复核或提交改动 | [项目验证器](mini_hyperloom/verify.py) · [档案复算](audit/reconcile.py) · [测试](tests/) · [贡献指南](CONTRIBUTING.md) |

## 复现边界与常见问题

**为什么复算结果相同，重新上卡却可能不同？** 回放使用同一批时钟、答案和资源记录。重跑会受到硬件、频率、驱动、调度、编译和缓存状态影响。这里的配对与反序测量有助于发现不稳定结果，有限轮次无法证明统计显著性。

**这些结果能代表线上容量或通用模型质量吗？** 负载来自合成任务，包括严格编号、库存计算、文档检索和定长生成。跨模型和多轮测试复用了输入。定速复验的两批可来自同一服务进程，短时测量没有覆盖长期流量、突发到达或真实网络。所有推荐均需按目标任务重测，工具不会自动部署配置。

**哪些记录没有保存？** 另计 11,268 次质量检查、7,212 条预热和 14 项辅助材料。预热只有 256 条逐行留存。16 次启动保留 18,059 个显存采样点，其余启动主要有峰值等摘要。定长性能请求没有完整生成文本。模型权重和私有运行日志不随包提供。详见[完整性与缺口](audit/README.md)。

**校验失败怎么办？** 先确认命令在仓库根目录执行，数据、测量代码和两个清单来自同一版本。只需分析改动时可用 `make replay` 跳过发布清单检查，测量协议本身仍会检查冻结的代码与数据。重新生成报告前先保留干净副本，按[贡献指南](CONTRIBUTING.md)检查差异。提交问题时请附最小复现命令、实验编号及预期与实际结果，移除凭据和设备标识。

## 来源与许可

Mini-Hyperloom 是独立的非官方项目，复用 [AMD Hyperloom 固定版本](https://github.com/AMD-AGI/Hyperloom/tree/352dd7e57ea32420b6ebed0c9499bc743628acca)中的部分裁决规则，保留[上游 MIT 许可](mini_hyperloom/gate/LICENSE)。Qwen 提供模型，vLLM 提供推理引擎、调度、前缀缓存、CUDA Graph 与 Marlin。

项目新增 NVIDIA 单卡执行与监督、候选选择、任务级验收、AWQ 分块转换、离线回放和可查询的实验档案。项目发起人确定研究问题、目标与资源约束。

项目自有代码、文档及原创实验材料采用 [MIT](LICENSE)。第三方代码、模型与相关材料适用各自条款，具体见 [NOTICE](NOTICE.md)。
