# 从零准备二期测量

[English](COLLECTION.en.md) · [已有数据的离线复算](README.md) · [采集控制器](collect.py) · [测试代码](../tools/check_collection.py)

**先用 CPU 检查计划。** 下列命令在仓库根目录运行，使用 CPython 3.12 和标准库。它们不连接模型服务、不读凭据、不使用 GPU。第二条通过临时工作区重放公开观测，检查决策、测量接收和验收能否衔接。

```sh
python3.12 -BS v2/prepare.py
python3.12 -BS tools/check_collection.py
```

## 1. 输入与计划

从合成输入包、校验清单、权重版本和四份公开整理稿开始。新目录不复制旧的 GPU 结果、API 回答、搜索表、留出表或已生成的任务队列。先生成任务，再与历史任务核对。先导轮的 CPU 专项分析仍使用[独立复算入口](pilot_replay.py)。此处的 4B 是主实验复用的两条 GPU 队列。

| 协议和生成器 | 新生成的起始队列 | 运行数 |
| --- | --- | ---: |
| [基础登记](night/plans/30-本轮登记.md) · [prepare.py](prepare.py) | v8a、s8a、v8b、s8b 各加 all | 128 |
| [交叉与规模](night/plans/33-同卡对照与规模.md) · [extension.py](extension.py) | v8ax、s8ax、v8bx、s8bx、v8c、s8c、v17a、s17a 各加 all | 256 |
| [模型与现场复验](night/plans/32-模型决策与交叉复验.md) · [补充分层](night/plans/35-难度与稳健性.md) | v8live、s8live、v17live、s17live 各加 begin | 16 |
| [4B 先导](pilot/night/packets) | p4aall、p4ball | 64 |

共 18 条起始队列、464 个不同任务。78 份计划直接对照历史文件，另比对 4 个现场设计。每条常规队列含预试、三次校准及 28 个候选服务任务。子队列仅是这些任务的分组。现场后续队列由当轮行动生成。对历史失败和额外核验不预设结果，因此新运行总数可能不同。

## 2. 新建独立工作区

```sh
python3.12 -BS v2/prepare.py --output ../mh2-dry
(cd ../mh2-dry && python3.12 -BS collect.py check && python3.12 -BS collect.py matrix)
```

省略 `--until` 会关闭启动权限。`extension.py` 支持同样的参数并重建全部前置计划。目标须位于仓库外，父目录已存在，目标目录尚未创建。两种入口任选一个。原始 `v2/` 继续用于复算。

**只有实际获准的采集才设置截止时间。** 将 `MH2_UNTIL` 设为包含时区的 ISO 8601 绝对时间，表示最迟完成清理的时刻。生成后检查 `collection.json`。API 在截止前 15 分钟停止，GPU 在截止前 5 分钟停止。每个任务还有独立准入、时间和资源检查，不能通过改变当前时区延长窗口。

```sh
python3.12 -BS v2/prepare.py --output ../mh2-run --until "${MH2_UNTIL:?set the authorized cleanup deadline}"
cd ../mh2-run
python3.12 -BS collect.py check
python3.12 -BS collect.py matrix
```

保留一份私有控制目录。需要分机时，把刚生成、尚未运行的工作区复制到各台已授权机器，保留 `packets` 相对链接。之后只向工作机传递新增的 `night/jobs/*.json`，只向控制目录送回本次队列涉及的运行子目录。不要把 API 日志、凭据、运行目录或模型放进公开仓库。原始现场时间依赖各机时钟同步。

## 3. 在独立 Linux 工作机配置单卡

原测量要求系统只有一张 GPU，显存至少 46,000 MiB，使用可编译 CUDA 的环境、GNU timeout、Python 开发头文件和 nvidia-smi。每卡无其他进程、利用率为零且显存占用至多 16 MiB，锁内间隔 10 秒检查三次，启动前再查。多卡主机只设可见卡掩码仍不能满足守护程序的物理设备检查。

在工作目录创建独立虚拟环境。下表是观测到的核心版本，按本机平台安装匹配的包和内核依赖。主轮使用 Python 3.10.12，三个环境均用 aiohttp 3.14.5、tokenizers 0.22.2 和提供 pynvml 的 nvidia-ml-py。参考[依赖快照](night/env)和[权重清单](night/weights)。控制目录使用 Python 3.12。工作机的守护程序和推理进程使用同一虚拟环境，启动前会检查该环境能否导入 pynvml。

| 代号 | 环境 | 框架 | torch | transformers | 模型编号 |
| --- | --- | --- | --- | --- | --- |
| v | envv | vLLM 0.20.2 | 2.11.0 | 4.57.6 | 8、17 |
| s | envs | SGLang 0.5.11 | 2.11.0 | 5.6.0 | 8、17 |
| p | envp | vLLM 0.10.2 | 2.8.0 | 4.56.2 | 4 |

把获授权的模型文件放在 `models/<清单中的 name>` 下。按清单逐文件验证。若需下载，先核对来源、许可和磁盘，再显式运行 `python3 -B -m mh2.fetch night/weights/8.json`。已有分词输入可直接使用。如需用本地分词器重新生成，单独在干净目录运行 [mh2.workload](mh2/workload.py)，比较解压后的内容摘要，保留原包不动。

以下命令在工作机运行，示例取 v8a。环境、模型和 CUDA 工具链需已就绪。将 CUDA_HOME 指向包含 bin/nvcc 的工具链。

```sh
export CUDA_VISIBLE_DEVICES=''
envv/bin/python -B -m mh2.environment env v
envv/bin/python -B -m mh2.environment verify 8
envv/bin/python -B -m mh2.compat v
bash launch.sh v8aall
```

s 组将 envv、v 和模型编号替换成对应项。p 组使用 envp 和 p，并以 `envp/bin/python -B -m mh2.legacy` 替代 compat。兼容层仅生成私有副本。首次使用每个引擎和模型时先做相应环境、权重与兼容检查。工作机可用 `touch STOP` 请求停止，检查各次 `cleanup.json` 并确认资源释放。失败时保留本次记录，查明原因后用新名称重试，禁止覆盖。

## 4. 从测量到决策

在控制目录用 `--source` 指定本次工作机送回的 `runs` 目录。单机可省略该参数。导入按任务逐项比对输入索引、启动与清理、正确性和批次，只接收指定字段文件。成功后生成独立的搜索表和留出表。

```sh
python3.12 -BS collect.py ingest v8aall
python3.12 -BS collect.py seal v8a
python3.12 -BS collect.py matrix
```

在基础组完成后再运行 x 和 C。保持协议的同卡关系，先导轮的 seal 标签是 p4a、p4b。使用 `mh2.stage retry` 处理支持的外部中断前，先确认该卡清理完成。完整成功记录不会重新采样。

**以下 request 命令会调用外部服务并可能收费。** 先确认模型访问权限、接口条款和预算。仅在控制机交互式终端输入凭据，不传命令行密钥，不随工作目录分发。每次明确给出发送上限，重试也计入上限。积分是估算值。创建 `night/ops/STOP_API` 可阻止后续发送。中断后核对 matrix 的已完成项。

```sh
python3.12 -BS collect.py request v8a main --max-calls 84
python3.12 -BS collect.py request v8a plan --max-calls 18
python3.12 -BS collect.py report v8a
```

按 `matrix` 给出的标签和条件单独选择任务。main、extra、effort、delayed 和 batch 对应选参，plan 和 plan-effort 对应组合规划。m2、m3 和 cap 分别使用 seal 自动生成的重排与受限视图。全套含 612 场模型选参、108 场规划、48 个现场模型步骤。模型只接触搜索记录，report 复核冻结提交后再读留出结果。常规结果在 `night/report/`。

## 5. 现场闭环

以 v8live 为例，工作机先运行 `bash launch.sh v8livebegin`。控制机导入 `collect.py ingest v8livebegin`，再按次序交替执行下表。每次 request 使用上节的完整控制命令，标签为 v8live，每轮三款模型各需一次成功响应。保持同卡，等待上一轮完整回收。

| 控制机条件 | 送到工作机的新队列 | 下一步 |
| --- | --- | --- |
| live1 | v8liver1 | 启动后导入同名队列 |
| live2 | v8liver2 | 同上 |
| live3 | v8liver3 | 同上 |
| live4 | v8livehold | 导入后验收 |

若探索轮的所有选择已测过，该轮没有新队列。第四轮提交后只测独立留出输入。运行 `python3.12 -BS collect.py verify-live v8live`，检查 `night/live/v8live/comparison.csv` 与 `validated.json`。其他三组按表中标签替换 v8live。历史回执测试不会调用供应商或重测物理设备。新测量受硬件、内核、模型响应和负载影响，不保证重现旧数值。
