# 从 0.5B 到 14B，怎样检验同一项优化

[五档交互报告](../artifacts/rtx4090-scale/report.html) · [按时答对的工单吞吐](../artifacts/rtx4090-goodput/report.html) · [7B 并发搜索](concurrency.md) · [3B / 7B 离线重排](prefix.md) · [调度搜索的由来](results.md) · [复核结果](../audit/README.md)

## 先分清三个问题

| 问题 | 怎么测 | 结论适用范围 |
| --- | --- | --- |
| 能不能自动找到候选 | 早期 0.5B 实验先估计基线噪声，搜索序列和 token 上限，必要时补测，冻结候选后用留出负载复验 | 规则生成候选，重用 Hyperloom 的首测和复测判断。历史实验 KV 预算 256 MiB |
| 换大模型后是否还值得用 | 先固定两个改动，在五档模型上分别重建基线、启动三种配置、逐对判断。另在第二台机器复验预先选定的 1.5B 和 7B | 固定策略迁移实验，KV 预算统一为 1 GiB。没有在各档模型上重新做参数搜索 |
| 速度能否转化成有用的响应 | 五档使用同一批双语工单，由 vLLM 决定编译和图策略。1.5B 还做三种路径对照与改写指令验证 | 只对本题集、闭环并发 16 和演示时间预算有效。自然结束生成，单独报告 |

### 模型、硬件与资源边界

[Qwen2.5 发布说明](https://qwenlm.github.io/blog/qwen2.5/)列出同一系列的参数档位。本实验采用 Instruct、未量化 BF16。每个进程只看得到一张已核实的物理卡，TP 为 1。两台机器各跑完整模型，单独建立基线，不拼显存，不做跨机张量并行。绝对速度会受 CPU、驱动、温度、磁盘和同时运行的其他工作影响。用本机同条件比值判断策略复现情况。两台机器的证据在 [主实验](../artifacts/rtx4090-scale/comparisons.csv)和[复验](../artifacts/rtx4090-replica/comparisons.csv)分别列出。

| 模型 | BF16 权重文件约 GiB | KV KiB / token | 16 × 288 个 token 理论 KV MiB | 整卡采样停止线 GiB |
| --- | ---: | ---: | ---: | ---: |
| [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 0.92 | 12 | 54 | 8 |
| [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 2.88 | 28 | 126 | 10 |
| [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | 5.75 | 36 | 162 | 14 |
| [7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 14.19 | 56 | 252 | 24 |
| [14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | 27.51 | 192 | 864 | 38 |

权重与配置来自公开文件。每个模型固定 revision 和逐文件 SHA-256，使用镜像下载也必须满足相同摘要。下载器支持分片、续传、短响应检查及分片索引核对。运行前全量哈希校验，每次启停前后复查文件身份和修改时间。只装载白名单中的 Safetensors。详情见[模型清单](../mini_hyperloom/scale/models.json)和[校验代码](../mini_hyperloom/scale/models.py)。3B 使用独立的 [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/LICENSE)。本包仅含实验代码和合成题的观测记录，不包含模型权重。

**为什么按 0.5B → 1.5B → 3B → 7B → 14B 逐档测？** 同一模型系列和同一精度便于比较执行策略。0.5B 用来先发现测量、格式和隔离问题，1.5B、3B 检查换一个参数量级后提速和准确率能否兼顾，7B、14B 观察权重更大时的变化。模型结构仍有差异，不能把结果拟合成只由参数量决定的规律。按 32B × 2 字节粗估，32B 的 BF16 权重已经约 59.6 GiB，超过单卡可用容量，尚未计 KV 与运行环境。72B 更大。换成量化或拆模型会同时改变精度或通信方式，本次不纳入同一条曲线。

**为什么要重跑 0.5B？** 一个 token 的 KV 字节数约为 2 × 层数 × KV 头数 × 每头维度 × 2。第一个 2 代表 K 与 V，最后一个 2 是 BF16 的字节数。14B 有 48 层、8 个 KV 头、头维度 128，每 token 192 KiB。将并发 16、输入 256、输出 32 代入，理论上限为 864 MiB。沿用早期 256 MiB 会对大模型形成额外约束。新一组实验统一分配 1 GiB，并核查计时区间前后 vLLM 抢占计数都为零。此估算只覆盖指定请求，不含激活、权重和图缓存，也没有预留 16 路各自跑满 512 token 的空间。

根据 [vLLM 0.20.2 引擎参数](https://docs.vllm.ai/en/v0.20.2/configuration/engine_args/)，显式设置 KV 缓存字节数优先于按比例推导缓存。命令中保留的显存比例 0.12 不能作为整卡配额。守护器约每 200 ms 用 NVML 读取整卡显存和计算、图形进程，启动前及释放后由 nvidia-smi 核对。达到停止线、发现外部占用或无法验证进程归属时停止本次作业。采样可能漏掉短暂尖峰。停止线是主动检测条件，无法保证内存分配绝不短暂越界。

### 每台机器怎样安排一次实验

1. **校准**　新进程启动 A 三次，每次只测主负载和开发题。三次原始测量完整归档。按照 Hyperloom 既定规则，若离中位数最远的一次相对偏差至少为 5%，且不小于其余两次样本变异系数的 4 倍，只在估计噪声时排除该次。相对增益门槛取 0.6% 与保留样本变异系数两倍的较大值。全部正式配对照常验收。它是调优规则中的波动门槛，不能当作置信区间。
2. **锁定对照**　A 关闭图，省略调度参数并读回 256 条序列、每步 2,048 token。B 只启用 `FULL_DECODE_ONLY`，捕获规模为 1、2、4、8、16。C 在 A 上只将 `max_num_seqs` 改为 16。三组均关闭 torch.compile，保持最大上下文 512、分块预填充、禁用前缀缓存、采样温度 0。没有测试把 B、C 叠加后的效果。
3. **交错复验**　依次 A1、B1、C1、C2、B2、A2，配对使用同编号的 A。每次启动都跑四种负载。顺序关于中点对称，能抵消部分时间趋势，仍可能受缓存、温度、相邻条件和偶然抖动影响。两项对照共用 A，两次重复足以展示反例，不能声称统计显著。
4. **验明路径**　从引擎读取真实配置，检查模型维度、运行时版本、缓存字节数和调度值。每个计时区间都要有可核对的执行计数。B 必须有 FULL，A 与 C 必须没有 FULL。计数读取自调度器上报的步骤，不能等同于 GPU kernel 数量。[vLLM 图模式文档](https://docs.vllm.ai/en/v0.20.2/design/cuda_graphs/)解释了解码图和非解码请求的路径区别。
5. **逐对验收**　每对主负载吞吐都必须增加，两对平均增益必须超过噪声门槛。每次其他负载吞吐至少为本机 A 的 95%。每对每种负载的 P95 首段等待最多增加 15%，P95 后续单 token 耗时最多增加 10%。任一轮缺请求、缺少真实图执行、发生配置漂移或释放失败，整份记录不能通过回放。
6. **质量验收**　另发允许自然停止的请求，分别做普通生成与约束生成。三套正式题逐套、逐对比较约束输出，每组至少严格答对一半，不允许丢失基线已答对的任何一道题。普通生成的变化单独披露。两台机器只有各自全部验收通过，才标记为两台均通过。

[协议与源文件指纹](../mini_hyperloom/scale/design.py) · [运行和资源回收](../mini_hyperloom/scale/runner.py) · [逐对验收](../mini_hyperloom/scale/judge.py) · [跨设备核对](../mini_hyperloom/scale/replication.py)

### 性能请求与质量请求分别回答什么

| 负载 | 并发 | 输入 | 输出 | 用途 |
| --- | ---: | --- | ---: | --- |
| main | 16 | 128 个固定随机 token | 32 | 主性能指标 |
| c8 | 8 | 与 main 相同 | 32 | 并发降低 |
| long | 16 | 256 个 token，和 main 共享前 128 个 | 32 | 输入长度加倍 |
| mixed | 16 | 自写中英文服务问题，长度可变 | 32 | 检查不同长度和语言的回退 |

压测使用 HTTP 流式接口，固定输出长度并忽略 EOS。每组另行预热 16 条，随后计时 128 条。每个槽收到完整响应后才发送下一条。吞吐按全部实际输出 token 数除以整批时间计算。首段等待为首个非空文本时间减提交时间，后续单 token 耗时为最后和首个非空文本时间差除以 31。它们是流式客户端观测，分块返回会引入近似。P95 取排序后第 122 个样本。每次先算 P95，表中再取两轮均值。配对倍率是两次候选吞吐分别除以相应 A 后的平均值。

每台每档共 3 × 1 + 6 × 4 = 27 组负载，计时 3,456 条、预热 432 条。另有 3 × 32 × 2 + 6 × 96 × 2 = 1,344 次质量检查。相同题目会重复使用。校准 32 题，正式三套各 32 题。第一套是历史工单与 JSON，第二套是五位编号，其中一半有账号干扰。这两套已经在早期实验见过。第三套是本轮新增的双语六位工单，每题带另一个六位编号，平衡语言与目标位置。它们无法衡量通用能力。

[逐题表](../artifacts/rtx4090-scale/answers.csv)把两种评分并列。只核对数值时必须恰好出现正确的那一串数字。严格评分还要求纯数字或符合约定的单字段 JSON。正则只允许特定格式，不包含目标答案。[约束输出](https://docs.vllm.ai/en/v0.20.2/features/structured_outputs/)可以限制外形，仍可能选错编号。性能请求未开启此正则，不能把两组独立测量直接拼成实际业务的吞吐保证。

### 已经释放显存，为什么还要检查进程组

早期引擎退出后曾出现 NCCL 进程组未显式销毁的警告，虽然整卡显存已回到空闲值。先用相同模型和两条短请求做启停验证，再通过 [SingleCardWorker](../mini_hyperloom/scale/lifecycle.py) 在本轮单卡 worker 的退出阶段显式销毁模型并行进程组及分布式环境。该类只覆盖 shutdown，未改动推理内核。再次验证后警告消失。[两条真实启动记录](../artifacts/rtx4090-scale/shutdown.json)单独保存，不计入计时数据。新协议同时要求进程组释放标记、端口关闭和显存复查。

## 工单有效吞吐实验

存量性能压测强制输出 32 个 token。实际工单提取通常很短，还要排除答错和太慢的请求。因此使用一套独立的 [1.5B 服务验证](../artifacts/rtx4090-goodput/report.html)。同一张卡、相同 BF16 权重，固定并发 16、KV 1 GiB、最大上下文 512、禁用前缀缓存，走非流式聊天接口，统一使用只规定 1 至 8 位数字的正则，无答案提示，最多输出 32 个 token，遇到正常结束就停止。每轮使用独立进程和单独的本地编译缓存目录。

| 配置 | 执行策略 | 要检验的问题 |
| --- | --- | --- |
| A | 禁用编译与图 | 固定执行路径的关图对照 |
| B | 禁用编译，仅解码开图 | 尽量只改变解码图开关 |
| D | 省略编译和图配置，记录引擎实际策略 | 在相同显存和上下文限制下，让框架自主选择执行策略 |

D 仍保留统一资源限制。B/D 可能同时改变 torch.compile、捕获规模和图模式，差异不能归因给某一个开关。A/B 才用于检验单一图策略改动。框架可以根据后端能力调整图路径，因此逐轮记录实际 NONE、PIECEWISE 和 FULL 步数。

每轮预热 32 个独立问题，正式使用同一批 512 条新工单。共有八个等规模子集，每种语言、目标位置和干扰项组合各 64 条。目标编号与客户账号或已关闭工单号都是六位，避免靠长度完成任务。每条回答都保留提交和响应结束时间、实际输出、token 计数和标准答案。端到端时间含 HTTP、本机排队、生成与客户端解析。顺序固定为 D1、B1、A1、A2、B2、D2。

**每秒按时答对数** = 编号完全正确且耗时不超过 200 ms 的响应数 ÷ 本轮全部请求历时。即便某条同时超时并答错，也只在分子里排除一次。200 ms 在执行前选定，作为本项目的演示目标。报告提供额外的延迟预算按钮，只对同一批数据作敏感性分析。工单结果独立记录，不改写五档迁移实验的验收决定。两组重复使用同一批题，3,072 次响应对应 512 个不同问题。

[独立题库与实验协议](../mini_hyperloom/goodput/design.py) · [按响应重新计算](../mini_hyperloom/goodput/judge.py) · [逐请求表](../artifacts/rtx4090-goodput/requests.csv)

### 只改指令能否消除选错旧工单的问题

在第二台机器的 1.5B 实验里，最容易出错的是英文、已关闭工单在前、待处理工单在后的组合。这一组 64 条在三种策略、共六次启动里都返回了旧工单编号。这个方向是在观察结果后提出的，不能把原题再当成未看过的测试集。

[追加验证](../artifacts/rtx4090-goodput/report.html#prompt)重新生成 512 条记录，目标和干扰编号全部与原题分离。半数保留原有模板，半数改写字段名称和文字。每个模板内均衡语言、干扰类型和目标位置。X 使用语义指令，Y 点明待抽取的字段。两者使用完全相同的工单正文、正则和采样设置。每轮同一进程先后测 X、Y，第二次交换顺序。独立启动顺序为 D1、B1、B2、D2。每种措辞分别预热 32 题并计时 512 题。四轮合计 4,096 次计时请求。

在 D 的两轮里，X 的严格匹配为 952/1,024，Y 为 852/1,024。单轮稳定新增 70 道错题，纠正 20 道。B 两轮也各新增 70 道，分别纠正 19、18 道。B1 虽然每秒按时答对从 136.11 增至 138.32，正确数却从 476/512 降至 425/512。追加实验保留原指令。没有反复改写到新题集通过。指令还会影响输入长度，时间差不能全部归结为某个词。对于固定模板，按字段直接解析通常更简单。这里选择工单是为了得到可逐条核验的答案，不能据此推断其他问答场景的收益。

[逐条原文与答案](../artifacts/rtx4090-field/requests.csv) · [输入生成](../mini_hyperloom/field_check/design.py) · [逐对统计](../mini_hyperloom/field_check/judge.py)

### 五档任务对照与敏感性分析

在第一台服务器按尺寸递增使用 D 的相同配置和原工单负载，额外独立启动每个模型两次。每次预热 32 条，计时 512 条。十轮总计 5,120 条。比较答对率、总请求数、P95、超时数和每秒按时答对的工单数。保持词表、输入、并发与约束正则一致，允许模型自行结束输出。保留实际 token 数。第二台的 D 组独立报告，主表只使用第一台的两轮。参见[五档服务曲线](../artifacts/rtx4090-scale/report.html#serviceCurve)、[原始回答](../artifacts/rtx4090-curve/requests.csv)和[含不同延迟预算的汇总](../artifacts/rtx4090-curve/summary.csv)。

还补做了两类不改变原判断的敏感性检查。定长负载分别按照原噪声规则和保留全部三次的规则重算，[主机 1](../artifacts/rtx4090-scale/sensitivity.csv)与[主机 2](../artifacts/rtx4090-replica/sensitivity.csv)分别列出结果。对工单负载，额外测算 50、100、150、250 和 400 ms 预算的影响，仍以 200 ms 为事前目标。

### 五档工单如何按需求挑模型

[交互筛选](../artifacts/rtx4090-scale/report.html#serviceCurve)可以选 6 个时间上限，要求每轮答对率达到 85%、95%、99% 或不限，再决定是否要求每轮 P95 也不超过这个上限。共 [48 组事后对照](../artifacts/rtx4090-curve/selection.csv)。只看第一台、同一并发、同一组工单的自动执行策略。第二台测过的低并发 7B 不进入这张表。

- **先检查单轮。** 每档取两次答对率的较小值、P95 的较大值。答对率分母含迟到请求。一个响应只要内容正确就计入答对率。还要按时返回，才能计入有效吞吐。
- **再计算排名。** 排除不满足条件或两轮均未按时答对过任何问题的档位。对每轮分别计算每秒按时答对数，再按两轮均值从高到低排序。同分时选整卡采样峰值更小的档位，再按参数量从小到大。若没有合格项，直接返回空结果。这些筛选不会改写原始请求、事前设定或其他实验的结论。
- **观察一个容易混淆的边界。** 3B 在 200 ms 内平均每秒答对 108.95 条，两次正确数为 497/512、499/512，均超过 95%。两轮 P95 却分别是 382.79 和 137.47 ms。每轮服务都预热过 32 条。第一轮有 48 次超时，集中在按提交时间排序的前 128 次，后一轮只有 16 次超时。保留全部响应，可以判断这两轮有差别。单凭这些客户端时间戳无法确认是编译、调度、硬件还是其他负载导致。
- **如何复核。** [计算逻辑](../mini_hyperloom/curve_report.py)从原始响应与两轮摘要生成表格。[独立检查](../tests/test_extended_claims.py)从实际输出、参考编号与时间戳复算各档得分、排名和空集。固定题目的敏感性分析适合找复测目标，仍要另换工作负载再判断能否使用。

## 用实测结果提出两个新问题

- [7B 能否靠降低客户端并发达到时限？](concurrency.md) 观察第一台机器的短工单延迟后，在第二台单独搜索并发，使用两套新编号做选参与终验。随后第一台按相同协议独立重做一遍。控制的是客户端压力，服务端参数不改动。
- [长输入可以利用相同文档减少重复计算吗？](prefix.md) 在 3B、7B 上保持工单内容不变，分别开关前缀缓存，比较原始队列与按文档分组的离线队列。保留命中 token 数、逐条答案与还原顺序开销。

## 怎么当场演示预算筛选

从 [五档交互报告](../artifacts/rtx4090-scale/report.html#planning) 切换预算。也可以用标准库读取已核验的原始数据，带 `--json` 时输出原有拒绝理由和可追溯的协议摘要。

~~~bash
python3 -B -m mini_hyperloom.scale.select --max-gib 8 --min-tps 1000 --ttft-ms 120 --tpot-ms 20 --min-strict 0.90
python3 -B -m mini_hyperloom.scale.select --max-gib 24 --min-tps 400 --ttft-ms 250 --tpot-ms 40 --min-strict 0.90 --replicated --json
~~~

- 每档有 A、B、C 三个观测配置。A 检查绝对目标。B、C 还要通过原研究的所有相对验收条件。对已在第二张卡做过复验的模型，两台数据全部纳入，不能挑最好的机器。加 `--replicated` 时还会排除只测过一台的档位。
- 吞吐取目标负载两轮的最低值，延迟取两轮各自 P95 的最高值，显存取正式复验的最高采样值，质量取三套约束题严格匹配率的最低值。两台都测过时采用四轮最保守的结果。
- 多项达标先选观测显存最低者，再按最低吞吐从高到低排。没有一项合格时返回空结果。负载默认为 main，可用 `--workload mixed` 等切换。
- 这是在已有数据上做的工程筛查。预算是演示者给出的目标，不能据此主张新的独立泛化结果。筛选器不写线上配置。实际容量要用新请求、真实到达过程与保留显存余量再做验证。

## 从零复跑

CPU 回放不需要模型和远程连接。要重新测量，先按[复现指南](reproduce.md)建立 Linux x86_64、Python 3.10 的项目专用环境，安装固定版本。先检查磁盘空间。五档完整公开模型文件总计约 51.3 GiB，另需为依赖和编译缓存保留空间。计划命令既不联网，也不接触 GPU。

~~~bash
python3 -B -m mini_hyperloom.scale.series plan --sizes 0.5 1.5 3 7 14
python3 -B -m mini_hyperloom.scale.series check --sizes 0.5 1.5 3 7 14 --out artifacts/rtx4090-scale
python3 -B -m mini_hyperloom.scale.series check --sizes 1.5 7 --out artifacts/rtx4090-replica
python3 -B -m mini_hyperloom.goodput replay --out artifacts/rtx4090-goodput
python3 -B -m mini_hyperloom.field_check replay --out artifacts/rtx4090-field
python3 -B -m mini_hyperloom.curve replay --sizes 0.5 1.5 3 7 14 --out artifacts/rtx4090-curve
python3 -B -m mini_hyperloom.prefix replay --sizes 3 7 --out artifacts/rtx4090-prefix
python3 -B -m mini_hyperloom.concurrency replay --out artifacts/rtx4090-concurrency
python3 -B -m mini_hyperloom.concurrency replay --out artifacts/rtx4090-concurrency/host1
~~~

以下 GPU 命令中的物理编号 0 为示例。只在获得授权、无预留且确认空闲的卡上执行。使用专用目录，每次指定新的输出路径。单模型下载器只拉取白名单中的文件，默认从 Hugging Face 下载。批量入口未指定来源时只读取本地权重。指定 `--source ms` 时从 ModelScope 获取并按同一清单核验。仅对有权使用的模型执行相应命令。

~~~bash
.venv/bin/python -B -m mini_hyperloom.scale.models 0.5 models/0.5 --source ms
.venv/bin/python -B -m mini_hyperloom.scale smoke 0.5 --model models/0.5 --gpu 0 --out runs/scale-smoke
.venv/bin/python -B -m mini_hyperloom.scale.series run --sizes 0.5 1.5 3 7 14 --gpu 0 --models models --source ms --out runs/primary
.venv/bin/python -B -m mini_hyperloom.curve run --sizes 0.5 1.5 3 7 14 --gpu 0 --models models --out runs/curve
~~~

顺序运行器每档都重新检查同一物理卡的三次空闲状态，间隔 10 秒，在各轮启动前再确认。下载过程中不持 GPU 锁。一档失败会停止，使用 `--resume` 时只会跳过开头连续、完整且能回放的档位。失败或不完整的目录要保留排障，另选输出路径。若只复测某一档，可以执行下列一条命令，模型必须已完整校验。

~~~bash
.venv/bin/python -B -m mini_hyperloom.scale run 3 --model models/3 --gpu 0 --out runs/only-3
~~~

第二台独立机器安装同版本依赖，各自启动本机服务即可，机器之间无需配置通信组件。工单实验需保留 1.5B、7B 模型和 C++ 编译环境。

~~~bash
.venv/bin/python -B -m mini_hyperloom.scale.series run --sizes 1.5 7 --gpu 0 --models models --source ms --out runs/replica
.venv/bin/python -B -m mini_hyperloom.goodput smoke --gpu 0 --model models/1.5 --out runs/goodput-smoke
.venv/bin/python -B -m mini_hyperloom.goodput run --gpu 0 --model models/1.5 --out runs/goodput
.venv/bin/python -B -m mini_hyperloom.field_check run --gpu 0 --model models/1.5 --out runs/new-prompts
~~~

最后两项扩展的完整说明见[离线队列重排](prefix.md)与[并发搜索](concurrency.md)。第一条在主机 1 执行，第二条在两台机器分别用本机权重和全新输出目录执行。无需把权重移动到另一台机器上才能使用回放功能。

~~~bash
.venv/bin/python -B -m mini_hyperloom.prefix run --sizes 3 7 --models models --gpu 0 --out runs/order-study
.venv/bin/python -B -m mini_hyperloom.concurrency run --gpu 0 --model models/7 --out runs/client-7b
~~~

实测时按档位分别启动相同的单档入口，下载可以和另一档的计算重叠。批量入口调用同一个测量器，另加按序检查与恢复。报告文件只收录成功场次的 manifest、rounds 和 summary，以及单独标记的两次清理验证，不收录模型、访问凭据、服务日志或缓存。完整包不需要联网即可通过回放和测试。
