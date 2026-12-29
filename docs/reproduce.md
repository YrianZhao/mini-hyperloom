# 复现实验

## 零安装演示

多档 BF16 从[五档实验与复跑命令](scaling.md)开始。单卡 32B、72B 的检查点获取、上卡与离线回放见[量化验证](quantization.md)。这里给出整个发布包的离线验证和早期 0.5B 的上卡步骤。

下载仓库或解压后打开 [index.html](../index.html)，保留相邻的 artifacts、audit 和 output 目录。三种演示情景和逐题对照都由随包数据预先生成。浏览器无需联网、起服务或存储访问凭据。可直接跳转各实验报告及数据表。仅需对外展示项目摘要时，可使用[多档实测 PDF](../output/pdf/mini-hyperloom-scale.pdf)或[早期单页 PDF](../output/pdf/mini-hyperloom.pdf)。

## 先在 CPU 上验证裁决

从项目根目录执行。macOS 和 Linux 的离线流程只使用 Python 3.9+ 标准库，不会连接远端或申请 GPU。

```bash
python3 -B -m mini_hyperloom.verify --checksums
python3 -B -m mini_hyperloom.demo
python3 -B -m unittest discover -s tests -v
python3 -B -m mini_hyperloom.serving replay artifacts/rtx4090-http
python3 -B -m mini_hyperloom.graphs replay artifacts/rtx4090-graphs
python3 -B -m mini_hyperloom replay artifacts/rtx4090
python3 -B -m mini_hyperloom replay artifacts/rtx4090 --inject drop
python3 -B -m mini_hyperloom replay artifacts/rtx4090 --inject quality
```

第一条命令检查发布时附带的文件摘要，从原始记录重算每组实测，并核对随包的表格、HTML 与交互页面。修改源码后可用不带 --checksums 的命令单独验证回放。实验契约覆盖的代码变动会拒绝回放旧证据，应保留原版。各组 replay 从原始请求重算统计量，再核对 `summary.json`。后两条分别在内存里删去第二次候选复验的一个留出请求、把这一轮的编号回答全部改错。看输出中的 `SIMULATION ONLY` 和具体拒绝原因。模拟不会改写证据。加 `--html` 可从验过的数据重建该目录下的 `report.html`。

随包原始记录和额外的模拟记录分开处理。若要独立核对公开指标，运行 `python3 -B -m unittest discover -s tests -p 'test*claims.py' -v`。这组测试绕过调优器直接核算。用 `make reports` 在项目副本里重建所有实验 HTML、数据表和首页。只更新首页可用 `python3 -B -m mini_hyperloom.showcase`。若不带参数的 verify 已拒绝回放，先检查所用项目版本，避免用新文件覆盖原始实测。

### 可选的上游差分验证

如果已有 [AMD Hyperloom 的固定版本](https://github.com/AMD-AGI/Hyperloom/tree/352dd7e57ea32420b6ebed0c9499bc743628acca)源码，使用 Python 3.12 执行下列命令。参数指向上游 Git 工作树的根目录。此步骤不属于离线快速验证。

~~~bash
python3.12 -B -S tests/compare_upstream.py /path/to/Hyperloom
~~~

预期显示 `1152 cases agree with 352dd7e`。组合覆盖 3 组基线、4 种首测、4 种复测、两次质量状态及丢请求情况。部分首测不会进入复测，所以 1,152 代表输入组合数。这里只核对移植代码在该集合的裁决一致性。

## 早期 0.5B 的单机单卡实测

测量环境是 Linux x86_64 裸机、Python 3.10、支持 CUDA 13 的驱动、单张 RTX 4090。使用有权限且无预留的机器。保持已有作业分配和全局环境不变。以下命令用独立环境，保留足够磁盘空间给 CUDA 软件包、安装缓存和约 1 GB 权重。

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements-gpu.txt -c constraints-linux-py310.txt
.venv/bin/python -m mini_hyperloom.fetch models/qwen05
nvidia-smi
```

Hugging Face 不可达时可改用 `.venv/bin/python -m mini_hyperloom.fetch models/qwen05 --source modelscope`。下载工具仅接受[本次模型清单](../artifacts/rtx4090/manifest.json)的七个文件摘要。目录只放指定模型，已有文件摘要不同时停止。模型来源见 [Qwen 模型卡与许可证](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)。项目包不含权重。

实测复用了机器上已有的同版本 CUDA、PyTorch 和 Triton 包，其他依赖装在本次独立虚拟环境中。约束表记录解析并核过版本的 188 个依赖。新环境可通过 `uv pip install --dry-run` 检查解析结果。只为 Linux x86_64 / Python 3.10 固定了这套组合。

确认实际物理编号再执行下方示例。每次换一个不存在的输出目录。裸机编号 0 仅为示例。主实验和扩展实验均在本机启动临时 HTTP 服务，完成后关闭。请串行执行。单次 smoke 用于确认服务能启停，不能当作实验样本。

~~~bash
.venv/bin/python -B -m mini_hyperloom.serving smoke --model models/qwen05 --gpu 0 --out runs/http-smoke
.venv/bin/python -B -m mini_hyperloom.serving tune --model models/qwen05 --gpu 0 --out runs/http
.venv/bin/python -B -m mini_hyperloom.serving replay runs/http --html

.venv/bin/python -B -m mini_hyperloom.graphs smoke --model models/qwen05 --gpu 0 --out runs/graph-smoke
.venv/bin/python -B -m mini_hyperloom.graphs validate --model models/qwen05 --gpu 0 --out runs/graphs
.venv/bin/python -B -m mini_hyperloom.graphs replay runs/graphs --html
~~~

运行后检查输出目录下的 manifest.json、rounds.jsonl、summary.json 和 report.html。报告内置图表与脚本，无需本地 Web 服务器。表格文件每行对应一个冷启轮次下的一个负载。同一轮的 wall_s、ready_s、peak_mib 会出现在多行，累计时间时按轮次去重。报告仅在检测到同级的对应实验报告时显示跨实验链接。

**执行边界。** 使用带有 PyNVML 的 Linux 裸机。服务端从空闲回环端口接收本机请求。单卡独立会话由父进程监督，检查整卡显存以及计算和图形进程的进程组、会话归属。被认证为本轮子进程的 EngineCore 可以使用指定设备。运行中的采样间隔约 200 ms，达到 8 GiB、遇到其他进程、监控异常或超过 180 秒则退出。单次请求超时 25 秒。每轮正常结束也会检查 GPU 空闲与端口释放。详细规则见[实验协议](protocol.md)。

**出错时先检查。** GPU 空闲检查失败时让出设备，避免清理他人进程。版本、文件摘要或生效配置与协议不符时停止。请求轮次失败时查看本场私有日志和已写入的逐轮记录。模型接口的参数、图调度统计及 UUID 适配依赖 vLLM 0.20.2。若服务退出时出现 NCCL 对未显式销毁进程组的警告，应复查引擎进程、显存、监听端口和协作锁，不能仅凭 HTTP 的关闭日志判断。随包实验逐轮复查过显存和端口。

### 单独运行历史引擎版本

这个入口的超时和进程策略与上面的 HTTP 入口不同。

```bash
.venv/bin/python -B -m mini_hyperloom smoke --model models/qwen05 --gpu 0 --out runs/smoke01
.venv/bin/python -B -m mini_hyperloom tune  --model models/qwen05 --gpu 0 --out runs/tune01
.venv/bin/python -B -m mini_hyperloom replay runs/tune01 --html
```

- **占用控制**　先解析指定物理卡的 UUID，加非阻塞协作锁。每隔 10 秒查一次，共查三次，每个子进程启动前再查。进程表必须为空，显存占用至多 16 MiB，利用率为零。图形进程也会让启动失败。已有容器、作业分配或可见设备掩码时退出。
- **运行中**　单卡 UUID 掩码、独立进程组，禁用 vLLM 引擎多进程。每约 250 毫秒查一次整卡显存和计算、图形进程。发现其他进程、整卡占用超过 8 GiB、监测异常或单轮超过 120 秒时中止，清理自己的进程组。采样监测无法捕获所有瞬时峰值，8 GiB 是触发停止的阈值。协作锁只对使用同一约定的程序生效。
- **让卡与清理**　有人需要卡时直接 Ctrl+C。查看退出时的 `postflight` 并复查 `nvidia-smi`。驱动崩溃、断电或强杀父进程时，用户态清理无法保证执行。调度器或容器环境需要另外适配。锁随文件描述符关闭而释放，已有空锁文件保留用于互斥。
- **排障顺序**　失败时先找本轮 `*.log` 最早的异常，再查型号、版本、显存和模型摘要。已完成的轮次保留在 `rounds.jsonl`，中断的实验没有最终推荐。修复后另建新目录，避免混拼不同轮次。公开演示时只取清单、数据、摘要和 HTML，日志留在本地。

## 核对最终包

在解压后的项目根目录执行下列命令。使用 `-S` 可验证离线流程不依赖额外安装的 Python 包。

~~~bash
python3 -B -S -m mini_hyperloom.verify --checksums
python3 -B -S -m unittest discover -s tests
~~~

历史三组应列出 13 轮引擎、16 轮调度和 7 轮解码图，决定依次是 `16x512`、`default` 和 `NONE`。然后能看到五档主测、两档复验、工单对照、字段验证、离线重排和 7B 并发搜索。五档 BF16 阶段合计 143 次启动、58,944 条计时请求。之后还有[量化检查与长文档](quantization.md)、[分块加载对照](awq-loader.md)和[定速工单](arrivals.md)。七档合计 171 次独立启动、66,856 条计时请求、7,212 条预热、11,268 条单独质量检查，计时回复共 1,282,224 个输出 token。将最后一行总计和[项目首页](../README.md)及[逐实验总表](../artifacts/experiments.csv)核对。

### 完整性、归档与再分发

运行 \`make check\` 可复算主实验、预实验和独立档案并执行测试。主清单和归档清单分别见 [SHA256SUMS](../SHA256SUMS) 与 [audit/SHA256SUMS](../audit/SHA256SUMS)。归档层独立重建 14 份派生数据，见[口径与限制](../audit/README.md)。[打包工具](../tools/build_release.py)只从经过核验的清单选取文件，使用方法见[贡献指南](../CONTRIBUTING.md)。

## 哪些行为依赖版本

[vLLM 引擎参数](https://docs.vllm.ai/en/v0.20.2/configuration/engine_args/)说明，显式设置的 KV 缓存字节数优先于显存比例。早期三组固定 256 MiB，五档 BF16 固定 1 GiB，量化短请求固定 512 MiB，量化长文按最大窗口单独设置，不能把 0.12 当成整卡硬配额。权重、执行工作区和 CUDA 上下文还会占用显存。

历史引擎入口调用 [LLMEngine 的 add_request 和 step](https://docs.vllm.ai/en/v0.20.2/api/vllm/v1/engine/llm_engine/) 直接测量流式 token。vLLM 0.20.2 对原始 prompt 参数有弃用警告，UUID 适配也依赖该版本。升级前需要重验设备映射、模型注册、请求输入和引擎关闭。版本不符时执行器会主动退出。
