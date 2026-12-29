# Sources, contributions and reuse

Mini-Hyperloom is an independent project. It is not affiliated with or endorsed by AMD, NVIDIA, Qwen or vLLM. The initiator specified the deployment constraints, research questions and scope of the experiments.

The [repository MIT license](LICENSE) covers the contributors’ own code, documentation, synthetic inputs, benchmark measurements and reports to the extent they hold the relevant rights. Keep attribution and the license with copies. Model-generated strings are retained for item-level verification. This repository does not grant rights in third-party materials, models, trademarks or dependencies. Check the applicable terms before using or redistributing those materials.

## AMD Hyperloom attribution

[AMD-AGI/Hyperloom, 352dd7e57ea32420b6ebed0c9499bc743628acca](https://github.com/AMD-AGI/Hyperloom/tree/352dd7e57ea32420b6ebed0c9499bc743628acca) · [MIT text and copyright](mini_hyperloom/gate/LICENSE).

The code in `mini_hyperloom/gate/` comes from that revision. The modules
`contracts/judgement.py` and `rulegate/{inferencex,accuracy,decision}.py` under
`hyperloom/program/hyperloom` retain their decision logic with relative imports.
`math_utils.py` contains the needed parts of `common/gain_math.py`,
`GRADED_OUTPUT` from `common/perf_metric.py` and `to_float` from
`hyperloom/libs/hyperloom_common/coerce.py`. No AMD runtime or kernel code is required.

The NVIDIA process guard, workload, vLLM worker, proposal policy, additional
acceptance criteria, evidence format and replay tool live outside this subset.
The [early studies](examples/early-studies/README.md) retain the separate SDPA microbenchmark and synthetic decision cases. These runs are excluded from the vLLM totals.
Model weights and third-party dependencies are not included.

## Experiment and software boundary

The HTTP client, two-factor search and confirmation protocol, process supervision,
dispatch observations, quality probes and offline reports are additions in this
project. The model, KV cache, scheduling engine, structured-output decoder and CUDA
Graph implementation are provided by Qwen and vLLM. The project uses those features
through vLLM 0.20.2. It contains no separately ported GPU kernel, distributed
model runner, proof of production deployment or autonomous code-editing agent.

The released request sets are synthetic. Model outputs in the traces are retained
for item-level verification. The first checkpoint and its integrity checks are documented in [fetch.py](mini_hyperloom/fetch.py). Redistribution of weights is outside this package.

## Multi-size experiments

The model list, versions and content digests are in
[models.json](mini_hyperloom/scale/models.json). The [Qwen2.5 release announcement](https://qwenlm.github.io/blog/qwen2.5/) and individual model cards describe the variants. The
[3B Instruct model](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) carries the
[Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/LICENSE).
Check the terms for each model before obtaining or reusing it. Use of the upstream
gate under MIT does not grant model rights.

The additional device checks, matched comparisons, ticket generator, timing and
quality metrics, budget filters and replay reports are project code. The ticket
records contain generated identifiers and text. They contain no user traffic.

## Quantized checkpoints and capacity measurements

The [checkpoint list](mini_hyperloom/quant/models.json) records the pinned Qwen
repositories and file digests. The [original 32B file sizes](mini_hyperloom/quant/bf16-reference.json)
are used only for memory arithmetic. Sources include the
[32B AWQ](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-AWQ),
[32B GPTQ Int4](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4),
[32B GPTQ Int8](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8),
[14B AWQ](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-AWQ) and
[72B AWQ](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct-AWQ) model cards.
Review the [72B Qwen license](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct-AWQ/blob/main/LICENSE)
before using those weights. No checkpoints, tokenizer files or GPU binaries are
part of this distribution.

[Quantization support in vLLM 0.20.2](https://docs.vllm.ai/en/v0.20.2/features/quantization/)
and its Marlin implementations are upstream work. The project uses published
quantized checkpoints. The source files here implement layout inspection, guarded
execution, runtime checks, synthetic tasks, a selection policy and independent
re-evaluation. All ticket and order numbers were generated for this benchmark.
The selection policy for this extension is local to Mini-Hyperloom. It does not
come from the AMD rule set.

### AWQ startup experiment

The reference converter and the Marlin inference path belong to
[vLLM v0.20.2](https://github.com/vllm-project/vllm/blob/v0.20.2/vllm/model_executor/layers/quantization/awq_marlin.py#L71-L152).
The [Triton kernels](mini_hyperloom/repack/kernels.py) in this project implement
the 4-bit storage permutation directly. The [worker](mini_hyperloom/repack/worker.py)
uses the installed vLLM package only in its own process. It checks the integration
point before loading and restores it afterward. The [comparison](mini_hyperloom/repack/oracle.py)
uses the installed reference converter to check every packed weight and zero point.
The source archive includes the new implementation and measurements. It does not redistribute vLLM, Triton or compiled kernels.
