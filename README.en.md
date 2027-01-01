# Mini-Hyperloom

[![CPU replay](https://github.com/YrianZhao/mini-hyperloom/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/YrianZhao/mini-hyperloom/actions/workflows/replay.yml)
[中文](README.md) · [Quick start](#quickstart) · [Studies](#studies) · [Trace a request](#trace) · [GPU measurements](#gpu) · [MIT](LICENSE)

**Single-GPU vLLM tuning and regression testing.** Mini-Hyperloom compares inference configurations and records how each change affects speed, tail latency, memory use and individual answers. This repository includes the measurement code, raw observations and an independent replay path. You can check every formal study with the Python standard library on a CPU.

| Model family | Studies | Engine or service starts | Timed batches | Timed requests | Distinct timed inputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Instruct 0.5B–72B | 33 | 171 | 433 | 66,856 | 3,824 |

## [Phase II · Serving engines and agent tuning](https://github.com/YrianZhao/mini-hyperloom/blob/main/v2/README.en.md)

The table above covers the 33 Phase I studies. Phase II adds Qwen3 experiments on vLLM and SGLang, from the pilot through live confirmation. On 16 primary tuning tasks, the fixed experiment default passed eight and the three agents passed five to six each. All eight gains for the default came from deliberately adverse starts.

[Per-task data](https://github.com/YrianZhao/mini-hyperloom/tree/main/v2/night/report/final/agent) · [Phase II checks](https://github.com/YrianZhao/mini-hyperloom/actions/workflows/phase2.yml). Run `python3.12 -BS v2/replay.py` from a full checkout for Phase II. The remaining sections and `make check` cover Phase I.

**The source ZIP covers both phases**, including synthetic inputs, public measurements and verification tools. See the [Phase II collection guide](v2/COLLECTION.en.md). Run from the checkout root with CPython 3.12, Make, Node.js and an unused ZIP path. The final command extracts a temporary copy and checks both phases, the collection path and the dashboard offline.

```sh
python3.12 -BS v2/prepare.py
python3.12 -BS tools/build_release.py ../mini-hyperloom-release.zip
python3.12 -BS tools/check_release.py ../mini-hyperloom-release.zip
```

## Why did reordering pass on 7B and fail on 3B?

A queue contains 512 synthetic tickets referencing 128 manuals. Each prompt starts with the appropriate manual. Processing related tickets closer together gives vLLM a chance to reuse cached input tokens before eviction. Does that improve throughput without making the slowest requests wait too long?

![Reordering increased correct answers per second by 66.43% for 7B with caching enabled and just 0.31% with caching disabled. For 3B one pair failed the latency check.](docs/assets/prefix.svg)

- **7B passed.** The share of input tokens served from the prefix cache rose from 29.21% to 67.97%. The paired gains in correct answers per second were 61.37% and 71.50%, averaging **66.43%**. With the cache disabled the same reordering yielded **0.31%**.
- **3B failed.** Mean throughput improved by **25.40%**, but the first pair's P95 rose from 311.43 ms to 432.11 ms. That 38.75% increase exceeded the 10% limit. The second pair's P95 fell by 25.73%. Averaging latencies across the two would hide the regression.

Both comparisons include the time to reorder tickets and restore the original answer order. All tickets were available before timing began. Online batching would add a waiting cost that this experiment does not measure.

[Study design](docs/prefix.md) · [Queue algorithm](mini_hyperloom/prefix/design.py) · [Decision logic](mini_hyperloom/prefix/judge.py) · [Paired measurements](artifacts/rtx4090-prefix/pairs.csv) · [Independent tests](tests/test_prefix_claims.py)

<a id="quickstart"></a>
## Quick start

Use Python 3.9–3.12 on macOS or Linux. The offline commands need no pip packages, model downloads or running services. [Download the source ZIP](https://github.com/YrianZhao/mini-hyperloom/archive/refs/heads/main.zip) and enter the extracted directory, or use Git.

```bash
git clone https://github.com/YrianZhao/mini-hyperloom.git
cd mini-hyperloom
python3 -B -S -m mini_hyperloom.prefix replay --sizes 3 7 --out artifacts/rtx4090-prefix
```

Expected output

```text
verified 3 B 4096 timed ['G1:p95']
verified 7 B 4096 timed passed
```

Both lines report a successful replay. `G1:p95` is the original rejection reason for the first grouped run. Each model ran eight passes over 512 tickets. With Make installed, `make quick` runs the same comparison and nine related tests.

### Inspect the evidence

| Goal | Entry point |
| --- | --- |
| Read the study ledger on GitHub | [Study catalogue](audit/catalogue.md) or [machine-readable ledger](artifacts/experiments.csv) |
| Change a deadline or simulate a missing request | Open [index.html](index.html) locally with the directory tree intact |
| Inspect an individual response | Open [audit/index.html](audit/index.html) locally, select E32 and filter the confirmation batch for late responses |
| Read a static report | [Engine and HTTP](output/pdf/mini-hyperloom.pdf) · [Scaling](output/pdf/mini-hyperloom-scale.pdf) · [Quantization](output/pdf/mini-hyperloom-quant.pdf) |

The interactive reports, detailed protocols and PDF files are in Chinese. The CSV columns, identifiers and most source code use English. GitHub displays HTML source in the file browser. Use a local copy for the interactive reports.

```bash
python3 -B -S -m mini_hyperloom.demo
python3 -B -S -m mini_hyperloom replay artifacts/rtx4090 --inject drop
python3 -B -S -m mini_hyperloom replay artifacts/rtx4090 --inject quality
```

The last two commands inject faults into an in-memory copy of the recorded 0.5B engine run. One load completes only 63 of 64 requests. The other changes a set of answers to incorrect values. Each should print `SIMULATION ONLY`, reject the candidate and fall back to `4x512`. Neither simulation changes the recorded measurements.

### Check the complete repository

The following commands cover Phase I. Use the ZIP check above to verify both phases.

Run `make check`. It validates the release inventory, replays all formal studies, runs the project tests, reconstructs the audit tables, runs the audit tests and replays the early studies. The initial version includes 198 project tests and 27 audit tests.

<details>
<summary>Equivalent commands without Make</summary>

```bash
python3 -B -S -m mini_hyperloom.verify --checksums
python3 -B -S -m unittest discover -s tests -v
python3 -B -S audit/review.py
python3 -B -S audit/test_audit.py
python3 -B -S examples/early-studies/replay.py
```

The main verifier applies each study's protocol. The audit reader separately reconstructs observed counts and metrics from the same records and compares them to the published tables. Agreement between the two validates the calculations. Repeating the measurements on hardware is a separate step.

</details>

<a id="studies"></a>
## Study guide

Each service used one RTX 4090 reporting approximately **48 GB of memory**. Two hosts were tested independently. The main experiments used vLLM 0.20.2, PyTorch 2.11.0, CUDA 13.0 and Python 3.10. Precision, workload and KV budget differ between studies. Each comparison uses its own host's baseline.

The [catalogue](audit/catalogue.md) records ten passes, ten rejections, ten observational studies, two baselines and one feasibility result.

| Studies | Question | Recorded result and boundary |
| --- | --- | --- |
| [E01–02](audit/catalogue.md#e01) | Does a scheduling change transfer to HTTP? | A deliberately constrained 0.5B engine baseline improved 3.85× on the main workload. Against the HTTP default a candidate gained 7.83% but lost 5.32% on one mixed pair and failed quality checks. |
| [E03](audit/catalogue.md#e03) | Can faster decode still cause rejection? | The fixed workload reached 4.79× the graph-off rate. Six newly wrong answers across two paired comparisons blocked adoption. The experiment does not isolate their cause. |
| [E04–10](audit/catalogue.md#e04) | Does decode-only graph capture transfer across sizes? | 1.5B reached 2.804× and 2.805× each host's graph-off baseline with compilation disabled. 7B passed on just one host. |
| [E11–15](audit/catalogue.md#e11) | Which model serves the most tickets within 200 ms? | At concurrency 16, 14B answered every ticket correctly and missed every deadline. The ranking depends on the quality floor. |
| [E16–17](audit/catalogue.md#e16) | How much of the reordering gain depends on prefix reuse? | 7B passed both pairs. 3B failed one latency check. The cache-off comparisons are included. |
| [E18–19](audit/catalogue.md#e18) | Do execution mode and prompt edits help? | The automatic mode yielded 151.93 timely correct answers/s on 1.5B. Rewriting the field prompt reduced its correct count from 952 to 852 out of 1,024. |
| [E20–21](audit/catalogue.md#e20) | Which client concurrency should a 7B service use? | Moving from 16 to 8 cut the mean of the two held-out P95s by 50.05% and 51.23% on the two hosts. Total throughput fell about 30%. |
| [E22–26](audit/catalogue.md#e22) | What does reducing weight precision cost? | The 32B GPTQ Int4 model ran 56.66% faster than Int8 on the fixed eight-way workload and answered three fewer inventory questions correctly per pass. |
| [E27–28](audit/catalogue.md#e27) | How much context fits? | Tested service windows of 4,096 on 32B and 2,048 on 72B. The 72B 4,096 case was skipped after the budget check. |
| [E29–30](audit/catalogue.md#e29) | Can tiled AWQ conversion lower peak memory? | 32B saved 1.47 GiB on average over the service lifetime. Only the tiled full-model path ran on 72B. |
| [E31](audit/catalogue.md#e31) | What does a client-side queue hide? | At 19 scheduled arrivals/s, counting from HTTP send gave 128/128 timely correct responses. Including pre-send wait left 24/128. |
| [E32](audit/catalogue.md#e32) | Can 72B meet a 500 ms deadline? | On new tickets, 188/192 were timely and correct at two arrivals/s, versus 4/192 at four arrivals/s. Both confirmations used a single restarted process. |
| [E33](audit/catalogue.md#e33) | What if the same 16 warm-ups follow the target arrival rate? | At the first rate, timely correct responses rose from 177 to 192 out of 192 and paired P95 fell 60.85%. Warm-up and measurement together took 1.09 s longer on average. |

The [early studies](examples/early-studies/README.md) include eight simulated decisions, a two-candidate comparison and a separate attention operator benchmark. The 2.359× operator result is specific to the measured shape and timing boundary.

## How decisions are made

1. **Fix the protocol.** Record the checkpoint, input set, active configuration, memory limits, metric definitions and acceptance criteria before running candidates.
2. **Measure and select.** Run the applicable baseline and candidate workloads. In the [7B concurrency study](docs/concurrency.md), a client replaces completed requests until the batch ends. It tries 16, 8 and 4 in-flight slots, then reverses the order. Among eligible candidates it ranks the worse of two timely-correct rates.
3. **Confirm the choice.** Freeze the winner before reading the held-out results. In that study two new launches compared 16 → 8 and 8 → 16 on a separate 512-ticket set. Each pair needed at least five additional timely correct responses per second, P95 at most 200 ms and accuracy at least 98%, with at most a one-point accuracy loss.
4. **Explain the cost.** On the second host, total completions fell from 65.06 to 45.52 per second while timely correct responses rose from 0.19 to 44.98 per second. Ranking by goodput alone reverses at a 250 ms deadline. The [sensitivity table](audit/data/sensitivity.csv) keeps that follow-up separate from the original decision.

**Metric definitions.** Fixed-length throughput counts output tokens per batch second. Goodput counts requests that are both correct and on time, divided by the entire batch duration. Scheduled-load latency starts at planned arrival. Compute each request's total latency before taking its percentile. For paired gains, compute `candidate / baseline − 1` per pair and then average those gains. Ratios across different baselines or measurement boundaries should be reported separately.

### Inside the AWQ loader

A fused 32B projection contains 5,120 × 55,296 values. Expanding them all into int32 would require about 1.055 GiB for one temporary tensor. [Two Triton kernels](mini_hyperloom/repack/kernels.py) extract the required 4-bit values at the destination and build the packed weights and zero points directly. The worker replaces the conversion step only during loading. The subsequent Marlin inference path remains unchanged.

| 32B measurement | Original | Tiled |
| --- | ---: | ---: |
| Largest extra allocation for one projection | 2,296.00 MiB | 136.05 MiB |
| Highest sampled device usage while loading | 21.71 GiB | 19.46 GiB |
| Device peak over the entire service lifetime | 21.71 / 21.71 GiB | 20.17 / 20.31 GiB |

The [reference comparison](mini_hyperloom/repack/oracle.py) checked both tensors bit-for-bit across [576 fused projections](artifacts/rtx4090-quant/layout_checks.csv) in the 32B and 72B models. With the tiled loader, the device peak shifted to the serving phase. The mean paired reduction in 32B device peak was 6.78%. Fixed eight-way throughput changed by −0.064%. No 72B full-model baseline was measured with the original loader.

<a id="trace"></a>
## Trace a 72B response

[E32](audit/catalogue.md#e32) requires P95 at most 500 ms, accuracy at least 97% and timely accuracy at least 95% in **each** batch. At two arrivals/s the two batches recorded 92/96 and 96/96 timely correct responses. A single additional late response in the first batch would fail its threshold even though the pooled percentage would still exceed 95%.

Read the original [JSONL trace](artifacts/rtx4090-quant/arrivals-72/rounds.jsonl) and match targets by question ID. This snippet recomputes one gate.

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

Request zero waited 0.506 ms before sending, then took 1,262.917 ms to complete. The sum determines whether the answer counted. Trace any batch via [studies](audit/data/studies.csv) → [runs](audit/data/runs.csv) → [batches](audit/data/batches.csv) → [requests](audit/data/requests.csv). The run gives the raw path, one-based line number and line digest. `pos` locates a sample in the recorded array and `idx` identifies the original question. These can differ after reordering. [Field definitions](audit/fields.md) include a raw-line verification example.

<a id="gpu"></a>
## Take new measurements

Start with a CPU capacity estimate. These commands do not acquire a GPU.

```bash
python3 -B -S -m mini_hyperloom.quant plan
python3 -B -S -m mini_hyperloom.quant.capacity --tokens 4096 --concurrent 8
```

At eight unshared sequences of 4,096 tokens, the 72B AWQ checkpoint files total about 38.74 GiB and the FP16 KV cache adds 10 GiB. The 48.74 GiB subtotal excludes temporary buffers and runtime overhead.

For a live 0.5B smoke test, use an authorized, idle NVIDIA GPU on a compatible Linux x86-64 host with Python 3.10 and a CUDA 13 capable driver. Read the [reproduction guide](docs/reproduce.md) first. The runner assumes bare metal. Keep any existing scheduler or container isolation in place.

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements-gpu.txt -c constraints-linux-py310.txt
.venv/bin/python -m mini_hyperloom.fetch models/qwen05
nvidia-smi
```

Set `GPU_ID` to the verified physical index of the available device. Start with a fresh output directory for every run.

```bash
.venv/bin/python -B -m mini_hyperloom.serving smoke \
  --model models/qwen05 --gpu "${GPU_ID:?Set GPU_ID to an authorized idle device}" \
  --out runs/http-smoke
```

After the smoke test, run the HTTP search and generate its report.

```bash
.venv/bin/python -B -m mini_hyperloom.serving tune \
  --model models/qwen05 --gpu "${GPU_ID:?Set GPU_ID to an authorized idle device}" \
  --out runs/http
.venv/bin/python -B -m mini_hyperloom.serving replay runs/http --html
```

Keep new runs separate from `artifacts/`. The manifest records conditions, the JSONL file contains observations, the summary holds decisions and the HTML file displays results.

## Reuse and limitations

- **Evidence.** In addition to the timed workload, the archive counts 11,268 quality probes, 7,212 warm-ups and 14 auxiliary checks. Only 256 warm-ups have per-request rows. Sixteen starts retain [18,059 device-memory samples](audit/data/memory.csv). Fixed-length requests retain timing and lengths without complete generated text.
- **Scope.** Synthetic inputs are reused across configurations. Short local runs cannot establish sustained production capacity, statistical significance or general model quality. The tool makes recommendations and never deploys automatically.
- **Contributing.** Start with the [design notes](docs/design.md), [source verifier](mini_hyperloom/verify.py), [independent reconciliation](audit/reconcile.py), [tests](tests/) and [contribution guide](CONTRIBUTING.md). Preserve the original measurement contracts and include a passing control and a failure case when proposing a new rule.
- **Attribution.** Mini-Hyperloom is independent. It reuses [selected MIT-licensed rules](mini_hyperloom/gate/LICENSE) from a [pinned AMD Hyperloom revision](https://github.com/AMD-AGI/Hyperloom/tree/352dd7e57ea32420b6ebed0c9499bc743628acca). Qwen provides the models. vLLM provides the serving engine, scheduling, prefix caching, CUDA Graph support and Marlin. The project adds NVIDIA execution and supervision, selection policies, task checks, tiled conversion and offline replay. The initiator defined the questions and resource constraints.
- **License.** The contributors' own work is available under [MIT](LICENSE). See [NOTICE](NOTICE.md) for third-party terms and model-specific licenses. Weights, credentials and private logs are excluded.
