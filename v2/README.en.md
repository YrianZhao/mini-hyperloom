# Mini-Hyperloom Phase II · Serving and independent verification

[中文](README.md) · [Phase I](../README.en.md) · [Results](night/report/final/results.json) · [Task records](night/report/final/agent/episodes.csv) · [Plans](night/report/final/agent/portfolios.csv) · [Fresh collection](COLLECTION.en.md)

Run `python3.12 -BS v2/prepare.py` to rebuild 18 initial queues in temporary storage. Fresh collection requires an isolated workspace and an explicit time window. The [two-phase packager](../tools/build_release.py) includes the four public protocol documents and [extension code](extension.py).

**Restoring the experiment default passed all eight deliberately adverse starts. Each agent passed five.** The other eight cases began at the default, where only four offered a qualifying improvement. Starting conditions varied with workload type, so these groups cannot isolate the causal effect of the start.

Qwen3-8B BF16 ran on a single RTX 4090 per service. Each engine contributed two blocks of four tasks. Each high-effort agent could inspect six measured candidates with immediate feedback and submit once. Hidden inputs determined acceptance. The mean counts extra correct, on-time replies per second, with zero for unchanged or rejected submissions.

| Policy | Tried a qualifying option | Accepted | Mean gain |
|---|---:|---:|---:|
| Fixed P0Q0 | No search | 8/16 | 3.418 |
| GLM-5.3-Flash | 10/12 | 6/16 | 1.501 |
| GLM-5.3 | 12/12 | 6/16 | 2.075 |
| GLM-5.4 | 10/12 | 5/16 | 1.425 |

In a separate planning task, agents proposed schedules for six batches with three checks per case. GLM-5.4 explicitly proposed a search optimum in 20/20 cases, GLM-5.3 in 13/20 and Flash in 12/20. All three passed the same four cases on hidden data. Only these four could meet the quality, latency and gain requirements. Ten measured tables each contributed two related cases, with no switching cost. These synthetic comparisons cannot establish a general ranking.

Filter the [summary](night/report/final/agent/summary.csv) to `all / primary / adaptive / high`. vLLM 0.20.2 and SGLang 0.5.11 each supplied two blocks. Each workload must pass correctness, P95 latency and completeness checks. For a single workload the minimum gain is the largest of 0.5 replies/s, 5% of baseline and twice the calibration standard deviation. Mixed tasks average the thresholds and limit individual regressions to 5%.

For planning, the shared and separate shift profiles have 24,577 and 148,225 plans respectively. The score divides total correct on-time answers by total elapsed seconds across six batches. The uplift must reach both 0.5 replies/s and 5% of baseline. See [proposals](night/report/final/agent/portfolio_actions.csv) and [exhaustive enumeration](night/report/final/agent/portfolio_oracles.csv). The column `explicitly_optimal` requires an agent proposal. A fallback to the default can also yield `optimal_score`. All four accepted cases came from two 1.7B tables.

## What the measurements cover

- [Pilot](pilot/night/report/totals.json) covers blind review of Phase I, cache and budget experiments, CPU paths, stress, crossover and GPU trials. It includes 147 CPU launches with 1,692 formal requests over 141 runs. Of 67 GPU records, 64 started and 63 completed, with 50,862 timed requests. The complete pilot includes 42 recovered records. [4B reuse](prior_bank.py) avoids double counting. The earlier decision snapshots retain their original coverage. There were 3,654 responses in 3,656 API attempts.
- [Main window](night/report/final/resources/runs.csv) covers 470 records, 469 starts and 466 completions over 16.8652 card-hours on five RTX 4090s. The retained 465 runs account for 340,776 of 341,696 timed requests. [Usage](night/ops/api_costs.csv) includes 3,852 responses in 3,863 attempts, 142 length stops and 9,452,211 reported tokens. Credits are estimates. See [interruptions](night/report/final/audit/api_interruptions.csv) and [final device checks](night/ops/release.json).
- [Matched engines](night/report/final/engine/engine_base.csv) yielded 28 same-card 8B holdout pairs. Median changes for SGLang relative to vLLM were −4.13% correct throughput, +5.77% P95 latency and +10.18% time to first token. These are full-stack comparisons.
- The 612 agent episodes, 324 controls and 108 planning sessions reuse measured menus. [Live confirmation](night/report/final/live/trials.csv) covered four scenarios, with 45 distinct measurements across 72 probes and 20 validation starts. Rules and 5.3 passed on 8B vLLM. Rules, Flash and 5.4 passed on 8B SGLang. Neither 1.7B scenario yielded a pass. See [fixed choices on new data](night/report/final/agent/fixed_choice.csv).

## Offline replay

Use the full checkout, including Phase I `audit/data`. Run from the repository root with CPython 3.12 and its standard library. Allow several minutes and temporary disk space. Replay runs offline without credentials, GPUs or weights.

```sh
python3.12 -BS v2/replay.py --quick
python3.12 -BS v2/replay.py
(cd v2 && node tests/check_view.cjs)
```

The quick check verifies [SHA-256](SHA256SUMS) and runs tests. The full check reconstructs 128 pilot and 61 main reports from observations in temporary storage, compares bytes and runs tests. Node.js is optional for dashboard checks. Open [compare.html](night/report/final/compare.html) locally after cloning.

## Evidence and scope

Follow [jobs](night/jobs) and [packets](night/packets) through [measurement code](mh2), [runs](night/runs), [structured calls](night/api), [pilot replay](pilot_replay.py) and [main analysis](analysis_round.py). Join by block tag. Prefixes v and s identify the two engines. The p4 tables reuse earlier 4B data. [Environment](night/env) and [weight inventories](night/weights) document versions.

Device, receipt and tool IDs use aliases. Observation clocks share a shifted timeline with synthetic 1970 dates. Fixed historical deadlines remain in collection code. Checksums cover the sanitized export. It retains synthetic requests, scoring inputs, structured actions and usage. Credentials, host connection details, private operations logs, free-form model text, private environments and model weights are excluded. Collection scripts retain historical environment assumptions and cutoffs. New measurements require separate authorized infrastructure and budgets. See [notices](../NOTICE.md) and applicable third-party licenses.
