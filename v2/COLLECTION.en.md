# Collect a new Phase II run

[中文](COLLECTION.md) · [Offline replay](README.en.md) · [Controller](collect.py) · [Integration checks](../tools/check_collection.py)

## Prepare without a GPU or account

Use CPython 3.12 on macOS or Linux from the repository root. The first command generates a temporary plan. The second runs recorded fixtures with worker launches and network access disabled. The last two keep a private, launch-disabled workspace for inspection.

```sh
python3.12 -BS v2/prepare.py
python3.12 -BS tools/check_collection.py
python3.12 -BS v2/prepare.py --output ../mh2-dry
(cd ../mh2-dry && python3.12 -BS collect.py check && python3.12 -BS collect.py matrix)
```

The generator starts with synthetic token packets, source code, weight manifests and the four public protocols. It creates the jobs before comparing them to the archive. It copies no old results, agent responses or candidate scores into the new workspace. The entry point [extension.py](extension.py) also builds the base queues first.

| Plan | Labels | Initial jobs |
| --- | --- | ---: |
| [8B baseline](night/plans/30-本轮登记.md) | v8a, s8a, v8b, s8b with suffix all | 128 |
| [Crossovers, C inputs and 1.7B](night/plans/33-同卡对照与规模.md) | v8ax, s8ax, v8bx, s8bx, v8c, s8c, v17a, s17a with suffix all | 256 |
| [Live](night/plans/32-模型决策与交叉复验.md) and [additional cases](night/plans/35-难度与稳健性.md) | v8live, s8live, v17live, s17live with suffix begin | 16 |
| [Earlier 4B data used by the main comparisons](pilot/night/packets) | p4aall, p4ball | 64 |

The 18 queues contain 464 distinct initial jobs. The offline checks compare 78 plans, four live designs and 16 follow-up queues to the public evidence. Subqueues are partitions of the same jobs. Later proposals, failures and retries determine the actual total. The earlier CPU studies have a separate [replay path](pilot_replay.py).

## Set a real operating window

Set MH2_UNTIL to an authorized, timezone-aware ISO 8601 cleanup deadline. The parent directory must exist. Choose a new destination outside the repository. The API cutoff is 15 minutes before the deadline. GPU work stops five minutes before it. Per-launch time checks still apply.

```sh
python3.12 -BS v2/prepare.py --output ../mh2-run --until "${MH2_UNTIL:?set the authorized cleanup deadline}"
cd ../mh2-run
python3.12 -BS collect.py check
python3.12 -BS collect.py matrix
```

Keep the controller private. For separate workers, distribute the freshly generated workspace before collection, preserving the relative packets link. Only send new job JSON files to workers. Return the corresponding run subdirectories to the controller. Synchronize clocks. Keep credentials, worker logs, private results, environments and weights out of version control.

## Worker setup

Use an authorized single-device Linux host with at least 46,000 MiB GPU memory, nvidia-smi, GNU timeout, Python development headers and a compatible CUDA toolkit. The supervisor checks an idle device three times ten seconds apart under a lock, then again before startup. It requires zero utilization, no processes and at most 16 MiB occupied. A mask alone on a multi-device system will fail the identity check.

Use isolated environments under the working directory. The supervisor uses the same environment as the engine and checks for pynvml before launching. The recorded main workers used Python 3.10.12, aiohttp 3.14.5, tokenizers 0.22.2 and nvidia-ml-py. Install the appropriate wheel and kernel dependencies for the platform. See the [package snapshots](night/env) and [weight manifests](night/weights).

| Queue prefix | Environment | Engine | torch | transformers | Model |
| --- | --- | --- | --- | --- | --- |
| v | envv | vLLM 0.20.2 | 2.11.0 | 4.57.6 | 8 or 17 |
| s | envs | SGLang 0.5.11 | 2.11.0 | 5.6.0 | 8 or 17 |
| p | envp | vLLM 0.10.2 | 2.8.0 | 4.56.2 | 4 |

Place authorized files under `models/<manifest name>`. An optional explicit download uses `python3 -B -m mh2.fetch night/weights/8.json`. Check terms, storage and source availability first. Use the included token packets or independently verify them with [the generator](mh2/workload.py) in a scratch directory. Point CUDA_HOME at the toolkit with bin/nvcc. Example for v8a on a prepared worker:

```sh
export CUDA_VISIBLE_DEVICES=''
envv/bin/python -B -m mh2.environment env v
envv/bin/python -B -m mh2.environment verify 8
envv/bin/python -B -m mh2.compat v
bash launch.sh v8aall
```

Substitute the environment, prefix and model as needed. For p, run `envp/bin/python -B -m mh2.legacy` instead of compat. Compatibility edits are private copies. To stop, create STOP in the worker root and verify cleanup.json. Preserve failed attempts. Use fresh run labels for supported retries.

## Controller, decisions and validation

Use `--source` with the returned worker runs directory, or omit it on a single host. Ingest checks each job and receipt, startup observations, cleanup and individual answers. Seal keeps search and holdout data separate.

```sh
python3.12 -BS collect.py ingest v8aall
python3.12 -BS collect.py seal v8a
python3.12 -BS collect.py matrix
```

Finish primary blocks before crossovers and C inputs. Pair v8ax with the original s8a card, s8ax with v8a and likewise for B. Use each engine's A card for C, the B cards for 8B live trials and a fifth shared card for 1.7B. Recalibrate each block. Use p4a or p4b when sealing the 4B runs.

**Requests contact an external model service and can incur costs.** Verify access, service terms and budget. Enter a credential at the hidden terminal prompt on the controller. Supply a per-command call bound, including retries. Check matrix before resuming. Create `night/ops/STOP_API` to pause further sends.

```sh
python3.12 -BS collect.py request v8a main --max-calls 84
python3.12 -BS collect.py request v8a plan --max-calls 18
python3.12 -BS collect.py report v8a
```

The matrix covers 612 model selection episodes, 108 planning sessions and 48 live model steps. Choose registered labels and conditions individually. Use main, extra, effort, delayed and batch for selection, plan and plan-effort for planning. The m2, m3 and cap views are created when sealing primary blocks. Reports under night/report score frozen decisions against unseen inputs.

For a live trial, launch and ingest v8livebegin. Alternate controller requests (tag v8live, conditions live1 through live4, three successful responses per round) with worker launches and ingestion of v8liver1, v8liver2, v8liver3 and finally v8livehold. Skip a measurement round if there are no new choices. Keep this sequence on the same device. Run `python3.12 -BS collect.py verify-live v8live` and inspect night/live/v8live/comparison.csv and validated.json. Repeat with the other three live labels. New measurements depend on hardware, software and model responses. Offline fixture checks cannot establish fresh performance.
