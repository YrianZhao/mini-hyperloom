"""Precommitted comparison. No score from the confirmation bank is used for screening."""

from __future__ import annotations

import json
from pathlib import Path

from ..graphs.design import GRAPH, args_for
from ..scale.runner import pins
from ..spec import digest, file_hash
from .models import LIMIT_MIB, PROFILES, kv_bytes
from .workloads import LIMITS, REGEX, N, bank

BASE = Path(__file__).resolve().parents[1]
TOKENS = json.loads((BASE / "quant" / "inputs.json").read_text())
CACHE = 512 * 2**20
CONTEXT = 192
BLOCK = 16
SIZES = [1, 2, 4, 8]
MAX_S = 540
SLO_US = 500_000
BASELINE = "32-g8"
OPTIONS = ("32-awq", "32-g4")
SCREEN = (*OPTIONS, BASELINE)
QUALITY = 0.97
MAX_DROP = 0.01
MIN_GAIN = 0.05
WEIGHT_BUDGET = 24 * 1024
SAFETY = 43 * 1024
VERSIONS = ("vllm", "torch", "transformers", "aiohttp", "tokenizers", "nvidia-ml-py")


def quantizer(key):
    method = PROFILES[key]["method"]
    return method + "_marlin" if method else None


def cache_for(key, context=CONTEXT):
    if context == CONTEXT:
        return CACHE
    if (
        key not in ("32-awq", "72-awq")
        or type(context) is not int
        or context not in (1024, 2048, 4096)
    ):
        raise ValueError("unsupported single-document profile")
    # Long prompts are strictly serial. Leave at least 64 MiB beyond one full window.
    return max(CACHE, context * kv_bytes(key) + 64 * 2**20)


def arguments(key, context=CONTEXT):
    argv = args_for(GRAPH)
    conf = {"mode": 0, "cudagraph_mode": GRAPH, "cudagraph_capture_sizes": SIZES}
    for flag, val in {
        "--dtype": "float16",
        "--kv-cache-memory-bytes": str(cache_for(key, context)),
        "--max-model-len": str(context),
        "--compilation-config": json.dumps(conf, separators=(",", ":")),
    }.items():
        argv[argv.index(flag) + 1] = val
    argv.extend(
        [
            "--worker-cls",
            "mini_hyperloom.quant.worker.AuditedWorker",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "1024",
            "--block-size",
            str(BLOCK),
        ]
    )
    if quantizer(key):
        argv.extend(["--quantization", quantizer(key)])
    return argv


def split(tag):
    if tag not in ("S1", "S2", "A1", "B1", "B2", "A2"):
        raise ValueError("unknown visit")
    return "pilot" if tag.startswith("S") else "hold"


def loads(tag):
    groups = tuple(N[split(tag)])
    return groups if tag.endswith("1") else groups[::-1]


def budget(key):
    per = kv_bytes(key)
    blocks = CACHE // (per * BLOCK)
    # The largest possible request including its output and rounded-up tail.
    required = max(
        ((max(pin["lengths"]) + 32 + BLOCK - 1) // BLOCK) * LIMITS[load]
        for row in TOKENS.values()
        for load, pin in row.items()
    )
    if blocks < required or LIMIT_MIB[key] > SAFETY:
        raise ValueError("profile cannot fit the selected budget")
    return {
        "kv_bytes_per_token": per,
        "max_blocks": blocks,
        "required_blocks": required,
        "stop_mib": LIMIT_MIB[key],
    }


def protocol():
    versions = pins()
    files = [
        "__init__.py",
        "__main__.py",
        "spec.py",
        "guard.py",
        "worker.py",
        "search.py",
    ]
    for group, names in {
        "serving": "client protocol launch runner server judge",
        "graphs": "server design quality",
        "scale": "runner models lifecycle design guard judge",
        "goodput": "runner design server judge",
        "quant": "models design workloads worker server judge runner __main__ capacity",
    }.items():
        files.extend(f"{group}/{name}.py" for name in ["__init__", *names.split()])
    files.extend(
        [
            "scale/models.json",
            "quant/models.json",
            "quant/inputs.json",
            "quant/bf16-reference.json",
        ]
    )
    return {
        "schema": "mh-quant-v1",
        "source": {k: file_hash(BASE / k) for k in sorted(files)},
        "environment_lock": file_hash(BASE.parent / "constraints-linux-py310.txt"),
        "versions": {k: versions[k] for k in VERSIONS},
        "profiles": {
            k: {"model": PROFILES[k], "argv": arguments(k), "budget": budget(k)}
            for k in PROFILES
        },
        "inputs": {
            s: {
                k: {"text_or_ids": digest(bank(s, k)), "encoded": TOKENS[s][k]["ids"]}
                for k in N[s]
            }
            for s in N
        },
        "counts": N,
        "limits": LIMITS,
        "max_seconds": MAX_S,
        "sampling": {
            "temperature": 0,
            "max_tokens": 32,
            "route_stock_regex": REGEX,
            "serial_batch_stream_ignore_eos": True,
            "request_timeout_s": 40,
        },
        "pilot": ["S1", "S2"],
        "confirm": ["A1", "B1", "B2", "A2"],
        "orders": {
            tag: list(loads(tag)) for tag in ("S1", "S2", "A1", "B1", "B2", "A2")
        },
        "gate": {
            "options": list(OPTIONS),
            "reference": BASELINE,
            "stop_mib": WEIGHT_BUDGET,
            "deadline_us": SLO_US,
            "min_accuracy": QUALITY,
            "max_drop": MAX_DROP,
            "min_gain": MIN_GAIN,
            "objective": "maximize the lower of two timely correct route rates at C8, then lower worst P95, memory and key. Recheck against GPTQ 8 on disjoint IDs. Stock is diagnostic.",
        },
        "columns": {
            "fixed": ["id", "input", "output", "sent", "first", "last", "end"],
            "natural": ["id", "input", "output", "sent", "end", "answer"],
        },
    }


def validate_runtime(key, cfg, context=CONTEXT):
    model = PROFILES[key]
    expected = {
        "dtype": "torch.float16",
        "kv_bytes": cache_for(key, context),
        "block_size": BLOCK,
        "compilation": 0,
        "mode": GRAPH,
        "tp": 1,
        "prefix": False,
        "eager": False,
        "chunked": True,
        "max_model_len": context,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 1024,
        "torch": "2.11.0+cu130",
        "cuda": "13.0",
        "layers": model["layers"],
        "kv_heads": model["kv_heads"],
        "hidden_size": model["hidden_size"],
        "sizes": SIZES,
        "cpu_offload_gb": 0.0,
        "prefetch_group": 0,
        "quantization": quantizer(key),
    }
    if any(type(cfg.get(k)) is not type(v) or cfg[k] != v for k, v in expected.items()):
        bad = [
            k
            for k, v in expected.items()
            if type(cfg.get(k)) is not type(v) or cfg[k] != v
        ]
        raise ValueError(f"vLLM settings changed: {bad}")
    audit = cfg["worker"]
    lower = budget(key)["required_blocks"] if context == CONTEXT else context // BLOCK
    upper = cache_for(key, context) // (kv_bytes(key) * BLOCK)
    if not (
        type(audit["blocks"]) is int
        and lower <= audit["blocks"] <= upper
        and audit["block_size"] == BLOCK
        and audit["kv_dtype"] == "torch.float16"
        and audit["cache_layers"] == model["layers"]
        and audit["devices"] == ["cuda:0"]
    ):
        raise ValueError("KV budget or parameter placement changed")
    # Require every decoder projection to have the expected layout and backend.
    count = model["layers"]
    if audit["projections"] != dict.fromkeys(
        ("down_proj", "gate_up_proj", "o_proj", "qkv_proj"), count
    ):
        raise ValueError("not all projections present")
    family = {
        "awq": "AWQMarlinLinearMethod",
        "gptq": "GPTQMarlinLinearMethod",
        None: "UnquantizedLinearMethod",
    }
    method = model["method"]
    if (
        audit["method"] != family[method]
        or audit["act"] != "torch.float16"
        or audit["bits"] != model["bits"]
        or audit["group"] != model["group_size"]
        or audit["zeros"] != (method == "awq")
    ):
        raise ValueError("linear layers do not match the requested format")
    if audit["kernel"] != ("MarlinLinearKernel" if method else None):
        raise ValueError("unexpected linear kernel")
