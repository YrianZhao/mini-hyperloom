"""Frozen experimental contract. Only the two scheduler knobs vary."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
ROOT = "4x512"
CONFIGS = ("2x512", ROOT, "8x512", "16x512", "16x2048")
ENGINE = {
    "dtype": "bfloat16",
    "max_model_len": 512,
    "enforce_eager": True,
    "gpu_memory_utilization": 0.12,
    "kv_cache_memory_bytes": 256 * 1024**2,
    "enable_prefix_caching": False,
    "enable_chunked_prefill": True,
    "tensor_parallel_size": 1,
    "seed": 17,
    "trust_remote_code": False,
    "load_format": "safetensors",
    "generation_config": "vllm",
    "disable_log_stats": True,
}
VLLM_VERSION = "0.20.2"


@dataclass(frozen=True)
class Load:
    concurrency: int
    input_len: int
    output_len: int
    requests: int
    seed: int


LOADS = {"tune": Load(16, 128, 32, 64, 43), "holdout": Load(8, 256, 32, 64, 716)}
WARMUP = 16


def knobs(config):
    if config not in CONFIGS:
        raise ValueError("unknown scheduler configuration")
    seqs, tokens = map(int, config.split("x"))
    return {"max_num_seqs": seqs, "max_num_batched_tokens": tokens}


def prompts(name, warmup=False):
    work = LOADS[name]
    rng = random.Random(work.seed + int(warmup))
    return [
        [rng.randrange(1000, 16000) for _ in range(work.input_len)]
        for _ in range(WARMUP if warmup else work.requests)
    ]


def digest(obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def prompt_hash(name):
    return digest(prompts(name))


def answers():
    return [str(300 + (i * 137) % 601) for i in range(20)]


def question(ticket):
    return (
        "Return only the ticket number from this text, without punctuation. "
        f"Text: Ticket {ticket} is open."
    )


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_files(folder):
    # Require a dedicated, single-shard directory and never load custom model code.
    if sorted(p.name for p in folder.glob("*.safetensors")) != ["model.safetensors"]:
        raise ValueError("expected one model.safetensors")
    files = [
        "model.safetensors",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
    ]
    hashes = {name: file_hash(folder / name) for name in files}
    if hashes["model.safetensors"] != WEIGHTS_SHA256:
        raise ValueError("wrong weights for " + MODEL)
    return hashes


def contract(hashes):
    return {
        "model": MODEL,
        "files": hashes,
        "engine": ENGINE,
        "vllm": VLLM_VERSION,
        "loads": {k: asdict(v) for k, v in LOADS.items()},
        "inputs": {k: prompt_hash(k) for k in LOADS},
        "warmup": WARMUP,
        "quality": [question(a) for a in answers()],
        "greedy": True,
        "ignore_eos": True,
        "worker_sha256": file_hash(Path(__file__).with_name("worker.py")),
    }
