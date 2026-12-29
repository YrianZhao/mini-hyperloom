"""Planning estimates only. Weight format does not quantize the KV cache."""

from __future__ import annotations

import json
from pathlib import Path

from .models import LIMIT_MIB, kv_bytes, weight_bytes

BF16 = json.loads(Path(__file__).with_name("bf16-reference.json").read_text())
KEYS = ("14-fp16", "14-awq", "32-bf16", "32-awq", "32-g4", "32-g8", "72-awq")
BIG_KEY = "72-awq"
RESERVE_MIB = 512


def account(key, tokens, concurrent):
    """Resident-file proxy plus unshared FP16 KV pages. Excludes allocator and workspace."""
    if (
        key not in KEYS
        or type(tokens) is not int
        or tokens <= 0
        or type(concurrent) is not int
        or concurrent <= 0
    ):
        raise ValueError("unknown profile or nonpositive scenario")
    inc = kv_bytes("32-awq" if key == "32-bf16" else key)
    weights = sum(BF16["shards"].values()) if key == "32-bf16" else weight_bytes(key)
    allocated = (tokens + 15) // 16 * 16 * concurrent * inc
    return {
        "weights": weights,
        "per_token": inc,
        "kv": allocated,
        "subtotal": weights + allocated,
    }


def estimate_large(pilots):
    """Require measured 32B headroom before attempting 72B on the same machine."""
    profiles = ("32-g8", "32-g4", "32-awq")
    overheads = {}
    for k in profiles:
        r = pilots[k]
        if r["study"] != k or [(s["tag"], s["key"]) for s in r["rounds"]] != [
            ("S1", k),
            ("S2", k),
        ]:
            raise ValueError("complete 32B pilot measurements required")
        extra = max(s["peak_mib"] for s in r["rounds"]) - weight_bytes(k) / 2**20
        if not 0 < extra < LIMIT_MIB[k]:
            raise ValueError("unusable overhead estimate")
        overheads[k] = extra
    size_mib = weight_bytes(BIG_KEY) / 2**20
    gross = size_mib + max(overheads.values()) + RESERVE_MIB
    return {
        "files_mib": size_mib,
        "overhead_mib": overheads,
        "extra_mib": RESERVE_MIB,
        "projected_mib": gross,
        "stop_mib": LIMIT_MIB[BIG_KEY],
        "eligible": gross < LIMIT_MIB[BIG_KEY],
        "inputs": {k: [r["sha256"] for r in pilots[k]["rounds"]] for k in profiles},
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tokens",
        type=int,
        default=4096,
        help="resident tokens per sequence incl. output",
    )
    p.add_argument("--concurrent", type=int, default=8)
    opt = p.parse_args()
    print(
        "GiB estimates: files + full FP16 KV, without scratch, graphs or other overhead"
    )
    for k in KEYS:
        row = account(k, opt.tokens, opt.concurrent)
        print(
            f"{k:>8} {row['weights'] / 2**30:7.2f} + {row['kv'] / 2**30:7.2f} = {row['subtotal'] / 2**30:7.2f}"
        )
