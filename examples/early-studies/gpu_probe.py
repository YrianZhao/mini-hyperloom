"""Original CUDA operator benchmark. Use replay.py for an offline review."""

import json

import torch
import torch.nn.functional as F

BATCH, HEADS, KLEN, DIM = 4, 8, 1024, 64
ROUNDS, WARMUP = 100, 20


def eager(q, k, v):
    weights = (q @ k.transpose(-1, -2)) * (DIM**-0.5)
    return weights.softmax(-1) @ v


def run_once(fn, qkv, expected):
    result = fn(*qkv)
    error = (result.float() - expected).abs().max().item()
    passed = torch.allclose(result.float(), expected, rtol=0.01, atol=0.001)
    for _ in range(WARMUP):
        fn(*qkv)
    torch.cuda.synchronize()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(ROUNDS):
        fn(*qkv)
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end)
    return {
        "ms_total": ms,
        "queries_per_s": BATCH * ROUNDS * 1000 / ms,
        "score": float(passed),
        "max_abs_error": error,
    }


@torch.inference_mode()
def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("请只暴露一张确认空闲的 GPU")
    torch.manual_seed(20261225)
    torch.backends.cuda.matmul.allow_tf32 = False

    def sample(length):
        return torch.randn(
            (BATCH, HEADS, length, DIM), device="cuda", dtype=torch.float16
        )

    qkv = (sample(1), sample(KLEN), sample(KLEN))
    expected = eager(*(x.float() for x in qkv))
    base, candidate = [], []
    for arm in "ABABA":
        row = run_once(
            eager if arm == "A" else F.scaled_dot_product_attention, qkv, expected
        )
        (base if arm == "A" else candidate).append(row)
    tps = [row["queries_per_s"] for row in base]
    reads = [[row["queries_per_s"], row["score"], 0] for row in candidate]
    print(
        json.dumps(
            {
                "source": "gpu_microbench",
                "device": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "order": "ABABA",
                "warmup": WARMUP,
                "rounds": ROUNDS,
                "shape": [BATCH, HEADS, 1, KLEN, DIM],
                "unit": "single-query rows/s",
                "seed": 20261225,
                "dtype": "float16",
                "root_tps": tps,
                "root_scores": [row["score"] for row in base],
                "raw": {"A": base, "B": candidate},
                "trials": [
                    {
                        "id": "sdpa",
                        "parent": "root",
                        "first": reads[0],
                        "again": reads[1],
                    }
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
