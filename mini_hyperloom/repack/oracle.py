"""GPU child. Compare every int32 result to the pinned vLLM converter, one module at a time."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from ..worker import bind_nvml
from .layout import checked_module, shapes

COLUMNS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "out": ("self_attn.o_proj",),
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
}
TINY = ((128, 8), (256, 136), (384, 264), (640, 1024))


def compare(w, z, reference, fast):
    import torch

    k, c = w.shape

    def call(fn):
        holder = SimpleNamespace(qweight=w, qzeros=z)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        fn(holder, "qweight", "qzeros", 4)
        torch.cuda.synchronize()
        return holder, torch.cuda.max_memory_allocated() - baseline

    left, ref_delta = call(reference)
    right, fast_delta = call(fast)
    for name, shape in (("qweight", (k // 8, c * 8)), ("qzeros", (c, k // 128))):
        x, y = getattr(left, name), getattr(right, name)
        if (
            x.dtype != torch.int32
            or y.dtype != torch.int32
            or x.shape != shape
            or y.shape != shape
            or not y.is_contiguous()
            or not torch.equal(x, y)
        ):
            raise ValueError(f"mismatch in {name} at {k} x {c * 8}")
    return [k, c * 8, ref_delta, fast_delta, True, True]


def load_matrix(folder, lookup, layer, kind, suffix):
    import torch
    from safetensors import safe_open

    tensors = []
    for sub in COLUMNS[kind]:
        name = f"model.layers.{layer}.{sub}.{suffix}"
        with safe_open(str(folder / lookup[name]), framework="pt", device="cpu") as f:
            tensors.append(f.get_tensor(name))
    return torch.cat(tensors, dim=1).to("cuda:0")


def main(key, folder, out):
    bind_nvml()
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    if (
        torch.cuda.device_count() != 1
        or current_platform.get_device_uuid(0) != os.environ["CUDA_VISIBLE_DEVICES"]
        or torch.cuda.get_device_capability() != (8, 9)
    ):
        raise RuntimeError("wrong device or invisible GPU")
    # PackedvLLMParameter reads TP rank and size even when TP=1.
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    torch.cuda.set_device(0)
    with set_current_vllm_config(VllmConfig()):
        try:
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method=(out.parent / "local_store").as_uri(),
                backend="nccl",
            )
            initialize_model_parallel(1, 1)
            if torch.distributed.get_world_size() != 1:
                raise ValueError("refusing multi-rank validation")
            tests, rows = check_model(key, folder)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
    if torch.distributed.is_initialized():
        raise RuntimeError("proof process group still active")
    with out.open("x") as f:
        json.dump({"tiny": tests, "rows": rows, "group_released": True}, f)


def check_model(key, folder):
    import torch

    from ..quant.models import PROFILES
    from .kernels import convert

    reference = checked_module()._convert_awq_to_standard_format
    gen = torch.Generator(device="cuda").manual_seed(721128)

    def rand(k, c):
        return torch.randint(
            -(2**31), 2**31, (k, c), device="cuda:0", dtype=torch.int32, generator=gen
        )

    tests = []
    lookup = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    rows = []
    with torch.inference_mode():
        for k, n in TINY:
            tests.append(
                compare(rand(k, n // 8), rand(k // 128, n // 8), reference, convert)
            )
        print("Synthetic signed and tail-tile checks passed", flush=True)
        for index in range(PROFILES[key]["layers"]):
            for kind, (k, n) in shapes(key).items():
                w = load_matrix(folder, lookup, index, kind, "qweight")
                z = load_matrix(folder, lookup, index, kind, "qzeros")
                if w.shape != (k, n // 8) or z.shape != (k // 128, n // 8):
                    raise ValueError("unverified input shape")
                result = compare(w, z, reference, convert)
                rows.append([index, kind, *result])
                del w, z
                torch.cuda.empty_cache()
            if index % 16 == 15:
                print("Verified layers", index + 1, flush=True)
    return tests, rows


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
