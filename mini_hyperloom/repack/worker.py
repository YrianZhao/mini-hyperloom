"""Scoped replacement of one pinned Python converter inside the disposable GPU worker."""

import json
import os
from collections import Counter
from pathlib import Path
from time import monotonic_ns

import torch

from ..quant.worker import AuditedWorker
from .layout import checked_module, receipt_shapes


class PackingWorker(AuditedWorker):
    def load_model(self, *, load_dummy_weights=False):
        from .kernels import convert

        key = os.environ["MH_PACK_KEY"]
        branch = os.environ["MH_PACK_IMPL"]
        origin = int(os.environ["MH_CLOCK0"])
        if load_dummy_weights or branch not in ("vllm", "triton"):
            raise RuntimeError("actual AWQ weights and named loader required")
        module = checked_module()
        original = module._convert_awq_to_standard_format
        fn = convert if branch == "triton" else original
        expected = receipt_shapes(key)
        calls = Counter()

        def watched(layer, w_q_name, w_zp_name, size_bits):
            k, c = layer.qweight.shape
            name = f"{k}x{c * 8}"
            if (
                name not in expected
                or size_bits != 4
                or layer.qzeros.shape != (k // 128, c)
            ):
                raise ValueError("unverified AWQ projection shape")
            fn(layer, w_q_name, w_zp_name, size_bits)
            calls[name] += 1

        if torch.distributed.get_world_size() != 1:
            raise RuntimeError("only single-GPU startup supported")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = monotonic_ns()
        module._convert_awq_to_standard_format = watched
        try:
            super().load_model(load_dummy_weights=load_dummy_weights)
            torch.cuda.synchronize()
        finally:
            module._convert_awq_to_standard_format = original
        end = monotonic_ns()
        if calls != expected:
            raise ValueError("worker did not convert the entire model")
        receipt = {
            "start_us": (begin - origin) // 1000,
            "end_us": (end - origin) // 1000,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "end_allocated": torch.cuda.memory_allocated(),
            "end_reserved": torch.cuda.memory_reserved(),
            "impl": branch,
            "calls": dict(calls),
            "restored": module._convert_awq_to_standard_format is original,
        }
        with Path(os.environ["MH_PACK_RECEIPT"]).open("x") as f:
            json.dump(receipt, f)
