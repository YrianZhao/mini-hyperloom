"""Read back vLLM's real projection implementations and KV allocation inside the worker."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from ..scale.lifecycle import SingleCardWorker


class AuditedWorker(SingleCardWorker):
    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        (group,) = kv_cache_config.kv_cache_groups
        counts = Counter()
        layouts = set()
        net = self.get_model()
        for path, layer in net.named_modules():
            name = path.rsplit(".", 1)[-1]
            if name not in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"):
                continue
            counts[name] += 1
            method = layer.quant_method
            kernel = getattr(method, "kernel", None)
            if kernel is None:
                layouts.add(
                    (
                        type(method).__name__,
                        None,
                        str(layer.weight.dtype),
                        layer.weight.element_size() * 8,
                        None,
                        False,
                    )
                )
            else:
                config = kernel.config
                layouts.add(
                    (
                        type(method).__name__,
                        type(kernel).__name__,
                        str(config.act_type),
                        int(config.weight_type.size_bits),
                        config.group_size,
                        bool(config.zero_points),
                    )
                )
        if len(layouts) != 1:
            raise RuntimeError("missing or mixed linear methods in decoder")
        method, kernel, act, bits, width, zeros = layouts.pop()
        record = {
            "method": method,
            "kernel": kernel,
            "act": act,
            "bits": bits,
            "group": width,
            "zeros": zeros,
            "projections": dict(counts),
            "devices": sorted({str(p.device) for p in net.parameters()}),
            "blocks": kv_cache_config.num_blocks,
            "block_size": group.kv_cache_spec.block_size,
            "kv_dtype": str(group.kv_cache_spec.dtype),
            "cache_layers": len(group.layer_names),
        }
        with Path(os.environ["MH_QUANT_RECEIPT"]).open("x") as f:
            json.dump(record, f, sort_keys=True)

    def shutdown(self):
        if not getattr(self, "_mh_released", False):
            import torch

            print(
                "MH_TORCH_PEAK_RESERVED", torch.cuda.max_memory_reserved(), flush=True
            )
        super().shutdown()
