"""One fresh, single-process vLLM engine per measurement. Started only by guard.py."""

from __future__ import annotations

import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from .spec import (
    ENGINE,
    LOADS,
    VLLM_VERSION,
    answers,
    contract,
    digest,
    knobs,
    model_files,
    prompts,
    question,
)


def bind_nvml():
    """vLLM 0.20.2 int(mask) fails on GPU UUIDs. Keep the mask, translate NVML queries only."""
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if (
        not gpu.startswith("GPU-")
        or "," in gpu
        or os.getppid() != int(os.environ["MINI_PARENT"])
    ):
        raise RuntimeError("use the guarded single-card launcher")
    if version("vllm") != VLLM_VERSION:
        raise RuntimeError("this NVML adapter requires vLLM " + VLLM_VERSION)
    import pynvml as nv

    nv.nvmlInit()
    try:
        index = nv.nvmlDeviceGetIndex(nv.nvmlDeviceGetHandleByUUID(gpu))
    finally:
        nv.nvmlShutdown()

    from vllm.platforms.interface import Platform

    def physical(cls, device_id):
        if device_id != 0 or os.environ["CUDA_VISIBLE_DEVICES"] != gpu:
            raise ValueError("GPU assignment changed")
        return index

    Platform.device_id_to_physical_device_id = classmethod(physical)


def stream(engine, inputs, concurrency, params):
    """Closed loop. Measure from admission to first/last decoded token, including queueing."""
    sent = 0
    pending, first, rows = {}, {}, []
    start = perf_counter()
    while sent < len(inputs) or pending:
        while sent < len(inputs) and len(pending) < concurrency:
            key = str(sent)
            pending[key] = perf_counter()
            engine.add_request(key, {"prompt_token_ids": inputs[sent]}, params)
            sent += 1
        if not engine.has_unfinished_requests():
            raise RuntimeError("engine lost outstanding requests")
        batch = engine.step()
        now = perf_counter()
        for out in batch:
            key = out.request_id
            count = len(out.outputs[0].token_ids)
            if count:
                first.setdefault(key, now)
            if out.finished:
                submitted = pending.pop(key)
                rows.append(
                    [
                        int(key),
                        count,
                        round((first.pop(key, now) - submitted) * 1000, 6),
                        round((now - submitted) * 1000, 6),
                    ]
                )
    elapsed = perf_counter() - start
    return {"prompt_hash": digest(inputs), "elapsed_s": elapsed, "samples": rows}


def main(job):
    bind_nvml()
    import torch
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.platforms import current_platform

    # Lazy inspection spawns a new interpreter without the NVML adapter.
    # Register vLLM's own class eagerly in this single-process worker.
    ModelRegistry.register_model("Qwen2ForCausalLM", Qwen2ForCausalLM)

    if (
        torch.cuda.device_count() != 1
        or current_platform.get_device_uuid(0) != os.environ["CUDA_VISIBLE_DEVICES"]
    ):
        raise RuntimeError("CUDA / NVML device mismatch")
    model = Path(job["model"])
    surface = digest(contract(model_files(model)))
    if job["surface"] != surface:
        raise ValueError("model, code or input drift")
    llm = LLM(model=str(model), **ENGINE, **knobs(job["config"]))
    engine = llm.llm_engine
    try:
        workloads = {}
        for name in job["loads"]:
            work = LOADS[name]
            params = SamplingParams(
                temperature=0,
                max_tokens=work.output_len,
                ignore_eos=True,
                detokenize=False,
            )
            stream(engine, prompts(name, warmup=True), work.concurrency, params)
            workloads[name] = stream(engine, prompts(name), work.concurrency, params)

        tok = llm.get_tokenizer()
        checks = [
            tok.apply_chat_template(
                [{"role": "user", "content": question(a)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for a in answers()
        ]
        outputs = llm.generate(
            checks, SamplingParams(temperature=0, max_tokens=12), use_tqdm=False
        )
        result = {
            "tag": job["tag"],
            "config": job["config"],
            "surface": surface,
            "workloads": workloads,
            "answers": [x.outputs[0].text for x in outputs],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "torch_peak_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
        }
    finally:
        engine.engine_core.shutdown()
    Path(job["result"]).write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
