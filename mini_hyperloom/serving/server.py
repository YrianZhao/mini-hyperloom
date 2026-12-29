"""Child only. Run vLLM's OpenAI app on an inherited loopback socket."""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

from ..worker import bind_nvml
from .protocol import server_args


def prepare():
    # This also runs at spawn in the single EngineCore process. Never translate
    # CUDA_VISIBLE_DEVICES into a numeric mask, even for a moment.
    bind_nvml()
    import torch
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.platforms import current_platform

    ModelRegistry.register_model("Qwen2ForCausalLM", Qwen2ForCausalLM)
    if (
        torch.cuda.device_count() != 1
        or current_platform.get_device_uuid(0) != os.environ["CUDA_VISIBLE_DEVICES"]
    ):
        raise RuntimeError("CUDA/NVML identity mismatch")
    os.environ["MINI_PARENT"] = str(os.getpid())


def effective_config(cfg):
    import torch

    sc, cache, model = cfg.scheduler_config, cfg.cache_config, cfg.model_config
    return {
        "max_num_seqs": sc.max_num_seqs,
        "max_num_batched_tokens": sc.max_num_batched_tokens,
        "max_model_len": model.max_model_len,
        "dtype": str(model.dtype),
        "eager": model.enforce_eager,
        "tp": cfg.parallel_config.tensor_parallel_size,
        "kv_bytes": cache.kv_cache_memory_bytes,
        "prefix": cache.enable_prefix_caching,
        "chunked": sc.enable_chunked_prefill,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


async def serve(job, sock):
    from vllm.entrypoints.openai import api_server as api

    host, port = sock.getsockname()
    if host != "127.0.0.1" or not port or not os.environ.get("VLLM_API_KEY"):
        raise RuntimeError("private loopback socket required")
    api.cli_env_setup()
    parser = api.make_arg_parser(api.FlexibleArgumentParser())
    argv = [
        "--model",
        job["model"],
        "--host",
        host,
        "--port",
        str(port),
        *server_args(job["config"]),
    ]
    args = parser.parse_args(argv)
    api.validate_parsed_serve_args(args)
    api.validate_api_server_args(args)
    async with api.build_async_engine_client(args) as engine:
        # Read the runtime configuration itself. Defaults are never inferred from docs.
        Path(job["receipt"]).write_text(
            json.dumps(effective_config(engine.vllm_config))
        )
        shutdown = await api.build_and_serve(
            engine, f"http://{host}:{port}", sock, args
        )
    await shutdown


if __name__ in ("__main__", "__mp_main__"):
    prepare()
    if __name__ == "__main__":
        import uvloop

        job = json.loads(sys.argv[1])
        with socket.socket(fileno=job["fd"]) as listener:
            uvloop.run(serve(job, listener))
