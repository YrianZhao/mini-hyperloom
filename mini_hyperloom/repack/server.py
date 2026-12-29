"""One local engine on the inherited, authenticated socket. No public listener."""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

from ..goodput.server import ExecutionLogger
from ..quant.design import validate_runtime
from ..serving.server import effective_config, prepare
from .design import args_for


async def serve(job, sock):
    from vllm.entrypoints.openai import api_server as api

    host, port = sock.getsockname()
    if host != "127.0.0.1" or not port or not os.environ.get("VLLM_API_KEY"):
        raise RuntimeError("private socket and auth required")
    api.cli_env_setup()
    parser = api.make_arg_parser(api.FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            job["model"],
            "--host",
            host,
            "--port",
            str(port),
            *args_for(job["key"], job["context"]),
        ]
    )
    api.validate_parsed_serve_args(args)
    api.validate_api_server_args(args)
    async with api.build_async_engine_client(args) as engine:
        cfg = engine.vllm_config
        cc = cfg.compilation_config
        model = cfg.model_config
        effective = dict(
            effective_config(cfg),
            layers=int(model.hf_config.num_hidden_layers),
            hidden_size=int(model.hf_config.hidden_size),
            kv_heads=int(model.hf_config.num_key_value_heads),
            mode=str(cc.cudagraph_mode),
            compilation=int(cc.mode),
            sizes=cc.cudagraph_capture_sizes or [],
            quantization=model.quantization,
            block_size=int(cfg.cache_config.block_size),
            cpu_offload_gb=float(cfg.offload_config.uva.cpu_offload_gb),
            prefetch_group=cfg.offload_config.prefetch.offload_group_size,
            worker=json.loads(Path(os.environ["MH_QUANT_RECEIPT"]).read_text()),
        )
        Path(job["receipt"]).write_text(json.dumps(effective))
        validate_runtime(job["key"], effective, job["context"])
        engine.logger_manager.stat_loggers.append(ExecutionLogger())
        shutdown = await api.build_and_serve(
            engine, f"http://{host}:{port}", sock, args
        )
    await shutdown


if __name__ in ("__main__", "__mp_main__"):
    prepare()
    if __name__ == "__main__":
        import uvloop

        job = json.loads(sys.argv[1])
        with socket.socket(fileno=job["fd"]) as sock:
            uvloop.run(serve(job, sock))
