"""The API process counts the GPU scheduler's reported dispatch modes, not CLI flags."""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

from ..graphs.server import DispatchLogger
from ..serving.server import effective_config, prepare
from .design import arguments, validate


class ExecutionLogger(DispatchLogger):
    """Count automatic piecewise dispatches alongside full and eager execution."""

    def __init__(self):
        from prometheus_client import Counter

        super().__init__()
        self.counters["PIECEWISE"] = Counter(
            "mh_piecewise_steps", "Observed piecewise scheduler dispatches"
        )


async def serve(job, sock):
    from vllm.entrypoints.openai import api_server as api

    host, port = sock.getsockname()
    if host != "127.0.0.1" or not port or not os.environ.get("VLLM_API_KEY"):
        raise RuntimeError("private socket and authentication required")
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
            *arguments(job["arm"]),
        ]
    )
    api.validate_parsed_serve_args(args)
    api.validate_api_server_args(args)
    async with api.build_async_engine_client(args) as engine:
        cfg = engine.vllm_config
        cc = cfg.compilation_config
        effective = dict(
            effective_config(cfg),
            layers=int(cfg.model_config.hf_config.num_hidden_layers),
            hidden_size=int(cfg.model_config.hf_config.hidden_size),
            kv_heads=int(cfg.model_config.hf_config.num_key_value_heads),
            mode=str(cc.cudagraph_mode),
            compilation=int(cc.mode),
            sizes=cc.cudagraph_capture_sizes or [],
        )
        validate(job["arm"], effective)
        engine.logger_manager.stat_loggers.append(ExecutionLogger())
        Path(job["receipt"]).write_text(json.dumps(effective))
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
