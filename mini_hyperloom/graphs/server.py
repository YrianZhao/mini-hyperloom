"""The API process counts the GPU scheduler's reported dispatch modes, not CLI flags."""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

from ..serving.server import effective_config, prepare
from .design import args_for, check_config


class DispatchLogger:
    """vLLM 0.20.2 stat-logger interface, one counter increment per observed step."""

    def __init__(self):
        from prometheus_client import Counter

        self.counters = {
            key: Counter(
                "mh_" + key.lower() + "_steps", "Observed scheduler dispatches"
            )
            for key in ("NONE", "FULL")
        }

    def record(self, scheduler_stats, iteration_stats, **kwargs):
        if scheduler_stats is not None and scheduler_stats.cudagraph_stats is not None:
            self.counters[scheduler_stats.cudagraph_stats.runtime_mode].inc()

    def log(self):
        pass

    def log_engine_initialized(self):
        pass

    def record_sleep_state(self, *args, **kwargs):
        pass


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
            *args_for(job["arm"]),
        ]
    )
    api.validate_parsed_serve_args(args)
    api.validate_api_server_args(args)
    async with api.build_async_engine_client(args) as engine:
        cfg = engine.vllm_config
        cc = cfg.compilation_config
        effective = dict(
            effective_config(cfg),
            mode=str(cc.cudagraph_mode),
            compilation=int(cc.mode),
            sizes=cc.cudagraph_capture_sizes or [],
        )
        check_config(effective, job["arm"])
        engine.logger_manager.stat_loggers.append(DispatchLogger())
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
