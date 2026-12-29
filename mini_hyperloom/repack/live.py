"""A disposable local endpoint with a synchronized, per-phase memory trace."""

import asyncio
import json
import re
import secrets
import socket
import subprocess
import sys
import time

from ..goodput.runner import private_env
from ..guard import stop_group
from ..quant.runner import measure, supervise
from ..scale.models import identity
from ..serving.launch import observer
from ..serving.runner import read
from ..spec import digest


def run_visit(
    card,
    out,
    profile,
    folder,
    initial,
    surface,
    tag,
    encoded,
    *,
    label,
    impl,
    context,
    client,
    contract,
):
    def check_source():
        if identity(folder) != initial or digest(contract()) != surface:
            raise ValueError("unexpected file or code change")

    check_source()
    token = secrets.token_urlsafe(32)
    nvml = observer(card.uuid)
    points = []

    def observe():
        used, pids = nvml()
        points.append([(time.monotonic_ns() - origin) // 1000, used])
        return used, pids

    memory = out / (label + ".startup.json")
    receipt = out / (label + ".effective.json")
    worker = out / (label + ".worker.json")
    logpath = out / (label + ".log")
    with socket.socket() as sock, logpath.open("x") as log:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
        fd = sock.fileno()
        job = {
            "model": str(folder),
            "fd": fd,
            "key": profile,
            "receipt": str(receipt),
            "context": context,
        }
        args = [
            sys.executable,
            "-B",
            "-m",
            "mini_hyperloom.repack.server",
            json.dumps(job),
        ]
        env = dict(
            private_env(card, out, token, label),
            MH_QUANT_RECEIPT=str(worker),
            MH_PACK_RECEIPT=str(memory),
            MH_PACK_KEY=profile,
            MH_PACK_IMPL=impl,
        )
        pre = card.check()
        origin = time.monotonic_ns()
        start = origin / 1e9
        env["MH_CLOCK0"] = str(origin)
        proc = subprocess.Popen(
            args,
            start_new_session=True,
            pass_fds=(fd,),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            sock.close()
            work = measure(
                f"http://{host}:{port}",
                token,
                receipt,
                start,
                tag,
                profile,
                encoded,
                False,
                context,
                client,
            )
            record = asyncio.run(supervise(proc, observe, work, profile))
            proc.terminate()
            proc.wait(timeout=15)
        finally:
            try:
                stop_group(proc)
            finally:
                post = card.released()
        with socket.socket() as check:
            check.settimeout(0.5)
            if check.connect_ex((host, port)) == 0:
                raise RuntimeError("local port still serving")
        check_source()
        if read(worker) != record["effective"]["worker"]:
            raise ValueError("worker receipt and controller disagree")
        logged = logpath.read_text(errors="replace")
        peaks = re.findall(r"MH_TORCH_PEAK_RESERVED\s+(\d+)", logged)
        if len(peaks) != 1:
            raise RuntimeError("worker peak-reservation receipt missing")
        return dict(
            record,
            visit=label,
            load=read(memory),
            device=points,
            tag=tag,
            key=profile,
            surface=surface,
            torch_peak_bytes=int(peaks[0]),
            pre_mib=pre["used_mib"],
            post_mib=post["used_mib"],
            port_released=True,
            group_released="MH_SINGLE_CARD_GROUP_RELEASED" in logged,
            shutdown_warning="destroy_process_group" in logged
            or "WARNING: process group" in logged,
            wall_s=round(time.monotonic() - start, 3),
        )
