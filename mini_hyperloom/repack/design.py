"""Memory-specific follow-up, independent of the original 500 ms throughput gate."""

from __future__ import annotations

from pathlib import Path

from ..quant.design import CONTEXT, arguments, protocol
from ..quant.long_trial import contract as long_protocol
from ..quant.models import LIMIT_MIB, weight_bytes
from ..spec import digest, file_hash
from . import proof
from .layout import shapes

PAIR = "repack-32"
BIG = "repack-72"
LONG = "context-72"
STUDIES = (PAIR, BIG, LONG)
BASE_KEY = "32-awq"
BIG_KEY = "72-awq"
SAVING = 1024
SLACK = 512
HERE = Path(__file__).resolve().parent


def args_for(key, context):
    values = arguments(key, context)
    values[values.index("--worker-cls") + 1] = (
        "mini_hyperloom.repack.worker.PackingWorker"
    )
    return values


def visits(study):
    """Name, workload order and the only changed operation during weight loading."""
    return {
        PAIR: [
            ("A1", "S1", "vllm"),
            ("B1", "S1", "triton"),
            ("B2", "S2", "triton"),
            ("A2", "S2", "vllm"),
        ],
        BIG: [("S1", "S1", "triton"), ("S2", "S2", "triton")],
        LONG: [("L1", "L1", "triton"), ("L2", "L2", "triton")],
    }[study]


def model(study):
    if study not in STUDIES:
        raise ValueError("unknown startup experiment")
    return BASE_KEY if study == PAIR else BIG_KEY


def contract(study, window=CONTEXT):
    key = model(study)
    check = proof.spec(key)
    return {
        "schema": "mh-pack-v1",
        "study": study,
        "key": key,
        "window": window,
        "sources": {
            f: file_hash(HERE / f)
            for f in (
                "design.py",
                "judge.py",
                "live.py",
                "runner.py",
                "worker.py",
                "server.py",
            )
        },
        "proof": digest(check),
        "versions": check["versions"],
        "measurement": digest(
            long_protocol(key, window) if study == LONG else protocol()
        ),
        "argv": args_for(key, window),
        "schedule": [list(item) for item in visits(study)],
        "gate": {
            "min_pair_saving_mib": SAVING,
            "no_new_route_misses": True,
            "slack_mib": SLACK,
            "shape_reserve_mib": shape_reserve(),
            "stop_mib": LIMIT_MIB[key],
        },
    }


def shape_reserve():
    def largest(key):
        return max((k + k // 128) * n // 2 for k, n in shapes(key).values())

    # Allow two extra copies of the difference in the largest packed outputs,
    # with a floor of 256 MiB, in addition to the existing safety allowance.
    return max(256, 2 * (largest(BIG_KEY) - largest(BASE_KEY)) / 2**20)


def project(study):
    if study["campaign"] != PAIR or [r["visit"] for r in study["rounds"]] != [
        "A1",
        "B1",
        "B2",
        "A2",
    ]:
        raise ValueError("a paired 32B study is required")
    ref = weight_bytes(BASE_KEY) / 2**20
    file_mib = weight_bytes(BIG_KEY) / 2**20
    candidates = [r for r in study["rounds"] if r["impl"] == "triton"]
    if len(candidates) != 2:
        raise ValueError("expected two optimized loads")
    extra = max(r["peak_mib"] for r in candidates) - ref
    if not 0 < extra < LIMIT_MIB[BASE_KEY]:
        raise ValueError("invalid measured overhead")
    projected = file_mib + extra + shape_reserve() + SLACK
    return {
        "files_mib": file_mib,
        "overhead_mib": extra,
        "shape_mib": shape_reserve(),
        "slack_mib": SLACK,
        "stop_mib": LIMIT_MIB[BIG_KEY],
        "projected_mib": projected,
        "eligible": bool(study["passed"] and projected < LIMIT_MIB[BIG_KEY]),
        "evidence": [r["sha256"] for r in study["rounds"]],
    }
