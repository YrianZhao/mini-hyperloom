"""Join replayed studies on the same GPU. Keep preflight receipts outside timed totals."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from ..serving.runner import read
from ..spec import digest
from .capacity import BIG_KEY
from .design import BASELINE, SCREEN, protocol, validate_runtime
from .models import LIMIT_MIB, weight_bytes
from .runner import headroom, host, replay, screening
from .storage import validate

ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "rtx4090-quant"
PREFLIGHT = ("0.5-awq", "0.5-g8")
PILOTS = ("14-fp16", "14-awq", BASELINE, "32-g4", "32-awq")
LABELS = {
    "14-fp16": "14B FP16",
    "14-awq": "14B AWQ 4",
    "32-g8": "32B GPTQ 8",
    "32-g4": "32B GPTQ 4",
    "32-awq": "32B AWQ 4",
    "72-awq": "72B AWQ 4",
    "32-bf16": "32B BF16",
    "0.5-awq": "0.5B AWQ 4",
    "0.5-g8": "0.5B GPTQ 8",
}


def lines(directory):
    return [
        json.loads(s) for s in (directory / "rounds.jsonl").read_text().splitlines()
    ]


def check_smoke(folder, key):
    if key not in PREFLIGHT or (folder / "aborted.json").exists():
        raise ValueError("unexpected smoke profile or failed preflight")
    meta = read(folder / "manifest.json")
    host(meta)
    (row,) = lines(folder)
    if (
        meta["mode"] != "smoke"
        or meta["selection"] is not None
        or meta["capacity"] is not None
        or meta["study"] != key
        or meta["contract"] != protocol()
        or row["surface"] != digest(meta["contract"])
        or (row["tag"], row["key"]) != ("S1", key)
        or row["batches"] != {"batch": 2, "route": 2}
        or row["group_released"] is not True
        or row["port_released"] is not True
        or row["shutdown_warning"] is not False
        or not 0 <= row["pre_mib"] <= 16
        or not 0 <= row["post_mib"] <= 16
        or not 0 < row["ready_s"] < row["wall_s"] <= 575
        or not weight_bytes(key) * 0.90
        < row["peak_mib"] * 2**20
        < LIMIT_MIB[key] * 2**20
        or not 0 < row["torch_peak_bytes"] < LIMIT_MIB[key] * 2**20
        or row["monitor_samples"] < 2
        or row["max_gpu_processes"] < 1
    ):
        raise ValueError("invalid quantization smoke receipt")
    validate_runtime(key, row["effective"])
    return row


def storage(root, keys):
    return {k: validate(k, read(root / "storage" / f"{k}.json")) for k in keys}


def studies(root=ROOT):
    """All required pilots, conditional comparisons and weights. Reject mixed hardware."""
    choice, machine = screening(root)
    forecast, _ = headroom(root)
    keys = list(PILOTS)
    if forecast["eligible"]:
        keys.append(BIG_KEY)
    if choice["winner"]:
        keys.append("confirm")
    data = {k: replay(root, k) for k in keys}
    smokes = {k: check_smoke(root / "preflight" / k, k) for k in PREFLIGHT}
    raw = {k: lines(root / k) for k in keys}
    counters = storage(root, [*PREFLIGHT, *(k for k in keys if k != "confirm")])
    paths = {k: root / "preflight" / k for k in smokes}
    for k, _ in entries(root):
        paths[k] = root / k
    for k in ("proof-32", "proof-72"):
        if (root / k).exists():
            paths[k] = root / k
    # A manifest is written after the idle checks and before the first server launch.
    # Its timestamp plus summed service times is only a lower bound on the end time.
    windows = {}
    for k, directory in paths.items():
        meta = read(directory / "manifest.json")
        if host(meta) != machine:
            raise ValueError("mixed GPU, driver or Python environment")
        start = datetime.fromisoformat(meta["start"])
        if k.startswith("proof-"):
            rows = [read(directory / "proof.json")]
        elif k in smokes:
            rows = [smokes[k]]
        else:
            rows = raw[k] if k in raw else lines(directory)
        duration = sum(r["wall_s"] for r in rows)
        windows[k] = (start, start + timedelta(seconds=duration))
        if any(
            "torch_peak_bytes" in r
            and r["torch_peak_bytes"] > (r["peak_mib"] + 128) * 2**20
            for r in rows
        ):
            raise ValueError("unexplained allocator peak above sampled device usage")
    by_time = sorted(windows.values())
    if any(w[1] > n[0] for w, n in zip(by_time, by_time[1:])):
        raise ValueError("overlapping measurements on a single GPU")
    last_precheck = max(windows[k][1] for k in smokes)
    if min(windows[k][0] for k in windows if k not in smokes) < last_precheck:
        raise ValueError("measurement precedes preflight")
    for k in ("confirm", BIG_KEY, "repack-72"):
        if (
            k in windows
            and min(windows[k][0] - windows[s][1] for s in SCREEN) < timedelta()
        ):
            raise ValueError("selection or headroom check precedes evidence")
    if "confirm" in data:
        for r in data["confirm"]["rounds"]:
            if r["effective"] != data[r["key"]]["rounds"][0]["effective"]:
                raise ValueError("confirmation runtime differs from pilot")
    return data, raw, counters, choice, forecast


def entries(root=ROOT):
    """Allowlist of studies shared by the site, experiment ledger and archive."""
    for key in (
        *PILOTS,
        "confirm",
        BIG_KEY,
        "context-32",
        "context-72",
        "repack-32",
        "repack-72",
        "arrivals-32",
        "arrivals-72",
        "warmup-32",
    ):
        if key in PILOTS or (root / key).exists():
            size = (
                "32"
                if key == "confirm"
                else key.split("-")[
                    -1
                    if key.startswith(("context-", "repack-", "arrivals-", "warmup-"))
                    else 0
                ]
            )
            yield key, size
