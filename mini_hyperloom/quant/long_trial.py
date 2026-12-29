"""Serial document lookup. Window size depends only on two verified AWQ pilots."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import signal
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import median

from ..__main__ import dump, stable
from ..goodput.runner import snapshot
from ..guard import lease
from ..scale.runner import pins
from ..serving.client import batch
from ..serving.runner import read
from ..spec import digest, file_hash
from .design import CACHE, MAX_S, arguments, cache_for, protocol, validate_runtime
from .long_inputs import LINES, LOCATIONS, ROWS, WINDOWS, cases, encode, receipt
from .models import LIMIT_MIB, verify_weights, weight_bytes
from .runner import host, numeric, replay, run_visit
from .workloads import REGEX

HERE = Path(__file__).resolve().parent
PINS = read(HERE / "documents.json")
KEYS = ("32-awq", "72-awq")
TAGS = ("L1", "L2")
SLACK = 768


def name(key):
    if key not in KEYS:
        raise ValueError("document trial requires AWQ 32B or 72B")
    return "context-" + key.split("-")[0]


def window_plan(pilot, key):
    name(key)
    if pilot["study"] != key or [(r["tag"], r["key"]) for r in pilot["rounds"]] != [
        ("S1", key),
        ("S2", key),
    ]:
        raise ValueError("two short AWQ runs required")
    peak = max(pilot["peak_mib"], *(r["peak_mib"] for r in pilot["rounds"]))
    candidates = {
        str(w): peak + (cache_for(key, w) - CACHE) / 2**20 + SLACK for w in WINDOWS[1:]
    }
    largest = max(
        (int(w) for w, mib in candidates.items() if mib < LIMIT_MIB[key]), default=None
    )
    return {
        "evidence": [r["sha256"] for r in pilot["rounds"]],
        "peak_mib": peak,
        "slack_mib": SLACK,
        "stop_mib": LIMIT_MIB[key],
        "projected_mib": candidates,
        "window": largest,
    }


def order(tag, window):
    if tag not in TAGS or window not in WINDOWS[1:]:
        raise ValueError("invalid document visit")
    spans = [str(w) for w in WINDOWS if w <= window]
    return spans if tag == "L1" else spans[::-1]


def contract(key, window):
    base = protocol()
    return {
        "schema": "mh-document-v1",
        "pilot_contract": digest(base),
        "versions": base["versions"],
        "max_seconds": MAX_S,
        "source": {
            f: file_hash(HERE / f)
            for f in ("long_trial.py", "long_inputs.py", "documents.json")
        },
        "model": key,
        "window": window,
        "argv": arguments(key, window),
        "cache_bytes": cache_for(key, window),
        "client_concurrency": 1,
        "orders": {t: order(t, window) for t in TAGS},
        "sampling": base["sampling"],
        "tokenized": PINS,
        "prompts": {p: {str(w): digest(cases(p, w)) for w in WINDOWS} for p in ROWS},
        "samples": ["id", "input", "output", "start_us", "end_us", "answer"],
    }


async def serial(session, tag, prepared):
    window, data = prepared
    groups = {}
    for span in order(tag, window):
        await batch(session, numeric, data["warm"][span], 1)
        before, d0, p0 = await snapshot(session)
        samples, elapsed = await batch(session, numeric, data["probe"][span], 1)
        after, d1, p1 = await snapshot(session)
        groups[span] = {
            "warm_n": len(data["warm"][span]),
            "warm_encoded": digest(data["warm"][span]),
            "encoded": digest(data["probe"][span]),
            "concurrency": 1,
            "queue_before": before,
            "queue_after": after,
            "dispatch": {k: d1[k] - d0[k] for k in d0},
            "preemptions": [p0, p1],
            "samples": samples,
            "elapsed_us": elapsed,
        }
    return groups


def summarize(work, span, seen):
    n = ROWS["probe"]
    warm = ROWS["warm"]
    expected = PINS["probe"][span]
    before, after = work["queue_before"], work["queue_after"]
    dispatch = work["dispatch"]
    if (
        work["encoded"] != expected["ids"]
        or work["warm_encoded"] != PINS["warm"][span]["ids"]
        or work["warm_n"] != warm
        or type(work["concurrency"]) is not int
        or work["concurrency"] != 1
        or before[0] != seen + warm
        or after[0] != seen + warm + n
        or not 0 <= before[1] <= after[1]
        or not math.isfinite(after[1])
        or work["preemptions"] != [0, 0]
        or set(dispatch) != {"FULL", "NONE", "PIECEWISE"}
        or any(type(v) is not int or v < 0 for v in dispatch.values())
        or dispatch["PIECEWISE"]
        or not dispatch["FULL"]
        or not dispatch["NONE"]
        or len(work["samples"]) != n
        or type(work["elapsed_us"]) is not int
    ):
        raise ValueError("invalid counters or document inputs")
    latencies = []
    by_position = dict.fromkeys(LOCATIONS, 0)
    wrong = []
    last = tokens = 0
    for i, (r, q) in enumerate(zip(work["samples"], cases("probe", int(span)))):
        if len(r) != 6 or any(type(x) is not int for x in r[:5]):
            raise ValueError("invalid document row")
        idx, nt, no, begin, end, answer = r
        if (
            idx != i
            or nt != expected["lengths"][i]
            or not 0 < no <= 32
            or nt + 32 > int(span)
            or not last <= begin < end <= work["elapsed_us"]
            or not isinstance(answer, str)
            or not re.fullmatch(REGEX, answer)
        ):
            raise ValueError("prompt, length, timing or answer mismatch")
        last = end
        tokens += no
        latencies.append((end - begin) / 1000)
        if answer == q["target"]:
            by_position[q["position"]] += 1
        else:
            wrong.append(i)
    return {
        "n": n,
        "right": n - len(wrong),
        "wrong": wrong,
        "positions": by_position,
        "output_tokens": tokens,
        "document_rows": LINES[int(span)],
        "min_input": min(expected["lengths"]),
        "max_input": max(expected["lengths"]),
        "p50_ms": median(latencies),
        "max_ms": max(latencies),
        "elapsed_us": work["elapsed_us"],
    }


def score(row, key, tag, window, surface):
    if row["key"] != key or row["tag"] != tag or row["surface"] != surface:
        raise ValueError("different document study")
    validate_runtime(key, row["effective"], window)
    if (
        not 0 <= row["pre_mib"] <= 16
        or not 0 <= row["post_mib"] <= 16
        or row["port_released"] is not True
        or row["group_released"] is not True
        or row["shutdown_warning"] is not False
        or row["monitor_samples"] < 2
        or row["max_gpu_processes"] < 1
        or not 0 < row["ready_s"] < row["wall_s"] <= MAX_S + 35
        or not weight_bytes(key) * 0.90
        < row["peak_mib"] * 2**20
        < LIMIT_MIB[key] * 2**20
        or not weight_bytes(key) * 0.90
        < row["torch_peak_bytes"]
        < LIMIT_MIB[key] * 2**20
        or list(row["batches"]) != order(tag, window)
    ):
        raise ValueError("document resource, lifecycle or order mismatch")
    groups = {}
    seen = 0
    for span, work in row["batches"].items():
        groups[span] = summarize(work, span, seen)
        seen += ROWS["warm"] + ROWS["probe"]
    if (
        sum(r["elapsed_us"] for r in groups.values()) / 1e6
        > row["wall_s"] - row["ready_s"] + 0.002
    ):
        raise ValueError("duration exceeds service lifetime")
    return {
        "tag": tag,
        "key": key,
        "effective": row["effective"],
        "batches": groups,
        "peak_mib": row["peak_mib"],
        "wall_s": row["wall_s"],
        "sha256": digest(row),
    }


def campaign(visit, key, plan, surface):
    rounds = [score(visit(t), key, t, plan["window"], surface) for t in TAGS]
    if rounds[0]["effective"] != rounds[1]["effective"]:
        raise ValueError("document runtime changed")
    groups = [b for r in rounds for b in r["batches"].values()]
    return {
        "schema": "mh-document-v1",
        "study": name(key),
        "window": plan["window"],
        "rounds": rounds,
        "peak_mib": max(r["peak_mib"] for r in rounds),
        "completed": sum(g["n"] for g in groups),
        "warmup": ROWS["warm"] * len(groups),
        "output_tokens": sum(g["output_tokens"] for g in groups),
    }


def inputs(root, key):
    pilot = replay(root, key)
    plan = window_plan(pilot, key)
    if not plan["window"]:
        raise ValueError("no additional window cleared for this GPU")
    return plan, contract(key, plan["window"]), read(root / key / "manifest.json")


def replay_long(root, key):
    plan, spec, previous = inputs(root, key)
    folder = root / name(key)
    meta = read(folder / "manifest.json")
    if (
        meta["contract"] != spec
        or meta["study"] != name(key)
        or meta["mode"] != "document"
        or meta["capacity"] != plan
        or host(meta) != host(previous)
        or datetime.fromisoformat(meta["start"])
        <= datetime.fromisoformat(previous["start"])
        or (folder / "aborted.json").exists()
    ):
        raise ValueError("invalid document manifest or different host")
    lines = (folder / "rounds.jsonl").read_text().splitlines()
    if len(lines) != 2:
        raise ValueError("expected two document visits")
    data = iter(map(json.loads, lines))
    result = campaign(lambda tag: next(data), key, plan, digest(spec))
    if stable(read(folder / "summary.json")) != stable(result):
        raise ValueError("document summary differs from replay")
    return result


def run(root, key, models, gpu):
    os.umask(0o077)
    root, models = root.absolute(), models.absolute()
    if root == models or root.is_symlink() or models.is_symlink():
        raise ValueError("use separate private directories")
    plan, spec, prior = inputs(root, key)
    window = plan["window"]
    study = root / name(key)
    folder = models / key
    if study.exists() or study.is_symlink():
        raise FileExistsError(study)
    versions = {p: version(p) for p in pins()}
    if (
        versions != pins()
        or sys.version_info[:2] != (3, 10)
        or "PROMETHEUS_MULTIPROC_DIR" in os.environ
    ):
        raise ValueError("need clean, pinned Python 3.10 environment")
    print(
        "Checking document profile",
        key,
        window,
        "tokens before acquiring GPU",
        flush=True,
    )
    initial = verify_weights(key, folder)
    prepared = encode(folder)
    if receipt(prepared) != PINS:
        raise ValueError("different document tokenization")
    study.mkdir(mode=0o700)

    def interrupt(sig, frame):
        raise KeyboardInterrupt(f"interrupted: {sig}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    surface = digest(spec)
    with lease(gpu) as card:
        meta = {
            "contract": spec,
            "study": name(key),
            "mode": "document",
            "capacity": plan,
            "versions": {k: versions[k] for k in spec["versions"]},
            "environment": versions,
            "start": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "preflight": list(card.snapshots),
            "device_tag": digest(["mini-hyperloom-size-v1", card.uuid])[:16],
        }
        if host(meta) != host(prior):
            raise ValueError("document and short-request host mismatch")
        dump(study / "manifest.json", meta)

        def live(tag):
            print("Starting", tag, key, window, flush=True)
            row = run_visit(
                card,
                study,
                key,
                folder,
                initial,
                surface,
                tag,
                (window, prepared),
                False,
                context=window,
                client=serial,
                contract=lambda: contract(key, window),
            )
            with (study / "rounds.jsonl").open("a") as f:
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
                f.flush()
                os.fsync(f.fileno())
            print(
                "Finished",
                tag,
                key,
                round(row["peak_mib"] / 1024, 3),
                "GiB",
                row["wall_s"],
                "s, post",
                row["post_mib"],
                flush=True,
            )
            return row

        try:
            result = campaign(live, key, plan, surface)
        except BaseException as exc:
            dump(study / "aborted.json", {"reason": type(exc).__name__})
            raise
    dump(study / "summary.json", result)
    return replay_long(root, key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    for action in ("plan", "run", "replay"):
        parser = cmd.add_parser(action)
        parser.add_argument("key", choices=KEYS)
        parser.add_argument("--out", type=Path, required=True)
        if action == "run":
            parser.add_argument("--models", type=Path, required=True)
            parser.add_argument("--gpu", type=int, required=True)
    opts = p.parse_args()
    if opts.action == "plan":
        print(json.dumps(window_plan(replay(opts.out, opts.key), opts.key), indent=2))
        return
    if opts.action == "run":
        r = run(opts.out, opts.key, opts.models, opts.gpu)
    else:
        r = replay_long(opts.out, opts.key)
    for row in r["rounds"]:
        for span, g in row["batches"].items():
            print(
                row["tag"],
                opts.key,
                span,
                g["min_input"],
                g["max_input"],
                g["right"],
                "/",
                g["n"],
                round(g["p50_ms"], 1),
                "ms median",
            )


if __name__ == "__main__":
    main()
