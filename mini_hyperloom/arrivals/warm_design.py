"""A new paired test for the order effect at the bottom of the 32B grid."""

import math
import re

from ..quant.design import MAX_S, validate_runtime
from ..quant.models import LIMIT_MIB, weight_bytes
from ..quant.workloads import REGEX
from ..repack.judge import phases
from ..spec import digest, file_hash
from .design import HERE, MAX_DRAIN, MAX_LAG, PINS, SLOTS, WINDOW, contract
from .inputs import COUNTS, prompts
from .judge import audit

KEY = "32-awq"
STUDY = "warmup-32"
VISITS = ("A1", "B1", "B2", "A2")
GRID = (6, 10, 13, 16)
MIN_CUT = 0.20
EXTRA_S = 4


def spec():
    base = contract(KEY)
    return {
        "schema": "mh-warmup-v1",
        "study": STUDY,
        "versions": base["versions"],
        "parent": digest(base),
        "sources": {n: file_hash(HERE / n) for n in ("warm_design.py", "warmup.py")},
        "order": list(VISITS),
        "rates": list(GRID),
        "prompts": "test1 in pair 1, test2 in pair 2",
        "warmup": {
            "n": COUNTS["warm"],
            "A": "closed loop 8",
            "B": "same rate as measured",
        },
        "entry": {
            "rate": 6,
            "relative_p95_cut": MIN_CUT,
            "max_extra_warmup_s": EXTRA_S,
            "no_new_errors": True,
            "deadline_quality": base["criteria"],
        },
        "secondary": "largest prefix of rates through 16 passing both B runs",
    }


def check_warm(batch, closed, rate):
    rows = batch["warm_rows"]
    us = batch["warm_us"]
    if (
        type(us) is not int
        or us <= 0
        or len(rows) != COUNTS["warm"]
        or us - max(r[4] for r in rows) > MAX_DRAIN
    ):
        raise ValueError("missing warmup or invalid clock")
    events = []
    for i, row in enumerate(rows):
        idx, prompt, count, s, e, answer, *extra = row
        if (
            any(type(n) is not int for n in (*row[:5], *extra))
            or idx != i
            or prompt != PINS["warm"]["lengths"][i]
            or not 0 < count <= 32
            or not 0 <= s < e <= us
            or not isinstance(answer, str)
            or not re.fullmatch(REGEX, answer)
        ):
            raise ValueError("warmup did not complete normally")
        if closed:
            if extra:
                raise ValueError("unexpected offered rate for control")
        else:
            target, awake = extra
            if (
                target != i * 1_000_000 // rate
                or not target <= awake <= s
                or awake - target > MAX_LAG
            ):
                raise ValueError("warmup arrival mismatch")
        events.extend(((s, 1), (e, -1)))
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(active, peak)
    if active or not 0 < peak <= SLOTS or (closed and peak != SLOTS):
        raise ValueError("warmup concurrency mismatch")
    return {"warm_us": us, "warm_peak": peak}


def visit(row, tag, surface):
    if (
        (row["key"], row["tag"], row["visit"], row["surface"])
        != (KEY, tag, tag, surface)
        or not 0 <= row["pre_mib"] <= 16
        or not 0 <= row["post_mib"] <= 16
        or row["port_released"] is not True
        or row["group_released"] is not True
        or row["shutdown_warning"] is not False
        or row["max_gpu_processes"] < 1
        or not 0 < row["ready_s"] < row["wall_s"] <= MAX_S + 35
        or any(
            not weight_bytes(KEY) * 0.9 < v < LIMIT_MIB[KEY] * 2**20
            for v in (row["peak_mib"] * 2**20, row["torch_peak_bytes"])
        )
        or list(row["batches"]) != [str(x) for x in GRID]
    ):
        raise ValueError("invalid resource, protocol or rate trace")
    validate_runtime(KEY, row["effective"], WINDOW)
    memory = phases(row, KEY, "triton")
    split = "test" + tag[1]
    groups = {}
    seen = elapsed = 0
    for rate in GRID:
        r = row["batches"][str(rate)]
        metrics = audit(r, split, rate, seen)
        metrics.update(check_warm(r, tag[0] == "A", rate))
        metrics["wrong"] = [
            i
            for i, _, _, _, _, a, *_ in r["samples"]
            if a != prompts()[split][i]["target"]
        ]
        groups[str(rate)] = metrics
        seen += COUNTS[split] + COUNTS["warm"]
        elapsed += r["elapsed_us"] + r["warm_us"]
    if elapsed / 1e6 > row["wall_s"] - row["ready_s"] + 0.002:
        raise ValueError("warmup and measured time exceed wall clock")
    return {
        "key": KEY,
        "tag": tag,
        "visit": tag,
        "impl": "triton",
        "batches": groups,
        "sha256": digest(row),
        "peak_mib": row["peak_mib"],
        "effective": row["effective"],
        "wall_s": row["wall_s"],
        **memory,
    }


def compare(a, b):
    x, y = a["batches"]["6"], b["batches"]["6"]
    delta = (y["warm_us"] - x["warm_us"]) / 1e6
    cut = 1 - y["p95_ms"] / x["p95_ms"]
    lost = sorted(set(y["wrong"]) - set(x["wrong"]))
    return {
        "saving": cut,
        "warm_delta_s": delta,
        "lost": lost,
        "timely_delta": y["on_time"] - x["on_time"],
        "accepted": cut >= MIN_CUT and delta <= EXTRA_S and y["passed"] and not lost,
    }


def campaign(surface, measure):
    records = [visit(measure(tag), tag, surface) for tag in VISITS]
    if any(r["effective"] != records[0]["effective"] for r in records):
        raise ValueError("model or runtime change")
    pairs = [compare(records[0], records[1]), compare(records[3], records[2])]
    last = None
    for rate in GRID:
        if not all(r["batches"][str(rate)]["passed"] for r in records[1:3]):
            break
        last = rate
    groups = [b for r in records for b in r["batches"].values()]
    return {
        "schema": "mh-warmup-v1",
        "campaign": STUDY,
        "study": KEY,
        "window": WINDOW,
        "rounds": records,
        "pairs": pairs,
        "passed": all(p["accepted"] for p in pairs),
        "mean_cut": math.fsum(p["saving"] for p in pairs) / 2,
        "mean_warm_delta_s": math.fsum(p["warm_delta_s"] for p in pairs) / 2,
        "observed_through": last,
        "peak_mib": max(r["peak_mib"] for r in records),
        "completed": sum(x["n"] for x in groups),
        "warmup": len(groups) * COUNTS["warm"],
        "output_tokens": sum(x["output_tokens"] for x in groups),
    }
