"""Change only how the 16 warmup requests arrive. All timed arrivals stay fixed."""

import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from ..__main__ import dump, stable
from ..goodput.runner import snapshot
from ..guard import lease
from ..quant.models import verify_weights
from ..quant.runner import host, numeric
from ..repack import proof
from ..repack.live import run_visit
from ..serving.client import batch
from ..serving.runner import read
from ..spec import digest
from .client import at_rate
from .design import PINS, SLOTS, WINDOW, name
from .inputs import encode, receipt
from .runner import replay as offered
from .warm_design import GRID, KEY, STUDY, campaign, spec


async def exercise(session, tag, pools):
    warm = pools["warm"]
    split = "test" + tag[1]
    data = pools[split]
    result = {}
    for rate in GRID:
        if tag[0] == "A":
            rows, us = await batch(session, numeric, warm, SLOTS)
        else:
            rows, us = await at_rate(session, warm, rate)
        queue0, d0, p0 = await snapshot(session)
        timed, duration = await at_rate(session, data, rate)
        queue1, d1, p1 = await snapshot(session)
        result[str(rate)] = {
            "bank": split,
            "rate": rate,
            "warm_n": len(warm),
            "warm_rows": rows,
            "warm_us": us,
            "warm_encoded": digest(warm),
            "encoded": digest(data),
            "queue_before": queue0,
            "queue_after": queue1,
            "preemptions": [p0, p1],
            "dispatch": {k: d1[k] - d0[k] for k in d0},
            "samples": timed,
            "elapsed_us": duration,
        }
    return result


def earlier(root):
    study = offered(root, KEY)
    meta = read(root / name(KEY) / "manifest.json")
    earliest = datetime.fromisoformat(meta["start"]) + timedelta(
        seconds=sum(r["wall_s"] for r in study["rounds"])
    )
    return [r["sha256"] for r in study["rounds"]], host(meta), earliest


def replay(root):
    dest = root / STUDY
    prior, device, earliest = earlier(root)
    rules = spec()
    meta = read(dest / "manifest.json")
    if (
        dest.is_symlink()
        or (dest / "aborted.json").exists()
        or meta["mode"] != "warmup"
        or meta["study"] != STUDY
        or meta["contract"] != rules
        or meta["prior"] != prior
        or host(meta) != device
        or datetime.fromisoformat(meta["start"]) <= earliest
    ):
        raise ValueError("warmup metadata or status mismatch")
    traces = (dest / "rounds.jsonl").read_text().splitlines()
    if len(traces) != 4:
        raise ValueError("incomplete ABBA experiment")
    rows = iter(traces)
    study = campaign(digest(rules), lambda tag: json.loads(next(rows)))
    if stable(study) != stable(read(dest / "summary.json")):
        raise ValueError("warmup summary disagreement")
    return study


def run(root, models, gpu):
    os.umask(0o077)
    if root.is_symlink() or models.is_symlink() or root.resolve() == models.resolve():
        raise ValueError("use separate private directories")
    root = root.absolute()
    dest = root / STUDY
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    prior, device, earliest = earlier(root)
    rules = spec()
    surface = digest(rules)
    folder = models.absolute() / KEY
    print("Verifying 32B files before lease", flush=True)
    initial = verify_weights(KEY, folder)
    banks = encode(folder)
    if receipt(banks) != PINS:
        raise ValueError("tokenizer mismatch")
    dest.mkdir(mode=0o700)
    proof.handlers()
    with lease(gpu) as card:
        meta = proof.machine(card, rules, STUDY, "warmup")
        if host(meta) != device or datetime.fromisoformat(meta["start"]) <= earliest:
            raise ValueError("wrong host or inconsistent chronology")
        meta["prior"] = prior
        dump(dest / "manifest.json", meta)

        def live(tag):
            print("Starting", tag, "burst" if tag[0] == "A" else "paced", flush=True)
            row = run_visit(
                card,
                dest,
                KEY,
                folder,
                initial,
                surface,
                tag,
                banks,
                label=tag,
                impl="triton",
                context=WINDOW,
                client=exercise,
                contract=spec,
            )
            with (dest / "rounds.jsonl").open("a") as fh:
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=fh)
                fh.flush()
                os.fsync(fh.fileno())
            print(
                "Finished",
                tag,
                round(row["peak_mib"] / 1024, 3),
                "GiB, post MiB",
                row["post_mib"],
                flush=True,
            )
            return row

        try:
            result = campaign(surface, live)
        except BaseException as exc:
            dump(dest / "aborted.json", {"reason": type(exc).__name__})
            raise
    dump(dest / "summary.json", result)
    return replay(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--gpu", type=int)
    opt = p.parse_args()
    if opt.gpu is None and opt.models is None:
        report = replay(opt.out)
    elif opt.gpu is not None and opt.models is not None:
        report = run(opt.out, opt.models, opt.gpu)
    else:
        p.error("use both --gpu and --models for a real trial")
    for r in report["rounds"]:
        print(r["visit"], "rate, warm seconds, P95 ms, timely /96")
        for rate, g in r["batches"].items():
            print(
                " ",
                rate,
                round(g["warm_us"] / 1e6, 3),
                round(g["p95_ms"], 1),
                g["on_time"],
            )
    print(
        "accepted",
        report["passed"],
        "paired P95 cut",
        f"{report['mean_cut']:.2%}",
        "extra warm seconds",
        round(report["mean_warm_delta_s"], 3),
    )
