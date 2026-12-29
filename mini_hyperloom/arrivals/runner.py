"""Run two isolated starts or replay both from disk. No GPU needed for replay."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from ..__main__ import dump, stable
from ..guard import lease
from ..quant.long_trial import window_plan
from ..quant.models import verify_weights
from ..quant.runner import host
from ..repack import proof, runner
from ..repack.design import BASE_KEY, BIG_KEY
from ..repack.live import run_visit
from ..serving.runner import read
from ..spec import digest
from .client import measure
from .design import PINS, WINDOW, contract, name, prior
from .inputs import encode, receipt
from .judge import campaign


def prerequisites(root, key):
    study = prior(key)
    result = runner.replay(root, study)
    if key == BASE_KEY and not result["passed"]:
        raise ValueError("32B loader not accepted")
    if key == BIG_KEY and not window_plan(result, key)["window"]:
        raise ValueError("no room for the service window")
    meta = read(root / study / "manifest.json")
    stamp = datetime.fromisoformat(meta["start"])
    end = stamp + timedelta(seconds=sum(r["wall_s"] for r in result["rounds"]))
    return [r["sha256"] for r in result["rounds"]], host(meta), end


def replay(root, key):
    folder = root / name(key)
    if folder.is_symlink() or (folder / "aborted.json").exists():
        raise ValueError("failed or linked trial")
    earlier, machine, after = prerequisites(root, key)
    meta = read(folder / "manifest.json")
    spec = contract(key)
    if (
        meta["mode"] != "arrivals"
        or meta["study"] != name(key)
        or meta["prior"] != earlier
        or host(meta) != machine
        or meta["contract"] != spec
        or datetime.fromisoformat(meta["start"]) <= after
    ):
        raise ValueError("incompatible host, loader, timestamp or criteria")
    first, second = (
        json.loads(line) for line in (folder / "rounds.jsonl").read_text().splitlines()
    )

    def recorded(phase, choice):
        if phase == "fit":
            if first["selection"] is not None:
                raise ValueError("premature holdout selection")
            return first
        if second["selection"] != choice or second["fit_digest"] != digest(first):
            raise ValueError("selection changed before held-out check")
        return second

    result = campaign(key, digest(spec), recorded)
    if stable(result) != stable(read(folder / "summary.json")):
        raise ValueError("summary does not match recorded arrivals")
    return result


def run(root, key, models, gpu):
    os.umask(0o077)
    if root.is_symlink() or models.is_symlink() or root.resolve() == models.resolve():
        raise ValueError("use distinct private directories")
    root = root.absolute()
    out = root / name(key)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    earlier, machine, after = prerequisites(root, key)
    spec = contract(key)
    surface = digest(spec)
    folder = models.absolute() / key
    print("Verifying weights and arrival IDs before lease", flush=True)
    initial = verify_weights(key, folder)
    banks = encode(folder)
    if receipt(banks) != PINS:
        raise ValueError("tokenizer mismatch")
    out.mkdir(mode=0o700)
    proof.handlers()
    with lease(gpu) as card:
        meta = proof.machine(card, spec, name(key), "arrivals")
        if host(meta) != machine or datetime.fromisoformat(meta["start"]) <= after:
            raise ValueError("unexpected runtime or chronology")
        meta["prior"] = earlier
        dump(out / "manifest.json", meta)

        def live(phase, choice):
            # Validation is launched only after the search trace has been flushed.
            print("Starting", phase, "selected", choice, flush=True)
            prepared = {
                k: v for k, v in banks.items() if k == "warm" or k.startswith(phase)
            }
            row = run_visit(
                card,
                out,
                key,
                folder,
                initial,
                surface,
                phase,
                (key, prepared, choice),
                label=phase,
                impl="triton",
                context=WINDOW,
                client=measure,
                contract=lambda: contract(key),
            )
            row["selection"] = choice
            dest = out / "rounds.jsonl"
            if phase == "test":
                row["fit_digest"] = digest(read(dest))
            with dest.open("a") as fh:
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=fh)
                fh.flush()
                os.fsync(fh.fileno())
            print(
                "Finished",
                phase,
                round(row["peak_mib"] / 1024, 3),
                "GiB; post MiB",
                row["post_mib"],
                flush=True,
            )
            return row

        try:
            result = campaign(key, surface, live)
        except BaseException as exc:
            dump(out / "aborted.json", {"reason": type(exc).__name__})
            raise
    dump(out / "summary.json", result)
    return replay(root, key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=(BASE_KEY, BIG_KEY))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", type=int)
    p.add_argument("--models", type=Path)
    opt = p.parse_args()
    if opt.models is None and opt.gpu is None:
        result = replay(opt.out, opt.key)
    elif opt.models is not None and opt.gpu is not None:
        result = run(opt.out, opt.key, opt.models, opt.gpu)
    else:
        p.error("use both --models and --gpu for a real trial")
    for r in result["rounds"]:
        for tag, b in r["batches"].items():
            print(
                tag,
                "P95 ms",
                round(b["p95_ms"], 1),
                "wait P95 ms",
                round(b["wait_p95_ms"], 1),
                "timely",
                b["on_time"],
                "/",
                b["n"],
                b["passed"],
            )
    print("confirmed offered req/s", result["confirmed"])
