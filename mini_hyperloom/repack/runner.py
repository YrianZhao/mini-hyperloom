"""Run and replay the memory follow-up. A direct 72B run cannot use this as its pilot."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from ..__main__ import dump, stable
from ..guard import lease
from ..quant.design import CONTEXT
from ..quant.long_inputs import encode, receipt
from ..quant.long_trial import PINS, serial, window_plan
from ..quant.models import verify_weights
from ..quant.runner import headroom, host, prepare_inputs
from ..quant.runner import replay as short_replay
from ..serving.runner import read
from ..spec import digest
from . import proof
from .design import BIG, LONG, PAIR, STUDIES, contract, model, project
from .judge import campaign
from .live import run_visit


def earlier(root, study):
    key = model(study)
    equality, machine = proof.verify(root, key)
    checks = {"bitwise": equality}
    manifests = [proof.location(root, key)]
    window = CONTEXT
    if study == PAIR:
        pilot = short_replay(root, key)
        checks["pilot"] = [r["sha256"] for r in pilot["rounds"]]
        manifests.append(root / key)
    elif study == BIG:
        standard, device = headroom(root)
        if device != machine or standard["eligible"]:
            raise ValueError(
                "follow-up requires the blocked standard profile on this GPU"
            )
        checks["standard"] = standard
        checks["optimized"] = project(replay(root, PAIR))
        manifests.extend([root / PAIR, root / "32-g4", root / "32-g8"])
        if not checks["optimized"]["eligible"]:
            raise ValueError("the new loader has insufficient measured headroom")
    else:
        plan = window_plan(replay(root, BIG), key)
        if not plan["window"]:
            raise ValueError("longer 72B context not cleared")
        checks["long"] = plan
        window = plan["window"]
        manifests.append(root / BIG)
    records = [read(p / "manifest.json") for p in manifests]
    if any(host(m) != machine for m in records):
        raise ValueError("different physical GPU or environment")
    return (
        checks,
        window,
        machine,
        max(datetime.fromisoformat(m["start"]) for m in records),
    )


def replay(root, study):
    checks, window, machine, after = earlier(root, study)
    folder = root / study
    spec = contract(study, window)
    meta = read(folder / "manifest.json")
    if (
        meta["study"] != study
        or meta["mode"] != "repack"
        or meta["contract"] != spec
        or meta["prior"] != checks
        or host(meta) != machine
        or datetime.fromisoformat(meta["start"]) <= after
        or (folder / "aborted.json").exists()
    ):
        raise ValueError("unexpected or incomplete loading experiment")
    lines = iter((folder / "rounds.jsonl").read_text().splitlines())

    def recorded(*args):
        line = next(lines, None)
        if not line:
            raise ValueError("missing model launch")
        return json.loads(line)

    result = campaign(study, window, digest(spec), recorded)
    if next(lines, None) is not None or stable(result) != stable(
        read(folder / "summary.json")
    ):
        raise ValueError("spliced or missing record")
    return result


def run(root, study, models, gpu):
    os.umask(0o077)
    if root.is_symlink() or models.is_symlink() or root.resolve() == models.resolve():
        raise ValueError("use private separate folders")
    root = root.absolute()
    key = model(study)
    folder = models.absolute() / key
    output = root / study
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    checks, window, machine, after = earlier(root, study)
    spec = contract(study, window)
    surface = digest(spec)
    print("Checking pinned", key, "and bitwise evidence before GPU lease", flush=True)
    initial = verify_weights(key, folder)
    if study == LONG:
        data = encode(folder)
        if receipt(data) != PINS:
            raise ValueError("different tokenizer")
        prepared = (window, data)
    else:
        prepared = prepare_inputs(folder, "pilot")
    proof.handlers()
    output.mkdir(mode=0o700)
    with lease(gpu) as card:
        meta = proof.machine(card, spec, study, "repack")
        if host(meta) != machine or datetime.fromisoformat(meta["start"]) <= after:
            raise ValueError("prior measurements do not match this session")
        meta["prior"] = checks
        dump(output / "manifest.json", meta)

        def live(label, tag, impl):
            print("Starting", label, key, impl, "context", window, flush=True)
            row = run_visit(
                card,
                output,
                key,
                folder,
                initial,
                surface,
                tag,
                prepared,
                label=label,
                impl=impl,
                context=window,
                client=serial if study == LONG else None,
                contract=lambda: contract(study, window),
            )
            with (output / "rounds.jsonl").open("a") as fh:
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=fh)
                fh.flush()
                os.fsync(fh.fileno())
            print(
                "Finished",
                label,
                key,
                impl,
                round(row["peak_mib"] / 1024, 3),
                "GiB",
                row["wall_s"],
                "s, post",
                row["post_mib"],
                flush=True,
            )
            return row

        try:
            result = campaign(study, window, surface, live)
        except BaseException as exc:
            dump(output / "aborted.json", {"reason": type(exc).__name__})
            raise
    dump(output / "summary.json", result)
    return replay(root, study)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=STUDIES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--gpu", type=int)
    opts = p.parse_args()
    if opts.models is None and opts.gpu is None:
        result = replay(opts.out, opts.study)
    elif opts.models is not None and opts.gpu is not None:
        result = run(opts.out, opts.study, opts.models, opts.gpu)
    else:
        p.error("pass both --gpu and --models to run on hardware")
    print(opts.study, result["completed"], "timed completions")
    for r in result["rounds"]:
        print(
            r["visit"],
            r["impl"],
            "load",
            round(r["load_s"], 2),
            "s, peak",
            round(r["peak_mib"] / 1024, 3),
            "GiB, peak during load",
            round(r["load_peak_mib"] / 1024, 3),
            "GiB, while serving",
            round(r["serving_mib"] / 1024, 3),
            "GiB",
        )
    if opts.study == PAIR:
        print(json.dumps(project(result), indent=2))
    if opts.study == BIG:
        print(json.dumps(window_plan(result, model(BIG)), indent=2))


if __name__ == "__main__":
    main()
