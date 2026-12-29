"""Run each independent study once. Short and long windows share a guarded HTTP service."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..serving.runner import read
from . import long_trial
from .capacity import BIG_KEY
from .design import SCREEN
from .evidence import PREFLIGHT, check_smoke
from .long_trial import window_plan
from .models import SOURCES, fetch
from .report import verify_quant
from .runner import headroom, host, replay, run, screening
from .storage import inspect, validate


def prepare_file(key, root, models, source):
    path = models / key
    if source:
        fetch(key, path, source)
    location = root / "storage" / f"{key}.json"
    if location.is_symlink():
        raise ValueError("linked storage receipt")
    actual = inspect(path, key)
    validate(key, actual)
    if location.exists():
        if read(location) != actual:
            raise ValueError("checkpoint layout has changed")
    else:
        with location.open("x") as fh:
            print(json.dumps(actual, sort_keys=True, indent=2), file=fh)


def followup(root, models, gpu, source, resume, *, arrivals=False):
    from ..arrivals import runner as offered
    from ..arrivals import warmup

    # Invoked only for an explicitly selected alternative loader after the standard veto.
    from ..repack import proof, runner
    from ..repack.design import BASE_KEY, BIG, LONG, PAIR, project

    def bitcheck(key):
        dest = proof.location(root, key)
        if dest.is_symlink():
            raise ValueError("linked parity folder")
        if dest.exists() and resume:
            proof.verify(root, key)
        else:
            proof.run(root, key, models, gpu)

    def measure(study):
        dest = root / study
        if dest.is_symlink():
            raise ValueError("linked trial folder")
        if dest.exists() and resume:
            return runner.replay(root, study)
        return runner.run(root, study, models, gpu)

    def check_offered(key):
        dest = root / offered.name(key)
        if dest.is_symlink() or (dest / "aborted.json").exists():
            raise ValueError("failed or linked arrivals study")
        if resume and dest.exists():
            offered.replay(root, key)
        else:
            offered.run(root, key, models, gpu)

    bitcheck(BASE_KEY)
    measured = measure(PAIR)
    alternative = project(measured)
    print(
        "Tiled 72B projected GiB",
        round(alternative["projected_mib"] / 1024, 2),
        flush=True,
    )
    if arrivals and measured["passed"]:
        check_offered(BASE_KEY)
        dest = root / warmup.STUDY
        if resume and dest.exists():
            warmup.replay(root)
        else:
            warmup.run(root, models, gpu)
    if alternative["eligible"]:
        if not (resume and (root / BIG).exists()):
            prepare_file(BIG_KEY, root, models, source)
        bitcheck(BIG_KEY)
        large = measure(BIG)
        if window_plan(large, BIG_KEY)["window"]:
            measure(LONG)
            if arrivals:
                check_offered(BIG_KEY)


def execute(
    root, models, gpu, *, source=None, resume=False, tiled=False, arrivals=False
):
    if arrivals and not tiled:
        raise ValueError("the offered-rate experiment requires --tiled")
    os.umask(0o077)
    if (
        root.is_symlink()
        or models.is_symlink()
        or root.resolve() == models.resolve()
        or root.resolve() in models.resolve().parents
        or models.resolve() in root.resolve().parents
    ):
        raise ValueError("use two disjoint private directories")
    if root.exists() and not resume:
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.stat().st_uid != os.geteuid() or root.stat().st_mode & 0o077:
        raise ValueError("measurement directory must be private")
    for part in ("storage", "preflight"):
        path = root / part
        if path.is_symlink():
            raise ValueError("unexpected linked folder")
        path.mkdir(exist_ok=True, mode=0o700)
    initial = None

    def visit(key, kind):
        nonlocal initial
        where = root / "preflight" if kind == "smoke" else root
        dest = where / (long_trial.name(key) if kind == "document" else key)
        if dest.is_symlink() or (dest / "aborted.json").exists():
            raise ValueError("failed or linked run; inspect privately before retrying")
        if dest.exists():
            if not resume:
                raise FileExistsError(dest)
            print("Replaying", dest.name, flush=True)
            if kind == "smoke":
                result = check_smoke(dest, key)
            elif kind == "document":
                result = long_trial.replay_long(root, key)
            else:
                result = replay(root, key)
        elif kind == "document":
            result = long_trial.run(root, key, models, gpu)
        else:
            if key != "confirm":
                prepare_file(key, root, models, source)
            result = run(where, key, models, gpu, kind == "smoke")
            if kind == "smoke":
                check_smoke(dest, key)
        if key != "confirm":
            validate(key, read(root / "storage" / f"{key}.json"))
        machine = host(read(dest / "manifest.json"))
        if initial is None:
            initial = machine
        if machine != initial:
            raise ValueError("GPU or runtime changed during suite")
        return result

    def check_documents(key, pilot):
        plan = window_plan(pilot, key)
        print(key, "longest eligible serial window", plan["window"], flush=True)
        if plan["window"]:
            visit(key, "document")

    for key in PREFLIGHT:
        visit(key, "smoke")
    for key in ("14-fp16", "14-awq", *SCREEN):
        pilot = visit(key, "pilot")
        if key == "32-awq":
            check_documents(key, pilot)
    choice, _ = screening(root)
    print("Frozen 4-bit option", choice["winner"], flush=True)
    if choice["winner"]:
        visit("confirm", "validation")
    plan, _ = headroom(root)
    print("72B projected GiB", round(plan["projected_mib"] / 1024, 2), flush=True)
    if plan["eligible"]:
        check_documents(BIG_KEY, visit(BIG_KEY, "pilot"))
    elif tiled:
        followup(root, models, gpu, source, resume, arrivals=arrivals)
    return verify_quant(root, write=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument(
        "--source", choices=SOURCES, help="download public pinned weights if needed"
    )
    p.add_argument(
        "--resume", action="store_true", help="reuse only complete and verified runs"
    )
    p.add_argument(
        "--tiled",
        action="store_true",
        help="if 72B is blocked, validate a separate Triton load path before reconsidering",
    )
    p.add_argument(
        "--arrivals",
        action="store_true",
        help="also verify offered ticket rates and 32B warmup pacing after an accepted tiled loader",
    )
    args = p.parse_args()
    execute(
        args.out.absolute(),
        args.models.absolute(),
        args.gpu,
        source=args.source,
        resume=args.resume,
        tiled=args.tiled,
        arrivals=args.arrivals,
    )
