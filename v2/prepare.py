"""Rebuild all starting queues offline. Only --output retains a fresh workspace."""
import argparse
from contextlib import chdir
from datetime import datetime
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from mh2.bank import build_jobs
from mh2.common import digest, read, write
from mh2.design import calibration, chain, job, persist
from mh2.stage import packet, plan, calplan
from mh2.workload import read_pack

BASE = Path(__file__).resolve().parent
NIGHT = Path("night")
PROTOCOLS = ("30-本轮登记.md", "32-模型决策与交叉复验.md",
             "33-同卡对照与规模.md", "35-难度与稳健性.md")
MAIN = ("smoke8", "corecal", "corebank", "live8pack",
        "smoke17", "smallcal", "smallbank", "live17pack")
PILOT = ("smoke4", "pilot4cal", "pilot4bank")
CONTROL = ("collect.py", "launch.sh", "blocks.py", "expansion.py", "decisions.py", "coverage_audit.py")


def build(engine, letter, size="8"):
    """Planning is deterministic. Remaining wall time is checked at admission."""
    label = engine + size + letter
    smoke = job(label + "-smoke1", packet("smoke" + size), engine, 0, 0, timeout=840)
    cal = calplan(engine, size, seconds=540, tag=label + "cal")
    full = plan(engine, size, letter, seconds=660)
    searches = [j for part in ("start", "extend")
                for j in read(NIGHT / "jobs" / (label + part + ".json"))["jobs"]]
    assert len(searches) == 28
    assert sorted(j["run"] for j in searches) == sorted(j["run"] for j in full["jobs"])
    return chain(label + "all", [smoke] + cal["jobs"] + searches)


def pilot(letter):
    i = "ab".index(letter)
    label = "p4" + letter
    # The pilot smoke test predates within-job randomization.
    index = packet("smoke4")
    smoke = job("smoke-" + label, index, "p", 0, 0, timeout=400)
    smoke["batches"] = [dict(name=b["name"], q=0) for b in index["batches"]]
    cal = calibration("p4cal" + letter, packet("pilot4cal"), "p", [41, 42, 43], timeout=300)
    bank = build_jobs(label, "pilot4bank", "p", (51 + i, 61 + i), order=10 + i, timeout=360)
    return chain(label + "all", [smoke] + cal["jobs"] + bank["jobs"])


def generate():
    from extension import build_all

    for cat in MAIN + PILOT:
        idx = packet(cat)
        for b in idx["batches"]:
            path = NIGHT / "packets" / cat / (b["name"] + ".json.gz")
            if digest(read_pack(path)) != b["digest"]:
                raise ValueError("packet does not match its index: " + cat)
    queues = {e + "8" + s: build(e, s) for e in "vs" for s in "ab"}
    plans = NIGHT / "plans"
    persist(plans / "30-freeze.json", {
        "queues": {tag: digest(q) for tag, q in queues.items()},
        "registration": digest((plans / PROTOCOLS[0]).read_bytes()),
    })
    queues.update(build_all())
    queues.update({"p4" + s: pilot(s) for s in "ab"})
    names = [j["run"] for q in queues.values() for j in q["jobs"]]
    assert len(set(names)) == len(names) == 464
    assert all(len(q["jobs"]) == (4 if tag.endswith("live") else 32)
               for tag, q in queues.items())
    return {tag: q["chain"] for tag, q in queues.items()}


def compare_plans():
    # Use archived queues as a test oracle only after generating new ones.
    checked = 0
    for path in sorted((NIGHT / "jobs").glob("*.json")):
        if path.stem in ("p4aall", "p4ball"):
            continue  # New convenience wrappers for the two independent 4B runs.
        source = BASE / ("pilot" if path.stem.startswith("p4") else ".") / path
        if path.read_bytes() != source.read_bytes():
            raise ValueError(f"Job or order differs from the protocol: {path.name}")
        checked += 1
    for path in (NIGHT / "live").glob("*/design.json"):
        assert read(path) == read(BASE / path)
    for label in ("p4a", "p4b"):
        original = BASE / "pilot/night/jobs" / ("smoke-" + label + ".json")
        assert read(NIGHT / "jobs" / (label + "all.json"))["jobs"][0] == read(original)
        checked += 1
    assert checked == 78
    return checked


def stage(root, entries, until):
    """Copy only inputs and measured program sources. Never seed output directories."""
    for sub in ("night/plans", "night/jobs", "night/runs", "night/ops", "night/live",
                "night/packets", "logs", "tmp", "runs", "models", "compiled"):
        (root / sub).mkdir(mode=0o700, parents=True, exist_ok=True)
    inputs = {}
    for name, expected in entries.items():
        p = Path(name)
        dest = p
        if name in CONTROL or (p.parent == Path("mh2") and p.suffix == ".py"):
            pass
        elif name in ("night/weights/4.json", "night/weights/17.json", "night/weights/8.json"):
            pass
        elif p.parent == Path("night/plans") and p.name in PROTOCOLS:
            pass
        else:
            prefix = "pilot/" if name.startswith("pilot/") else ""
            group = PILOT if prefix else MAIN
            dest = Path(name.removeprefix(prefix))
            if not ((dest.parent == Path("night/plans") and dest.name in
                     {cat + ".json" for cat in group}) or
                    (dest.parent.parent == Path("night/packets") and dest.parent.name in group)):
                continue
        data = (BASE / p).read_bytes()
        if digest(data) != expected:
            raise ValueError(f"Modified input: {p}")
        target = root / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)
        inputs[dest.as_posix()] = expected
    # The GPU client reads packets/ while the controller reads night/packets/.
    (root / "packets").symlink_to("night/packets", target_is_directory=True)
    with chdir(root):
        queues = generate()
        checked = compare_plans()
        for path in [*NIGHT.glob("jobs/*.json"), *NIGHT.glob("live/*/design.json"),
                     *NIGHT.glob("plans/*-freeze.json")]:
            inputs[path.as_posix()] = digest(path.read_bytes())
        write(NIGHT / "plans/invalid-launch.json", {})
        write("collection.json", dict(format=1, until=until, queues=queues, inputs=inputs))
    print(f"{len(queues)} queues, 464 distinct initial jobs, {checked} archived plans matched")


def deadline(value):
    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if instant.tzinfo is None or instant.timestamp() <= time.time() + 900:
        raise ValueError("Use an absolute, timezone-aware cleanup deadline over 15 minutes away")
    return int(instant.timestamp())


def main():
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use CPython 3.12 with assertions enabled")
    from replay import inventory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new private directory outside the checkout")
    parser.add_argument("--until", type=deadline, help="authorized end of cleanup, ISO 8601 with timezone")
    args = parser.parse_args()
    os.umask(0o077)
    if args.until and not args.output:
        parser.error("--until needs --output")
    entries = inventory()
    if not args.output:
        with tempfile.TemporaryDirectory() as folder:
            stage(Path(folder).resolve(), entries, None)
        print("Offline plan verified. No devices, network or retained files.")
        return
    root = args.output.resolve()
    if root.is_relative_to(BASE.parent) or args.output.is_symlink() or root.exists():
        parser.error("choose a new directory outside the repository")
    root.mkdir(mode=0o700)
    try:
        stage(root, entries, args.until)
    except BaseException:
        shutil.rmtree(root)
        raise
    print("Prepared private workspace.", "Window configured." if args.until else "Launch disabled.")


if __name__ == "__main__":
    main()
