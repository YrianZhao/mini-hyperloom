"""Private collection controller. Start from a fresh prepare.py --output directory."""
import argparse
import getpass
import os
from pathlib import Path
import re
import sys
import tempfile
import time

from mh2.common import API_STOP, GPU_STOP, TERMINATE, digest, read, start_ok, write
from mh2.design import persist
from mh2.measure import ROOT, recheck

BASE = Path(__file__).resolve().parent
FILES = ("job.json", "cleanup.json", "checks.jsonl", "samples.jsonl",
         "ready.json", "effective.json", "batches.jsonl", "manifest.json")
LIVE = ("v8live", "s8live", "v17live", "s17live")


def checked(name):
    if not re.fullmatch(r"[a-z0-9-]{2,70}", name):
        raise ValueError("invalid job name")
    return name


def workspace():
    if not __debug__ or Path.cwd() != BASE or (BASE / "SHA256SUMS").exists():
        raise RuntimeError("run in a new private workspace with assertions enabled")
    cfg = read("collection.json")
    for name, expected in cfg["inputs"].items():
        path = BASE / name
        if (path.resolve() != path or not path.is_relative_to(BASE)
                or digest(path.read_bytes()) != expected):
            raise ValueError(f"input changed: {name}")
    if Path("packets").resolve() != (BASE / "night/packets"):
        raise ValueError("inconsistent packet directory")
    return cfg


def queue(name):
    plan = read(ROOT / "jobs" / (checked(name) + ".json"))
    jobs = plan["jobs"]
    if not jobs or plan["chain"] != name or len({checked(j["run"]) for j in jobs}) != len(jobs):
        raise ValueError("invalid queue")
    for job in jobs:
        if job["engine"] != name[0] or job["size"] != jobs[0]["size"]:
            raise ValueError("mixed engines or sizes")
        index = ROOT / "packets" / checked(job["catalog"]) / "index.json"
        if job["index_sha"] != digest(read(index)):
            raise ValueError("unexpected input index")
    return jobs


def admit(name):
    if Path("STOP").exists() or not TERMINATE:
        raise RuntimeError("collection disabled")
    jobs = queue(name)
    if not all(start_ok(j["timeout"]) for j in jobs):
        raise TimeoutError("not enough authorized time")
    print(jobs[0]["size"])


def ingest_one(job, source):
    """Only measured fields enter the controller. Keep raw logs on the worker."""
    name = checked(job["run"])
    worker = source / name
    target = ROOT / "runs" / name
    if worker.is_symlink() or not worker.is_dir():
        raise ValueError(f"missing worker record: {name}")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        candidate = Path(tmp) / name
        candidate.mkdir()
        hashes = {}
        for key in FILES:
            f = worker / key
            if f.is_symlink():
                raise ValueError("linked worker record")
            if f.is_file():
                body = f.read_bytes()
                (candidate / key).write_bytes(body)
                hashes[key] = digest(body)
        if read(candidate / "job.json") != job:
            raise ValueError(f"unexpected job: {name}")
        write(candidate / "receipt.json", hashes)
        status, _ = recheck(candidate, full=True)
        if target.is_symlink():
            raise ValueError("linked measurement directory")
        if target.exists():
            if ((target / "receipt.json").is_symlink() or read(target / "receipt.json") != hashes
                    or any((target / k).is_symlink() or digest((target / k).read_bytes()) != h
                           for k, h in hashes.items())):
                raise ValueError(f"refusing to replace {name}")
        else:
            candidate.rename(target)
    return status["ok"]


def ingest(name, source):
    count = 0
    for job in queue(name):
        if not ingest_one(job, source):
            raise RuntimeError("failed measurement retained, stop and inspect " + job["run"])
        count += 1
    print(name, count, "verified measurements")


def seal(tag):
    from blocks import MAIN, BLOCKS, PILOT, aliases, publish
    from expansion import make_views
    from mh2.bank import freeze_bank
    from mh2.stage import remember

    if tag in PILOT:
        cal = remember("p4cal" + tag[-1], tag, aliases())
        freeze_bank(tag, cal, replacements=aliases())
    elif tag in BLOCKS:
        if tag in MAIN:
            run = queue(tag + "cal")[0]["run"]
            actual = aliases().get(run, run)
            card = read(ROOT / "runs" / actual / "cleanup.json")["device"]
            persist(ROOT / "plans" / (tag + "-batch.json"), {"card": card})
        publish(tag)
        if tag in MAIN:
            make_views(tag)
    else:
        raise ValueError("unknown block")
    print("Search and holdout stored separately for", tag)


def request(args):
    """An explicit, bounded send. No key in arguments, files or worker environments."""
    import decisions

    if Path("STOP").exists() or (ROOT / "ops/STOP_API").exists() or time.time() + 160 >= API_STOP:
        raise RuntimeError("API window closed or paused")
    if not sys.stdin.isatty() or "ZHIPU_API_KEY" in os.environ:
        raise RuntimeError("use an interactive terminal without exported credentials")
    from coverage_audit import expected
    if not any(r["tag"] == args.tag and r["phase"] == args.condition
               for r in expected().values()):
        raise ValueError("condition outside the registered decision matrix")
    if args.tag not in LIVE and not (ROOT / "search" / (args.tag + ".json")).is_file():
        raise ValueError("seal the measurement block first")
    decisions.gate.configure([1, 12, args.max_calls])
    decisions.live.invoke = decisions.portfolio.invoke = decisions.agent_run.invoke = decisions.gate
    secret = getpass.getpass("API credential: ").strip()
    if not secret:
        raise ValueError("empty credential")
    decisions.experiment(args.condition + " " + checked(args.tag), secret)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("matrix")
    for action in ("admit", "ingest", "seal", "request", "verify-live"):
        part = sub.add_parser(action)
        part.add_argument("tag", type=checked)
        if action == "ingest":
            part.add_argument("--source", type=Path, default=Path("runs"))
        if action == "request":
            part.add_argument("condition", choices=("main", "extra", "effort", "delayed",
                              "batch", "plan", "plan-effort",
                              "live1", "live2", "live3", "live4"))
            part.add_argument("--max-calls", required=True, type=int)
    sub.add_parser("report").add_argument("tags", nargs="+", type=checked)
    args = parser.parse_args()
    os.umask(0o077)
    cfg = workspace()
    if args.command == "check":
        if TERMINATE:
            print("API stop", API_STOP, "GPU stop", GPU_STOP, "cleanup deadline", TERMINATE)
        else:
            print("Plan only. Launch disabled.")
        for tag, label in sorted(cfg["queues"].items()):
            print(tag, label, len(queue(label)))
    elif args.command == "matrix":
        from coverage_audit import audit, report
        rows = audit(ROOT / "report")
        report(rows)
        for row in rows:
            print(row["tag"], row["phase"], row["complete"], "/", row["sessions"],
                  "target responses", row["expected"])
    elif args.command == "admit":
        admit(args.tag)
    elif args.command == "ingest":
        ingest(args.tag, args.source.resolve())
    elif args.command == "seal":
        seal(args.tag)
    elif args.command == "request":
        if not 1 <= args.max_calls <= 4000:
            parser.error("choose --max-calls in [1, 4000]")
        request(args)
    elif args.command == "verify-live":
        from mh2.live import verify
        if args.tag not in LIVE:
            parser.error("unknown live tag")
        verify(args.tag)
    elif args.command == "report":
        from mh2.replay_report import execute
        execute(args.tags)


if __name__ == "__main__":
    main()
