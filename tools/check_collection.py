"""End-to-end, CPU-only checks for the private collection path, using published fixtures."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "v2"


def invoke(folder, *args, fails=False):
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    result = subprocess.run([sys.executable, "-BS", *args], cwd=folder, env=env,
                            capture_output=True, text=True, timeout=240)
    if bool(result.returncode) != fails:
        raise RuntimeError(f"unexpected exit {result.returncode} for {args[0]}\n"
                           + result.stdout[-700:] + result.stderr[-1200:])
    return result.stdout


def check_live(controller, live, read, tag):
    """Recreate each decision from the API replies, never from the next queue."""
    folder = Path("night/live") / tag
    original = SOURCE / folder
    controller.ingest(tag + "begin", SOURCE / "night/runs")
    for i in range(1, 5):
        replies = list(original.glob(f"api-*-{i}.jsonl"))
        assert len(replies) == 3
        for f in replies:
            shutil.copyfile(f, folder / f.name)
        recorded = read(original / f"round{i}.json")
        with patch.object(live, "stamp", return_value=recorded["decided"]), \
                patch.object(live, "invoke", side_effect=AssertionError("unexpected API call")):
            live.decide(tag, i, 0, cred=object(), workers=1)
        assert read(folder / f"round{i}.json") == recorded
        name = tag + ("hold" if i == 4 else f"r{i}")
        q = Path("night/jobs") / (name + ".json")
        assert q.read_bytes() == (SOURCE / q).read_bytes()
        controller.ingest(name, SOURCE / "night/runs")
    assert len(live.verify(tag)) == 6


def check_request(collect):
    """Exercise the actual request path with one simulated rate-limit response."""
    import decisions

    pause = Path("night/ops/STOP_API")
    command = ["collect.py", "request", "p4b", "main", "--max-calls", "1"]

    def limited(credential, model, effort, messages, **kwargs):
        assert credential == "fixture" and messages and kwargs["limit"] == 4800
        return dict(status=429, model=model, effort=effort)

    with patch.object(sys, "argv", command), patch.object(sys.stdin, "isatty", return_value=True), \
            patch.object(collect.getpass, "getpass", return_value="fixture") as prompt, \
            patch.object(decisions, "transport", side_effect=limited) as send:
        pause.touch()
        try:
            collect.main()
        except RuntimeError as exc:
            assert "paused" in str(exc)
        else:
            raise AssertionError("API stop file ignored")
        prompt.assert_not_called()
        send.assert_not_called()
        pause.unlink()
        collect.main()
        prompt.assert_called_once()
        send.assert_called_once()
        assert decisions.gate.sent == 1 and decisions.gate.blocked_until > 0
        try:
            decisions.gate()
        except RuntimeError as exc:
            assert "bounded slice" in str(exc)
        else:
            raise AssertionError("request cap ignored")
        send.assert_called_once()


def exercise():
    def offline(event, args):
        if event.startswith("socket.") or event in ("os.exec", "os.spawn", "os.system", "subprocess.Popen"):
            raise PermissionError("network and worker launches disabled for fixture tests")

    sys.addaudithook(offline)
    import collect
    from mh2 import live, replay_report
    from mh2.common import read, GPU_STOP, API_STOP, TERMINATE, start_ok

    cfg = collect.workspace()
    assert cfg["until"] == TERMINATE and GPU_STOP + 300 == TERMINATE == API_STOP + 900
    assert start_ok(900) and not start_ok(900, GPU_STOP - 965)
    assert not any(Path("night/runs").iterdir()) and not Path("night/api").exists()
    assert not Path("night/sealed").exists() and not Path("night/search").exists()
    assert len(cfg["queues"]) == 18
    assert sum(len(collect.queue(name)) for name in cfg["queues"].values()) == 464
    assert Path("packets").resolve() == Path("night/packets").resolve()

    with redirect_stdout(io.StringIO()):
        for tag in collect.LIVE:
            check_live(collect, live, read, tag)
        try:
            collect.ingest("p4aall", SOURCE / "pilot/night/runs")
        except RuntimeError as exc:
            assert "smoke-p4a" in str(exc)
            assert not read("night/runs/smoke-p4a/cleanup.json")["ok"]
        else:
            raise AssertionError("the recorded failed pilot smoke did not stop ingestion")
        for tag in ("s17a", "p4b"):
            source = SOURCE / ("pilot" if tag == "p4b" else ".") / "night/runs"
            collect.ingest(tag + "all", source)
            collect.seal(tag)
            assert len(read("night/search/" + tag + ".json")["meta"]["source"]) == 28
        for group in ("agent", "portfolio"):
            dest = Path("night/api") / group / "s17a"
            shutil.copytree(SOURCE / dest, dest)
        trials, plans = replay_report.execute(["s17a"])
        assert len(trials) == 24 and len(plans) == 6
        check_request(collect)
        # A retry cannot replace a previously sealed measurement.
        first = collect.queue("s17aall")[0]
        dest = Path("night/runs") / first["run"] / "job.json"
        dest.write_bytes(dest.read_bytes() + b" ")
        try:
            collect.ingest_one(first, SOURCE / "night/runs")
        except ValueError:
            pass
        else:
            raise AssertionError("modified receipt accepted")
    print("Verified 16 live queues, four validations, a failed smoke stop, two bank freezes, "
          "24 selection rows and six planning rows with recorded data. Checked API pause, cap and 429.")


def run():
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use CPython 3.12 with assertions enabled")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        dry, active = work / "dry", work / "active"
        now = datetime.now(timezone.utc)
        first = invoke(work, SOURCE / "prepare.py", "--output", dry)
        print(first.strip())
        invoke(dry, "collect.py", "check")
        matrix = invoke(dry, "collect.py", "matrix")
        assert "0 768" in matrix and "0 3852" in matrix
        invoke(dry, "collect.py", "admit", "v8aall", fails=True)
        invoke(work, SOURCE / "prepare.py", "--output", dry, fails=True)
        invoke(work, SOURCE / "prepare.py", "--output", active,
               "--until", (now - timedelta(hours=1)).isoformat(), fails=True)
        assert not active.exists()
        invoke(work, SOURCE / "extension.py", "--output", active,
               "--until", (now + timedelta(hours=2)).isoformat())
        for name in ("v8aall", "s17livebegin", "p4ball"):
            invoke(active, "collect.py", "admit", name)
        (active / "STOP").touch()
        invoke(active, "collect.py", "admit", "v8aall", fails=True)
        (active / "STOP").unlink()
        assert json.loads((dry / "collection.json").read_text())["inputs"] == \
               json.loads((active / "collection.json").read_text())["inputs"]
        print(invoke(active, Path(__file__).resolve(), "--fixtures").strip())
        (active / "night/jobs/v8aall.json").write_text("{}")
        invoke(active, "collect.py", "check", fails=True)
        print("Verified closed, expired and active windows, STOP, non-overwrite and tamper rejection.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--fixtures"]:
        # Import worker/controller modules only from the fresh workspace.
        sys.path.insert(0, str(Path.cwd()))
        exercise()
    else:
        run()
