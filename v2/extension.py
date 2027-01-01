"""Generate crossovers, new seeds and live starting queues without observations."""
from pathlib import Path

from expansion import register
from mh2.common import digest, read
from mh2.design import chain, persist
from mh2.live import define

NIGHT = Path("night")


def clone(tag):
    """Reuse input and order on the opposite device, with new run IDs."""
    for suffix in ("", "cal", "start", "extend", "all"):
        jobs = read(NIGHT / "jobs" / (tag + suffix + ".json"))["jobs"]
        assert all(j["run"].startswith(tag) for j in jobs)
        updated = [dict(j, run=tag + "x" + j["run"][len(tag):]) for j in jobs]
        result = chain(tag + "x" + suffix, updated)
    return result


def build_all():
    from prepare import build

    queues = {}
    for engine in "vs":
        for letter in "ab":
            tag = engine + "8" + letter
            queues[tag + "x"] = clone(tag)
        queues[engine + "8c"] = build(engine, "c")
        queues[engine + "17a"] = build(engine, "a", size="17")
        tag = engine + "8live"
        define(tag, "live8pack", engine)
        jobs = [j for part in ("cal", "base")
                for j in read(NIGHT / "jobs" / (tag + part + ".json"))["jobs"]]
        queues[tag] = chain(tag + "begin", jobs)

    assert len({j["run"] for q in queues.values() for j in q["jobs"]}) == 264
    plans = NIGHT / "plans"
    persist(plans / "33-freeze.json", {
        "plans": {k: digest(q) for k, q in queues.items()},
        "protocol": digest((plans / "33-同卡对照与规模.md").read_bytes()),
        "decision": digest((plans / "32-模型决策与交叉复验.md").read_bytes()),
    })
    # The later registration adds both independent 1.7B live trials.
    register()
    for engine in "vs":
        tag = engine + "17live"
        queues[tag] = read(NIGHT / "jobs" / (tag + "begin.json"))
    return queues


if __name__ == "__main__":
    from prepare import main
    main()
