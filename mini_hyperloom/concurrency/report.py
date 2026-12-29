"""Show the frozen search, fresh verification, and what other budgets would imply."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from statistics import fmean
from string import Template

from ..scale.tables import encode
from ..serving.runner import read
from .design import CONTROL, SLO_US, bank, split
from .runner import replay

ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "rtx4090-concurrency"
BUDGETS = (100, 150, 175, 200, 225, 250, 300, 400)


def samples(raw):
    for visit in raw:
        phase = split(visit["tag"])
        for key, b in visit["batches"].items():
            for i, length, n, begin, end, answer in b["samples"]:
                case = bank()[phase][i]
                timely = end - begin <= SLO_US
                yield {
                    "phase": phase,
                    "visit": visit["tag"],
                    "limit": int(key),
                    "item": i,
                    "input_tokens": length,
                    "output_tokens": n,
                    "start_us": begin,
                    "end_us": end,
                    "latency_ms": (end - begin) / 1000,
                    "answer": answer,
                    "correct": answer == case["target"],
                    "on_time": timely,
                    "good": timely and answer == case["target"],
                    **case,
                }


def visits(result):
    for v in result["rounds"]:
        for order, b in enumerate(v["batches"].values(), 1):
            yield {
                "visit": v["tag"],
                "position": order,
                **{
                    k: b[k]
                    for k in (
                        "limit",
                        "n",
                        "correct",
                        "on_time_right",
                        "rps",
                        "goodput",
                        "elapsed_s",
                        "p95_ms",
                        "mean_input",
                        "mean_output",
                    )
                },
                "late": len(b["late"]),
                "peak_mib": v["peak_mib"],
                "frozen": v["winner"],
                "wrong_ids": " ".join(map(str, b["wrong"])),
            }


def budgets(raw):
    values = {}
    for threshold in BUDGETS:
        v = {}
        for visit in raw[-2:]:
            for key, b in visit["batches"].items():
                ok = sum(
                    a == bank()["holdout"][i]["target"]
                    and end - start <= threshold * 1000
                    for i, _, _, start, end, a in b["samples"]
                )
                v.setdefault(key, []).append(ok * 1e6 / b["elapsed_us"])
        values[threshold] = {k: fmean(rate) for k, rate in v.items()}
    return values


def tr(items):
    return "<tr>" + "".join("<td>" + escape(str(v)) + "</td>" for v in items) + "</tr>"


def paired_rows(studies):
    """Each effect stays paired within one card, even when the choices differ."""
    for host, study in zip((2, 1), studies):
        key = str(study["winner"])
        a, b = (study["validation"][c] for c in (str(CONTROL), key))
        yield {
            "host": host,
            "winner": int(key),
            "a_goodput": a["goodput"],
            "b_goodput": b["goodput"],
            "added_per_s": b["goodput"] - a["goodput"],
            "a_mean_p95_ms": a["p95_ms"],
            "b_mean_p95_ms": b["p95_ms"],
            "a_correct": a["correct"],
            "b_correct": b["correct"],
            "a_on_time_right": a["on_time_right"],
            "b_on_time_right": b["on_time_right"],
            "passed": study["passed"],
            "vetoes": " ".join(study["vetoes"]),
        }


def render(result, data, host, studies):
    comparison = []
    for row in paired_rows(studies):
        comparison.append(
            tr(
                [
                    "主机 " + str(row["host"]),
                    row["winner"],
                    f"{row['a_goodput']:.2f} → {row['b_goodput']:.2f}",
                    f"{row['added_per_s']:+.2f}",
                    f"{row['a_mean_p95_ms']:.1f} → {row['b_mean_p95_ms']:.1f}",
                    f"{row['a_on_time_right']} → {row['b_on_time_right']}",
                    "通过" if row["passed"] else "未通过",
                ]
            )
        )
    common = (
        "两台选参一致且均通过留出复验。"
        if len({r["winner"] for r in studies}) == 1
        and all(r["passed"] for r in studies)
        else "未满足两台选参一致且都通过复验的要求。"
    )
    pick = str(result["winner"])
    held = result["validation"]
    a, b = (held[key] for key in (str(CONTROL), pick))
    trials = []
    for v in visits(result):
        trials.append(
            tr(
                [
                    v["visit"] + " · " + str(v["position"]),
                    v["limit"],
                    f"{v['rps']:.2f}",
                    f"{v['goodput']:.2f}",
                    f"{v['p95_ms']:.1f}",
                    f"{v['correct']}/{v['n']}",
                    v["late"],
                    v["on_time_right"],
                    f"{v['elapsed_s']:.3f}",
                ]
            )
        )
    search = []
    for k, p in result["bounds"].items():
        label = (
            "保留对照" if k == str(CONTROL) else "选中复验" if k == pick else "未选中"
        )
        search.append(
            tr(
                [
                    k,
                    f"{p['min_accuracy']:.2%}",
                    f"{p['min_goodput']:.2f}",
                    f"{p['max_p95_ms']:.1f}",
                    label,
                ]
            )
        )
    pairs = []
    for i, p in enumerate(result["pairs"], 1):
        pairs.append(
            tr(
                [
                    f"H{i}",
                    f"{p['added']:+.2f}",
                    f"{p['rps_gain']:+.2%}",
                    len(p["lost"]),
                    len(p["fixed"]),
                    " / ".join(p["errors"]) or "通过",
                ]
            )
        )
    summary = []
    for x in (a, b):
        summary.append(
            tr(
                [
                    CONTROL if x is a else pick,
                    f"{x['rps']:.2f}",
                    f"{x['goodput']:.2f}",
                    f"{x['p95_ms']:.1f}",
                    f"{x['correct']}/{x['n']}",
                    x["late"],
                    x["on_time_right"],
                ]
            )
        )
    return Template(Path(__file__).with_name("dashboard.html").read_text()).substitute(
        host=host,
        other_host=3 - host,
        up="../" if host == 2 else "../../",
        other_link="host1/report.html" if host == 2 else "../report.html",
        join_link="across_devices.csv" if host == 2 else "../across_devices.csv",
        across="".join(comparison),
        common=common,
        pick=pick,
        a=f"{a['goodput']:.2f}",
        b=f"{b['goodput']:.2f}",
        diff=f"{b['goodput'] - a['goodput']:+.2f}",
        state="复验通过" if result["passed"] else "维持原设置",
        reasons=escape("，".join(result["vetoes"]) or "全部约束均满足"),
        search="".join(search),
        visits="".join(trials),
        pairs="".join(pairs),
        summary="".join(summary),
        search_p95=f"{result['bounds'][pick]['max_p95_ms']:.1f}",
        held_p95=json.dumps(
            {
                key: [r["batches"][key]["p95_ms"] for r in result["rounds"][-2:]]
                for key in (str(CONTROL), pick)
            },
            separators=(",", ":"),
            allow_nan=False,
        ),
        curves=json.dumps(data, separators=(",", ":"), allow_nan=False),
    )


def verify_concurrency(folder=ROOT, *, write=False, assets=True):
    specs = []
    studies = []
    locations = ((folder, 2, "rtx4090-replica"), (folder / "host1", 1, "rtx4090-scale"))
    for where, _, peer in locations:
        result = replay(where)
        meta = read(where / "manifest.json")
        control = read(folder.parent / peer / "7" / "manifest.json")
        if any(
            meta[k] != control[k] for k in ("device_tag", "environment", "versions")
        ):
            raise ValueError("expected matched host for limit experiment")
        specs.append(meta)
        studies.append(result)
    second, first = specs
    if (
        first["device_tag"] == second["device_tag"]
        or first["contract"] != second["contract"]
        or first["environment"] != second["environment"]
        or first["versions"] != second["versions"]
        or first["start"] <= second["start"]
        or studies[0]["rounds"][0]["effective"] != studies[1]["rounds"][0]["effective"]
    ):
        raise ValueError("different experiment, duplicate host or unexpected order")
    if write or assets:
        outputs = {folder / "across_devices.csv": encode(paired_rows(studies))}
        for (where, host, _), r in zip(locations, studies):
            raw = [
                json.loads(s) for s in (where / "rounds.jsonl").read_text().splitlines()
            ]
            data = budgets(raw)
            if any(
                abs(v - r["validation"][k]["goodput"]) > 1e-8
                for k, v in data[200].items()
            ):
                raise ValueError("extra budgets disagree with measured service level")
            outputs[where / "measurements.csv"] = encode(visits(r))
            outputs[where / "requests.csv"] = encode(samples(raw))
            outputs[where / "report.html"] = render(r, data, host, studies)
        for dest, text in outputs.items():
            if write:
                dest.write_bytes(text.encode())
            elif text.encode() != dest.read_bytes():
                raise ValueError("modified limit report " + str(dest))
    for row in paired_rows(studies):
        print(
            "7B client search, host",
            row["host"],
            "picked",
            row["winner"],
            row["vetoes"] or "pass",
        )
    return studies


if __name__ == "__main__":
    verify_concurrency(write=True)
