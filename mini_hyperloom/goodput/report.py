"""Offline service-budget curves. The registered 200 ms result never changes."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from statistics import fmean

from ..field_check.report import block, verify_field
from ..scale.tables import encode
from ..serving.runner import read
from .design import BASE, COUNT, SLO_US, cases
from .runner import replay

ROOT = BASE.parent / "artifacts" / "rtx4090-goodput"
BUDGETS = (50, 100, 150, 200, 250, 400)
LABELS = {"A": "关图", "B": "仅解码开图", "D": "框架自动选择"}
CATEGORIES = {"account": "客户账号", "closed": "旧工单"}


def records(folder):
    return [
        json.loads(line) for line in (folder / "rounds.jsonl").read_text().splitlines()
    ]


def sample_table(raw):
    for row in raw:
        for i, prompt, n, start, end, reply in row["samples"]:
            q = cases()[i]
            yield {
                "visit": row["tag"],
                "item": i,
                "input_tokens": prompt,
                "output_tokens": n,
                "start_us": start,
                "end_us": end,
                "latency_ms": (end - start) / 1000,
                "timely_200ms": end - start <= SLO_US,
                "correct": reply == q["target"],
                "good_200ms": end - start <= SLO_US and reply == q["target"],
                "answer": reply,
                **q,
            }


def sensitivity(raw, groups="ABD"):
    data = {}
    for limit in BUDGETS:
        speeds = {}
        for row in raw:
            hits = sum(
                reply == cases()[i]["target"] and end - start <= limit * 1000
                for i, _, _, start, end, reply in row["samples"]
            )
            speeds[row["tag"]] = hits * 1e6 / row["elapsed_us"]
        data[limit] = {k: fmean([speeds[k + "1"], speeds[k + "2"]]) for k in groups}
    return data


def cells(items):
    return (
        "<tr>"
        + "".join("<td>" + escape(str(value)) + "</td>" for value in items)
        + "</tr>"
    )


def format_ratio(result, group):
    pairs = result["pairs"][group]
    if any(x["goodput_ratio"] is None for x in pairs):
        return "对照中有零值"
    return f"{fmean(x['goodput_ratio'] for x in pairs):.3f}×"


def render(folder, result):
    raw = records(folder)
    template = Path(__file__).with_name("dashboard.html").read_text()
    arms = result["arms"]
    first = next(r for r in result["rounds"] if r["config"] == "D")
    by_group = {k: [r for r in result["rounds"] if r["config"] == k] for k in "ABD"}
    budgets = sensitivity(raw)
    if any(abs(budgets[200][g] - arms[g]["goodput"]) > 1e-8 for g in "ABD"):
        raise ValueError("different registered and exploratory curves")
    overall = []
    for g in "ABD":
        a = arms[g]
        overall.append(
            cells(
                [
                    g + " · " + LABELS[g],
                    f"{a['goodput']:.2f}",
                    f"{a['rps']:.2f}",
                    f"{a['correct_rps']:.2f}",
                    f"{a['right']:,} / {a['n']:,}",
                    a["late"],
                    f"{a['on_time_right']:,}",
                    f"{a['p95_ms']:.1f}",
                ]
            )
        )
    breakdown = []
    for lang in ("zh", "en"):
        for kind in ("account", "closed"):
            for position in ("first", "last"):
                key = "_".join([lang, kind, position])
                group = [
                    ("中文" if lang == "zh" else "英文")
                    + " · "
                    + CATEGORIES[kind]
                    + " · "
                    + ("目标在前" if position == "first" else "目标在后")
                ]
                for g in "ABD":
                    right = sum(r["strata"][key]["right"] for r in by_group[g])
                    both = sum(r["strata"][key]["on_time_right"] for r in by_group[g])
                    group.append(f"{right} / {both}")
                breakdown.append(cells(group))
    visits = []
    for r in result["rounds"]:
        counts = r["dispatch"]
        visits.append(
            cells(
                [
                    r["tag"],
                    f"{r['ready_s']:.1f}",
                    f"{r['elapsed_s']:.2f}",
                    f"{r['mean_output']:.2f}",
                    f"{r['goodput']:.2f}",
                    f"{r['p95_ms']:.2f}",
                    f"{r['peak_mib'] / 1024:.2f}",
                    counts["NONE"],
                    counts["PIECEWISE"],
                    counts["FULL"],
                ]
            )
        )
    failures = {}
    for row in sample_table(raw):
        if not row["correct"]:
            failures.setdefault(row["item"], []).append((row["visit"], row["answer"]))
    examples = []
    for i, pairs in sorted(failures.items(), key=lambda x: (-len(x[1]), x[0]))[:4]:
        q = cases()[i]
        examples.append(
            "<article><b>#"
            + str(i)
            + "　目标 "
            + escape(q["target"])
            + "</b><p>"
            + escape(q["prompt"])
            + "</p><p>"
            + escape(" · ".join(tag + " → " + ans for tag, ans in pairs))
            + "</p></article>"
        )
    if not examples:
        examples.append("<p>在当前题集没有提取错误，仍需检查超时。</p>")
    replacements = {
        "FIELD": block(
            read(folder.parent / "rtx4090-field" / "summary.json"),
            folder.parent / "rtx4090-field",
        ),
        "BA": format_ratio(result, "A"),
        "BD": format_ratio(result, "D"),
        "COUNT": f"{COUNT:,}",
        "POLICY": escape(str(first["effective"]["mode"])),
        "COMPILATION": str(first["effective"]["compilation"]),
        "OVERALL": "".join(overall),
        "VISITS": "".join(visits),
        "STRATA": "".join(breakdown),
        "EXAMPLES": "".join(examples),
        "SENSITIVITY": json.dumps(budgets, allow_nan=False),
    }
    for k, v in replacements.items():
        token = "@@" + k + "@@"
        if template.count(token) != 1:
            raise ValueError("missing or duplicate template token " + token)
        template = template.replace(token, v)
    return template


def verify_goodput(folder=ROOT, *, write=False, assets=True):
    replay(folder)
    result = read(folder / "summary.json")
    if assets or write:
        outputs = {
            "requests.csv": encode(sample_table(records(folder))),
            "report.html": render(folder, result),
        }
        for filename, txt in outputs.items():
            if write:
                (folder / filename).write_bytes(txt.encode())
            elif txt.encode() != (folder / filename).read_bytes():
                raise ValueError("goodput report changed " + filename)
    print(
        "Goodput",
        len(result["rounds"]),
        "starts",
        result["completed"],
        "requests",
        "B/A",
        format_ratio(result, "A"),
        "B/D",
        format_ratio(result, "D"),
    )
    return result


if __name__ == "__main__":
    verify_field(write=True)
    verify_goodput(write=True)
