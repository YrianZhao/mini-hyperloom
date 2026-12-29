"""Local outputs. No network requests and no extrapolation of missing records."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict

from integrity import BASE, ROOT, require


def as_csv(rows):
    stream = io.StringIO(newline="")
    fields = list(rows[0])
    writer = csv.DictWriter(stream, fields, lineterminator="\r\n")
    writer.writeheader()
    for r in rows:
        require(list(r) == fields, "inconsistent CSV columns")
        for v in r.values():
            if isinstance(v, str):
                require(
                    not v.lstrip().startswith(("=", "-", "+", "@")),
                    "unsafe formula in CSV",
                )
        writer.writerow(
            {
                k: format(v, ".12f").rstrip("0").rstrip(".") if type(v) is float else v
                for k, v in r.items()
            }
        )
    return stream.getvalue().encode("utf-8-sig")


def memory_table(runs):
    """Export all device samples. The original loader report intentionally covers only three studies."""
    with (BASE / "rtx4090-quant/timeline.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        prior = list(csv.DictReader(f))
    checks = {
        (x["study"], x["visit"], int(x["elapsed_us"])): (
            x["key"],
            x["impl"],
            x["phase"],
            float(x["device_mib"]),
        )
        for x in prior
    }
    require(len(checks) == len(prior) == 8081, "incomplete original memory export")
    out = []
    for r in runs:
        if not r["curve_n"]:
            continue
        raw = json.loads((ROOT / r["raw"]).read_bytes().splitlines()[r["line"] - 1])
        m = raw["load"]
        for pos, (t, v) in enumerate(raw["device"]):
            if t < m["start_us"]:
                phase = "init"
            elif t <= m["end_us"]:
                phase = "load"
            elif t < r["ready_s"] * 1e6:
                phase = "prepare"
            else:
                phase = "serve"
            key = (r["raw"].split("/")[-2], r["visit"], t)
            if r["study"] in ("E28", "E29", "E30"):
                require(
                    checks.pop(key, None) == (raw["key"], m["impl"], phase, v),
                    "memory phase mismatch",
                )
            out.append(
                {
                    "study": r["study"],
                    "run": r["run"],
                    "visit": r["visit"],
                    "profile": raw["key"],
                    "loader": m["impl"],
                    "point": pos,
                    "elapsed_us": t,
                    "phase": phase,
                    "device_mib": v,
                }
            )
    require(not checks and len(out) == 18059, "memory export coverage")
    return out


def js_data(data, catalog, aux, memory):
    """Use row arrays for large tables. Prompt IDs refer to the sorted catalog."""
    hashes = sorted(catalog)
    ref = {k: i for i, k in enumerate(hashes)}
    prompts = [[k, catalog[k]["value"]] for k in hashes]
    payload = {
        "studies": data["studies"],
        "runs": data["runs"],
        "batches": data["batches"],
        "aux": aux,
        "prompts": prompts,
    }
    payload["memory"] = defaultdict(list)
    for point in memory:
        payload["memory"][point["run"]].append(
            [point["elapsed_us"], point["device_mib"], point["phase"]]
        )
    for name, key in (("requests", "batch"), ("warm_rows", "batch"), ("probes", "run")):
        fields = [field for field in data[name][0] if field != key]
        by = defaultdict(list)
        for v in data[name]:
            by[v[key]].append(
                [ref[v[c]] if c == "prompt_sha256" else v[c] for c in fields]
            )
        payload[name] = {"fields": fields, "by": by}
    return (
        "window.MH="
        + json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
        + ";\n"
    ).encode()


def catalogue(data, aux):
    lines = [
        "# Mini-Hyperloom · 33 组实验逐项记录",
        "",
        "[核验结论与缺口](README.md) · [离线逐条查询](index.html) · [实验表](data/studies.csv) · [启动表](data/runs.csv) · [批次表](data/batches.csv) · [计时请求](data/requests.csv) · [附加质量检查](data/probes.csv)",
        "",
        "## 按实际开始时间查找",
        "",
        "E 编号沿用原始总账行序。时间来自各组清单，已换算为北京时间。主机编号由原始匿名标签对应，前三组没有该字段。审核状态只针对该组主要问题。E04 至 E10 的状态对应解码图 B，序列上限 C 另行说明。",
        "",
        "| 编号 | 北京时间 | 模型 | 主机 | 问题 | 启动 | 批次 | 计时请求 | 峰值 GiB | 判断 |",
        "|---|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for g in sorted(data["studies"], key=lambda g: g["start_cn"]):
        sid = g["study"]
        lines.append(
            f"| [{sid}](#{sid.lower()}) | {g['start_cn'][5:19].replace('T', ' ')} | {g['profile']} | {g['device']} | {g['title']} | {g['starts']} | {g['batches']} | {g['timed']:,} | {g['peak_gib']:.2f} | {g['decision']} |"
        )
    for g in data["studies"]:
        sid = g["study"]
        root = "../" + g["raw"].rsplit("/", 1)[0]
        runs = [r for r in data["runs"] if r["study"] == sid]
        lines += [
            "",
            f'<a id="{sid.lower()}"></a>',
            "",
            f"## {sid}　{g['size_b']}B · {g['title']}",
            "",
            f"**{g['decision']}**　{g['result']}",
            "",
            g["method"],
            "",
            "**适用边界**　" + g["limit"],
            "",
            f"- {g['repository']}　{g['device']}　{g['start_cn'][:19].replace('T', ' ')} 开始。权重版本见 [模型及版本表](data/studies.csv)。",
            f"- {g['starts']} 次启动 · {g['batches']} 批 · {g['timed']:,} 条计时请求 · {g['unique_inputs']:,} 份不同输入 · {g['warmup']:,} 条预热 · {g['separate_quality']:,} 次另计质量检查。",
            f"- 计时区间合计 {g['request_batch_s']:.3f} 秒 · 启动到结束的进程用时合计 {g['visit_wall_s']:.3f} 秒 · 输出 {g['timed_output_tokens']:,} token。",
            "",
            f"[逐批和逐题](index.html#{sid}) · [原始行]({root}/rounds.jsonl) · [协议]({root}/manifest.json) · [原始摘要]({root}/summary.json) · [报告](../{g['doc']})",
            "",
            "| 启动 / 源文件行 | 标识 | 配置 | 实际各批顺序 | 计时 | 整卡峰值 GiB | 退出 MiB | 进程秒 |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
        for r in runs:
            cfg = r["setting"] + ((" / " + r["loader"]) if r["loader"] else "")
            lines.append(
                f"| {r['run']} / {r['line']} | {r['visit']} | {cfg} | {r['batch_order']} | {r['timed']:,} | {r['peak_mib'] / 1024:.3f} | {r['post_mib']} | {r['wall_s']:.3f} |"
            )
    lines += [
        "",
        "## 不计入正式请求的证据",
        "",
        "排障和预检单列。重排比对单位是投影，权重头部单位是分片。状态记录无法还原早期私有日志。",
        "",
        "| 编号 | 类型 | 对象 | 数量 | 判断 | 原始记录 |",
        "|---|---|---|---:|---|---|",
    ]
    for x in aux:
        lines.append(
            f"| {x['aux']} | {x['category']} | {x['case']} | {x['observations']} {x['unit']} | {x['note']} | [记录](../{x['raw']}) |"
        )
    return ("\n".join(lines) + "\n").encode()


def prompt_table(data, catalog, cases):
    refs = defaultdict(set)
    counts = Counter()
    for (sid, category), keys in cases.items():
        for key in keys:
            refs[key].add(f"{sid}/{category}")
    for table in ("requests", "probes", "warm_rows"):
        for row in data[table]:
            counts[(table, row["prompt_sha256"])] += 1
    for k in sorted(catalog):
        yield {
            **catalog[k],
            "studies": sorted(refs[k]),
            "timed": counts["requests", k],
            "separate_quality": counts["probes", k],
            "warm_rows": counts["warm_rows", k],
        }


def coverage(cases):
    groups = []
    for category in ("timed", "warm", "quality"):
        items = sorted(
            (sid, values)
            for (sid, kind), values in cases.items()
            if kind == category and values
        )
        for j, (sid, a) in enumerate(items):
            for other, b in items[j:]:
                groups.append(
                    {
                        "kind": category,
                        "study": sid,
                        "peer": other,
                        "unique_a": len(a),
                        "unique_b": len(b),
                        "common": len(a & b),
                        "union": len(a | b),
                    }
                )
    return groups


def report_precision(value):
    # Summary only. The standard library stdev algorithm changed between Python releases.
    # Round after comparing and adjudicating at full precision. Keep original traces untouched.
    if isinstance(value, dict):
        return {k: report_precision(v) for k, v in value.items()}
    if isinstance(value, list):
        return [report_precision(v) for v in value]
    return round(value, 9) if isinstance(value, float) else value


def export(data, catalog, cases, aux, report, sensitivity):
    for key, v in data.items():
        yield "data/" + key + ".csv", as_csv(v)
    yield "data/sensitivity.csv", as_csv(sensitivity)
    memory = memory_table(data["runs"])
    yield "data/memory.csv", as_csv(memory)
    yield "data/auxiliary.csv", as_csv(aux)
    yield "data/overlap.csv", as_csv(coverage(cases))
    yield (
        "data/prompts.jsonl",
        "".join(
            json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            + "\n"
            for item in prompt_table(data, catalog, cases)
        ).encode(),
    )
    yield (
        "data/review.json",
        (
            json.dumps(
                report_precision(report),
                indent=2,
                sort_keys=True,
                allow_nan=False,
                ensure_ascii=False,
            )
            + "\n"
        ).encode(),
    )
    yield "catalogue.md", catalogue(data, aux)
    yield "data/reader.js", js_data(data, catalog, aux, memory)
