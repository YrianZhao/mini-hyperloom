"""Join raw events to the original release, without calling any original report or judge."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import fsum

from events import SRC, batch_replay, grade_probes, load_rows, match
from integrity import (
    BASE,
    PREFLIGHT,
    PROOFS,
    check_coverage,
    digest,
    read,
    require,
    sha,
)

BF = read(SRC / "scale/models.json")
Q = read(SRC / "quant/models.json")
Q["14-fp16"] = BF["14"]
EXPECTED = {
    "starts": 171,
    "batches": 433,
    "timed": 66856,
    "warmup": 7212,
    "separate_quality": 11268,
    "timed_output_tokens": 1282224,
}
TZ = timezone(timedelta(hours=8))


def localtime(manifest):
    stamp = datetime.fromisoformat(manifest["start"])
    require(stamp.tzinfo is not None, "start time must include zone")
    return stamp.astimezone(TZ)


def device_info(m, devs):
    checks = m["preflight"]
    require(
        len(checks) == 3
        and all(
            t["name"] == "NVIDIA GeForce RTX 4090"
            and t["total_mib"] == 49140
            and 0 <= t["used_mib"] <= 16
            and t["util_pct"] == 0
            for t in checks
        ),
        "GPU preflight",
    )
    tag = m.get("device_tag")
    require(tag is None or tag in devs, "unknown device tag")
    return devs.get(tag, "未标记")


def release_check(row, i, run):
    require(0 <= row["post_mib"] <= 16 and row["wall_s"] > 0, run + " exit")
    if i != 1:
        require(
            0 <= row["pre_mib"] <= 16
            and row["port_released"] is True
            and row["monitor_samples"] >= 2
            and 0 < row["ready_s"] < row["wall_s"],
            run + " HTTP exit",
        )
    if i >= 4:
        require(
            row["group_released"] is True and row["shutdown_warning"] is False,
            run + " process group",
        )
    if "device" in row:
        match(max(x[1] for x in row["device"]), row["peak_mib"], run + " peak sample")
        require(
            all(a[0] < b[0] for a, b in zip(row["device"], row["device"][1:])),
            run + " sampling order",
        )


def validate_visit(i, r, s, m, run):
    match(r["tag"], s["tag"], run + " tag")
    match(r.get("visit"), s.get("visit"), run + " visit")
    match(r["surface"], digest(m["contract"]), run + " measurement identity")
    if i > 1:
        recorded = s.get("raw_sha256") or s["sha256"]
        match(digest(r), recorded, run + " row identity")
    for key in (
        "wall_s",
        "ready_s",
        "peak_mib",
        "config",
        "effective",
        "key",
        "post_mib",
    ):
        if key in s:
            match(r[key], s[key], run + " " + key)
    if i == 29:
        require(
            (r["visit"], r["tag"], r["load"]["impl"])
            in {
                ("A1", "S1", "vllm"),
                ("B1", "S1", "triton"),
                ("B2", "S2", "triton"),
                ("A2", "S2", "vllm"),
            },
            run + " paired loader",
        )
    if i >= 28 and i != 29:
        require(r["load"]["impl"] == "triton", run + " loader")
    release_check(r, i, run)


def run_summary(i, study, m, raw, s, run_id, lineno, line, batches, probes):
    eff = raw.get("effective", {})
    cfg = raw.get("config", raw.get("key"))
    if i == 1:
        knobs = [int(x) for x in cfg.split("x")]
        eff = {
            "max_num_seqs": knobs[0],
            "max_num_batched_tokens": knobs[1],
            "max_model_len": 512,
            "dtype": "bfloat16",
            "eager": True,
            "prefix": False,
            "kv_bytes": m["contract"]["engine"]["kv_cache_memory_bytes"],
            "tp": 1,
            "torch": raw["torch"],
            "cuda": raw["cuda"],
        }
    load = raw.get("load", {})
    elapsed = fsum(b["elapsed_s"] for b in batches)
    accounted = fsum(b["accounted_s"] + (b["warm_s"] or 0) for b in batches)
    require(0 < accounted <= raw["wall_s"] + 0.001, run_id + " interval accounting")
    if load:
        require(
            load["restored"] is True
            and sum(load["calls"].values()) == 4 * eff["layers"],
            run_id + " missing projections",
        )
        start, end = load["start_us"], load["end_us"]
        points = raw["device"]
        match(len(points), raw["monitor_samples"], run_id + " retained curve")
        match((end - start) / 1e6, s["load_s"], run_id + " loading time")
        match(
            max(v for t, v in points if start <= t <= end),
            s["load_peak_mib"],
            run_id + " load peak",
        )
        match(
            max(v for t, v in points if t > end),
            s["after_load_mib"],
            run_id + " after load peak",
        )
        match(
            max(v for t, v in points if t >= raw["ready_s"] * 1e6),
            s["serving_mib"],
            run_id + " serving peak",
        )
    return {
        "study": study["study"],
        "run": run_id,
        "visit": raw.get("visit", raw["tag"]),
        "tag": raw["tag"],
        "size_b": study["size_b"],
        "device": study["device"],
        "setting": cfg,
        "loader": load.get("impl"),
        "dtype": eff["dtype"].replace("torch.", ""),
        "quantization": eff.get("quantization"),
        "graph": "eager" if eff["eager"] else eff.get("mode"),
        "prefix": eff["prefix"],
        "tp": eff["tp"],
        "max_seqs": eff["max_num_seqs"],
        "max_tokens": eff["max_num_batched_tokens"],
        "model_len": eff["max_model_len"],
        "kv_mib": eff["kv_bytes"] / 2**20,
        "torch": eff["torch"],
        "cuda": eff["cuda"],
        "batch_n": len(batches),
        "batch_order": " ".join(b["load"] for b in batches),
        "timed": sum(b["n"] for b in batches),
        "warmup": sum(b["warmup"] for b in batches),
        "quality": len(probes),
        "strict_ok": sum(q["strict"] for q in probes) if probes else None,
        "batch_s": elapsed,
        "wall_s": raw["wall_s"],
        "ready_s": raw.get("ready_s"),
        "load_s": s.get("load_s"),
        "load_peak_mib": s.get("load_peak_mib"),
        "after_load_mib": s.get("after_load_mib"),
        "serving_mib": s.get("serving_mib"),
        "pre_mib": raw.get("pre_mib"),
        "peak_mib": raw["peak_mib"],
        "post_mib": raw["post_mib"],
        "monitor_n": raw.get("monitor_samples"),
        "curve_n": len(raw.get("device", [])),
        "port_released": raw.get("port_released"),
        "group_released": raw.get("group_released"),
        "shutdown_warning": raw.get("shutdown_warning"),
        "raw": study["raw"],
        "line": lineno,
        "line_sha256": sha(line),
        "surface": raw["surface"],
    }


def compare_ledger(study, old):
    match(study["raw"], "artifacts/" + old["trace"], "ledger name")
    for num in (
        "request_batch_s",
        "visit_wall_s",
        "peak_gib",
        "max_post_mib",
        *EXPECTED,
    ):
        match(study[num], float(old[num]), study["study"] + " ledger " + num)
    match(study["generation"], old["generation"], "ledger sampling")


def read_experiments():
    with (BASE / "experiments.csv").open(encoding="utf-8-sig", newline="") as f:
        ledger = list(csv.DictReader(f))
    paths = [r["trace"].rsplit("/", 1)[0] for r in ledger]
    check_coverage(paths)
    devices = {
        read(BASE / "rtx4090-scale/1.5/manifest.json")["device_tag"]: "主机 1",
        read(BASE / "rtx4090-replica/1.5/manifest.json")["device_tag"]: "主机 2",
    }
    require(len(devices) == 2, "duplicate hosts")
    timeline = defaultdict(list)
    data = {
        k: [] for k in ("studies", "runs", "batches", "requests", "probes", "warm_rows")
    }
    catalog = {}
    case_sets = defaultdict(set)
    summaries = {}
    for i, (k, old) in enumerate(zip(paths, ledger), 1):
        source = BASE / k
        m = read(source / "manifest.json")
        summary = read(source / "summary.json")
        rows = (source / "rounds.jsonl").read_bytes().splitlines()
        sid = f"E{i:02}"
        summaries[sid] = summary
        size = old["size_b"]
        profile = json.loads(rows[0]).get("key")
        card = Q[profile] if profile else BF[size]
        require(
            f"-{size}B-" in card["repository"]
            and (profile is None or profile.startswith(size + "-")),
            sid + " size",
        )
        if i <= 3:
            match(
                m["contract"]["files"]["model.safetensors"],
                card["files"]["model.safetensors"]["sha256"],
                sid + " checkpoint",
            )
        device = device_info(m, devices)
        start = localtime(m)
        require((i <= 3) == (device == "未标记"), sid + " label coverage")
        require(len(rows) == len(summary["rounds"]) > 0, sid + " summary visit count")
        study = {
            "study": sid,
            "series": k,
            "mode": m["mode"],
            "size_b": size,
            "profile": profile or size + "-bf16",
            "repository": card["repository"],
            "revision": card["revision"],
            "identity_source": "weights match" if i <= 3 else "catalog",
            "device": device,
            "start_utc": m["start"],
            "start_cn": start.isoformat(),
            "driver": m["preflight"][0]["driver"],
            "python": m.get("python"),
            "vllm": m["versions"]["vllm"] if "versions" in m else m["contract"]["vllm"],
            "raw": "artifacts/" + k + "/rounds.jsonl",
        }
        runs = []
        visits = set()
        kinds = set()
        for lineno, (line, s) in enumerate(zip(rows, summary["rounds"]), 1):
            r = json.loads(line)
            run_id = f"{sid}-R{lineno:02}"
            visit = r.get("visit", r["tag"])
            require(visit not in visits, run_id + " duplicate visit")
            visits.add(visit)
            validate_visit(i, r, s, m, run_id)
            probes = grade_probes(i, r, s, run_id, catalog)
            data["probes"].extend(probes)
            case_sets[(sid, "quality")].update(x["prompt_sha256"] for x in probes)
            batches = []
            for label, b, old_stats in load_rows(r, s, i):
                stats, events, warm_rows, warm_keys = batch_replay(
                    i, run_id, label, b, old_stats, r, m["contract"], catalog
                )
                kinds.add("fixed" if stats["correct"] is None else "natural")
                case_sets[(sid, "timed")].update(x["prompt_sha256"] for x in events)
                case_sets[(sid, "warm")].update(warm_keys)
                batches.append(stats)
                data["requests"].extend(events)
                data["warm_rows"].extend(warm_rows)
            data["batches"].extend(batches)
            runs.append(
                run_summary(i, study, m, r, s, run_id, lineno, line, batches, probes)
            )
        data["runs"].extend(runs)
        study.update(
            generation=next(iter(kinds)) if len(kinds) == 1 else "mixed",
            starts=len(runs),
            batches=sum(u["batch_n"] for u in runs),
            timed=sum(u["timed"] for u in runs),
            unique_inputs=len(case_sets[(sid, "timed")]),
            warmup=sum(u["warmup"] for u in runs),
            separate_quality=sum(u["quality"] for u in runs),
            timed_output_tokens=sum(
                z["output_tokens"]
                for z in data["batches"]
                if z["run"].startswith(sid + "-")
            ),
            request_batch_s=fsum(u["batch_s"] for u in runs),
            visit_wall_s=fsum(u["wall_s"] for u in runs),
            peak_gib=max(u["peak_mib"] for u in runs) / 1024,
            max_post_mib=max(u["post_mib"] for u in runs),
            visits=" ".join(u["visit"] for u in runs),
        )
        compare_ledger(study, old)
        if device in devices.values():
            timeline[device].append((start, study["visit_wall_s"], sid))
        if i > 1:
            for metric, key in (
                ("completed", "timed"),
                ("warmup" if i >= 22 else "warm_requests", "warmup"),
                ("quality_checks", "separate_quality"),
                ("output_tokens", "timed_output_tokens"),
            ):
                if metric in summary or key != "timed_output_tokens":
                    match(study[key], summary.get(metric, 0), sid + " " + metric)
        data["studies"].append(study)
    for col, expected in EXPECTED.items():
        match(sum(q[col] for q in data["studies"]), expected, col)
    aux = auxiliary(devices, timeline)
    for host, intervals in timeline.items():
        items = sorted(intervals)
        for (a, duration, x), (b, _, y) in zip(items, items[1:]):
            require(
                a + timedelta(seconds=duration) <= b,
                host + " minimum study spans overlap: " + x + " " + y,
            )
    return data, catalog, case_sets, summaries, aux


def auxiliary(devices, timeline):
    """Inventory diagnostic, non-timing and offline evidence. Never add to the ledger."""
    out = []

    def add(category, case, source, n, unit, note, row=None, m=None, host=None):
        row = row or {}
        out.append(
            {
                "aux": f"X{len(out) + 1:02}",
                "category": category,
                "case": case,
                "start_cn": localtime(m).isoformat() if m else None,
                "device": host,
                "observations": n,
                "unit": unit,
                "note": note,
                "wall_s": row.get("wall_s"),
                "peak_mib": row.get("peak_mib"),
                "post_mib": row.get("post_mib"),
                "group_released": row.get("group_released"),
                "port_released": row.get("port_released"),
                "raw": "artifacts/" + source,
            }
        )

    shut = "rtx4090-scale/shutdown.json"
    trials = read(BASE / shut)
    match(
        [x["shutdown_warning"] for x in trials], [True, False], "shutdown diagnostics"
    )
    for i, t in enumerate(trials):
        require(
            len(t["format_smoke"]) == t["completed"] == 2
            and t["port_released"]
            and t["post_mib"] <= 16,
            "shutdown recovery",
        )
        add(
            "关停排障",
            "0.5B · " + ("修复前" if i == 0 else "修复后"),
            shut,
            2,
            "回复",
            "有退出警告，已归还端口" if i == 0 else "无退出警告，进程组与端口均已释放",
            t,
        )
    for group in sorted(PREFLIGHT | PROOFS):
        path = BASE / group
        m = read(path / "manifest.json")
        dev = device_info(m, devices)
        if group in PREFLIGHT:
            one = (path / "rounds.jsonl").read_text().splitlines()
            match(len(one), 1, "smoke records")
            row = json.loads(one[0])
            release_check(row, 22, group)
            match(row["batches"], {"batch": 2, "route": 2}, "smoke")
            add(
                "量化预检",
                row["key"],
                group + "/rounds.jsonl",
                4,
                "请求",
                "2 条定长、2 条工单，只记完成数",
                row,
                m,
                dev,
            )
        else:
            row = read(path / "proof.json")
            layers = 64 if group.endswith("32") else 80
            require(
                row["released"] and row["group_released"] and row["post_mib"] <= 16,
                "proof cleanup",
            )
            require(
                len(row["tiny"]) == 4
                and len(row["rows"]) == 4 * layers
                and all(x[-2:] == [True, True] for x in row["tiny"] + row["rows"]),
                "failed layout test",
            )
            require(
                {(x[0], x[1]) for x in row["rows"]}
                == {
                    (i, k)
                    for i in range(layers)
                    for k in ("qkv", "gate_up", "down", "out")
                },
                "missing layout",
            )
            add(
                "分块重排比对",
                path.name,
                group + "/proof.json",
                4 * layers,
                "真实投影",
                "另有 4 个小形状。每项两种张量比对均一致",
                row,
                m,
                dev,
            )
        match(row["surface"], digest(m["contract"]), group + " identity")
        timeline[dev].append((localtime(m), row["wall_s"], group))
    storage = BASE / "rtx4090-quant/storage"
    match({f.stem for f in storage.glob("*.json")}, set(Q), "all storage profiles")
    for key, model in sorted(Q.items()):
        fn = storage / (key + ".json")
        x = read(fn)
        files = {k: v for k, v in model["files"].items() if k.endswith(".safetensors")}
        match(x["key"], key, "storage profile")
        match(x["revision"], model["revision"], key + " storage revision")
        match(set(x["headers"]), set(files), key + " shards")
        total = sum(x["sizes"].values()) + sum(
            h["bytes"] for h in x["headers"].values()
        )
        match(total, sum(f["bytes"] for f in files.values()), key + " file size")
        add(
            "权重头部核算",
            key,
            fn.relative_to(BASE).as_posix(),
            len(files),
            "分片",
            f"张量与头部共 {total:,} 字节，与固定文件目录一致",
        )
    return out
