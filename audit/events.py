"""Independent replay. Use the archived *stimulus generators*, none of the judges."""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from statistics import median

from integrity import ROOT, digest, read, require

from mini_hyperloom import spec
from mini_hyperloom.arrivals import inputs
from mini_hyperloom.concurrency import design as conc
from mini_hyperloom.field_check import design as fields
from mini_hyperloom.goodput import design as tickets
from mini_hyperloom.prefix import design as prefix
from mini_hyperloom.quant import long_inputs, workloads
from mini_hyperloom.scale import design as scale
from mini_hyperloom.serving import protocol as http

SRC = ROOT / "mini_hyperloom"
PINS = read(SRC / "quant/inputs.json")
DOC_PINS = read(SRC / "quant/documents.json")
ARR_PINS = read(SRC / "arrivals/inputs.json")


def match(value, expected, desc):
    ok = value == expected
    if isinstance(expected, float) and value is not None:
        ok = math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-9)
    require(
        ok, f"{desc}: computed {str(value)[:120]} vs archived {str(expected)[:120]}"
    )


def p95(v):
    return sorted(v)[(95 * len(v) + 99) // 100 - 1]


def document(item):
    if isinstance(item, dict):
        s = item.get("prompt", item.get("text"))
        require(s is not None, "unknown input format")
        return s, item.get("target")
    return item, None


def add_prompt(catalog, item):
    value, target = document(item)
    kind = "ids" if isinstance(value, list) else "text"
    code = digest(value)
    row = {"prompt_sha256": code, "kind": kind, "target": target, "value": value}
    require(
        catalog.setdefault(code, row) == row, "same input mapped to different targets"
    )
    return code


@lru_cache(None)
def bank_for(family, label, split, warm=False):
    if family == 1:
        return spec.prompts(label, warm)
    if family == 2:
        return http.inputs(label, warm)
    if family == 11:
        return tickets.cases(warm)
    if family == 16:
        # Prefix rows use the original ticket ID, not the sorted send position.
        return [
            dict(item, target=tickets.cases(warm)[idx]["target"])
            for idx, item in enumerate(prefix.jobs(warm))
        ]
    if family == 19:
        return [{"prompt": x[label], "target": x["target"]} for x in fields.cases(warm)]
    if family == 20:
        return conc.bank()["warm" if warm else split]
    if family == 22:
        return workloads.bank("warm" if warm else "pilot", label)
    if family == 27:
        return long_inputs.cases("warm" if warm else "probe", int(label))
    if family == 31:
        return inputs.prompts()["warm" if warm else split]
    raise ValueError("unknown workload family")


def bank_info(i, label, row, b, contract):
    split = None
    if i == 1:
        family = 1
    elif i <= 10:
        family = 2
    elif i in (16, 17):
        family = 16
    elif i <= 18:
        family = 11
    elif i == 19:
        family = 19
    elif i in (20, 21):
        family = 20
        split = "search" if row["tag"].startswith("S") else "holdout"
    elif i in (27, 28):
        family = 27
    elif i <= 30:
        family = 22
    else:
        family = 31
        split = b["bank"]
    items = bank_for(family, label, split)
    warm = bank_for(family, label, split, True)
    pin = None
    want = list(range(len(items)))
    if family == 1:
        check = digest(items)
        match(b["prompt_hash"], check, label)
        match(contract["inputs"][label], check, label)
    elif family in (2, 11, 16, 19, 20):
        prepared, initial = items, warm
        if family == 16:
            prepared = prefix.planned(row["tag"])
            want = [x["index"] for x in prepared]
            initial = prefix.jobs(True)
        if family == 19:
            prepared, initial = fields.requests(label), fields.requests(label, True)
        check = digest(prepared)
        match(b["hash"], check, label + " input")
        match(
            b.get(
                "warm_hash",
                contract["loads"][label]["warmup_hash"] if family == 2 else None,
            ),
            digest(initial),
            label + " warm input",
        )
    else:
        if family == 22:
            pin = PINS["pilot"][label]
            init = PINS["warm"][label]
            if "inputs" in contract:
                match(
                    digest(items),
                    contract["inputs"]["pilot"][label]["text_or_ids"],
                    "pilot bank",
                )
            if label in ("serial", "batch"):
                match(digest(items), pin["ids"], "direct IDs")
                match(digest(warm), init["ids"], "warm IDs")
        elif family == 27:
            if "prompts" in contract:
                match(
                    digest(items), contract["prompts"]["probe"][label], "document bank"
                )
                match(digest(warm), contract["prompts"]["warm"][label], "document warm")
            pin = DOC_PINS["probe"][label]
            init = DOC_PINS["warm"][label]
        else:
            if "inputs" in contract:
                match(digest(inputs.prompts()), contract["inputs"], "arrival bank")
            pin = ARR_PINS[split]
            init = ARR_PINS["warm"]
        check = pin["ids"]
        match(b["encoded"], check, "encoded input")
        match(b["warm_encoded"], init["ids"], "warm encoded input")
    match(len(warm), contract["warmup"] if i == 1 else b["warm_n"], label + " warm n")
    ids = [x[0] for x in b["samples"]]
    # Engine emits in completion order. For other non-prefix rows IDs may be sorted by the recorder.
    match(
        ids if family == 16 else sorted(ids),
        want,
        label + " missing or duplicated sample",
    )
    return items, warm, pin, split, check


def grade_probes(i, r, s, uid, catalog):
    out = []
    for field in ("answers", "plain"):
        if field not in r:
            continue
        data = r[field]
        if i == 1:
            data = {"engine": data}
        for split, answers in data.items():
            cases = (
                [
                    {"kind": "ticket", "target": a, "prompt": spec.question(a)}
                    for a in spec.answers()
                ]
                if i == 1
                else scale.probes(split)
            )
            require(len(cases) == len(answers) > 0, uid + " quality length")
            strict, value = [], []
            for pos, item in enumerate(cases):
                reply = answers[pos]
                target = item["target"]
                require(
                    isinstance(reply, str) and reply.strip(),
                    uid + " invalid quality reply",
                )
                text = reply.strip()
                if item["kind"] == "ticket":
                    passed = text == target
                else:
                    require(item["kind"] == "json", uid + " unknown format")
                    try:
                        passed = text.startswith("{") and json.loads(
                            text, object_pairs_hook=list
                        ) == [("id", target)]
                    except ValueError:
                        passed = False
                numeric = re.findall(r"\d+", text) == [target]
                if not passed:
                    strict.append(pos)
                if not numeric:
                    value.append(pos)
                out.append(
                    {
                        "run": uid,
                        "field": field,
                        "policy": "plain" if i <= 2 or field == "plain" else "regex",
                        "split": split,
                        "idx": pos,
                        "kind": item["kind"],
                        "prompt_sha256": add_prompt(catalog, item),
                        "target": target,
                        "answer": reply,
                        "strict": int(passed),
                        "numeric": int(numeric),
                    }
                )
            if i == 1:
                match(strict, s["miss"], uid + " misses")
                match(1 - len(strict) / len(cases), s["score"], uid + " score")
            else:
                old = s["quality" if field == "answers" else "plain"][split]
                match(strict, old["strict_miss"], uid + " strict errors")
                match(value, old["value_miss"], uid + " numeric errors")
                match(len(cases), old["n"], uid + " quality count")
                match(
                    1 - len(strict) / len(cases), old["score"], uid + " strict accuracy"
                )
                match(
                    1 - len(value) / len(cases),
                    old["value_score"],
                    uid + " numeric accuracy",
                )
    return out


def event(trace, pos, record, item, ms_limit, seconds, rate, code, token_len=None):
    """Raw signatures: engine, HTTP stream, natural reply, paced natural reply."""
    idx = record[0]
    sent = first = last = end = scheduled = awake = ttft = tpot = wait = http_ms = None
    target = reply = hit = timely = None
    prompt, want = document(item)
    if len(record) == 4:
        _, count, ttft, latency = record
        n_input = len(prompt)
        require(
            0 < ttft <= latency and count == 32 and want is None and not rate,
            trace + " engine timeline",
        )
        tpot = (latency - ttft) / (count - 1)
    else:
        n_input, count, sent = record[1:4]
        require(
            all(type(t) is int for t in record[:4]) and 0 < count <= 32 and n_input > 0,
            trace + " HTTP lengths",
        )
        if len(record) == 7:
            first, last, end = record[4:]
            require(
                want is None and count == 32 and sent < first <= last <= end,
                trace + " stream order",
            )
            ttft = (first - sent) / 1000
            tpot = (last - first) / ((count - 1) * 1000)
        else:
            require(len(record) in (6, 8) and want is not None, trace + " reply shape")
            end, reply = record[4:6]
            target = want
            require(
                isinstance(reply, str) and re.fullmatch(r"[0-9]{1,8}", reply),
                trace + " malformed numeric answer",
            )
            hit = int(reply == target)
            if len(record) == 8:
                scheduled, awake = record[6:]
                require(
                    rate
                    and scheduled == idx * 1000000 // rate
                    and scheduled <= awake <= sent
                    and awake - scheduled <= 100000,
                    trace + " pacing",
                )
                wait = (sent - scheduled) / 1000
        require(bool(rate) == (scheduled is not None), trace + " missing arrival time")
        require(0 <= sent < end <= round(seconds * 1e6), trace + " invalid timeline")
        http_ms = (end - sent) / 1000
        latency = (end - (sent if scheduled is None else scheduled)) / 1000
        if ms_limit is not None:
            timely = int(hit == 1 and latency <= ms_limit)
    if isinstance(prompt, list):
        match(n_input, len(prompt), trace + " length vs raw IDs")
    if token_len is not None:
        match(n_input, token_len, trace + " pinned length")
    return {
        "batch": trace,
        "pos": pos,
        "idx": idx,
        "prompt_sha256": code,
        "input_tokens": n_input,
        "output_tokens": count,
        "scheduled_us": scheduled,
        "awake_us": awake,
        "sent_us": sent,
        "first_us": first,
        "last_us": last,
        "end_us": end,
        "wait_ms": wait,
        "http_ms": http_ms,
        "latency_ms": latency,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "target": target,
        "answer": reply,
        "correct": hit,
        "slo_ms": ms_limit,
        "timely_correct": timely,
    }


def concurrency(events):
    if events[0]["sent_us"] is None:
        return None
    changes = []
    for e in events:
        changes.extend([(e["sent_us"], 1), (e["end_us"], -1)])
    active = peak = 0
    for _, delta in sorted(changes):
        active += delta
        require(active >= 0, "unmatched completion")
        peak = max(peak, active)
    require(not active, "unclosed request")
    return peak


def load_rows(r, s, i):
    if "workloads" in r:
        stats = s if i == 1 else s["loads"]
        raw = r["workloads"]
    elif "variants" in r:
        raw, stats = r["variants"], s["variants"]
    elif "batches" in r:
        raw, stats = r["batches"], s["batches"]
    else:
        raw, stats = {"tickets": r}, {"tickets": s}
    require(raw and (i == 1 or raw.keys() == stats.keys()), "summary workload coverage")
    for name, b in raw.items():
        yield name, b, stats[name]


def batch_replay(i, run, label, b, s, r, contract, catalog):
    name = run + "-" + label
    items, warm, pin, split, check = bank_info(i, label, r, b, contract)
    codes = [add_prompt(catalog, t) for t in items]
    warm_codes = [add_prompt(catalog, t) for t in warm]
    require(not set(codes).intersection(warm_codes), name + " warm/test overlap")
    requested = (
        contract["loads"][label]["concurrency"]
        if i <= 10
        else b.get("concurrency", b.get("limit", 8 if i >= 31 else 16))
    )
    rate = b.get("rate")
    slo = (
        200
        if 11 <= i <= 21 and i not in (16, 17)
        else (500 if label in ("route", "stock") or rate else None)
    )
    seconds = b["elapsed_s"] if i == 1 else b["elapsed_us"] / 1e6
    require(seconds > 0 and math.isfinite(seconds), name + " elapsed")
    rows = [
        event(
            name,
            pos,
            v,
            items[v[0]],
            slo,
            seconds,
            rate,
            codes[v[0]],
            pin["lengths"][v[0]] if pin else None,
        )
        for pos, v in enumerate(b["samples"])
    ]
    warm_rows = []
    if i == 33:
        require(
            [v[0] for v in b["warm_rows"]] == list(range(len(warm))), name + " warm IDs"
        )
        for pos, v in enumerate(b["warm_rows"]):
            paced = rate if r["tag"].startswith("B") else None
            warm_rows.append(
                event(
                    name,
                    pos,
                    v,
                    warm[pos],
                    None,
                    b["warm_us"] / 1e6,
                    paced,
                    warm_codes[pos],
                    ARR_PINS["warm"]["lengths"][pos],
                )
            )
        match(concurrency(warm_rows), s["warm_peak"], name + " warm concurrency")
    n = len(rows)
    peak = concurrency(rows)
    if i != 1:
        require(
            0 < peak <= requested and (rate or peak == requested), name + " concurrency"
        )
    queue = None
    if i != 1:
        q0, t0 = b["queue_before"]
        q1, t1 = b["queue_after"]
        require(
            q1 - q0 == n and 0 <= t0 <= t1 and math.isfinite(t1),
            name + " server accounting",
        )
        queue = (t1 - t0) * 1000 / n
    if "preemptions" in b:
        match(b["preemptions"], [0, 0], name + " preemption")
    inputs_list = [x["input_tokens"] for x in rows]
    outputs = [x["output_tokens"] for x in rows]
    net = sum(outputs)
    delays = [x["latency_ms"] for x in rows]
    wrong = sorted(x["idx"] for x in rows if x["correct"] == 0)
    correct = n - len(wrong) if rows[0]["target"] is not None else None
    late = sorted(x["idx"] for x in rows if slo and x["latency_ms"] > slo)
    good = sum(x["timely_correct"] for x in rows) if slo else None
    http_good = (
        sum(x["correct"] and x["http_ms"] <= slo for x in rows) if rate else None
    )
    order = b.get("order_us", 0)
    restore = b.get("restore_us", 0)
    wall = seconds + (order + restore) / 1e6
    hits = queries = ratio = None
    if i in (16, 17):
        hits, queries = [
            b["cache_after"][k] - b["cache_before"][k] for k in ("hits", "queries")
        ]
        require(
            0 <= hits <= queries
            and queries == (sum(inputs_list) if r["effective"]["prefix"] else 0),
            name + " hit count",
        )
        ratio = hits / queries if queries else None

    def tail(field):
        return p95([x[field] for x in rows]) if rows[0][field] is not None else None

    passed = (
        (p95(delays) <= 500 and 100 * correct >= 97 * n and 100 * good >= 95 * n)
        if rate
        else None
    )
    stats = {
        "batch": name,
        "run": run,
        "visit": r.get("visit", r["tag"]),
        "load": label,
        "bank": split
        or ("probe" if i in (27, 28) else "pilot" if 22 <= i <= 30 else label),
        "clock": "arrival" if rate else "engine" if i == 1 else "send",
        "rate": rate,
        "cap": requested,
        "peak_concurrency": peak,
        "warmup": len(warm),
        "warm_rows": len(warm_rows),
        "warm_s": b["warm_us"] / 1e6 if "warm_us" in b else None,
        "n": n,
        "unique_inputs": len(set(codes)),
        "input_min": min(inputs_list),
        "input_max": max(inputs_list),
        "output_tokens": net,
        "elapsed_s": seconds,
        "order_us": order if i in (16, 17) else None,
        "restore_us": restore if i in (16, 17) else None,
        "accounted_s": wall,
        "tps": net / wall,
        "rps": n / wall,
        "median_ms": median(delays),
        "p95_ms": p95(delays),
        "max_ms": max(delays),
        "ttft_p95_ms": tail("ttft_ms"),
        "tpot_p95_ms": tail("tpot_ms"),
        "http_p95_ms": tail("http_ms"),
        "wait_p95_ms": tail("wait_ms"),
        "queue_mean_ms": queue,
        "correct": correct,
        "correct_rps": None if correct is None else correct / wall,
        "slo_ms": slo,
        "timely_correct": good,
        "http_only_timely": http_good,
        "goodput": None if good is None else good / wall,
        "rate_pass": passed,
        "hits": hits,
        "queries": queries,
        "hit_share": ratio,
        "preemptions": b.get("preemptions", [None])[-1],
        "dispatch_none": b.get("dispatch", {}).get("NONE"),
        "dispatch_full": b.get("dispatch", {}).get("FULL"),
        "dispatch_piecewise": b.get("dispatch", {}).get("PIECEWISE"),
        "input_digest": check,
    }
    # Match like-for-like fields only. Short tickets use nearest-rank P50. Documents use the usual median.
    verify = {
        "n": n,
        "completed": n,
        "dropped": 0,
        "concurrency": peak,
        "peak_concurrency": peak,
        "in_flight": peak,
        "tps": stats["tps"],
        "rps": stats["rps"],
        "p95_ms": p95(delays),
        "e2e_ms": p95(delays),
        "ttft_ms": stats["ttft_p95_ms"],
        "tpot_ms": stats["tpot_p95_ms"],
        "max_ms": max(delays),
        "p50_ms": median(delays) if i in (27, 28) else sorted(delays)[(n - 1) // 2],
        "wait_p95_ms": tail("wait_ms"),
        "http_p95_ms": tail("http_ms"),
        "mean_server_queue_ms": queue,
        "mean_queue_ms": queue,
        "queue_ms": queue,
        "right": correct,
        "correct": correct,
        "n_right": correct,
        "correct_rps": stats["correct_rps"],
        "wrong": wrong,
        "late_ids": late,
        "late": len(late) if type(s.get("late")) is int else late,
        "on_time": good,
        "on_time_right": good,
        "http_only_on_time": http_good,
        "goodput": stats["goodput"],
        "passed": passed,
        "accuracy": correct / n if correct is not None else None,
        "seconds": wall,
        "elapsed_s": seconds,
        "elapsed_us": b.get("elapsed_us"),
        "hits": hits,
        "queries": queries,
        "hit_share": ratio if queries else 0.0,
        "mean_input": sum(inputs_list) / n,
        "mean_output": net / n,
        "min_input": min(inputs_list),
        "max_input": max(inputs_list),
        "input_range": [min(inputs_list), max(inputs_list)],
        "output_range": [min(outputs), max(outputs)],
        "output_tokens": net,
        "full": stats["dispatch_full"],
        "dispatch": b.get("dispatch"),
        "rate": rate,
        "bank": split,
        "limit": requested,
        "warm_us": b.get("warm_us"),
        "max_lag_ms": max(x["awake_us"] - x["scheduled_us"] for x in rows) / 1000
        if rate
        else None,
    }
    for key, val in verify.items():
        if key in s:
            match(val, s[key], name + " " + key)
    return stats, rows, warm_rows, set(warm_codes)
