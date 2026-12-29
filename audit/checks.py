"""Cross-check target labels from prompt text, splits and the published comparisons."""

from __future__ import annotations

import re
from collections import defaultdict
from statistics import mean, median, stdev

from events import match
from integrity import BASE, read, require
from reconcile import Q


def infer_target(text):
    """Do not read the generated target or reference implementation."""
    if "warehouse starts" in text or "仓库原有" in text:
        initial, outflow, change = map(int, re.findall(r"\d+", text))
        received = "receives" in text or "入库" in text
        return str(initial - outflow + (change if received else -change))
    order = re.search(r"(?:for order|请找到订单) (\d{6})", text)
    if order:
        result = re.findall("^" + order[1] + r" \| (\d{6})", text, flags=re.M)
    elif " | " in text and "<|im_start|>" in text:
        team = re.search(r"(?:Team|当前值班组为) ([A-Za-z]+)", text)
        result = [
            ticket
            for group, ticket in re.findall(
                r"^([A-Za-z]+) \| (?:pending|待处理) \| (\d{6})", text, flags=re.M
            )
            if not team or group == team[1]
        ]
    elif "Return only JSON" in text:
        result = re.findall(r"ID (\d+) was", text)
    else:
        result = re.findall(
            r"(?:待处理工单 |待办事项编号：|Open case #|Pending ticket |Ticket |(?<!closed )ticket |工单编号 |Support ticket ID )(\d+)",
            text,
        )
    require(len(result) == 1, "cannot uniquely recover target for " + text[-100:])
    return result[0]


def overlap(catalog, cases, data):
    for q in catalog.values():
        if q["target"] is not None:
            match(infer_target(q["value"]), q["target"], q["prompt_sha256"] + " label")
    used = defaultdict(set)
    for (_, kind), values in cases.items():
        used[kind].update(values)
    for a, b in [("timed", "warm"), ("timed", "quality"), ("quality", "warm")]:
        require(not (used[a] & used[b]), a + " vs " + b + " exact-input overlap")
    match(len(used["timed"]), 3824, "timed unique inputs")
    match(len(used["quality"]), 128, "quality unique inputs")
    match(len(used["warm"]), 272, "warm unique inputs")
    index = {x["batch"]: x for x in data["batches"]}
    for e in data["requests"]:
        b = index[e["batch"]]
        sid = b["run"][:3]
        if sid in ("E20", "E21", "E31", "E32", "E33", "E01"):
            used[sid + "-" + b["bank"]].add(e["prompt_sha256"])
    for sid in ("E20", "E21"):
        a, b = [used[sid + "-" + k] for k in ("search", "holdout")]
        require(len(a) == 256 and len(b) == 512 and not a & b, sid + " not held out")
        require(
            not {catalog[q]["target"] for q in a} & {catalog[q]["target"] for q in b},
            sid + " IDs",
        )
    for sid in ("E31", "E32"):
        a, b, c, d = [used[sid + "-" + k] for k in ("fit1", "fit2", "test1", "test2")]
        union = a | b | c | d
        require(
            len(union) == 320 and len(a | b) == 128 and len(c | d) == 192,
            sid + " fit/test",
        )
        require(
            len({catalog[h]["target"] for h in union}) == 320, sid + " reused target"
        )
    for k in ("test1", "test2"):
        match(used["E31-" + k], used["E32-" + k], k + " model reuse")
        match(used["E31-" + k], used["E33-" + k], k + " followup reuse")
    require(len(used["E01-tune"] | used["E01-holdout"]) == 128, "early holdout")
    return {
        "unique_timed": len(used["timed"]),
        "unique_warm": len(used["warm"]),
        "unique_probes": len(used["quality"]),
        "unique_labeled": sum(x["target"] is not None for x in catalog.values()),
        "timed_labeled": sum(e["correct"] is not None for e in data["requests"]),
        "unique_timed_labeled": sum(
            catalog[k]["target"] is not None for k in used["timed"]
        ),
    }


def spread(cal):
    def cv(x):
        return stdev(x) / mean(x) * 100

    center = median(cal)
    far = max(range(3), key=lambda j: abs(cal[j] - center))
    other = cal[:far] + cal[far + 1 :]
    chosen = other if 100 * abs(cal[far] / center - 1) >= max(5, 4 * cv(other)) else cal
    return max(0.6, 2 * cv(chosen)), max(0.6, 2 * cv(cal))


def quality_veto(qa, qb):
    def quality_index(rows):
        return {(v["split"], v["idx"]): v for v in rows if v["field"] == "answers"}

    a, b = quality_index(qa), quality_index(qb)
    require(a.keys() == b.keys() and a, "quality pair mismatch")
    veto = False
    for split in {s for s, _ in a}:
        for x in (a, b):
            veto |= mean(v["strict"] for (s, _), v in x.items() if s == split) < 0.5
    new = sum(any(a[k][m] and not b[k][m] for m in ("strict", "numeric")) for k in a)
    return veto or new > 0, new


def fixed_decisions(i, s, bs, quality, runs):
    engine = i == 1
    primary = "tune" if engine else "main"
    base = [bs[r["visit"], primary]["tps"] for r in runs[:3]]
    threshold, all_threshold = spread(base)
    match(threshold, s["noise_pct"], "calibration")
    result = {}
    for candidate in ("B", "C") if i >= 4 else ("B",):
        published = s["contrasts"][candidate] if i >= 4 else s
        pairs = []
        veto = False
        new = 0
        for k in "12":
            a, b = (
                ("final-a" + k, "final-b" + k) if engine else ("A" + k, candidate + k)
            )
            if not engine:
                miss, extra = quality_veto(quality[a], quality[b])
                veto |= miss
                new += extra
            else:
                allowed = set.intersection(
                    *[
                        {v["idx"] for v in quality[r["visit"]] if not v["strict"]}
                        for r in runs[:3]
                    ]
                )
                veto |= any(
                    not t["strict"] and t["idx"] not in allowed
                    for x in (a, b)
                    for t in quality[x]
                )
            gain = {}
            for label in published["gain_pct"]:
                x, y = bs[a, label], bs[b, label]
                match(x["input_digest"], y["input_digest"], "paired inputs")
                ratio = y["tps"] / x["tps"]
                gain[label] = (ratio - 1) * 100
                veto |= ratio <= 1 if label == primary else ratio < 0.95
                veto |= y["ttft_p95_ms"] > 1.15 * x["ttft_p95_ms"]
                if engine:
                    veto |= max(x["tpot_p95_ms"], y["tpot_p95_ms"]) > 20
                    if label == primary:
                        veto |= (
                            max(x["ttft_p95_ms"], y["ttft_p95_ms"])
                            > s["ttft_budget_ms"]
                        )
                else:
                    veto |= y["tpot_p95_ms"] > 1.10 * x["tpot_p95_ms"]
            pairs.append(gain)
        gains = {label: mean(p[label] for p in pairs) for label in pairs[0]}
        for label, value in gains.items():
            match(value, published["gain_pct"][label], "paired gain")
        passed = not veto and gains[primary] > threshold
        match(passed, not published["vetoes"], "decision")
        if i >= 4:
            match(passed, published["passed"], "scale decision")
        if i < 4:
            match(passed, s["recommendation"] != s["root"], "early choice")
        result[candidate] = {
            "gains": gains,
            "main": gains[primary],
            "pairs": [p[primary] for p in pairs],
            "threshold": threshold,
            "threshold_all": all_threshold,
            "passed": passed,
            "passed_all": not veto and gains[primary] > all_threshold,
            "new_errors": new,
            "vetoes": published["vetoes"],
        }
    return result


def timely_at(events, deadline):
    return sum(row["correct"] == 1 and row["latency_ms"] <= deadline for row in events)


def sensitivity(batches, by_id):
    output = []
    for x in batches:
        if x["slo_ms"] is None:
            continue
        rows = by_id[x["batch"]]
        grid = (
            (150, 175, 200, 225, 250, 275, 300)
            if x["slo_ms"] == 200
            else (400, 450, 475, 500, 525, 550, 575, 600)
        )
        for d in grid:
            good = timely_at(rows, d)
            paced = x["rate"] is not None
            mark = None
            if paced:
                mark = (
                    100 * x["correct"] >= 97 * x["n"]
                    and x["p95_ms"] <= d
                    and 100 * good >= 95 * x["n"]
                )
                if x["slo_ms"] == d:
                    match(mark, x["rate_pass"], x["batch"] + " original deadline")
            output.append(
                {
                    "study": x["run"][:3],
                    "batch": x["batch"],
                    "visit": x["visit"],
                    "load": x["load"],
                    "offered_rps": x["rate"],
                    "deadline_ms": d,
                    "original": int(d == x["slo_ms"]),
                    "n": x["n"],
                    "correct": x["correct"],
                    "timely_correct": good,
                    "goodput": good / x["accounted_s"],
                    "p95_ms": x["p95_ms"],
                    "p95_within": x["p95_ms"] <= d,
                    "rate_pass": mark,
                    "timely_margin": good - ((95 * x["n"] + 99) // 100)
                    if paced
                    else None,
                }
            )
    return output


def monotone_choice(rows):
    rates = sorted({b["rate"] for b in rows})
    result = None
    for rate in rates:
        pair = [x for x in rows if x["rate"] == rate]
        require(len(pair) == 2, "incomplete rate pair")
        if not all(t["rate_pass"] for t in pair):
            break
        result = rate
    return result


def overview(data, sums):
    runs = data["runs"]
    batches = data["batches"]
    rows = defaultdict(list)
    for e in data["requests"]:
        rows[e["batch"]].append(e)
    idx = {x["batch"]: x for x in batches}
    require(len(idx) == len(batches) and rows.keys() == idx.keys(), "request join")
    q = defaultdict(list)
    for x in data["probes"]:
        q[x["run"]].append(x)
    decisions = {}

    def failed(x):
        return {t["prompt_sha256"] for t in rows[x["batch"]] if t["correct"] == 0}

    def same_items(x, y):
        require(
            {e["prompt_sha256"] for e in rows[x["batch"]]}
            == {e["prompt_sha256"] for e in rows[y["batch"]]},
            "unmatched items",
        )

    for i, group in enumerate(data["studies"], 1):
        sid = group["study"]
        s = sums[sid]
        subset = [x for x in batches if x["run"].startswith(sid + "-")]
        b = {(x["visit"], x["load"]): x for x in subset}
        require(len(subset) == len(b), sid + " ambiguous batch names")
        trials = [r for r in runs if r["study"] == sid]
        r = {x["visit"]: x for x in trials}
        details = {}
        if i <= 10:
            qa = {v: q[t["run"]] for v, t in r.items()}
            details = fixed_decisions(i, s, b, qa, trials)
        elif i in (16, 17):
            paired = []
            for j in "12":
                a, g, x, y = [b[arm + j, "tickets"] for arm in "RGXY"]
                for t in (g, x, y):
                    same_items(a, t)
                on = g["correct_rps"] / a["correct_rps"] - 1
                off = y["correct_rps"] / x["correct_rps"] - 1
                hit_delta = g["hit_share"] - a["hit_share"]
                delay = g["p95_ms"] / a["p95_ms"] - 1
                ok = (
                    on >= 0.05
                    and off <= on - 0.05
                    and hit_delta >= 0.1
                    and delay <= 0.1
                    and not (failed(g) - failed(a))
                    and min(t["correct"] / t["n"] for t in (a, g)) >= 0.95
                )
                paired.append(
                    {
                        "on": on,
                        "off": off,
                        "hit_delta": hit_delta,
                        "p95_delta": delay,
                        "passed": ok,
                    }
                )
            passed = all(t["passed"] for t in paired)
            match(passed, s["passed"], sid + " prefix outcome")
            details = {"pairs": paired, "passed": passed}
        elif i in (20, 21):

            def rank(cap, b=b):
                pool = [b[x, cap] for x in ("S1", "S2")]
                return (
                    min(t["correct"] / t["n"] for t in pool) < 0.98,
                    -min(t["goodput"] for t in pool),
                    max(t["p95_ms"] for t in pool),
                    int(cap),
                )

            pick = min(("8", "4"), key=rank)
            match(int(pick), s["winner"], sid + " chosen cap")
            ok = not rank(pick)[0] and rank(pick)[1] < rank("16")[1]
            pairs = []
            for j in ("H1", "H2"):
                x, y = b[j, "16"], b[j, pick]
                same_items(x, y)
                ok &= (
                    y["goodput"] - x["goodput"] >= 5
                    and y["p95_ms"] <= 200
                    and y["correct"] / y["n"] >= 0.98
                    and x["correct"] - y["correct"] <= 0.01 * x["n"]
                )
                pairs.append(
                    {
                        "added": y["goodput"] - x["goodput"],
                        "new_errors": len(failed(y) - failed(x)),
                        "p95_change": y["p95_ms"] / x["p95_ms"] - 1,
                    }
                )
            match(ok, s["passed"], sid + " cap checks")
            details = {"winner": pick, "passed": ok, "pairs": pairs}
        elif i in (22, 23, 24, 25, 26, 30):
            route = [t for t in subset if t["load"] == "route"]
            eligible = group["peak_gib"] < 24 and all(
                x["correct"] >= x["n"] * 0.97
                and x["p95_ms"] <= 500
                and x["goodput"] > 0
                for x in route
            )
            details = {"screen_pass": eligible if i in (25, 26) else None}
        elif i == 29:
            pairs = []
            for j in "12":
                a, y = "A" + j, "B" + j
                same_items(b[a, "route"], b[y, "route"])
                saved = r[a]["peak_mib"] - r[y]["peak_mib"]
                lost = failed(b[y, "route"]) - failed(b[a, "route"])
                pairs.append(
                    {
                        "saved_mib": saved,
                        "fraction": saved / r[a]["peak_mib"],
                        "tps_delta": b[y, "batch"]["tps"] / b[a, "batch"]["tps"] - 1,
                        "passed": saved >= 1024 and not lost,
                    }
                )
            ok = all(x["passed"] for x in pairs)
            match(ok, s["passed"], "repack checks")
            match(
                mean(x["fraction"] for x in pairs),
                s["mean_reduction"],
                "repack reduction",
            )
            details = {"pairs": pairs, "passed": ok}
        elif i in (31, 32):
            fitted = [t for t in subset if t["visit"] == "fit"]
            test = [t for t in subset if t["visit"] == "test"]
            pick = monotone_choice(fitted)
            match(pick, s["selection"]["selected"], sid + " continuous rate")
            held = [t for t in test if t["rate"] == pick]
            confirmed = (
                pick
                if pick and len(held) == 2 and all(x["rate_pass"] for x in held)
                else None
            )
            match(confirmed, s["confirmed"], sid + " held-out rate")
            for j in ("test1", "test2"):
                if i == 32:
                    same_items(b["test", j + "-2"], b["test", j + "-4"])
            details = {"selected": pick, "confirmed": confirmed}
        elif i == 33:
            pairs = []
            for j in "12":
                a, y = b["A" + j, "6"], b["B" + j, "6"]
                same_items(a, y)
                reduction = 1 - y["p95_ms"] / a["p95_ms"]
                extra = y["warm_s"] - a["warm_s"]
                total = extra + y["elapsed_s"] - a["elapsed_s"]
                ok = (
                    reduction >= 0.20
                    and extra <= 4
                    and y["rate_pass"]
                    and not (failed(y) - failed(a))
                )
                pairs.append(
                    {
                        "cut": reduction,
                        "extra_warm_s": extra,
                        "combined_delta_s": total,
                        "passed": ok,
                    }
                )
            ok = all(x["passed"] for x in pairs)
            match(ok, s["passed"], "warm check")
            match(mean(x["cut"] for x in pairs), s["mean_cut"], "warm cut")
            through = monotone_choice([t for t in subset if t["visit"][0] == "B"])
            match(through, s["observed_through"], "warm additional rates")
            details = {"pairs": pairs, "passed": ok, "observed_through": through}
        if details:
            decisions[sid] = details
    require(
        not any(decisions[t]["screen_pass"] for t in ("E25", "E26")),
        "32B candidate would require a separate held-out test",
    )
    for sid in ("E04", "E05", "E06", "E07", "E08", "E09", "E10"):
        for pick in decisions[sid].values():
            require(
                pick["passed"] == pick["passed_all"],
                "sensitivity to calibration filter",
            )
    return decisions, sensitivity(batches, rows)


def budget(data):
    def size(key):
        return (
            sum(
                d["bytes"]
                for f, d in Q[key]["files"].items()
                if f.endswith(".safetensors")
            )
            / 2**20
        )

    def highest(sid, loader=None):
        return max(
            r["peak_mib"]
            for r in data["runs"]
            if r["study"] == sid and (not loader or r["loader"] == loader)
        )

    prior = read(BASE / "rtx4090-quant/repack-72/manifest.json")["prior"]
    standard = (
        size("72-awq")
        + max(
            highest(s) - size(k)
            for s, k in zip(("E24", "E25", "E26"), ("32-g8", "32-g4", "32-awq"))
        )
        + 512
    )
    shapes = []
    for n in (32, 72):
        records = read(BASE / f"rtx4090-quant/proof-{n}/proof.json")["rows"]
        shapes.append(
            max((k + k // 128) * width // 2 for _, _, k, width, *_ in records)
        )
    extra = max(256, 2 * (shapes[1] - shapes[0]) / 2**20)
    optimized = size("72-awq") + highest("E29", "triton") - size("32-awq") + extra + 512
    for kind, estimate in [("standard", standard), ("optimized", optimized)]:
        match(estimate, prior[kind]["projected_mib"], kind + " estimate")
        match(estimate < 43520, prior[kind]["eligible"], kind + " eligibility")
    require(optimized < 43520 <= standard, "unexplained launch path")
    require(
        all(r["loader"] == "triton" for r in data["runs"] if r["size_b"] == "72"),
        "unreported 72B stock deployment",
    )
    windows = {}
    for key, sid, context, limit in (
        ("32-awq", "E26", "E27", 24576),
        ("72-awq", "E30", "E28", 43520),
    ):
        m = Q[key]
        inc = 4 * m["layers"] * m["kv_heads"] * m["head_size"]
        projections = {
            w: highest(sid) + max(512, 64 + inc * w / 2**20) - 512 + 768
            for w in (1024, 2048, 4096)
        }
        approved = max(w for w, mb in projections.items() if mb < limit)
        longest = max(
            int(b["load"])
            for b in data["batches"]
            if b["run"].startswith(context + "-")
        )
        match(approved, longest, key + " admitted window")
        windows[key] = {
            "approved": approved,
            "projected_mib": projections,
            "stop_mib": limit,
        }
    return {
        "stock_mib": standard,
        "tiled_mib": optimized,
        "stop_mib": 43520,
        "windows": windows,
    }
