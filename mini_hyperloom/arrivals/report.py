"""Reconstruct scheduled arrivals and show queue-inclusive and HTTP-only results."""

from ..quant.design import SLO_US
from ..quant.evidence import lines
from ..scale.tables import encode
from .design import RATES, name
from .inputs import prompts
from .runner import replay


def at_rate(groups, rate, phase):
    rows = [groups[f"{phase}{i}-{rate}"] for i in (1, 2)]
    return {
        "rate": rate,
        "phase": phase,
        "n": sum(x["n"] for x in rows),
        "right": sum(x["n_right"] for x in rows),
        "timely": sum(x["on_time"] for x in rows),
        "http_timely": sum(x["http_only_on_time"] for x in rows),
        "p95": [x["p95_ms"] for x in rows],
        "http": [x["http_p95_ms"] for x in rows],
        "wait": [x["wait_p95_ms"] for x in rows],
        "passed": all(x["passed"] for x in rows),
    }


def integrate(root):
    data, summary, rows, view = {}, [], [], {}
    for key, rates in RATES.items():
        folder = root / name(key)
        if not folder.exists():
            continue
        result = replay(root, key)
        data[name(key)] = result
        profiles = []
        for info, trace in zip(result["rounds"], lines(folder)):
            phase = trace["tag"]
            groups = info["batches"]
            for rate in rates:
                if f"{phase}1-{rate}" in groups:
                    profiles.append(at_rate(groups, rate, phase))
            for label, obs in groups.items():
                header = {
                    "study": name(key),
                    "profile": key,
                    "visit": phase,
                    "batch": label,
                }
                summary.append({**header, **obs, "row_sha256": info["sha256"]})
                raw = trace["batches"][label]
                qs = prompts()[obs["bank"]]
                for rid, ni, no, s, e, a, at, awake in raw["samples"]:
                    q = qs[rid]
                    rows.append(
                        {
                            **header,
                            "rate": obs["rate"],
                            "bank": obs["bank"],
                            "id": rid,
                            "input": ni,
                            "output": no,
                            "scheduled_us": at,
                            "wake_us": awake,
                            "sent_us": s,
                            "end_us": e,
                            "client_wait_us": s - at,
                            "http_us": e - s,
                            "total_us": e - at,
                            "lang": q["lang"],
                            "kind": q["kind"],
                            "expected": q["target"],
                            "answer": a,
                            "right": int(a == q["target"]),
                            "timely_correct": int(
                                a == q["target"] and e - at <= SLO_US
                            ),
                        }
                    )
        view[key] = {
            "profiles": profiles,
            "selection": result["selection"],
            "confirmed": result["confirmed"],
        }
    return (
        data,
        view,
        (
            {"arrivals.csv": encode(rows), "arrival_summary.csv": encode(summary)}
            if rows
            else {}
        ),
    )


def panel(view):
    if not view:
        return ""
    options = "".join(
        f'<button type="button" aria-pressed="{str(i == 0).lower()}" data-traffic="{k}">{k.split("-")[0]}B AWQ</button>'
        for i, k in enumerate(view)
    )
    deep_link = ' id="traffic-72"' if "72-awq" in view else ""
    return f"""
    <section id="traffic">
    <div class="heading"{deep_link}><div><span class="num">04　/　固定速率到达</span>
    <h2>工单按时到达，服务能跟上吗？</h2></div>
    <div class="toggle" role="group" aria-label="按模型查看到达速率">{options}</div></div>
    <p>每秒固定送入若干条，最多同时发出 8 个 HTTP 请求。服务跟不上时，请求在客户端等候。按计划到达时刻起算，等候也占用 500 ms 预算。</p>
    <div class="status" id="rateOutcome" aria-live="polite"></div>
    <div class="scroll" tabindex="0" role="region" aria-label="到达速率与端到端时延">
    <table><thead><tr><th>阶段</th><th>到达 /s</th><th>总 P95 ms</th><th>HTTP P95 ms</th><th>发出前 P95 ms</th><th>按时答对</th><th>只计 HTTP</th><th>两轮达标</th></tr></thead>
    <tbody id="rateRows"></tbody></table></div>
    <p class="note">P95 依次列出升序和降序两轮，三列分位数不可相加。按时答对按两轮合计。“只计 HTTP”忽略了客户端排队，仅供对照。每轮要求总 P95 ≤ 500 ms、答对率 ≥ 97%、按时答对比例 ≥ 95%。</p>
    <p class="note">第一进程每档每轮 64 条，取从低到高连续通过的最高档。独立重启后用两组新工单复验该档和相邻高档，每档每轮 96 条。若最低档落选，仅对最低档复查。均匀短时流量无法代表生产峰值。<a href="arrival_summary.csv">逐批数据</a>　<a href="arrivals.csv">请求时间戳</a>　<a href="../../docs/arrivals.md">验收方法</a></p>
    </section>
    """
