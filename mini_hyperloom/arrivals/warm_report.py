"""Link the independent ABBA follow-up to the original open-loop baseline."""

from ..quant.design import SLO_US
from ..quant.evidence import lines
from ..scale.tables import encode
from .inputs import prompts
from .warm_design import GRID, STUDY
from .warmup import replay


def collect(root):
    result = replay(root)
    groups = []
    rows = []
    for r, t in zip(result["rounds"], lines(root / STUDY)):
        for k, g in r["batches"].items():
            raw = t["batches"][k]
            head = {
                "visit": r["visit"],
                "rate": int(k),
                "warm_mode": "closed" if r["visit"].startswith("A") else "paced",
            }
            groups.append(
                {
                    **head,
                    **{key: val for key, val in g.items() if key != "wrong"},
                    "row_sha256": r["sha256"],
                }
            )
            for kind, field in (("warm", "warm_rows"), ("timed", "samples")):
                pool = "warm" if kind == "warm" else g["bank"]
                for idx, ni, no, s, e, a, *more in raw[field]:
                    at, awake = more or (None, None)
                    expected = prompts()[pool][idx]["target"]
                    rows.append(
                        {
                            **head,
                            "phase": kind,
                            "bank": pool,
                            "id": idx,
                            "input": ni,
                            "output": no,
                            "scheduled_us": at,
                            "wake_us": awake,
                            "sent_us": s,
                            "end_us": e,
                            "total_us": None if at is None else e - at,
                            "answer": a,
                            "target": expected,
                            "right": int(a == expected),
                            "timely_correct": None
                            if kind == "warm"
                            else int(a == expected and e - at <= SLO_US),
                        }
                    )
    view = {
        k: result[k]
        for k in (
            "passed",
            "mean_cut",
            "mean_warm_delta_s",
            "observed_through",
            "pairs",
        )
    }
    view["data"] = groups
    return (
        result,
        view,
        {"pacing.csv": encode(groups), "pacing_requests.csv": encode(rows)},
    )


def section(view):
    if not view:
        return ""
    outcome = "两对都通过首档验收" if view["passed"] else "首档未通过全部验收条件"
    through = view["observed_through"]
    message = (
        "按速率预热的两次启动均连续通过至每秒 " + str(through) + " 条。"
        if through
        else "按速率预热没有一档从低到高连续通过两次验证。"
    )
    rows = []
    for rate in GRID:
        a, b, c, d = [obs for obs in view["data"] if obs["rate"] == rate]

        def two(x, y, key, scale=1):
            return f"{x[key] / scale:.1f} / {y[key] / scale:.1f}"

        rows.append(
            f'<tr><th scope="row">{rate}</th><td>{two(a, d, "warm_us", 1e6)}</td><td>{two(b, c, "warm_us", 1e6)}</td>'
            f"<td>{two(a, d, 'p95_ms')}</td><td>{two(b, c, 'p95_ms')}</td>"
            f"<td>{a['on_time'] + d['on_time']}/192</td><td>{b['on_time'] + c['on_time']}/192</td></tr>"
        )
    return f"""
    <section id="pacing">
    <div class="heading"><div><span class="num">05　/　32B AWQ 预热对照</span><h2>同样 16 条预热，按什么节奏发？</h2></div></div>
    <p>独立重启四次，依次运行 A1、B1、B2、A2。A 保持 8 路闭环预热，B 按下一批工单的速率预热。每档正式工单都按计划送入。</p>
    <div class="status">{outcome}。每秒 6 条这一档，计时工单 P95 配对平均变化 {-view["mean_cut"]:+.2%}，每批预热用时平均变化 {view["mean_warm_delta_s"]:+.2f} 秒。{message}</div>
    <div class="scroll" tabindex="0" role="region" aria-label="32B 预热方式与 P95"><table>
    <thead><tr><th>到达 /s</th><th>A 预热秒</th><th>B 预热秒</th><th>A 总 P95 ms</th><th>B 总 P95 ms</th><th>A 按时答对</th><th>B 按时答对</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
    <p class="note">每个单元的两项分别来自第 1、2 对。每批 96 条。升序执行，首档从服务就绪后开始预热，后续档位受前面工作影响。只验证 32B 和这一组流量，保留先前选档结果。<a href="pacing.csv">各批次</a>　<a href="pacing_requests.csv">预热与正式工单</a></p>
    </section>"""
