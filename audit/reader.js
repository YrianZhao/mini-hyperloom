"use strict";
(() => {
  const data = window.MH;
  const $ = (id) => document.getElementById(id);
  const fmt = (x, d = 2) =>
    x == null
      ? "—"
      : Number(x).toLocaleString("en-US", { maximumFractionDigits: d });
  const clean = (s) =>
    String(s ?? "—").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const html = (id, value) => {
    $(id).innerHTML = value;
  };
  const opts = (id, pairs) =>
    $(id).replaceChildren(...pairs.map(([v, t]) => new Option(t, v)));
  const flag = (t) =>
    '<span class="flag ' +
    (t === "拒绝" ? "bad" : t === "通过" ? "ok" : "") +
    '">' +
    clean(t) +
    "</span>";
  const stats = (pairs) =>
    '<div class="stats">' +
    pairs
      .map(
        ([t, n]) =>
          "<div><span>" + clean(t) + "</span><b>" + clean(n) + "</b></div>",
      )
      .join("") +
    "</div>";
  const table = (head, body) =>
    "<table><thead><tr>" +
    head.map((t) => '<th scope="col">' + clean(t) + "</th>").join("") +
    "</tr></thead><tbody>" +
    body.join("") +
    "</tbody></table>";
  const loadName = (l) =>
    ({
      main: "定长主负载",
      tune: "引擎主负载",
      holdout: "引擎留出",
      mixed: "混合请求",
      c8: "并发 8",
      long: "加长输入",
      serial: "串行定长",
      batch: "并发 8 定长",
      tickets: "工单",
      route: "工单路由",
      stock: "库存计算",
      X: "原提问",
      Y: "改写提问",
    })[l] || "";
  if (
    !data ||
    data.studies.length !== 33 ||
    data.runs.length !== 171 ||
    data.batches.length !== 433
  )
    return;
  const { studies, runs, batches, aux } = data;
  let group,
    run,
    batch,
    results = [];
  const active = (id) => group && group.study === id;
  const ofStudy = (s, list = batches) =>
    list.filter((x) => x.run.startsWith(s.study + "-"));
  const batchFrom = (value) => batches.find((b) => b.batch === value);
  const shortTime = (g) => g.start_cn.slice(5, 16).replace("T", " ");
  function filterList(reveal = false) {
    const query = $("search").value.toLowerCase().trim(),
      size = $("size").value,
      decision = $("verdict").value;
    let found = studies.filter(
      (g) =>
        (!size || size === g.size_b) &&
        (!decision || decision === g.decision) &&
        (!query ||
          [
            g.study,
            g.profile,
            g.title,
            g.family,
            g.series,
            g.repository,
            g.device,
            g.method,
            g.result,
            g.limit,
          ]
            .join(" ")
            .toLowerCase()
            .includes(query)),
    );
    if ($("order").value === "time")
      found.sort((a, b) => a.start_cn.localeCompare(b.start_cn));
    $("count").textContent = found.length + " / " + studies.length;
    html(
      "list",
      found.length
        ? found
            .map(
              (g) =>
                '<button data-id="' +
                g.study +
                '" aria-current="' +
                active(g.study) +
                '"><span class="ref">' +
                g.study +
                " · " +
                g.size_b +
                "B</span><br>" +
                clean(g.title) +
                '<span class="sub">' +
                clean(g.device) +
                "　" +
                shortTime(g) +
                " " +
                flag(g.decision) +
                "</span></button>",
            )
            .join("")
        : '<p class="muted">没有匹配的实验。请试试其他关键词或重置筛选。</p>',
    );
    const current = $("list").querySelector("button[aria-current=true]");
    if (reveal && current) {
      const r = current.getBoundingClientRect(),
        l = $("list").getBoundingClientRect();
      if (r.top < l.top || r.bottom > l.bottom)
        $("list").scrollTop += r.top - l.top;
    }
  }
  function describe(g) {
    const dir = "../" + g.raw.slice(0, g.raw.lastIndexOf("/"));
    const revision =
      g.identity_source === "weights match"
        ? "目录权重摘要匹配"
        : "模型目录版本";
    html(
      "summary",
      '<div class="labels"><span class="ref">' +
        g.study +
        "　/　" +
        clean(g.family) +
        "</span>" +
        flag(g.decision) +
        "</div>" +
        "<h2>" +
        g.size_b +
        "B　" +
        clean(g.title) +
        '</h2><div class="meta">' +
        g.device +
        " · " +
        g.start_cn.slice(0, 19).replace("T", " ") +
        " 北京时间开始<br>" +
        clean(g.repository) +
        " · " +
        revision +
        " " +
        g.revision.slice(0, 10) +
        "</div>" +
        "<p>" +
        clean(g.method) +
        '</p><p class="result">' +
        clean(g.result) +
        '</p><p class="limit">' +
        clean(g.limit) +
        "</p>" +
        stats([
          ["启动 / 批次", g.starts + " / " + g.batches],
          ["计时请求", fmt(g.timed)],
          ["不同输入", fmt(g.unique_inputs)],
          ["峰值 GiB", fmt(g.peak_gib, 3)],
          ["预热", fmt(g.warmup)],
          ["另计质量检查", fmt(g.separate_quality)],
        ]) +
        '<div class="links"><a href="' +
        dir +
        '/rounds.jsonl">原始记录</a><a href="' +
        dir +
        '/manifest.json">实验配置</a><a href="' +
        dir +
        '/summary.json">原摘要</a><a href="../' +
        g.doc +
        '">详细报告</a><a href="fields.md">字段和公式</a></div>',
    );
  }
  function showMemory(r) {
    const points = data.memory[r.run];
    $("memory").hidden = !points;
    if (!points) {
      html("memory", "");
      return;
    }
    const names = {
      init: "初始化",
      load: "加载",
      prepare: "准备",
      serve: "就绪后",
    };
    const fill = {
      init: "#e6eff2",
      load: "#ffebc5",
      prepare: "#e3e2f3",
      serve: "#e1f3eb",
    };
    const maxTime = points.at(-1)[0],
      ceil = r.size_b === "72" ? 48 : 24;
    const X = (t) => 45 + (610 * t) / maxTime,
      Y = (m) => 166 - (145 * m) / (1024 * ceil);
    const peak = points.findIndex((v) => v[1] === r.peak_mib);
    let svg =
      '<svg id="memoryChart" viewBox="0 0 670 198" role="img" aria-label="整卡显存随启动时间变化，单位 GiB。浅橙色为权重加载，浅绿为就绪后。">';
    let legend = "";
    for (const phase of Object.keys(names)) {
      const values = points.filter((v) => v[2] === phase);
      if (!values.length) continue;
      const left = X(values[0][0]),
        right = X(values.at(-1)[0]);
      svg +=
        '<rect x="' +
        left +
        '" y="21" width="' +
        (right - left) +
        '" height="145" fill="' +
        fill[phase] +
        '"/>';
      legend +=
        '<span><svg width="12" height="12" aria-hidden="true"><rect width="12" height="12" rx="2" fill="' +
        fill[phase] +
        '"/></svg> ' +
        names[phase] +
        "</span>";
    }
    for (const v of [0, ceil / 2, ceil]) {
      const y = Y(v * 1024);
      svg +=
        '<path d="M45 ' +
        y +
        'H655" stroke="#bacfc8" stroke-dasharray="4,4"/><text x="33" y="' +
        (y + 5) +
        '" text-anchor="end">' +
        v +
        "</text>";
    }
    svg +=
      '<text x="45" y="15">GiB</text><text x="45" y="188">0 s</text><text x="655" y="188" text-anchor="end">' +
      fmt(maxTime / 1e6, 1) +
      " s</text>";
    svg +=
      '<polyline fill="none" stroke="#00695b" stroke-width="2.7" stroke-linejoin="round" points="' +
      points
        .map((p) => X(p[0]).toFixed(2) + "," + Y(p[1]).toFixed(2))
        .join(" ") +
      '"/>';
    svg +=
      '<path id="cursor" stroke="#c3680e" stroke-dasharray="4,3" stroke-width="1.5"/><circle id="dot" r="5.5" fill="#b75605" stroke="#fff" stroke-width="1.8"/></svg>';
    html(
      "memory",
      '<div class="heading"><strong>本次启动的整卡显存</strong><a href="data/memory.csv">' +
        fmt(points.length) +
        ' 个点 · CSV</a></div><div class="legend">' +
        legend +
        "</div>" +
        svg +
        '<input type="range" aria-label="检查显存采样点" id="time" min="0" max="' +
        (points.length - 1) +
        '" value="' +
        peak +
        '"><div class="heading"><output id="atTime" for="time"></output><button class="flat" id="peak">回到峰值</button></div>' +
        '<p class="muted">加载期间峰值 ' +
        fmt(r.load_peak_mib / 1024, 3) +
        " GiB，就绪后 " +
        fmt(r.serving_mib / 1024, 3) +
        " GiB。曲线覆盖整个启动过程，同次启动切换负载时保持不变。</p>",
    );
    function seek(pos) {
      const [t, m, phase] = points[pos];
      $("time").value = pos;
      $("dot").setAttribute("cx", X(t));
      $("dot").setAttribute("cy", Y(m));
      $("cursor").setAttribute("d", "M" + X(t) + " 21V166");
      $("atTime").textContent =
        "#" +
        pos +
        " · " +
        fmt(t / 1e6, 3) +
        " s · " +
        names[phase] +
        " · " +
        fmt(m / 1024, 4) +
        " GiB";
    }
    $("peak").onclick = () => seek(peak);
    $("time").oninput = () => seek(Number($("time").value));
    $("memoryChart").onclick = (ev) => {
      const rect = $("memoryChart").getBoundingClientRect();
      const t =
        ((((ev.clientX - rect.left) * 670) / rect.width - 45) * maxTime) / 610;
      seek(
        points.reduce(
          (best, p, k) =>
            Math.abs(p[0] - t) < Math.abs(points[best][0] - t) ? k : best,
          0,
        ),
      );
    };
    seek(peak);
  }
  function showRuntime() {
    const b = batch,
      r = run,
      fixed = b.correct == null;
    let extra = r.loader ? " · 加载实现 " + r.loader : "";
    const release = r.port_released ? " · 端口已释放" : "";
    const policy =
      b.clock === "arrival"
        ? "从计划到达至回复，包含发送前等待"
        : b.clock === "send"
          ? "从实际发送至回复"
          : "引擎接收到生成完成，原始行只有时长";
    const control =
      b.rate != null
        ? "目标 " + b.rate + " 条/s，最多在途 " + b.cap
        : "并发上限 " + b.cap;
    const fields = [
      ["计时请求", fmt(b.n)],
      ["批耗时 s", fmt(b.accounted_s, 4)],
      ["输出 tok/s", fmt(b.tps)],
      ["P95 ms", fmt(b.p95_ms, 3)],
    ];
    if (fixed)
      fields.push(
        ["首段 P95 ms", fmt(b.ttft_p95_ms, 3)],
        ["后续 P95 ms", fmt(b.tpot_p95_ms, 3)],
        [
          "输入长度",
          b.input_min === b.input_max
            ? b.input_min
            : b.input_min + "–" + b.input_max,
        ],
        ["输出 token", fmt(b.output_tokens)],
      );
    else
      fields.push(
        ["答对", b.correct + " / " + b.n],
        ["按时答对", b.slo_ms ? b.timely_correct + " / " + b.n : "未设时限"],
        [
          b.slo_ms ? "按时答对 / s" : "答对 / s",
          fmt(b.slo_ms ? b.goodput : b.correct_rps),
        ],
        ["总请求 / s", fmt(b.rps)],
      );
    const measure = b.slo_ms ? "。本批时限 " + b.slo_ms + " ms" : "";
    const prefix =
      b.order_us == null
        ? ""
        : "。吞吐分母含排序与还原耗时。缓存" +
          (b.hit_share == null
            ? "关闭"
            : "命中 " + fmt(100 * b.hit_share) + "%");
    const pacing = b.rate
      ? "。发送前等待 P95 为 " +
        fmt(b.wait_p95_ms, 3) +
        " ms，仅按 HTTP 计时可按时答对 " +
        b.http_only_timely +
        " 条"
      : "";
    html(
      "runtime",
      "<p>" +
        clean(r.setting) +
        " · " +
        r.dtype +
        " · " +
        r.graph +
        " · KV " +
        fmt(r.kv_mib) +
        " MiB · 序列/批 token 上限 " +
        r.max_seqs +
        "/" +
        r.max_tokens +
        extra +
        "</p>" +
        '<p class="muted">本次启动峰值 ' +
        fmt(r.peak_mib / 1024, 3) +
        " GiB · 进程 " +
        fmt(r.wall_s, 3) +
        " 秒 · 退出后 " +
        r.post_mib +
        " MiB" +
        release +
        "</p>" +
        stats(fields) +
        "<p>" +
        control +
        "。" +
        policy +
        measure +
        prefix +
        pacing +
        '。</p><p class="meta">' +
        b.batch +
        "　·　预热 " +
        b.warmup +
        " 条" +
        (b.warm_s != null ? "，" + fmt(b.warm_s, 3) + " 秒" : "") +
        '　·　<a href="../' +
        r.raw +
        '">rounds.jsonl</a> 第 ' +
        r.line +
        " 行</p>",
    );
    showMemory(r);
    const list = ofStudy(group);
    html(
      "allBatches",
      table(
        [
          "批次编号",
          "负载",
          "n",
          "tok/s",
          "P95 ms",
          "正确",
          "按时正确",
          "峰值 GiB",
        ],
        list.map((x) => {
          const rr = runs.find((y) => y.run === x.run);
          return (
            '<tr class="' +
            (b === x ? "here" : "") +
            '"><td><a href="#' +
            x.batch +
            '">' +
            x.batch +
            "</a></td><td>" +
            x.visit +
            " · " +
            x.load +
            "</td><td>" +
            x.n +
            "</td><td>" +
            fmt(x.tps) +
            "</td><td>" +
            fmt(x.p95_ms, 3) +
            "</td><td>" +
            fmt(x.correct) +
            "</td><td>" +
            fmt(x.timely_correct) +
            "</td><td>" +
            fmt(rr.peak_mib / 1024, 3) +
            "</td></tr>"
          );
        }),
      ),
    );
  }
  function getRecords(scope) {
    const store = data[scope],
      key = scope === "probes" ? run.run : batch.batch;
    return (store.by[key] || []).map((arr) =>
      Object.fromEntries(store.fields.map((field, i) => [field, arr[i]])),
    );
  }
  function buildScope() {
    const groups = [["requests", "计时请求 · 当前批次"]];
    if (data.probes.by[run.run])
      groups.push(["probes", "另计质量题 · 本次启动"]);
    if (data.warm_rows.by[batch.batch])
      groups.push(["warm_rows", "预热记录 · 当前批次"]);
    opts("scope", groups);
    buildFilter();
  }
  function buildFilter() {
    const scope = $("scope").value,
      probe = scope === "probes",
      timed = scope === "requests";
    const choices = [["all", "全部记录"]];
    if (probe || batch.correct != null) choices.push(["wrong", "只看答错"]);
    if (timed && batch.slo_ms)
      choices.push(["late", "只看超时"], ["good", "只看按时答对"]);
    if (!probe) choices.push(["slow", "按耗时从高到低"]);
    opts("filter", choices);
    const tip = probe
      ? "本次启动的质量题另计，未进入计时吞吐。严格匹配与仅核数值可能给出不同判断。"
      : !timed
        ? "这是预热批的独立时钟。原始 warm_rows 只在 E33 保留。"
        : batch.correct == null
          ? "定长请求测长度与耗时，未保存逐 token 输出。该批不判答案。"
          : "答案以原始回复和题目标准值逐条核对。计时行与预热、另计质量题分开。";
    html("note", '<p class="muted">' + tip + "</p>");
    showRecords();
  }
  function showRecords() {
    const scope = $("scope").value,
      filter = $("filter").value,
      probe = scope === "probes";
    const all = getRecords(scope);
    results = all.filter((r) =>
      filter === "wrong"
        ? (probe ? r.strict : r.correct) === 0
        : filter === "late"
          ? r.latency_ms > r.slo_ms
          : filter === "good"
            ? r.timely_correct === 1
            : true,
    );
    if (filter === "slow") results.sort((a, b) => b.latency_ms - a.latency_ms);
    $("sampleCount").textContent = results.length + " / " + all.length;
    opts(
      "record",
      results.length
        ? results.map((r, i) => [
            i,
            probe
              ? r.field +
                " · " +
                r.split +
                "　#" +
                r.idx +
                " " +
                (r.strict ? "正确" : "错误")
              : "#" +
                r.idx +
                "　" +
                fmt(r.latency_ms, 3) +
                " ms" +
                (r.correct == null ? "" : r.correct ? "　答对" : "　答错") +
                (r.slo_ms && r.latency_ms > r.slo_ms ? " · 超时" : ""),
          ])
        : [["", "无匹配记录"]],
    );
    $("record").disabled = !results.length;
    inspect();
  }
  function inspect() {
    const i = +$("record").value,
      r = results[i],
      scope = $("scope").value;
    $("prev").disabled = !r || i <= 0;
    $("next").disabled = !r || i >= results.length - 1;
    if (!r) {
      html("detail", '<p class="muted">当前范围没有符合条件的记录。</p>');
      return;
    }
    const [hash, prompt] = data.prompts[r.prompt_sha256];
    const head =
      scope === "probes"
        ? r.field + "." + r.split + "[" + r.idx + "]"
        : (scope === "warm_rows" ? "warm_rows" : "samples") + "[" + r.pos + "]";
    const values =
      scope === "probes"
        ? [
            ["回答方式", r.policy],
            ["格式要求", r.kind],
            ["严格匹配", r.strict ? "通过" : "失败"],
            ["仅核数值", r.numeric ? "通过" : "失败"],
          ]
        : [
            ["原题号", r.idx],
            ["输入 / 输出 token", r.input_tokens + " / " + r.output_tokens],
            ["总延迟 ms", fmt(r.latency_ms, 4)],
          ];
    if (r.http_ms != null) values.push(["HTTP ms", fmt(r.http_ms, 3)]);
    if (r.wait_ms != null) values.push(["发出前 ms", fmt(r.wait_ms, 3)]);
    if (r.ttft_ms != null)
      values.push(
        ["首段 ms", fmt(r.ttft_ms, 4)],
        ["每 token ms", fmt(r.tpot_ms, 4)],
      );
    if (r.correct != null) values.push(["答案", r.correct ? "正确" : "错误"]);
    let raw =
      '<div class="meta">源文件第 ' +
      run.line +
      " 行　·　" +
      clean(head) +
      "　·　原题号 " +
      r.idx +
      "</div>";
    if (r.sent_us != null)
      raw +=
        '<p class="mono">批内微秒　' +
        (r.scheduled_us != null
          ? "计划 " + r.scheduled_us + "　唤醒 " + r.awake_us + "　"
          : "") +
        "发送 " +
        r.sent_us +
        (r.first_us != null
          ? "　首段 " + r.first_us + "　末段 " + r.last_us
          : "") +
        "　结束 " +
        r.end_us +
        "</p>";
    const answer =
      r.target == null
        ? ""
        : "<h3>标准值与实际回复</h3><pre>标准值　" +
          clean(r.target) +
          "\n实际回复　" +
          clean(JSON.stringify(r.answer)) +
          "</pre>";
    html(
      "detail",
      stats(values) +
        answer +
        "<h3>按协议重建的" +
        (Array.isArray(prompt) ? "输入 token ID" : "题面") +
        '</h3><pre id="prompt">' +
        clean(Array.isArray(prompt) ? prompt.join(" ") : prompt) +
        "</pre>" +
        raw +
        '<p class="mono muted">输入 SHA-256　' +
        hash +
        "</p>",
    );
  }
  function selectBatch(b) {
    batch = b;
    $("load").value = batch.batch;
    showRuntime();
    buildScope();
  }
  function selectRun(r, specific) {
    run = r;
    $("run").value = run.run;
    const options = batches.filter((t) => t.run === r.run);
    opts(
      "load",
      options.map((t) => [
        t.batch,
        t.load + "　" + loadName(t.load) + " · " + t.n + " 条",
      ]),
    );
    selectBatch(specific || options[0]);
  }
  function open(specific, scroll = false) {
    const pick = batchFrom(specific);
    const id = pick ? pick.run.slice(0, 3) : specific;
    const target = studies.find((s) => s.study === id);
    if (!target) return;
    const visits = ofStudy(target, runs);
    const chosen = pick ? visits.find((x) => x.run === pick.run) : visits[0];
    if (target !== group) {
      group = target;
      describe(group);
      $("compare").open = false;
      opts(
        "run",
        visits.map((r) => [
          r.run,
          r.run +
            " · " +
            r.visit +
            " · " +
            r.setting +
            (r.loader ? " / " + r.loader : ""),
        ]),
      );
    }
    filterList(true);
    selectRun(chosen, pick);
    if (scroll) $("study").scrollIntoView({ block: "start" });
  }
  function route(hash, scroll) {
    const token = hash.replace(/^#/, "");
    if (/^E[0-9]{2}/.test(token)) open(token, scroll);
    if (!group) open("E17");
  }
  function updateLink() {
    try {
      history.replaceState(null, "", "#" + batch.batch);
    } catch {
      // Some local-file viewers restrict URL changes. Keep the selection usable.
    }
  }
  $("search").addEventListener("input", () => filterList());
  for (const id of ["order", "size", "verdict"])
    $(id).addEventListener("change", () => filterList());
  $("clear").onclick = () => {
    for (const id of ["search", "size", "verdict"]) $(id).value = "";
    $("order").value = "id";
    filterList(true);
  };
  $("list").onclick = (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    if (location.hash === "#" + btn.dataset.id) open(btn.dataset.id, true);
    else location.hash = btn.dataset.id;
  };
  $("run").onchange = () => {
    selectRun(runs.find((r) => r.run === $("run").value));
    updateLink();
  };
  $("load").onchange = () => {
    selectBatch(batchFrom($("load").value));
    updateLink();
  };
  $("scope").onchange = buildFilter;
  $("filter").onchange = showRecords;
  $("record").onchange = inspect;
  for (const kind of ["prev", "next"])
    $(kind).onclick = () => {
      $("record").selectedIndex += kind === "next" ? 1 : -1;
      inspect();
    };
  window.addEventListener("hashchange", () => route(location.hash, true));
  for (const k of [...new Set(studies.map((g) => g.size_b))])
    $("size").add(new Option(k + "B", k));
  for (const k of [...new Set(studies.map((g) => g.decision))])
    $("verdict").add(new Option(k, k));
  html(
    "other",
    table(
      ["编号", "类别", "对象", "样本单位", "结果"],
      aux.map(
        (x) =>
          '<tr><td><a href="../' +
          x.raw +
          '">' +
          x.aux +
          "</a></td><td>" +
          clean(x.category) +
          "</td><td>" +
          clean(x.case) +
          "</td><td>" +
          x.observations +
          " " +
          clean(x.unit) +
          '</td><td class="note">' +
          clean(x.note) +
          "</td></tr>",
      ),
    ),
  );
  const files = [
    ["studies.csv", "33 组实验"],
    ["runs.csv", "171 次启动"],
    ["batches.csv", "433 个计时批次"],
    ["requests.csv", "66,856 条计时请求"],
    ["probes.csv", "11,268 条质量检查"],
    ["warm_rows.csv", "256 条详细预热"],
    ["prompts.jsonl", "4,224 份输入内容"],
    ["auxiliary.csv", "14 项辅助证据"],
    ["memory.csv", "18,059 个整卡采样点"],
    ["sensitivity.csv", "900 条时限复算"],
    ["overlap.csv", "输入复用情况"],
    ["review.json", "计数和判定"],
    ["../catalogue.md", "逐组文字记录"],
  ];
  html(
    "files",
    files
      .map(
        ([path, title]) =>
          '<a href="' +
          (path.startsWith("../") ? "catalogue.md" : "data/" + path) +
          '" download>' +
          title +
          "<small>" +
          path.split("/").pop() +
          "</small></a>",
      )
      .join(""),
  );
  $("layout").hidden = false;
  route(location.hash, false);
  $("loading").hidden = true;
})();
