/* Live fog load page. It polls the aggregation server's metrics through the backend and draws only
   what was measured. The forecast panel fits curves to measured scale runs and marks every
   projected value as a forecast. All server text goes through textContent, never innerHTML. */
(() => {
  const $ = (id) => document.getElementById(id);
  const POLL_MS = 2000;
  const MB = 1e6;
  const state = { feed: null, prev: null, rates: {}, paused: false, scale: null, failures: 0, classes: [], live: false, perFogSet: false };

  const fmt = {
    mb: (v) => (v === null || v === undefined ? "n/a" : v >= 100 ? (v).toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)),
    int: (v) => (v === null || v === undefined ? "n/a" : Math.round(v).toLocaleString()),
    pct: (v) => (v === null || v === undefined ? "n/a" : `${v.toFixed(0)}%`),
    ms: (v) => (v === null || v === undefined ? "n/a" : v >= 100 ? v.toFixed(0) : v.toFixed(1)),
    s: (v) => (v === null || v === undefined ? "n/a" : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)),
  };
  // Big numbers with units, for forecasts that run to millions.
  function human(v, unit) {
    if (v === null || v === undefined || !isFinite(v)) return "n/a";
    if (unit === "bytes") {
      const units = ["B", "KB", "MB", "GB", "TB", "PB"];
      let i = 0;
      while (Math.abs(v) >= 1000 && i < units.length - 1) { v /= 1000; i++; }
      return `${v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)} ${units[i]}`;
    }
    if (unit === "s") return v >= 3600 ? `${(v / 3600).toFixed(1)} h` : v >= 60 ? `${(v / 60).toFixed(1)} min` : `${v >= 10 ? v.toFixed(1) : v.toFixed(2)} s`;
    if (unit === "ms") return v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${v >= 10 ? v.toFixed(0) : v.toFixed(1)} ms`;
    if (unit === "MB") return human(v * MB, "bytes");
    if (unit === "count") return Math.abs(v) >= 1e9 ? `${(v / 1e9).toFixed(2)} billion` : Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(2)} million` : Math.round(v).toLocaleString();
    return String(v);
  }

  function make(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function tile(host, label, value, hint) {
    const t = make("div", "tile");
    t.appendChild(make("div", "label", label));
    t.appendChild(make("div", "value", value));
    if (hint) t.appendChild(make("div", "hint", hint));
    host.appendChild(t);
  }
  function row(cells) {
    const tr = document.createElement("tr");
    for (const c of cells) {
      const td = make("td", c.cls || "", c.node ? undefined : c.text);
      if (c.node) td.appendChild(c.node);
      tr.appendChild(td);
    }
    return tr;
  }
  function banner(message) {
    $("banner").textContent = message || "";
    $("banner").hidden = !message;
  }
  async function getJSON(path) {
    const res = await fetch(path, { cache: "no-store" });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(body.detail || `Request failed (${res.status})`);
      err.status = res.status;
      throw err;
    }
    return body;
  }

  /* ---------- the feed ---------- */
  // The server's /metrics reply, read in one place so a rename touches only this function.
  // Counters in run, server and fogs are cumulative; timeline rows carry per-round byte deltas and
  // cumulative cpu_seconds and peak_memory_mb, so per-round CPU comes from differences between rows.
  const n = (v) => (v === null || v === undefined || v === "" ? null : Number(v));
  function readFog(f) {
    return {
      name: String(f.name),
      devices: n(f.devices),
      bytes_in: n(f.bytes_in) ?? 0,
      bytes_out: n(f.bytes_out) ?? 0,
      forwarded_bytes: n(f.forwarded_bytes),
      held_back: n(f.held_back) ?? 0,
      rejected: n(f.rejected) ?? 0,
      gate_seconds: n(f.gate_seconds),
      cpu_seconds: n(f.cpu_seconds),
      peak_mb: n(f.peak_memory_mb),
      rounds: n(f.rounds),
      live: Boolean(f.live),
      detect: f.detect ? {
        flows: n(f.detect.flows) ?? 0, alerts: n(f.detect.alerts) ?? 0, labelled: n(f.detect.labelled) ?? 0, correct: n(f.detect.correct) ?? 0,
        by_class: Array.isArray(f.detect.by_class) ? f.detect.by_class.map((v) => n(v) ?? 0) : [], infer_seconds: n(f.detect.infer_seconds), model_round: n(f.detect.model_round),
      } : null,
    };
  }
  function readRow(r) {
    const fog = r.fog || {};
    const fogs = Object.fromEntries(Object.entries(fog).map(([k, f]) => [k, { bytes_in: n(f.bytes_in), flows: n(f.flows), alerts: n(f.alerts), forwarded_bytes: n(f.forwarded_bytes), held_back: n(f.held_back), rejected: n(f.rejected), gate_ms: n(f.gate_ms), cpu_seconds: n(f.cpu_seconds) }]));
    const sum = (key) => { const v = Object.values(fogs).map((f) => f[key]).filter((x) => x !== null); return v.length ? v.reduce((a, x) => a + x, 0) : null; };
    const gates = Object.values(fogs).map((f) => f.gate_ms).filter((x) => x !== null);
    return {
      round: n(r.round), at: n(r.at), seconds: n(r.seconds), accepted: n(r.accepted), rejected: n(r.rejected), devices: n(r.devices),
      server_in: n(r.server?.bytes_in), server_out: n(r.server?.bytes_out), server_cpu_total: n(r.server?.cpu_seconds), peak_mb: n(r.server?.peak_memory_mb),
      fog_in: sum("bytes_in"), flows: sum("flows"), alerts: sum("alerts"), held_back: sum("held_back"), gate_ms_max: gates.length ? Math.max(...gates) : null,
      fogs,
    };
  }
  // CPU % over a round: cumulative CPU seconds differenced between rows, over the round's wall time.
  function addCpu(timeline) {
    for (let i = 0; i < timeline.length; i++) {
      const r = timeline[i], before = timeline[i - 1];
      r.cpu_pct = before && r.server_cpu_total !== null && before.server_cpu_total !== null && r.seconds > 0
        ? (100 * Math.max(0, r.server_cpu_total - before.server_cpu_total)) / r.seconds : null;
    }
  }

  function updateRates(feed) {
    const prev = state.prev;
    state.rates = {};
    if (prev && feed.t > prev.t) {
      const dt = feed.t - prev.t;
      const before = Object.fromEntries(prev.fogs.map((f) => [f.name, f]));
      for (const f of feed.fogs) {
        const b = before[f.name];
        if (!b) continue;
        state.rates[f.name] = {
          bytes: Math.max(0, (f.bytes_in - b.bytes_in) / dt),
          cpu: f.cpu_seconds !== null && b.cpu_seconds !== null ? (100 * Math.max(0, f.cpu_seconds - b.cpu_seconds)) / dt : null,
          flows: f.detect && b.detect ? Math.max(0, (f.detect.flows - b.detect.flows) / dt) : null,
          alerts: f.detect && b.detect ? Math.max(0, (f.detect.alerts - b.detect.alerts) / dt) : null,
        };
      }
      const s = feed.server, p = prev.server;
      state.rates.__server = {
        bytes: Math.max(0, (n(s.bytes_in) - n(p.bytes_in)) / dt),
        cpu: n(s.cpu_seconds) !== null && n(p.cpu_seconds) !== null ? (100 * Math.max(0, n(s.cpu_seconds) - n(p.cpu_seconds))) / dt : null,
      };
    }
    state.prev = feed;
  }

  async function poll() {
    if (state.paused) return;
    try {
      const since = state.feed ? state.feed.timeline.length : 0;
      const raw = await getJSON(`/api/fog/live?since=${since}`);
      const run = raw.run || {};
      // A new run: the server restarted (uptime went back) or the federation changed size.
      const fresh = !state.feed || n(run.uptime_s) < n(state.feed.run.uptime_s) || n(run.devices) !== state.feed.run.devices;
      if (fresh) { state.prev = null; state.rates = {}; }
      const old = fresh ? [] : state.feed.timeline;
      const seen = new Set(old.map((r) => r.round));
      const timeline = [...old, ...(raw.timeline || []).map(readRow).filter((r) => r.round !== null && !seen.has(r.round))].sort((a, b) => a.round - b.round);
      addCpu(timeline);
      const feed = {
        t: n(raw.t) ?? Date.now() / 1000,
        run: { ...run, devices: n(run.devices), fogs: n(run.fogs), rounds: n(run.rounds), round: n(run.round), uptime_s: n(run.uptime_s), done: Boolean(run.done) },
        server: raw.server || {},
        fogs: (raw.fogs || []).map(readFog),
        timeline,
      };
      if (fresh && since > 0) {
        // We asked for rows after the old run's count; ask the new run from the start.
        state.feed = null;
        return poll();
      }
      state.failures = 0;
      updateRates(feed);
      state.feed = feed;
      state.live = true;
      banner(feed.run.error ? `The run stopped with an error: ${feed.run.error}` : "");
      render();
    } catch (err) {
      state.failures++;
      if (err.status === 503) { state.rates = {}; showIdle(err.message); }
      else banner(err.message);
    }
  }

  function setPill(kind, text) {
    const pill = $("livePill");
    pill.className = `pill ${kind}`;
    pill.textContent = text;
  }

  function showIdle(why) {
    $("idle").hidden = false;
    $("idleWhy").textContent = why || "";
    $("idleFull").hidden = Boolean(state.feed);
    $("idleStale").hidden = !state.feed;
    if (state.feed) {
      // Keep the last measured picture on screen, and say it is no longer live.
      if (state.live) { state.live = false; render(); }
      setPill("off", "Not live: last run shown");
    } else {
      setPill("off", "No run");
      $("runTitle").textContent = "Waiting for a run";
      $("runSub").textContent = "";
    }
  }

  /* ---------- live panels ---------- */
  const pretty = (v) => String(v).replaceAll("_", " ");
  function render() {
    const { run, server, fogs, timeline } = state.feed;
    $("idle").hidden = state.live;
    $("livePanels").hidden = false;
    // The server answering means the run is live: after training ends, fog nodes keep detecting.
    const detecting = fogs.some((f) => f.detect);
    if (state.live) setPill(run.error ? "off" : "live", run.error ? "Run failed" : !run.done ? `Live: ${pretty(run.status || "training")}` : detecting ? "Live: training done, detecting" : "Live: training done");
    $("runTitle").textContent = `${fmt.int(run.devices)} devices, ${fmt.int(run.fogs)} fog nodes`;
    $("runSub").textContent = [
      run.round ? `round ${run.round} of ${run.rounds ?? "?"}` : run.status ? pretty(run.status) : null,
      run.registered !== undefined && run.registered < run.devices ? `${run.registered} of ${run.devices} devices registered` : null,
      run.forward ? (run.forward === "aggregate" ? "fog nodes send one combined update" : "fog nodes forward passing updates") : null,
      run.defence ? `defence ${pretty(run.defence)}` : null,
      run.attackers ? `${run.attackers} attackers` : null,
      run.data ? `data: ${run.data}` : null,
      `updated ${new Date(state.feed.t * 1000).toLocaleTimeString()}`,
    ].filter(Boolean).join(" · ");
    $("roundBar").style.width = run.rounds ? `${Math.min(100, (100 * timeline.length) / run.rounds)}%` : "0";

    const tiles = $("tiles");
    tiles.textContent = "";
    const fogIn = fogs.reduce((a, f) => a + f.bytes_in, 0);
    const sIn = n(server.bytes_in);
    // Fog nodes report cumulative rejects with their last batch; the timeline counts them per round.
    const rejected = Math.max(fogs.reduce((a, f) => a + f.rejected, 0), timeline.reduce((a, r) => a + (r.rejected ?? 0), 0));
    const held = fogs.reduce((a, f) => a + f.held_back, 0);
    const kept = fogIn > 0 && sIn !== null ? 1 - sIn / fogIn : null;
    const lastRound = timeline[timeline.length - 1];
    const sr = state.rates.__server;
    const fogRate = Object.entries(state.rates).filter(([k]) => k !== "__server").reduce((a, [, v]) => a + v.bytes, 0);
    const now = (v) => (!state.live ? "stopped" : v === null || v === undefined ? "measuring" : v);
    tile(tiles, "Server intake now", now(sr && `${fmt.mb(sr.bytes / MB)} MB/s`), `${fmt.mb((sIn ?? 0) / MB)} MB so far`);
    tile(tiles, "Fog tier intake now", now(sr && `${fmt.mb(fogRate / MB)} MB/s`), `${fmt.mb(fogIn / MB)} MB so far`);
    tile(tiles, "Kept off the server", kept === null ? "n/a" : fmt.pct(kept * 100), "share of device traffic that stopped at the fog tier");
    tile(tiles, "Rejected at fog gates", fmt.int(rejected), run.forward === "aggregate" ? `fog nodes merged ${fmt.int(held)} updates into one per round` : `${fmt.int(held)} updates not sent on to the server`);
    tile(tiles, "Last round", lastRound ? human(lastRound.seconds, "s") : "n/a", lastRound ? `round ${lastRound.round}, ${fmt.int(lastRound.accepted)} accepted` : "none finished yet");
    tile(tiles, "Server CPU now", now(sr && sr.cpu !== null ? fmt.pct(sr.cpu) : null), n(server.peak_memory_mb) !== null ? `peak memory ${fmt.int(n(server.peak_memory_mb))} MB` : "memory not reported on this OS");

    drawTimelines(timeline);
    drawDetection(fogs, timeline);
    drawFogs(fogs, lastRound);
  }

  /* Edge detection: fog nodes classify real traffic with the current global model. */
  function drawDetection(fogs, timeline) {
    const withDetect = fogs.filter((f) => f.detect);
    $("detectCard").hidden = !withDetect.length;
    if (!withDetect.length) return;
    const sum = (key) => withDetect.reduce((a, f) => a + f.detect[key], 0);
    const rate = (key) => { const v = withDetect.map((f) => state.rates[f.name]?.[key]).filter((x) => x !== null && x !== undefined); return v.length ? v.reduce((a, x) => a + x, 0) : null; };
    const flows = sum("flows"), alerts = sum("alerts"), labelled = sum("labelled"), correct = sum("correct");
    const rounds = withDetect.map((f) => f.detect.model_round).filter((v) => v !== null);
    const modelRound = rounds.length ? Math.min(...rounds) : null;
    const rr = state.feed.run.rounds;
    const tiles = $("detectTiles");
    tiles.textContent = "";
    const fr = rate("flows"), ar = rate("alerts");
    const now = (v, f) => (!state.live ? "stopped" : v === null ? "measuring" : f(v));
    tile(tiles, "Flows classified now", now(fr, (v) => `${fmt.int(v)}/s`), `${fmt.int(flows)} so far`);
    tile(tiles, "Alerts now", now(ar, (v) => `${fmt.int(v)}/s`), `${fmt.int(alerts)} so far, ${flows ? fmt.pct((100 * alerts) / flows) : "n/a"} of flows`);
    tile(tiles, "Attack-or-benign accuracy", labelled ? fmt.pct((100 * correct) / labelled) : "n/a", `${fmt.int(correct)} of ${fmt.int(labelled)} labelled flows right`);
    tile(tiles, "Model in use", modelRound === null ? "n/a" : rr && (modelRound > rr || (state.feed.run.done && modelRound >= rr)) ? "final" : `round ${modelRound}`, state.feed.run.done ? "training is over; fog nodes keep classifying with the final model" : "global model the fog nodes classify with");

    const s1 = Charts.css("--series-1"), s2 = Charts.css("--series-2");
    // Per second, not per round: rounds differ in length, so raw counts per round would swing with them.
    const perSecond = (key) => timeline.filter((r) => r[key] !== null && r.seconds > 0).map((r) => ({ x: r.round, y: r[key] / r.seconds }));
    const series = [{ name: "Flows/s", color: s1, points: perSecond("flows") }, { name: "Alerts/s", color: s2, points: perSecond("alerts") }];
    if (series.some((x) => x.points.length)) {
      Charts.legend($("detectLegend"), series.filter((x) => x.points.length));
      lines($("detectChart"), series, fmt.int, 220);
    } else {
      $("detectLegend").textContent = "";
      noData($("detectChart"), "No round has finished yet.");
    }
    const byClass = [];
    for (const f of withDetect) f.detect.by_class.forEach((v, i) => { byClass[i] = (byClass[i] ?? 0) + v; });
    const rows = byClass.map((v, i) => ({ name: (state.classes[i] ?? `class ${i}`).replaceAll("_", " "), value: v ?? 0 })).filter((x) => x.value > 0).sort((a, b) => b.value - a.value);
    if (rows.length) Charts.hbars($("classBars"), rows, { color: s1, fmt: fmt.int, labelWidth: 140, tipName: "flows" });
    else noData($("classBars"), "No flows classified yet.");
  }

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = 10 ** Math.floor(Math.log10(v));
    for (const k of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (k * p >= v) return k * p;
    return 10 * p;
  }
  const pts = (timeline, key, scale = 1) => timeline.filter((r) => r[key] !== null && r[key] !== undefined).map((r) => ({ x: r.round, y: r[key] / scale }));

  function noData(host, text) {
    host.textContent = "";
    host.appendChild(make("p", "muted small", text));
  }
  function lines(host, series, yFmt, height, integer = false) {
    series = series.filter((s) => s.points.length);
    const all = series.flatMap((s) => s.points);
    const xs = all.map((p) => p.x);
    // One finished round is drawn as a point on a two-round axis, so the chart still reads.
    const yMax = niceMax(Math.max(...all.map((p) => p.y)));
    // Pick a tick count whose step is a round number (1, 2, 2.5 or 5 times a power of ten).
    const round = (step) => { const m = step / 10 ** Math.floor(Math.log10(step) + 1e-9); return [1, 2, 2.5, 5, 10].some((k) => Math.abs(m - k) < 1e-6); };
    let yTicks = [5, 4, 6, 3, 2].find((t) => round(yMax / t) && (!integer || Number.isInteger(yMax / t))) ?? 5;
    if (integer && yMax < yTicks) yTicks = Math.max(1, yMax);
    Charts.line(host, { series, xMin: Math.min(...xs), xMax: Math.max(...xs, Math.min(...xs) + 1), yMin: 0, yMax, yFmt, yTicks, height });
  }

  function drawTimelines(timeline) {
    const s1 = Charts.css("--series-1"), s2 = Charts.css("--series-2");
    if (!timeline.length) {
      for (const id of ["trafficChart", "heldChart", "roundChart", "cpuChart", "memChart"]) noData($(id), "No round has finished yet.");
      $("trafficLegend").textContent = "";
      return;
    }
    const traffic = [{ name: "Fog tier intake", color: s2, points: pts(timeline, "fog_in", MB) }, { name: "Server intake", color: s1, points: pts(timeline, "server_in", MB) }];
    Charts.legend($("trafficLegend"), traffic);
    lines($("trafficChart"), traffic, fmt.mb, 240);
    const charts = [
      ["heldChart", "rejected", "Rejected at fog gates", fmt.int, 240],
      ["roundChart", "seconds", "Round time", fmt.s, 180],
      ["cpuChart", "cpu_pct", "CPU", (v) => (v >= 10 || v === 0 ? v.toFixed(0) : v.toFixed(1)), 180],
      ["memChart", "peak_mb", "Peak memory", (v) => v.toFixed(0), 180],
    ];
    for (const [id, key, name, f, h] of charts) {
      const p = pts(timeline, key);
      if (!p.length) noData($(id), key === "cpu_pct" ? "Needs two finished rounds." : "Not reported on this run.");
      else lines($(id), [{ name, color: s1, points: p }], f, h, key === "rejected");
    }
  }

  function fogValue(f, metric, lastRound) {
    if ((metric === "rate_in" || metric === "cpu_pct") && !state.live) return null;
    if (metric === "rate_in") return state.rates[f.name] ? state.rates[f.name].bytes / MB : null;
    if (metric === "bytes_in") return f.bytes_in / MB;
    if (metric === "rejected") return f.rejected;
    if (metric === "gate_ms") return lastRound?.fogs?.[f.name]?.gate_ms ?? null;
    if (metric === "cpu_pct") return state.rates[f.name]?.cpu ?? null;
    return null;
  }

  function drawFogs(fogs, lastRound) {
    const metric = $("fogMetric").value;
    const top = Number($("fogTop").value);
    const rows = fogs.map((f) => ({ name: f.name, value: fogValue(f, metric, lastRound) })).filter((r) => r.value !== null && r.value !== undefined);
    rows.sort((a, b) => b.value - a.value);
    const shown = top ? rows.slice(0, top) : rows;
    $("fogSub").textContent = `${fogs.length} nodes${top && rows.length > top ? `, busiest ${top} shown` : ""}`;
    const f = metric === "rejected" ? fmt.int : metric === "gate_ms" ? fmt.ms : metric === "cpu_pct" ? (v) => v.toFixed(0) : fmt.mb;
    if (!shown.length && !state.live && (metric === "rate_in" || metric === "cpu_pct")) noData($("fogBars"), "Nothing is flowing now that the run has stopped. Choose Intake so far, Rejected or Gate time to see how the load was spread.");
    else if (!shown.length) noData($("fogBars"), metric === "rate_in" || metric === "cpu_pct" ? "Measuring: this needs two readings." : "Not in this run's feed yet.");
    else Charts.hbars($("fogBars"), shown, { color: Charts.css("--series-1"), fmt: f, labelWidth: 120, tipName: $("fogMetric").selectedOptions[0].textContent });

    const body = document.querySelector("#fogTable tbody");
    body.textContent = "";
    for (const fog of [...fogs].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }))) {
      const cpu = fogValue(fog, "cpu_pct");
      body.appendChild(row([
        { text: fog.name },
        { text: fmt.int(fog.devices), cls: "num" },
        { text: fmt.mb(fog.bytes_in / MB), cls: "num" },
        { text: fog.forwarded_bytes === null ? "n/a" : fmt.mb(fog.forwarded_bytes / MB), cls: "num" },
        { text: fmt.int(fog.rejected), cls: "num" },
        { text: fmt.ms(fogValue(fog, "gate_ms", lastRound)), cls: "num" },
        { text: cpu === null ? "n/a" : cpu.toFixed(0), cls: "num" },
        { text: fmt.int(fog.peak_mb), cls: "num" },
      ]));
    }
  }

  /* ---------- forecast ---------- */
  // Every measure the scale runs may carry. Only those present in the file are offered.
  const MEASURES = [
    { key: "server_bytes_in_per_round", label: "Server intake per round", unit: "bytes" },
    { key: "round_seconds", label: "Round time", unit: "s" },
    { key: "server_cpu_s_per_round", label: "Server CPU time per round", unit: "s" },
    { key: "server_peak_mb", label: "Server peak memory", unit: "MB" },
    // A fog node gates only its own devices, so with a fixed number of devices per node its gate time
    // does not grow with the federation: the forecast is the measured level, not a trend.
    { key: "gate_ms_per_fog", label: "Gate time per fog node", unit: "ms", flat: true },
  ];
  // The set-ups the scale runs compare. Colours follow the set-up, never its rank.
  const SETUPS = [
    { id: "central", name: "No fog tier", color: "--series-2" },
    { id: "fog_updates", name: "Fog nodes forward updates", color: "--series-1" },
    { id: "fog_aggregate", name: "Fog nodes send one combined update", color: "--series-3" },
  ];
  const setupOf = (r) => r.setup ?? (r.fog_tier ? (r.forward === "aggregate" ? "fog_aggregate" : "fog_updates") : "central");

  // Straight line by least squares, y = a + b·x, because every measured series grows in proportion
  // to devices. R² is on the measured points. A fit that goes to zero or below is not drawn there.
  function fitLine(points) {
    const xs = new Set(points.map((q) => q.x));
    if (xs.size < 2) return null;
    const k = points.length;
    const mx = points.reduce((a, q) => a + q.x, 0) / k, my = points.reduce((a, q) => a + q.y, 0) / k;
    let sxy = 0, sxx = 0, syy = 0;
    for (const q of points) { sxy += (q.x - mx) * (q.y - my); sxx += (q.x - mx) ** 2; syy += (q.y - my) ** 2; }
    const b = sxy / sxx, a = my - b * mx;
    const r2 = syy > 0 ? (sxy * sxy) / (sxx * syy) : 1;
    return { a, b, r2, n: k, xMin: Math.min(...xs), xMax: Math.max(...xs), at: (x) => a + b * x };
  }

  // The measured level for a flat measure: the median over runs at the measured devices per node.
  function fitFlat(points, perNode) {
    const full = points.filter((p) => !perNode || (n(p.run.fogs) > 0 && Math.round(p.x / n(p.run.fogs)) === perNode));
    const use = (full.length ? full : points).map((p) => p.y).sort((a, b) => a - b);
    if (!use.length) return null;
    const mid = use[Math.floor(use.length / 2)];
    return { flat: true, n: use.length, xMin: Math.min(...points.map((p) => p.x)), xMax: Math.max(...points.map((p) => p.x)), at: () => mid };
  }
  const fitFor = (m, points) => (m.flat ? fitFlat(points, n(state.scale?.devices_per_fog)) : fitLine(points));
  const fitNote = (f) => (f.flat ? `measured level, median of ${f.n} runs` : `R² ${f.r2.toFixed(3)}`);

  async function loadScale() {
    try {
      state.scale = await getJSON("/api/fog/scale");
    } catch (err) {
      state.scale = null;
      forecastReady(false);
      $("fcEmpty").hidden = false;
      $("fcEmpty").textContent = err.status === 404
        ? "No scale measurements yet. The forecast appears once runs at several sizes have been measured (python -m experiments.fog_scale)."
        : err.message;
      return;
    }
    const runs = state.scale.runs || [];
    const present = MEASURES.filter((m) => runs.some((r) => n(r[m.key]) !== null));
    const sel = $("fcMetric");
    const keep = sel.value;
    sel.textContent = "";
    for (const m of present) {
      const opt = make("option", "", m.label);
      opt.value = m.key;
      if (m.key === keep) opt.selected = true;
      sel.appendChild(opt);
    }
    if (!state.perFogSet && n(state.scale.devices_per_fog)) $("fcPerFog").value = n(state.scale.devices_per_fog);
    renderForecast();
  }
  function forecastReady(ready) {
    for (const node of document.querySelectorAll("#forecastCard .fc-body")) node.hidden = !ready;
  }

  function seriesFor(key, setup) {
    return (state.scale?.runs || []).filter((r) => setupOf(r) === setup).map((r) => ({ x: n(r.devices), y: n(r[key]), run: r })).filter((p) => p.x > 0 && p.y !== null);
  }

  function renderForecast() {
    const scale = state.scale || {};
    const runs = scale.runs || [];
    forecastReady(runs.length > 0);
    if (!runs.length) {
      $("fcEmpty").hidden = false;
      $("fcEmpty").textContent = "The scale file has no runs yet.";
      return;
    }
    $("fcEmpty").hidden = true;
    const target = Number($("fcDevices").value);
    const perFog = Math.max(1, Number($("fcPerFog").value) || 1);
    const perDay = Math.max(1, Number($("fcRounds").value) || 1);
    const measuredPerFog = n(scale.devices_per_fog);
    const label = `${target.toLocaleString()} devices`;
    $("fcTarget").textContent = label;
    $("fcTarget2").textContent = label;

    // Where the measurements come from, so nobody reads a forecast as a measurement.
    const sizes = [...new Set(runs.map((r) => n(r.devices)))].sort((a, b) => a - b);
    const machine = scale.machine ? `${scale.machine.cpus ?? "?"}-CPU ${String(scale.machine.platform || "").split("-")[0] || "machine"}` : null;
    $("fcSource").textContent = [
      `Measured at ${sizes.map((v) => v.toLocaleString()).join(", ")} devices`,
      scale.data ? `on ${scale.data}` : null,
      machine ? `on a ${machine}` : null,
      scale.rounds ? `${scale.rounds} rounds each` : null,
      scale.attack ? `attack ${pretty(scale.attack)}` : null,
      measuredPerFog ? `${measuredPerFog} devices per fog node` : null,
      scale.measured_at ? `measured ${new Date(scale.measured_at).toLocaleString()}` : null,
    ].filter(Boolean).join(" · ");

    const key = $("fcMetric").value;
    const measure = MEASURES.find((m) => m.key === key);
    const groups = SETUPS.map((g) => ({ ...g, color: Charts.css(g.color), points: seriesFor(key, g.id) })).filter((g) => g.points.length);
    for (const g of groups) g.fit = fitFor(measure, g.points);
    Charts.legend($("fcLegend"), groups.map((g) => ({ name: g.name, color: g.color })));
    forecastChart($("fcChart"), groups, target, measure);

    // Forecast table: every measure and set-up at the target size.
    const present = SETUPS.filter((g) => runs.some((r) => setupOf(r) === g.id));
    const head = document.querySelector("#fcTable thead");
    head.textContent = "";
    const hr = document.createElement("tr");
    hr.appendChild(make("th", "", "Measure"));
    for (const g of present) hr.appendChild(make("th", "num", g.name));
    head.appendChild(hr);
    const body = document.querySelector("#fcTable tbody");
    body.textContent = "";
    for (const m of MEASURES) {
      const fits = present.map((g) => fitFor(m, seriesFor(m.key, g.id)));
      if (!fits.some(Boolean)) continue;
      const cells = fits.map((f) => {
        if (!f) return { text: "not measured", cls: "num muted" };
        const v = f.at(target);
        const wrap = make("div", "");
        wrap.appendChild(make("div", "", v > 0 ? human(v, m.unit) : "n/a"));
        wrap.appendChild(make("div", "small muted", fitNote(f)));
        return { node: wrap, cls: "num" };
      });
      body.appendChild(row([{ text: m.label }, ...cells]));
    }
    const beyond = target > Math.max(...sizes);
    $("fcTag").className = beyond ? "tag warn" : "tag ok";
    $("fcTag").textContent = beyond ? `forecast: ${Math.round(target / Math.max(...sizes)).toLocaleString()}× the largest measured run` : "within the measured range";
    $("fcPerFogNote").textContent = measuredPerFog && perFog !== measuredPerFog
      ? `Server forecasts assume ${measuredPerFog} devices per fog node, as measured. Your ${perFog} changes only the fog node count and intake per node below.`
      : "";

    // Files and storage: counts follow from the device count; sizes are measured.
    const files = document.querySelector("#fcFiles tbody");
    files.textContent = "";
    const sizesB = runs.map((r) => n(r.update_bytes)).filter((v) => v > 0).sort((a, b) => a - b);
    const updateBytes = sizesB.length ? sizesB[Math.floor(sizesB.length / 2)] : null;
    const fogNodes = Math.ceil(target / perFog);
    const add = (name, value, from) => files.appendChild(row([{ text: name }, { text: value, cls: "num" }, { text: from, cls: "wrap small muted" }]));
    add("Fog nodes needed", human(fogNodes, "count"), `${perFog} devices per fog node`);
    add("Update files per round", human(target, "count"), "one model update per device per round");
    add("Update files per day", human(target * perDay, "count"), `${perDay} rounds per day`);
    add("Update size", updateBytes ? human(updateBytes, "bytes") : "n/a", "measured: one update of the current model");
    if (updateBytes) {
      add("Update storage per day", human(target * perDay * updateBytes, "bytes"), "files per day × measured update size");
      add("Intake per fog node per round", human(perFog * updateBytes, "bytes"), "devices per fog node × measured update size");
      add("Server intake per round, combined updates", human(fogNodes * updateBytes, "bytes"), "one combined update per fog node × measured update size");
    }
    add("Ledger records per day", human(target * perDay, "count"), "one trust record per device per round, plus one model anchor per round");

    // The measured runs themselves.
    const cols = ["setup", "devices", "fogs", ...MEASURES.map((m) => m.key).filter((k) => runs.some((r) => n(r[k]) !== null))];
    const rh = document.querySelector("#fcRuns thead");
    rh.textContent = "";
    const tr = document.createElement("tr");
    for (const c of cols) tr.appendChild(make("th", c === "setup" ? "" : "num", MEASURES.find((m) => m.key === c)?.label || pretty(c)));
    rh.appendChild(tr);
    const rb = document.querySelector("#fcRuns tbody");
    rb.textContent = "";
    const order = Object.fromEntries(SETUPS.map((g, i) => [g.id, i]));
    for (const r of [...runs].sort((a, b) => (a.devices - b.devices) || (order[setupOf(a)] - order[setupOf(b)]))) {
      rb.appendChild(row(cols.map((c) => {
        if (c === "setup") return { text: SETUPS.find((g) => g.id === setupOf(r))?.name ?? setupOf(r) };
        const m = MEASURES.find((q) => q.key === c);
        const v = n(r[c]);
        return { text: v === null ? "" : m ? human(v, m.unit) : v.toLocaleString(), cls: "num" };
      })));
    }
  }

  // Log-log chart: measured dots, the fitted line across the measured range, dashed beyond it.
  function forecastChart(host, groups, target, measure) {
    host.textContent = "";
    if (!groups.length) return noData(host, "No measured runs carry this measure.");
    const NS = "http://www.w3.org/2000/svg";
    const el = (name, attrs, parent) => {
      const node = document.createElementNS(NS, name);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      parent.appendChild(node);
      return node;
    };
    const css = Charts.css;
    const W = Math.max(420, host.clientWidth || 800), H = 320, m = { l: 70, r: 140, t: 14, b: 38 };
    const allX = groups.flatMap((g) => g.points.map((p) => p.x));
    const xLo = 10 ** Math.floor(Math.log10(Math.min(...allX)));
    const xHi = 10 ** Math.ceil(Math.log10(Math.max(target, ...allX)));
    const ys = groups.flatMap((g) => [...g.points.map((p) => p.y), ...(g.fit ? [g.fit.at(target)] : [])]).filter((v) => v > 0);
    const yLo = 10 ** Math.floor(Math.log10(Math.min(...ys)));
    const yHi = 10 ** Math.ceil(Math.log10(Math.max(...ys)));
    const px = (x) => m.l + ((Math.log10(x) - Math.log10(xLo)) / (Math.log10(xHi) - Math.log10(xLo))) * (W - m.l - m.r);
    const py = (y) => H - m.b - ((Math.log10(y) - Math.log10(yLo)) / Math.max(1e-9, Math.log10(yHi) - Math.log10(yLo))) * (H - m.t - m.b);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${measure.label} against devices, measured and forecast` }, host);
    const decades = (lo, hi) => { const out = []; for (let v = lo; v <= hi * 1.0001; v *= 10) out.push(v); return out; };
    const yd = decades(yLo, yHi);
    const yStep = Math.ceil(yd.length / 6);
    yd.forEach((v, i) => {
      el("line", { x1: m.l, x2: W - m.r, y1: py(v), y2: py(v), stroke: i === 0 ? css("--axis") : css("--grid"), "stroke-width": 1 }, svg);
      if (i % yStep === 0) el("text", { x: m.l - 6, y: py(v) + 4, "text-anchor": "end" }, svg).textContent = human(v, measure.unit);
    });
    for (const v of decades(xLo, xHi)) el("text", { x: px(v), y: H - m.b + 16, "text-anchor": "middle" }, svg).textContent = human(v, "count").replace(" million", "M").replace(" billion", "B");
    el("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, svg).textContent = "devices (log scale)";
    el("line", { x1: px(target), x2: px(target), y1: m.t, y2: H - m.b, stroke: css("--text-2"), "stroke-width": 1, "stroke-dasharray": "2 3" }, svg);

    const tipOn = (node, fn) => {
      node.addEventListener("pointermove", fn);
      node.addEventListener("focus", fn);
      node.addEventListener("pointerleave", Charts.hideTip);
      node.addEventListener("blur", Charts.hideTip);
    };
    const ends = [];
    for (const g of groups) {
      if (g.fit) {
        // Sample the line in log steps; skip any stretch where the fit is zero or negative.
        const seg = (a, b) => {
          const k = 40, out = [];
          let pen = false;
          for (let i = 0; i <= k; i++) {
            const x = a * (b / a) ** (i / k), y = g.fit.at(x);
            if (!(y > 0)) { pen = false; continue; }
            out.push(`${pen ? "L" : "M"}${px(x).toFixed(1)} ${py(Math.max(y, yLo)).toFixed(1)}`);
            pen = true;
          }
          return out.join(" ");
        };
        el("path", { d: seg(g.fit.xMin, g.fit.xMax), fill: "none", stroke: g.color, "stroke-width": 2 }, svg);
        if (target > g.fit.xMax) el("path", { d: seg(g.fit.xMax, target), fill: "none", stroke: g.color, "stroke-width": 2, "stroke-dasharray": "6 5" }, svg);
        const fy = g.fit.at(target);
        if (fy > 0) {
          const ring = el("circle", { cx: px(target), cy: py(fy), r: 5, fill: css("--surface"), stroke: g.color, "stroke-width": 2, tabindex: 0 }, svg);
          tipOn(ring, (evt) => Charts.showTip(evt, `${g.name}: forecast at ${target.toLocaleString()} devices`, [{ color: g.color, value: human(fy, measure.unit), name: g.fit.flat ? fitNote(g.fit) : `straight-line fit, ${fitNote(g.fit)}` }]));
          ends.push({ y: py(fy), text: `${human(fy, measure.unit)} forecast` });
        }
      }
      for (const p of g.points) {
        if (!(p.y > 0)) continue;
        const dot = el("circle", { cx: px(p.x), cy: py(p.y), r: 4.5, fill: g.color, class: "measured", tabindex: 0 }, svg);
        tipOn(dot, (evt) => Charts.showTip(evt, `${g.name}: measured, ${p.x.toLocaleString()} devices`, [{ color: g.color, value: human(p.y, measure.unit), name: measure.label }]));
      }
    }
    ends.sort((a, b) => a.y - b.y);
    let last = -Infinity;
    for (const e of ends) {
      const y = Math.max(e.y, last + 14);
      last = y;
      el("text", { x: px(target) + 9, y: y + 4, class: "value" }, svg).textContent = e.text;
    }
  }

  /* ---------- wiring ---------- */
  function initTheme() {
    const saved = localStorage.getItem("theme");
    if (saved) document.documentElement.dataset.theme = saved;
    $("themeBtn").addEventListener("click", () => {
      const dark = document.documentElement.dataset.theme
        ? document.documentElement.dataset.theme === "dark"
        : matchMedia("(prefers-color-scheme: dark)").matches;
      document.documentElement.dataset.theme = dark ? "light" : "dark";
      localStorage.setItem("theme", document.documentElement.dataset.theme);
      if (state.feed) render();
      if (state.scale) renderForecast();
    });
  }

  $("pollEvery").textContent = String(POLL_MS / 1000);
  $("pauseBtn").addEventListener("click", () => {
    state.paused = !state.paused;
    $("pauseBtn").setAttribute("aria-pressed", String(state.paused));
    $("pauseBtn").textContent = state.paused ? "Resume" : "Pause";
    if (state.paused) setPill("", "Paused");
    else poll();
  });
  $("fogMetric").addEventListener("change", () => state.feed && render());
  $("fogTop").addEventListener("change", () => state.feed && render());
  for (const id of ["fcMetric", "fcDevices", "fcPerFog", "fcRounds"]) $(id).addEventListener("change", renderForecast);
  $("fcPerFog").addEventListener("change", () => { state.perFogSet = true; });
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { if (state.feed) render(); if (state.scale) renderForecast(); }, 150);
  });
  initTheme();
  getJSON("/api/options").then((o) => { state.classes = o.classes || []; }).catch(() => {});
  poll();
  setInterval(poll, POLL_MS);
  loadScale();
  setInterval(loadScale, 30000); // new scale runs appear without a reload
})();
