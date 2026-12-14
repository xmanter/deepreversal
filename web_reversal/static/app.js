(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const KC = window.klinecharts;
  const FONT = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif';

  const C = {
    red: "#e05a5a",
    green: "#2ebd85",
    blue: "#5b8cff",
    gold: "#f0b90b",
    purple: "#a78bfa",
    orange: "#e59a3a",
    muted: "#8a93a6",
    faint: "#5f687a",
    text: "#e7e9ef",
  };

  const state = {
    list: [],
    groups: { pending: [], triggered: [] },
    counts: { pending: 0, triggered: 0, new_today: 0 },
    tab: "all",
    date: null,
    generatedAt: null,
    refreshing: false,
    filtered: [],
    currentIndex: -1,
    detail: null,
    cache: new Map(),
    range: 180,
    query: "",
    loadingCode: null,
    reqSeq: 0,
    chart: null,
    currentBars: [],
    seq: 0,
  };

  // ------------------------------------------------------------ format

  const fmtPrice = (v) => {
    if (v === null || v === undefined || !Number.isFinite(+v)) return "--";
    return (+v).toFixed(2);
  };
  const fmtPct = (v) => {
    if (v === null || v === undefined || !Number.isFinite(+v)) return "--";
    const n = +v;
    return `${n >= 0 ? "+" : ""}${n.toFixed(2)}%`;
  };
  const fmtAmount = (v) => {
    if (v === null || v === undefined || !Number.isFinite(+v)) return "--";
    return `${(+v).toFixed(2)} 亿`;
  };
  const fmtHist = (v) =>
    v === null || v === undefined || !Number.isFinite(+v) ? "--" : (+v).toFixed(2);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));

  const dateTs = (date) => new Date(`${date}T00:00:00+08:00`).getTime();

  // ------------------------------------------------------------ KLineCharts 扩展

  function registerExtensions() {
    KC.registerIndicator({
      name: "MACD_STRATEGY",
      shortName: "MACD",
      calcParams: [12, 26, 9],
      precision: 4,
      figures: [
        { key: "dif", title: "DIF: ", type: "line" },
        { key: "dea", title: "DEA: ", type: "line" },
        {
          key: "hist",
          title: "HIST: ",
          type: "bar",
          baseValue: 0,
          styles: ({ data }) => ({
            color: (data.current?.hist ?? 0) >= 0 ? C.red : C.green,
          }),
        },
      ],
      styles: {
        lines: [{ color: C.blue }, { color: C.orange }],
        bars: [{ upColor: C.red, downColor: C.green, noChangeColor: C.muted }],
      },
      // 使用后端已经算好的 DIF / DEA / HIST，保证和 Python 口径完全一致
      calc: (dataList) => dataList.map((d) => ({
        dif: d.dif, dea: d.dea, hist: d.hist,
      })),
    });

    KC.registerOverlay({
      name: "pivotMark",
      totalStep: 1,
      lock: true,
      needDefaultPointFigure: false,
      needDefaultXAxisFigure: false,
      needDefaultYAxisFigure: false,
      createPointFigures: ({ coordinates, overlay }) => {
        const x = coordinates[0].x;
        const y = coordinates[0].y;
        const kind = overlay.extendData?.kind || "H";
        const up = kind === "H";
        const color = up ? C.red : C.green;
        return [
          {
            type: "polygon",
            attrs: {
              coordinates: up
                ? [{ x, y: y - 4 }, { x: x - 5, y: y - 12 }, { x: x + 5, y: y - 12 }]
                : [{ x, y: y + 4 }, { x: x - 5, y: y + 12 }, { x: x + 5, y: y + 12 }],
            },
            styles: { color, borderColor: color, borderSize: 0 },
          },
        ];
      },
    });

    KC.registerOverlay({
      name: "fractalMark",
      totalStep: 1,
      lock: true,
      needDefaultPointFigure: false,
      needDefaultXAxisFigure: false,
      needDefaultYAxisFigure: false,
      createPointFigures: ({ coordinates }) => {
        const x = coordinates[0].x;
        const y = coordinates[0].y;
        return [
          {
            type: "circle",
            attrs: { x, y, r: 5 },
            styles: { style: "stroke", color: C.green, borderColor: C.green, borderSize: 1.2 },
          },
          {
            type: "text",
            attrs: { x, y: y + 17, text: "底分型", align: "center", baseline: "middle" },
            styles: {
              color: C.green,
              size: 10,
              family: FONT,
              weight: "600",
              backgroundColor: "transparent",
              borderSize: 0,
              paddingLeft: 0,
              paddingRight: 0,
              paddingTop: 0,
              paddingBottom: 0,
            },
          },
        ];
      },
    });

    KC.registerOverlay({
      name: "pointLabel",
      totalStep: 1,
      lock: true,
      needDefaultPointFigure: false,
      needDefaultXAxisFigure: false,
      needDefaultYAxisFigure: false,
      createPointFigures: ({ coordinates, overlay }) => {
        const x = coordinates[0].x;
        const y = coordinates[0].y;
        const data = overlay.extendData || {};
        const above = data.above !== false;
        return [
          {
            type: "circle",
            attrs: { x, y, r: 2.5 },
            styles: { color: data.color || C.muted, borderSize: 0 },
          },
          {
            type: "text",
            attrs: {
              x,
              y: above ? y - 9 : y + 10,
              text: data.text || "",
              align: "center",
              baseline: "middle",
            },
            styles: {
              color: data.color || C.muted,
              size: 9.5,
              family: FONT,
              weight: "500",
              backgroundColor: "rgba(11,14,19,0.86)",
              borderSize: 0,
              paddingLeft: 3,
              paddingRight: 3,
              paddingTop: 1,
              paddingBottom: 1,
            },
          },
        ];
      },
    });
  }

  // ------------------------------------------------------------ chart

  function chartStyles() {
    return {
      grid: {
        horizontal: { color: "#1b2230" },
        vertical: { color: "#1b2230" },
      },
      candle: {
        bar: {
          upColor: C.red,
          downColor: C.green,
          noChangeColor: C.muted,
          upBorderColor: C.red,
          downBorderColor: C.green,
          noChangeBorderColor: C.muted,
          upWickColor: C.red,
          downWickColor: C.green,
          noChangeWickColor: C.muted,
        },
        tooltip: {
          showRule: "follow_cross",
          offsetTop: 48,
          offsetLeft: 8,
        },
        priceMark: {
          high: { show: false },
          low: { show: false },
        },
      },
      xAxis: {
        axisLine: { color: "#2a3343" },
        tickLine: { color: "#2a3343" },
        tickText: { color: C.muted, size: 10, family: FONT },
      },
      yAxis: {
        axisLine: { color: "#2a3343" },
        tickLine: { color: "#2a3343" },
        tickText: { color: C.muted, size: 10, family: FONT },
      },
      crosshair: {
        horizontal: { line: { color: "#8a93a6" } },
        vertical: { line: { color: "#8a93a6" } },
      },
    };
  }

  function initChart() {
    const chart = KC.init("chart", {
      locale: "zh-CN",
      timezone: "Asia/Shanghai",
      styles: "dark",
      layout: {
        barSpaceLimit: { min: 2, max: 40 },
        pane: { minHeight: 60 },
        yAxis: { position: "right" },
      },
    });
    state.chart = chart;
    chart.setStyles(chartStyles());
    chart.setSymbol({ ticker: "----", pricePrecision: 2, volumePrecision: 0 });
    chart.setPeriod({ span: 1, type: "day" });

    chart.createIndicator(
      { name: "MA", calcParams: [5, 10, 20], paneId: "candle_pane" },
      true,
    );
    chart.createIndicator(
      { name: "VOL", calcParams: [5, 10, 20], paneId: "vol_pane" },
      false,
    );
    chart.createIndicator(
      { name: "MACD_STRATEGY", paneId: "macd_pane" },
      false,
    );

    layoutPanes();

    chart.setDataLoader({
      getBars: ({ type, callback }) => {
        if (type !== "init") {
          callback([], false);
          return;
        }
        const token = state.seq;
        callback(state.currentBars, false);
        setTimeout(() => {
          if (token === state.seq) drawOverlays();
        }, 80);
      },
    });
  }

  function layoutPanes() {
    if (!state.chart) return;
    const wrap = document.querySelector(".canvas-wrap");
    const h = wrap?.clientHeight || 620;
    const candle = Math.max(200, Math.round(h * 0.48));
    const vol = Math.max(56, Math.round(h * 0.13));
    const macd = Math.max(100, Math.round(h * 0.23));
    state.chart.setPaneOptions({ id: "candle_pane", height: candle });
    state.chart.setPaneOptions({ id: "vol_pane", height: vol });
    state.chart.setPaneOptions({ id: "macd_pane", height: macd });
  }

  function fitBarSpace(n) {
    if (!state.chart || !n) return;
    const wrap = document.querySelector(".canvas-wrap");
    const size = state.chart.getSize("candle_pane");
    const width = size?.width || wrap?.clientWidth || 1200;
    const space = Math.max(2, Math.min(28, (width - 64) / n));
    state.chart.setBarSpace(space);
    state.chart.scrollToRealTime(0);
  }

  function toKLine(bar) {
    return {
      timestamp: dateTs(bar.date),
      open: bar.o,
      high: bar.h,
      low: bar.l,
      close: bar.c,
      volume: bar.v ?? 0,
      dif: bar.dif,
      dea: bar.dea,
      hist: bar.hist,
    };
  }

  function loadChart(detail) {
    if (!state.chart || !detail) return;
    const n = Math.min(state.range, detail.bars.length);
    const bars = detail.bars.slice(-n);
    state.currentBars = bars.map(toKLine);
    const token = ++state.seq;

    const ticker = detail.summary.code;
    if (state.chart.getSymbol()?.ticker !== ticker) {
      state.chart.setSymbol({
        ticker,
        pricePrecision: 2,
        volumePrecision: 0,
      });
    } else {
      state.chart.resetData();
    }

    const first = bars[0]?.date || "";
    const last = bars[bars.length - 1]?.date || "";
    $("#window-label").textContent = `${first} ~ ${last} · ${n} 根`;

    setTimeout(() => {
      if (token !== state.seq) return;
      fitBarSpace(n);
      state.chart.scrollToRealTime(0);
    }, 120);
  }

  function drawOverlays() {
    const chart = state.chart;
    const d = state.detail;
    const bars = state.currentBars;
    if (!chart || !d || bars.length < 2) return;

    chart.removeOverlay({ paneId: "candle_pane" });
    chart.removeOverlay({ paneId: "macd_pane" });

    const first = bars[0].timestamp;
    const last = bars[bars.length - 1].timestamp;
    const inRange = (date) => {
      const t = dateTs(date);
      return t >= first && t <= last;
    };

    const addTag = (label, point, color) => {
      if (!point || !inRange(point.date)) return;
      chart.createOverlay({
        name: "simpleTag",
        paneId: "candle_pane",
        lock: true,
        needDefaultPointFigure: false,
        needDefaultXAxisFigure: false,
        points: [{ timestamp: dateTs(point.date), value: point.price }],
        extendData: `${label} ${fmtPrice(point.price)}`,
        styles: {
          line: { color, size: 1, style: "dashed" },
          text: {
            color,
            size: 10,
            family: FONT,
            backgroundColor: "rgba(17,21,29,0.92)",
            borderSize: 0,
            paddingLeft: 4,
            paddingRight: 4,
            paddingTop: 2,
            paddingBottom: 2,
          },
        },
      });
    };

    addTag("H0", d.h0, C.orange);
    addTag("低", d.low, C.green);
    addTag("顶", d.top, C.blue);

    if (d.reclaim && inRange(d.reclaim.date)) {
      chart.createOverlay({
        name: "verticalStraightLine",
        paneId: "candle_pane",
        lock: true,
        needDefaultPointFigure: false,
        needDefaultXAxisFigure: false,
        needDefaultYAxisFigure: false,
        points: [{ timestamp: dateTs(d.reclaim.date), value: d.summary.top_price }],
        styles: { line: { color: C.purple, size: 1, style: "dashed" } },
      });
      chart.createOverlay({
        name: "pointLabel",
        paneId: "candle_pane",
        lock: true,
        points: [{ timestamp: dateTs(d.reclaim.date), value: d.summary.top_price }],
        extendData: { text: "收回", color: C.purple, above: true },
      });
    }

    for (const p of d.pivots || []) {
      if (!inRange(p.date)) continue;
      chart.createOverlay({
        name: "pivotMark",
        paneId: "candle_pane",
        lock: true,
        points: [{ timestamp: dateTs(p.date), value: p.price }],
        extendData: { kind: p.kind },
      });
    }

    // 笔：把相邻摆动点连起来
    const strokes = (d.pivots || [])
      .filter((p) => inRange(p.date))
      .sort((a, b) => a.t - b.t);
    for (let i = 1; i < strokes.length; i += 1) {
      chart.createOverlay({
        name: "segment",
        paneId: "candle_pane",
        lock: true,
        needDefaultPointFigure: false,
        needDefaultXAxisFigure: false,
        needDefaultYAxisFigure: false,
        points: [
          { timestamp: dateTs(strokes[i - 1].date), value: strokes[i - 1].price },
          { timestamp: dateTs(strokes[i].date), value: strokes[i].price },
        ],
        styles: { line: { color: "rgba(240,185,11,0.55)", size: 1, style: "dashed" } },
      });
    }

    if (d.bottom && inRange(d.bottom.date)) {
      chart.createOverlay({
        name: "fractalMark",
        paneId: "candle_pane",
        lock: true,
        points: [{ timestamp: dateTs(d.bottom.date), value: d.bottom.price }],
      });
      if (d.bottom.confirm_date && inRange(d.bottom.confirm_date)) {
        chart.createOverlay({
          name: "verticalStraightLine",
          paneId: "candle_pane",
          lock: true,
          needDefaultPointFigure: false,
          needDefaultXAxisFigure: false,
          needDefaultYAxisFigure: false,
          points: [{ timestamp: dateTs(d.bottom.confirm_date), value: d.bottom.price }],
          styles: { line: { color: C.green, size: 1, style: "dashed" } },
        });
        chart.createOverlay({
          name: "pointLabel",
          paneId: "candle_pane",
          lock: true,
          points: [{ timestamp: dateTs(d.bottom.confirm_date), value: d.bottom.price }],
          extendData: { text: "底分型确认", color: C.green, above: false },
        });
      }
    }

    for (const div of d.divergences || []) {
      if (!inRange(div.prev_date) || !inRange(div.date)) continue;
      const color = div.is_divergence ? C.purple : C.muted;
      chart.createOverlay({
        name: "segment",
        paneId: "macd_pane",
        lock: true,
        needDefaultPointFigure: false,
        needDefaultXAxisFigure: false,
        needDefaultYAxisFigure: false,
        points: [
          { timestamp: dateTs(div.prev_date), value: div.prev_hist },
          { timestamp: dateTs(div.date), value: div.hist },
        ],
        styles: { line: { color, size: 1.2, style: "dashed" } },
      });

      const addPoint = (date, value, text, pointColor, above) => {
        chart.createOverlay({
          name: "pointLabel",
          paneId: "macd_pane",
          lock: true,
          points: [{ timestamp: dateTs(date), value }],
          extendData: { text, color: pointColor, above },
        });
      };
      addPoint(div.prev_date, div.prev_hist, fmtHist(div.prev_hist), C.muted, div.prev_hist < 0);
      addPoint(div.date, div.hist, fmtHist(div.hist), color, div.hist < 0);
    }
  }

  // ------------------------------------------------------------ list

  function stockItem(s) {
    const up = (s.pct ?? 0) >= 0;
    const pending = s.group === "pending";
    const tail = pending
      ? `<span>距顶 ${s.distance_to_top ?? "--"}%</span><span>底分型 ${s.days_pending ?? "--"} 天</span>`
      : `<span>收回 ${s.days_since_reclaim ?? "--"} 天</span><span>反弹 ${s.rebound ?? "--"}%</span>`;
    return `
      <div class="stock-item ${s.code === state.list[state.currentIndex]?.code ? "active" : ""} ${s.new_today ? "new" : ""}" data-code="${esc(s.code)}">
        <div class="stock-main">
          <span class="stock-code">${esc(s.code)}</span>
          <span class="stock-name">${esc(s.name)}</span>
        </div>
        <div class="stock-price">${fmtPrice(s.close)}</div>
        <div class="stock-sub">
          <span class="${up ? "up" : "down"}">${fmtPct(s.pct)}</span>
          ${tail}
          <span class="stock-badge">${s.divergence_count} 次</span>
        </div>
      </div>`;
  }

  function renderList() {
    const list = $("#stock-list");
    const q = state.query.toLowerCase();
    const match = (s) =>
      !q || s.code.toLowerCase().includes(q) || s.name.toLowerCase().includes(q);
    const pending = state.groups.pending.filter(match);
    const triggered = state.groups.triggered.filter(match);
    const showPending = state.tab !== "triggered";
    const showTriggered = state.tab !== "pending";
    state.filtered = [
      ...(showPending ? pending : []),
      ...(showTriggered ? triggered : []),
    ];
    state.list = [...state.groups.pending, ...state.groups.triggered];

    $("#tab-all").textContent = state.counts.pending + state.counts.triggered;
    $("#tab-pending").textContent = state.counts.pending;
    $("#tab-triggered").textContent = state.counts.triggered;
    document.querySelectorAll("#side-tabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === state.tab);
    });

    if (!state.filtered.length) {
      list.innerHTML = `<div style="padding:18px 10px;color:var(--faint);font-size:12px">没有匹配的股票</div>`;
      return;
    }

    const section = (title, rows, total) => {
      if (!rows.length) return "";
      return `
        <div class="group-head"><span>${title}</span><b>${rows.length}${rows.length !== total ? ` / ${total}` : ""}</b></div>
        ${rows.map(stockItem).join("")}`;
    };

    list.innerHTML =
      (showPending ? section("① 待收回", pending, state.groups.pending.length) : "") +
      (showTriggered ? section("② 已收回", triggered, state.groups.triggered.length) : "");

    list.querySelectorAll(".stock-item").forEach((el) => {
      el.addEventListener("click", () => selectStock(el.dataset.code));
    });
  }

  // ------------------------------------------------------------ select

  async function selectStock(code) {
    const idx = state.list.findIndex((s) => s.code === code);
    if (idx < 0) return;
    state.currentIndex = idx;
    state.loadingCode = code;
    renderList();

    let detail = state.cache.get(code);
    if (!detail) {
      const seq = ++state.reqSeq;
      try {
        const res = await fetch(`/api/stock/${code}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        detail = await res.json();
        state.cache.set(code, detail);
        if (seq !== state.reqSeq) return;
      } catch (err) {
        if (seq !== state.reqSeq) return;
        showError(`加载 ${code} 失败：${err.message}`);
        return;
      }
    }
    if (state.loadingCode !== code) return;

    state.detail = detail;
    state.range = 180;
    updateRangeButtons();
    renderAll();
    history.replaceState(null, "", `#${code}`);
    const active = document.querySelector(`.stock-item[data-code="${code}"]`);
    if (active) active.scrollIntoView({ block: "nearest" });
  }

  function showError(message) {
    $("#summary").innerHTML = `<div class="summary-card" style="grid-column:1/-1">
      <div class="label">加载失败</div><div class="value small">${esc(message)}</div>
      <div class="sub">检查本地 server 是否还在运行。</div></div>`;
    $("#chain").innerHTML = "";
    $("#notes").innerHTML = "";
    state.currentBars = [];
    if (state.chart) state.chart.resetData();
    const empty = $("#chart-empty");
    empty.textContent = message;
    empty.classList.remove("hidden");
  }

  function renderAll() {
    const d = state.detail;
    if (!d) return;
    $("#chart-empty").classList.add("hidden");
    renderHeader(d);
    renderSummary(d);
    renderLogic(d);
    renderChain(d);
    renderNotes(d);
    loadChart(d);
  }

  function renderHeader(d) {
    const s = d.summary;
    const pending = s.group === "pending";
    $("#detail-code").textContent = s.code;
    $("#detail-name").textContent = s.name;
    $("#detail-date").textContent = `${s.date} 收盘`;
    $("#detail-badge").textContent = pending
      ? `待收回 · 第 ${(s.days_pending ?? 0) + 1} 天`
      : `已收回 · 观察 ${s.days_since_reclaim ?? 0} 天`;
    $("#detail-new").classList.toggle("hidden", !s.new_today);
    $("#detail-hint").textContent = pending
      ? `底分型 ${s.bottom_confirm_date} 已确认，等待收盘站上顶线 ${fmtPrice(s.top_price)}（还差 ${s.distance_to_top ?? "--"}%）`
      : `已于 ${s.reclaim_date} 首次站上顶线 ${fmtPrice(s.top_price)}，观察第 ${(s.days_since_reclaim ?? 0) + 1} 天 / 共 15 天`;
  }

  function renderSummary(d) {
    const s = d.summary;
    const up = (s.pct ?? 0) >= 0;
    const pending = s.group === "pending";
    const common = {
      label: "收盘 / 成交",
      value: fmtPrice(s.close),
      cls: up ? "up" : "down",
      sub: `<span class="${up ? "up" : "down"}">${fmtPct(s.pct)}</span> · 成交 ${fmtAmount(s.amount)}`,
    };
    const cards = pending ? [
      common,
      {
        label: "H0 局部高点",
        value: fmtPrice(s.h0_price),
        sub: `${esc(s.h0_date)} · 回撤 ${s.drawdown ?? "--"}%`,
      },
      {
        label: "最新低点",
        value: fmtPrice(s.low_price),
        sub: `${esc(s.low_date)} · 距今 ${s.low_age ?? "--"} 天`,
      },
      {
        label: "底分型",
        value: (s.bottom_confirm_date || "").slice(5),
        small: true,
        sub: `${esc(s.bottom_date)} 形成 · 已确认`,
      },
      {
        label: "待收回顶分型",
        value: fmtPrice(s.top_price),
        sub: `${esc(s.top_date)} · 距顶线 ${s.distance_to_top ?? "--"}%`,
      },
      {
        label: "待收回",
        value: `${s.days_pending ?? "--"} 天`,
        sub: `反弹 ${s.rebound ?? "--"}% · 前低 ${fmtPrice(s.stop_price)}`,
      },
    ] : [
      common,
      {
        label: "H0 局部高点",
        value: fmtPrice(s.h0_price),
        sub: `${esc(s.h0_date)} · 回撤 ${s.drawdown ?? "--"}%`,
      },
      {
        label: "最新低点",
        value: fmtPrice(s.low_price),
        sub: `${esc(s.low_date)} · 距今 ${s.low_age ?? "--"} 天`,
      },
      {
        label: "上一个顶分型",
        value: fmtPrice(s.top_price),
        sub: `${esc(s.top_date)} · 已收回`,
      },
      {
        label: "收回",
        value: (s.reclaim_date || "").slice(5),
        small: true,
        sub: `低点后 ${s.low_to_reclaim ?? "--"} 天 · 已观察 ${s.days_since_reclaim ?? "--"} 天`,
      },
      {
        label: "止损参考",
        value: fmtPrice(s.stop_price),
        sub: `距现价 <span class="warn">${s.stop_dist ?? "--"}%</span> · 反弹 ${s.rebound ?? "--"}%`,
      },
    ];
    $("#summary").innerHTML = cards.map((c) => `
      <div class="summary-card">
        <div class="label">${c.label}</div>
        <div class="value ${c.cls || ""} ${c.small ? "small" : ""}">${c.value}</div>
        <div class="sub">${c.sub}</div>
      </div>`).join("");
  }

  function renderLogic(d) {
    const el = $("#logic");
    const l = d.logic;
    if (!el) return;
    if (!l || !l.stages) {
      el.innerHTML = `<div style="padding:8px 0;color:var(--faint);font-size:12px">没有入选逻辑数据</div>`;
      return;
    }
    const icons = { ok: "✓", pending: "…", warn: "!", fail: "✗" };
    const rows = l.stages.map((s) => `
      <div class="logic-row ${s.status || "fail"}">
        <span class="logic-icon">${icons[s.status] || "·"}</span>
        <div class="logic-main">
          <div class="logic-title">${esc(s.label)}</div>
          <div class="logic-detail">${esc(s.detail || "")}</div>
        </div>
      </div>`).join("");
    el.innerHTML = rows;
  }

  function renderChain(d) {
    const rows = [];
    for (const item of d.chain || []) {
      const kind = item.kind === "H0" ? "H0" : item.kind;
      const cls = kind === "H0" ? "kind-H0" : kind === "H" ? "kind-H" : "kind-L";
      rows.push({
        kind,
        cls,
        date: item.date,
        price: item.price,
        hist: item.hist,
        hint: "",
      });
    }
    if (d.bottom) {
      rows.push({
        kind: "底", cls: "kind-B", date: d.bottom.date,
        price: d.bottom.price, hist: null, hint: `确认 ${d.bottom.confirm_date}`,
      });
    }
    if (d.top) {
      rows.push({
        kind: "顶", cls: "kind-T", date: d.top.date,
        price: d.top.price, hist: null,
        hint: d.summary.group === "pending" ? "待收回线" : "已收回",
      });
    }
    if (d.reclaim) {
      rows.push({
        kind: "收回", cls: "kind-R", date: d.reclaim.date,
        price: d.reclaim.price, hist: null,
        hint: `低点后 ${d.summary.low_to_reclaim ?? "--"} 天`,
      });
    } else if (d.summary.group === "pending") {
      rows.push({
        kind: "待", cls: "kind-P", date: d.window.end,
        price: d.summary.top_price, hist: null,
        hint: `距顶 ${d.summary.distance_to_top ?? "--"}%`,
      });
    }
    if (!rows.length) {
      $("#chain").innerHTML = `<div style="padding:14px 0;color:var(--faint);font-size:12px">没有结构数据</div>`;
      return;
    }
    $("#chain").innerHTML = rows.map((r) => `
      <div class="chain-row">
        <span class="chain-kind ${r.cls}">${r.kind}</span>
        <span class="chain-date">${esc(r.date)}</span>
        <span class="chain-price">${fmtPrice(r.price)}</span>
        <span class="chain-hint">${r.hist != null ? `HIST ${fmtHist(r.hist)}` : esc(r.hint || "")}</span>
      </div>`).join("");
  }

  function renderNotes(d) {
    const s = d.summary;
    const notes = [];
    const add = (tone, title, text) => notes.push({ tone, title, text });
    const pending = s.group === "pending";

    if (pending) {
      add(
        (s.distance_to_top ?? 99) <= 2 ? "warn" : "info",
        `距顶线 ${s.distance_to_top ?? "--"}%`,
        (s.distance_to_top ?? 99) <= 2
          ? "已经贴近收回线，重点看能否放量站上顶分型；缩量冲高容易失败。"
          : `还需要上涨约 ${s.distance_to_top ?? "--"}% 才能收回顶分型；在此之前只观察，不转入已收回组。`,
      );
      add("info", `底分型已确认 ${s.days_pending ?? 0} 天`,
        `底分型在 ${s.bottom_date} 形成、${s.bottom_confirm_date} 确认；跌破前低 ${fmtPrice(s.stop_price)} 则这个底部结构失效。`);
      add("ok", "观察逻辑",
        "放量收回顶分型 → 自动转入“已收回”组；跌破前低 → 从观察池移除。");
      if (s.new_today) {
        add("warn", "今日新加入",
          "今天刚确认底分型/进入待收回组，位置最新，优先检查量能和板块。");
      }
    } else {
      if ((s.rebound ?? 0) >= 30) {
        add("warn", `低点已反弹 ${s.rebound}%`,
          `距前低 ${s.stop_dist}%，位置已经不低，观察可以，追高需谨慎。`);
      } else {
        add("ok", `低点反弹 ${s.rebound}%`,
          `距前低 ${s.stop_dist}%，位置相对不高；观察后续能否站稳收回线。`);
      }
      add("info", `收回后已观察 ${s.days_since_reclaim ?? 0} 天`,
        "已收回组保留 15 个交易日；到期后从观察池移除。");
      if (s.new_today) {
        add("warn", "今日新收回",
          "今天第一次收盘站上顶分型，是两组里最值得先看的一批。");
      }
    }

    if ((s.low_age ?? 0) > 10) {
      add("info", `低点距今 ${s.low_age} 天`,
        "底部已经过一段时间，属于右侧确认，不是刚见底的左侧信号。");
    }

    if ((s.drawdown ?? 0) >= 50) {
      add("info", `H0 回撤 ${s.drawdown}%`,
        "下跌比较充分；同时也说明原趋势破坏较深，反弹初期的反复会比较多。");
    }

    add("info", "量能确认",
      "收回顶分型当天最好放量；缩量突破、或突破后立刻缩量回落，失败率更高。");

    add("warn", "基本面 / 公告",
      "检查减持、解禁、问询、业绩预告和停牌风险。形态筛选不覆盖这些，必须人工过一遍。");

    $("#notes").innerHTML = notes.map((n) => `
      <div class="note ${n.tone}">
        <span class="mark"></span>
        <div>
          <div class="note-title">${esc(n.title)}</div>
          <div class="note-text">${esc(n.text)}</div>
        </div>
      </div>`).join("");
  }

  // ------------------------------------------------------------ controls

  function updateRangeButtons() {
    document.querySelectorAll("#range-group button").forEach((b) => {
      b.classList.toggle("active", +b.dataset.range === state.range);
    });
  }

  function bindControls() {
    $("#prev-btn").addEventListener("click", () => move(-1));
    $("#next-btn").addEventListener("click", () => move(1));
    $("#search").addEventListener("input", (e) => {
      state.query = e.target.value.trim();
      renderList();
    });
    document.querySelectorAll("#side-tabs button").forEach((b) => {
      b.addEventListener("click", () => {
        state.tab = b.dataset.tab;
        renderList();
      });
    });
    document.querySelectorAll("#range-group button").forEach((b) => {
      b.addEventListener("click", () => {
        state.range = +b.dataset.range;
        updateRangeButtons();
        if (state.detail) loadChart(state.detail);
      });
    });
    document.addEventListener("keydown", (e) => {
      if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); move(-1); }
      if (e.key === "ArrowRight") { e.preventDefault(); move(1); }
    });
    window.addEventListener("hashchange", () => {
      const code = location.hash.replace("#", "");
      if (code && code !== state.list[state.currentIndex]?.code) selectStock(code);
    });
  }

  function move(delta) {
    if (!state.list.length) return;
    const next = (state.currentIndex + delta + state.list.length) % state.list.length;
    selectStock(state.list[next].code);
  }

  // ------------------------------------------------------------ refresh

  function applyGroups(data) {
    state.groups = {
      pending: data.pending || [],
      triggered: data.triggered || [],
    };
    state.counts = data.counts || { pending: 0, triggered: 0, new_today: 0 };
    state.list = [...state.groups.pending, ...state.groups.triggered];
    state.date = data.date;
    state.generatedAt = data.generated_at || data.date;
    $("#market-date").textContent = data.date;
    $("#group-counts").textContent =
      `待收回 ${state.counts.pending} · 已收回 ${state.counts.triggered} · 新增 ${state.counts.new_today}`;
    renderList();
  }

  async function checkForUpdate() {
    if (document.hidden || state.refreshing) return;
    state.refreshing = true;
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) return;
      const health = await res.json();
      if (health.date === state.date && (!health.generated_at || health.generated_at === state.generatedAt)) {
        return;
      }
      const gres = await fetch("/api/groups", { cache: "no-store" });
      if (!gres.ok) return;
      const data = await gres.json();
      const current = state.list[state.currentIndex]?.code;
      state.cache.clear();
      applyGroups(data);
      const next = data.pending.concat(data.triggered).some((s) => s.code === current)
        ? current
        : (data.pending[0]?.code || data.triggered[0]?.code);
      if (next) await selectStock(next);
    } catch (err) {
      // 静默失败，下一次检查再试
    } finally {
      state.refreshing = false;
    }
  }

  // ------------------------------------------------------------ init

  async function init() {
    if (!KC) {
      showError("KLineCharts 未加载");
      return;
    }
    registerExtensions();
    initChart();
    bindControls();

    const wrap = document.querySelector(".canvas-wrap");
    if (window.ResizeObserver) {
      new ResizeObserver(() => {
        if (!state.chart) return;
        layoutPanes();
        state.chart.resize();
      }).observe(wrap);
    } else {
      window.addEventListener("resize", () => {
        if (!state.chart) return;
        layoutPanes();
        state.chart.resize();
      });
    }

    try {
      const res = await fetch("/api/groups");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      applyGroups(data);
      const hash = location.hash.replace("#", "");
      const first = state.list.find((s) => s.code === hash)
        ? hash
        : (state.groups.pending[0]?.code || state.groups.triggered[0]?.code);
      if (first) await selectStock(first);
      setInterval(checkForUpdate, 60_000);
      document.addEventListener("visibilitychange", () => {
        if (!document.hidden) checkForUpdate();
      });
    } catch (err) {
      showError(`初始化失败：${err.message}`);
    }
  }

  init();
})();
