const PRIMARY_DATASETS = [
  {
    id: "yfinance-live",
    label: "Real ETF Backtest",
    mode: "real ETF simulation",
    path: "../reports/generated/yfinance-live/dashboard_data.json",
  },
];

const PACKAGED_DATASETS = [
  {
    id: "dashboard-data",
    label: "Packaged Real ETF Backtest",
    mode: "real ETF simulation",
    path: "data/dashboard_data.json",
  },
];

const DEMO_DATASETS = [
  {
    id: "demo",
    label: "Synthetic Regime Demo",
    mode: "synthetic demo",
    path: "../reports/generated/demo/dashboard_data.json",
  },
];

const STRATEGY_LABELS = {
  equal_weight_buy_hold: "Equal weight",
  naive_12m_time_series_momentum: "12M TSMOM",
  asset_vol_scaled_12m_momentum: "Vol-scaled 12M",
  risk_managed_multi_lookback_momentum: "Multi-lookback",
  risk_adjusted_top_trend_momentum: "Risk-adjusted top",
  quality_weighted_multi_lookback_momentum: "Quality ensemble",
  correlation_adjusted_quality_momentum: "Correlation-adjusted",
  market_stress_throttled_quality_momentum: "Stress-throttled",
  defensive_rotation_top_trends: "Defensive rotation",
  volatility_throttled_defensive_rotation: "Vol-throttled defensive",
};

const COLORS = {
  equal_weight_buy_hold: "#667085",
  naive_12m_time_series_momentum: "#2563eb",
  asset_vol_scaled_12m_momentum: "#b7791f",
  risk_managed_multi_lookback_momentum: "#0f766e",
  risk_adjusted_top_trend_momentum: "#4f46e5",
  quality_weighted_multi_lookback_momentum: "#0891b2",
  correlation_adjusted_quality_momentum: "#be123c",
  market_stress_throttled_quality_momentum: "#15803d",
  defensive_rotation_top_trends: "#475569",
  volatility_throttled_defensive_rotation: "#c2410c",
  teal: "#0f766e",
  red: "#b42318",
  green: "#15803d",
  violet: "#6d28d9",
  grid: "#d8dee9",
  ink: "#111827",
  muted: "#667085",
};

const state = {
  payload: null,
  datasets: [],
  activeDatasetId: null,
  index: 0,
  playing: false,
  lastFrame: 0,
};

const els = {
  dataLabel: document.getElementById("dataLabel"),
  dataMode: document.getElementById("dataMode"),
  datasetSelect: document.getElementById("datasetSelect"),
  playButton: document.getElementById("playButton"),
  resetButton: document.getElementById("resetButton"),
  timeSlider: document.getElementById("timeSlider"),
  currentDate: document.getElementById("currentDate"),
  metricEquity: document.getElementById("metricEquity"),
  metricDrawdown: document.getElementById("metricDrawdown"),
  metricVol: document.getElementById("metricVol"),
  metricGross: document.getElementById("metricGross"),
  metricTurnover: document.getElementById("metricTurnover"),
  metricCorr: document.getElementById("metricCorr"),
  equityCanvas: document.getElementById("equityCanvas"),
  drawdownCanvas: document.getElementById("drawdownCanvas"),
  riskCanvas: document.getElementById("riskCanvas"),
  weightsCanvas: document.getElementById("weightsCanvas"),
  pcCanvas: document.getElementById("pcCanvas"),
  metricsTable: document.getElementById("metricsTable"),
};

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function valueAt(series, index) {
  if (!series || !series.length) return null;
  for (let i = Math.min(index, series.length - 1); i >= 0; i -= 1) {
    if (finite(series[i])) return series[i];
  }
  return null;
}

function fmtNumber(value, digits = 2) {
  return finite(value) ? value.toFixed(digits) : "-";
}

function fmtPercent(value) {
  return finite(value) ? `${(value * 100).toFixed(1)}%` : "-";
}

function strategyLabel(name) {
  return STRATEGY_LABELS[name] || name.replaceAll("_", " ").replace("12m", "12M");
}

async function fetchDataset(dataset) {
  const response = await fetch(dataset.path, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Unable to load ${dataset.path}`);
  }
  const payload = await response.json();
  return {
    ...dataset,
    payload: {
      ...payload,
      meta: {
        ...payload.meta,
        dashboard_dataset_id: dataset.id,
        dashboard_dataset_label: dataset.label,
        dashboard_dataset_path: dataset.path,
      },
    },
  };
}

async function loadDatasetGroup(datasets) {
  const loaded = [];
  for (const dataset of datasets) {
    try {
      loaded.push(await fetchDataset(dataset));
    } catch {
      // Missing optional datasets are handled by the next group.
    }
  }
  return loaded;
}

async function loadDatasets() {
  const primary = await loadDatasetGroup(PRIMARY_DATASETS);
  if (primary.length) return [...primary, ...(await loadDatasetGroup(DEMO_DATASETS))];
  const packaged = await loadDatasetGroup(PACKAGED_DATASETS);
  if (packaged.length) return [...packaged, ...(await loadDatasetGroup(DEMO_DATASETS))];
  const demo = await loadDatasetGroup(DEMO_DATASETS);
  if (demo.length) return demo;
  return [
    {
      id: "embedded-fallback",
      label: "Embedded Synthetic Fallback",
      mode: "synthetic fallback",
      path: "embedded",
      payload: makeFallbackPayload(),
    },
  ];
}

function makeFallbackPayload() {
  const dates = [];
  const strategies = {
    equal_weight_buy_hold: { equity: [], drawdown: [], return: [] },
    naive_12m_time_series_momentum: { equity: [], drawdown: [], return: [] },
    asset_vol_scaled_12m_momentum: { equity: [], drawdown: [], return: [] },
    risk_managed_multi_lookback_momentum: { equity: [], drawdown: [], return: [] },
  };
  const selected = {
    name: "risk_managed_multi_lookback_momentum",
    rolling_volatility: [],
    rolling_average_correlation: [],
    turnover: [],
    leverage: [],
    gross_exposure: [],
    weights: { SPY: [], TLT: [], GLD: [], DBC: [], UUP: [], HYG: [] },
    pc_exposures: { PC1: [], PC2: [], PC3: [] },
  };
  const peaks = {};
  Object.keys(strategies).forEach((name) => {
    strategies[name].equity.push(1);
    strategies[name].return.push(0);
    peaks[name] = 1;
  });

  let date = new Date("2020-01-02T00:00:00");
  for (let i = 0; i < 520; i += 1) {
    while (date.getDay() === 0 || date.getDay() === 6) {
      date.setDate(date.getDate() + 1);
    }
    dates.push(date.toISOString().slice(0, 10));
    const shock = i > 150 && i < 205 ? -0.004 : 0;
    const rebound = i > 230 && i < 320 ? 0.0012 : 0;
    const wave = Math.sin(i / 19) * 0.002 + Math.cos(i / 43) * 0.0015;
    const seriesReturns = {
      equal_weight_buy_hold: 0.00012 + wave + shock,
      naive_12m_time_series_momentum: 0.00018 + wave * 0.9 + shock * 0.65 + rebound,
      asset_vol_scaled_12m_momentum: 0.00016 + wave * 0.65 + shock * 0.42 + rebound * 0.7,
      risk_managed_multi_lookback_momentum: 0.00014 + wave * 0.55 + shock * 0.34 + rebound * 0.8,
    };

    Object.entries(strategies).forEach(([name, target]) => {
      if (i === 0) {
        target.drawdown.push(0);
        return;
      }
      const ret = seriesReturns[name];
      const last = target.equity[target.equity.length - 1];
      const next = last * (1 + ret);
      peaks[name] = Math.max(peaks[name], next);
      target.return.push(ret);
      target.equity.push(next);
      target.drawdown.push(next / peaks[name] - 1);
    });

    selected.rolling_volatility.push(0.075 + Math.max(0, -shock) * 17 + Math.abs(wave) * 10);
    selected.rolling_average_correlation.push(0.12 + Math.max(0, -shock) * 30 + Math.sin(i / 30) * 0.04);
    selected.turnover.push(i % 21 === 0 ? 0.22 : 0.015 + Math.abs(Math.sin(i / 11)) * 0.03);
    selected.leverage.push(1.15 + Math.sin(i / 37) * 0.25);
    selected.gross_exposure.push(1.2 + Math.sin(i / 41) * 0.25);
    selected.weights.SPY.push(0.22 + Math.sin(i / 32) * 0.08);
    selected.weights.TLT.push(0.26 + Math.cos(i / 39) * 0.09);
    selected.weights.GLD.push(0.16 + Math.sin(i / 27) * 0.05);
    selected.weights.DBC.push(0.12 + Math.cos(i / 51) * 0.04);
    selected.weights.UUP.push(0.08 + Math.sin(i / 17) * 0.03);
    selected.weights.HYG.push(0.11 + Math.cos(i / 24) * 0.04);
    selected.pc_exposures.PC1.push(0.28 + Math.max(0, -shock) * 60 + Math.sin(i / 30) * 0.08);
    selected.pc_exposures.PC2.push(0.10 + Math.cos(i / 45) * 0.08);
    selected.pc_exposures.PC3.push(-0.06 + Math.sin(i / 25) * 0.06);
    date.setDate(date.getDate() + 1);
  }

  return {
    meta: {
      data_label: "embedded_synthetic_fallback",
      synthetic: true,
      selected_strategy: "risk_managed_multi_lookback_momentum",
    },
    dates,
    strategies,
    metrics: [
      metricRow("equal_weight_buy_hold", -0.02, 0.13, -0.1, -0.28),
      metricRow("naive_12m_time_series_momentum", 0.05, 0.12, 0.42, -0.18),
      metricRow("asset_vol_scaled_12m_momentum", 0.045, 0.095, 0.48, -0.13),
      metricRow("risk_managed_multi_lookback_momentum", 0.052, 0.09, 0.58, -0.11),
    ],
    selected,
    pca: { explained_variance_ratio: { PC1: 0.42, PC2: 0.18, PC3: 0.11, PC4: 0.07 } },
    factor_regression: [],
  };
}

function metricRow(strategy, annualizedReturn, annualizedVolatility, sharpe, maxDrawdown) {
  return {
    strategy,
    annualized_return: annualizedReturn,
    annualized_volatility: annualizedVolatility,
    sharpe,
    max_drawdown: maxDrawdown,
    calmar: Math.abs(maxDrawdown) > 0 ? annualizedReturn / Math.abs(maxDrawdown) : null,
    hit_rate: 0.51,
    average_turnover: 0.04,
    average_gross_exposure: 1.1,
  };
}

function datasetMode(entry) {
  if (entry.payload.meta?.synthetic) return entry.mode || "synthetic";
  return entry.mode || "market data";
}

function populateDatasetSelect(datasets) {
  els.datasetSelect.innerHTML = datasets
    .map((dataset) => `<option value="${dataset.id}">${dataset.label}</option>`)
    .join("");
  els.datasetSelect.disabled = datasets.length <= 1;
}

function activateDataset(datasetId) {
  const entry = state.datasets.find((dataset) => dataset.id === datasetId) || state.datasets[0];
  if (!entry) return;
  state.activeDatasetId = entry.id;
  state.payload = entry.payload;
  state.playing = false;
  state.lastFrame = 0;
  els.playButton.textContent = "Play";
  els.datasetSelect.value = entry.id;
  const payload = state.payload;
  state.index = Math.max(0, payload.dates.length - 1);
  els.timeSlider.max = String(Math.max(0, payload.dates.length - 1));
  els.timeSlider.value = String(state.index);
  els.dataLabel.textContent = payload.meta?.data_label || "backtest data";
  els.dataMode.textContent = datasetMode(entry);
  renderTable(payload.metrics || []);
  render();
}

function setup(datasets) {
  state.datasets = datasets;
  populateDatasetSelect(datasets);
  activateDataset(datasets[0]?.id);
}

function visibleWindow() {
  const end = state.index;
  const start = Math.max(0, end - 520);
  return { start, end };
}

function canvasContext(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.floor(rect.width * ratio));
  const height = Math.max(1, Math.floor((rect.width * canvas.height) / canvas.width) * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width: width / ratio, height: height / ratio };
}

function drawFrame(ctx, width, height) {
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  for (let i = 1; i < 5; i += 1) {
    const y = (height * i) / 5;
    ctx.beginPath();
    ctx.moveTo(42, y);
    ctx.lineTo(width - 12, y);
    ctx.stroke();
  }
}

function drawLineChart(canvas, seriesList, options = {}) {
  const { ctx, width, height } = canvasContext(canvas);
  drawFrame(ctx, width, height);
  const { start, end } = visibleWindow();
  const plot = { left: 42, top: 18, right: width - 12, bottom: height - 28 };
  const values = [];
  seriesList.forEach((series) => {
    for (let i = start; i <= end; i += 1) {
      if (finite(series.values[i])) values.push(series.values[i]);
    }
  });
  if (!values.length) return;
  let min = Math.min(...values);
  let max = Math.max(...values);
  if (options.zeroFloor) min = Math.min(min, 0);
  if (options.zeroCeil) max = Math.max(max, 0);
  if (Math.abs(max - min) < 1e-9) {
    max += 1;
    min -= 1;
  }

  ctx.fillStyle = COLORS.muted;
  ctx.font = "11px ui-sans-serif, system-ui";
  ctx.fillText(options.formatTick ? options.formatTick(max) : fmtNumber(max), 6, plot.top + 4);
  ctx.fillText(options.formatTick ? options.formatTick(min) : fmtNumber(min), 6, plot.bottom);

  const xFor = (i) => plot.left + ((i - start) / Math.max(1, end - start)) * (plot.right - plot.left);
  const yFor = (v) => plot.bottom - ((v - min) / (max - min)) * (plot.bottom - plot.top);

  seriesList.forEach((series) => {
    ctx.strokeStyle = series.color;
    ctx.lineWidth = series.width || 2;
    ctx.beginPath();
    let started = false;
    for (let i = start; i <= end; i += 1) {
      const value = series.values[i];
      if (!finite(value)) continue;
      const x = xFor(i);
      const y = yFor(value);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
  });

  ctx.fillStyle = COLORS.ink;
  ctx.font = "12px ui-sans-serif, system-ui";
  let legendX = plot.left;
  seriesList.forEach((series) => {
    ctx.fillStyle = series.color;
    ctx.fillRect(legendX, height - 16, 10, 3);
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(series.label, legendX + 14, height - 12);
    legendX += Math.min(210, 14 + series.label.length * 7);
  });
}

function drawBarChart(canvas, bars, options = {}) {
  const { ctx, width, height } = canvasContext(canvas);
  drawFrame(ctx, width, height);
  const plot = { left: 96, top: 16, right: width - 18, bottom: height - 18 };
  const values = bars.map((bar) => bar.value).filter(finite);
  if (!values.length) return;
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const span = max - min || 1;
  const zeroX = plot.left + ((0 - min) / span) * (plot.right - plot.left);
  const rowHeight = Math.min(28, (plot.bottom - plot.top) / bars.length);

  ctx.strokeStyle = COLORS.grid;
  ctx.beginPath();
  ctx.moveTo(zeroX, plot.top);
  ctx.lineTo(zeroX, plot.bottom);
  ctx.stroke();

  bars.forEach((bar, i) => {
    const y = plot.top + i * rowHeight + 5;
    const value = finite(bar.value) ? bar.value : 0;
    const x = plot.left + ((Math.min(0, value) - min) / span) * (plot.right - plot.left);
    const endX = plot.left + ((Math.max(0, value) - min) / span) * (plot.right - plot.left);
    ctx.fillStyle = value >= 0 ? COLORS.teal : COLORS.red;
    ctx.fillRect(x, y, Math.max(2, endX - x), Math.max(8, rowHeight - 10));
    ctx.fillStyle = COLORS.ink;
    ctx.font = "12px ui-sans-serif, system-ui";
    ctx.fillText(bar.label, 10, y + rowHeight - 12);
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(options.percent ? fmtPercent(value) : fmtNumber(value, 3), plot.right - 54, y + rowHeight - 12);
  });
}

function renderMetrics() {
  const payload = state.payload;
  const selected = payload.selected;
  const selectedStrategy = payload.strategies[selected.name];
  const equity = valueAt(selectedStrategy?.equity, state.index);
  const drawdown = valueAt(selectedStrategy?.drawdown, state.index);
  const rollingVol = valueAt(selected.rolling_volatility, state.index);
  const gross = valueAt(selected.gross_exposure, state.index);
  const turnover = valueAt(selected.turnover, state.index);
  const corr = valueAt(selected.rolling_average_correlation, state.index);
  els.metricEquity.textContent = fmtNumber(equity, 3);
  els.metricDrawdown.textContent = fmtPercent(drawdown);
  els.metricVol.textContent = fmtPercent(rollingVol);
  els.metricGross.textContent = fmtNumber(gross, 2);
  els.metricTurnover.textContent = fmtPercent(turnover);
  els.metricCorr.textContent = fmtNumber(corr, 2);
  els.currentDate.textContent = payload.dates[state.index] || "-";
  els.timeSlider.value = String(state.index);
}

function renderCharts() {
  const payload = state.payload;
  const strategySeries = Object.entries(payload.strategies).map(([name, data]) => ({
    label: strategyLabel(name),
    values: data.equity,
    color: COLORS[name] || COLORS.ink,
    width: name === payload.selected.name ? 3 : 2,
  }));
  drawLineChart(els.equityCanvas, strategySeries, { formatTick: (value) => fmtNumber(value, 2) });

  const drawdownSeries = Object.entries(payload.strategies).map(([name, data]) => ({
    label: strategyLabel(name),
    values: data.drawdown,
    color: COLORS[name] || COLORS.ink,
    width: name === payload.selected.name ? 3 : 2,
  }));
  drawLineChart(els.drawdownCanvas, drawdownSeries, {
    zeroCeil: true,
    formatTick: fmtPercent,
  });

  drawLineChart(
    els.riskCanvas,
    [
      {
        label: "rolling volatility",
        values: payload.selected.rolling_volatility,
        color: COLORS.red,
      },
      {
        label: "average correlation",
        values: payload.selected.rolling_average_correlation,
        color: COLORS.violet,
      },
    ],
    { zeroFloor: true, formatTick: (value) => fmtNumber(value, 2) },
  );

  const weightBars = Object.entries(payload.selected.weights || {})
    .map(([ticker, series]) => ({ label: ticker, value: valueAt(series, state.index) || 0 }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 12);
  drawBarChart(els.weightsCanvas, weightBars, { percent: true });

  const pcBars = Object.entries(payload.selected.pc_exposures || {}).map(([pc, series]) => ({
    label: pc,
    value: valueAt(series, state.index) || 0,
  }));
  drawBarChart(els.pcCanvas, pcBars, { percent: false });
}

function renderTable(metrics) {
  const columns = [
    "strategy",
    "annualized_return",
    "annualized_volatility",
    "sharpe",
    "max_drawdown",
    "calmar",
    "average_turnover",
    "average_gross_exposure",
  ];
  const head = els.metricsTable.querySelector("thead");
  const body = els.metricsTable.querySelector("tbody");
  head.innerHTML = `<tr>${columns.map((column) => `<th>${column.replaceAll("_", " ")}</th>`).join("")}</tr>`;
  body.innerHTML = metrics
    .map((row) => {
      const cells = columns.map((column) => {
        const value = row[column];
        const text =
          column === "strategy"
            ? strategyLabel(String(value))
            : column.includes("return") ||
                column.includes("volatility") ||
                column.includes("drawdown") ||
                column.includes("turnover")
              ? fmtPercent(value)
              : fmtNumber(value, 3);
        return `<td>${text}</td>`;
      });
      return `<tr>${cells.join("")}</tr>`;
    })
    .join("");
}

function render() {
  if (!state.payload) return;
  renderMetrics();
  renderCharts();
}

function tick(timestamp) {
  if (!state.playing) return;
  if (timestamp - state.lastFrame > 34) {
    state.index += 2;
    if (state.index >= state.payload.dates.length - 1) {
      state.index = state.payload.dates.length - 1;
      state.playing = false;
      els.playButton.textContent = "Play";
    }
    state.lastFrame = timestamp;
    render();
  }
  requestAnimationFrame(tick);
}

els.playButton.addEventListener("click", () => {
  state.playing = !state.playing;
  els.playButton.textContent = state.playing ? "Pause" : "Play";
  if (state.playing) requestAnimationFrame(tick);
});

els.resetButton.addEventListener("click", () => {
  state.index = 0;
  state.playing = false;
  els.playButton.textContent = "Play";
  render();
});

els.timeSlider.addEventListener("input", (event) => {
  state.index = Number(event.target.value);
  state.playing = false;
  els.playButton.textContent = "Play";
  render();
});

els.datasetSelect.addEventListener("change", (event) => {
  activateDataset(event.target.value);
});

window.addEventListener("resize", render);

loadDatasets().then(setup);
