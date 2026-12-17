/* PhytoGuard Lab — Interactive Frontend Controller */

(() => {
  "use strict";

  const state = {
    presets: null,
    benchmarks: null,
    activeSampleId: null,
  };

  // ---------- Utility Helpers ----------
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(payload.error || `HTTP ${res.status}`);
    }
    return payload;
  }

  function badgeClass(level) {
    const v = String(level || "").toUpperCase();
    if (v === "HIGH" || v === "SEVERE") return "badge badge-high";
    if (v === "MODERATE" || v === "MILD") return "badge badge-moderate";
    if (v === "LOW" || v === "NONE" || v === "HEALTHY") return "badge badge-low";
    return "badge badge-neutral";
  }

  function fillClass(probOrLevel) {
    if (typeof probOrLevel === "number") {
      if (probOrLevel >= 0.65) return "fill-crimson";
      if (probOrLevel >= 0.35) return "fill-amber";
      return "fill-emerald";
    }
    const v = String(probOrLevel || "").toUpperCase();
    if (v === "HIGH") return "fill-crimson";
    if (v === "MODERATE") return "fill-amber";
    return "fill-emerald";
  }

  // ---------- Navigation ----------
  function switchTab(tabId, subtabId = null) {
    $$(".nav-pill").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
    if (subtabId) {
      switchSubtab(subtabId);
    }
    if (tabId === "benchmarks" || tabId === "audit") {
      ensureBenchmarksLoaded();
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function switchSubtab(subtabId) {
    $$(".subtab-btn").forEach((b) => b.classList.toggle("active", b.dataset.subtab === subtabId));
    $$(".subtab-panel").forEach((p) => p.classList.toggle("active", p.id === `subtab-${subtabId}`));
  }

  function initNavigation() {
    $$(".nav-pill").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    $$("[data-tab-jump]").forEach((el) => {
      el.addEventListener("click", () => switchTab(el.dataset.tabJump, el.dataset.subtab || null));
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          switchTab(el.dataset.tabJump, el.dataset.subtab || null);
        }
      });
    });
    $$(".subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchSubtab(btn.dataset.subtab));
    });
  }

  // ---------- Health Check ----------
  async function checkHealth() {
    const chip = $("#healthChip");
    const txt = $("#healthText");
    try {
      const h = await apiJson("/api/health");
      chip.classList.add("online");
      txt.textContent = `API Online • ${h.models_loaded} ML + ${h.epidemiological_models} Weather`;
    } catch {
      txt.textContent = "API Offline";
    }
  }

  // ---------- Tomato Late Blight (IPI + 4 ML Models) ----------
  function syncSliderDisplays() {
    $("#valTav").textContent = `${Number($("#inTav").value).toFixed(1)} °C`;
    $("#valTmin").textContent = `${Number($("#inTmin").value).toFixed(1)} °C`;
    $("#valRH").textContent = `${Number($("#inRH").value).toFixed(0)} %`;
    $("#valRain").textContent = `${Number($("#inRain").value).toFixed(1)} mm`;
  }

  function readOptionalNum(id) {
    const raw = $(id).value.trim();
    return raw === "" ? null : Number(raw);
  }

  async function runTomatoPrediction() {
    const t_avg = Number($("#inTav").value);
    const t_min = Number($("#inTmin").value);
    const rh_avg = Number($("#inRH").value);
    const rainfall_48h = Number($("#inRain").value);

    const extra = {};
    const fields = [
      ["#extTempmax", "tempmax"],
      ["#extDew", "dew"],
      ["#extCloud", "cloudcover"],
      ["#extWind", "windspeed"],
      ["#extPressure", "sealevelpressure"],
      ["#extSolar", "solarradiation"],
    ];
    fields.forEach(([sel, key]) => {
      const v = readOptionalNum(sel);
      if (v !== null && !Number.isNaN(v)) extra[key] = v;
    });

    try {
      const data = await apiJson("/api/predict/tomato-late-blight", {
        method: "POST",
        body: JSON.stringify({ t_avg, t_min, rh_avg, rainfall_48h, include_ml: true, extra_features: extra }),
      });
      renderTomatoResult(data);
    } catch (err) {
      $("#ipiRecommendation").textContent = `Error: ${err.message}`;
    }
  }

  function renderTomatoResult(data) {
    const ep = data.epidemiological;
    const ml = data.ml_ensemble;

    const badge = $("#ipiBadge");
    badge.className = badgeClass(ep.risk_level);
    badge.textContent = ep.risk_label;

    $("#ipiScore").textContent = ep.ipi !== null ? ep.ipi.toFixed(2) : "N/A";

    const gateSpecs = [
      ["Tmin > 7 °C", ep.gates.tmin_above_7],
      ["9 °C ≤ Tav ≤ 25 °C", ep.gates.tav_between_9_and_25],
      ["RHav > 80 %", ep.gates.rh_above_80],
      ["48h Rain > 0.2 mm", ep.gates.rainfall_above_0_2],
    ];
    $("#ipiGates").innerHTML = gateSpecs
      .map(([lbl, ok]) => `<div class="gate-item ${ok ? "pass" : "fail"}"><span>${lbl}</span><strong>${ok ? "PASS" : "FAIL"}</strong></div>`)
      .join("");

    const c = ep.components;
    $("#ipiComponents").innerHTML = [
      ["Fc Factor", c.fc.toFixed(3)],
      ["TIndex", c.t_index.toFixed(3)],
      ["RHIndex" + (c.dominant_moisture_factor === "RHIndex" ? " ★" : ""), c.rh_index.toFixed(3)],
      ["RIndex" + (c.dominant_moisture_factor === "RIndex" ? " ★" : ""), c.r_index.toFixed(3)],
    ]
      .map(([k, v]) => `<div class="formula-cell"><div class="f-key">${k}</div><div class="f-val">${v}</div></div>`)
      .join("");

    $("#ipiRecommendation").textContent = ep.recommendation;

    if (ml) {
      const cons = ml.consensus;
      const mb = $("#mlConsensusBadge");
      mb.className = badgeClass(cons.risk_level);
      mb.textContent = `${cons.models_flagging_risk}/${cons.total_models} Flag Risk • Avg ${(cons.average_risk_probability * 100).toFixed(1)}%`;

      $("#mlModelBars").innerHTML = ml.models
        .map((m) => {
          const pct = (m.risk_probability * 100).toFixed(1);
          const star = m.id === "ann_mlp" ? " (Thesis Winner)" : "";
          return `
            <div class="bar-row">
              <div class="bar-meta">
                <span class="bar-name">${esc(m.name)}${star}</span>
                <span class="bar-val">${pct}% &bull; ${m.prediction === 1 ? "Risk" : "Safe"}</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill ${fillClass(m.risk_probability)}" style="width:${Math.max(2, Number(pct))}%"></div>
              </div>
            </div>`;
        })
        .join("");

      $("#mlPcaNote").textContent =
        `10-component PCA explains ${(ml.pca_cumulative_variance * 100).toFixed(2)}% variance. ` +
        `Top 3 PCs for current input: PC1=${ml.principal_components[0]}, PC2=${ml.principal_components[1]}, PC3=${ml.principal_components[2]}.`;
    }
  }

  async function runTomatoSeriesSim(type) {
    const wetDays = [
      { date: "Day 1", t_avg: 16.5, t_min: 11.0, rh_avg: 85, rainfall_48h: 6.0 },
      { date: "Day 2", t_avg: 17.5, t_min: 12.0, rh_avg: 88, rainfall_48h: 11.5 },
      { date: "Day 3", t_avg: 18.5, t_min: 13.0, rh_avg: 91, rainfall_48h: 18.0 },
      { date: "Day 4", t_avg: 19.0, t_min: 13.5, rh_avg: 93, rainfall_48h: 24.0 },
      { date: "Day 5", t_avg: 18.0, t_min: 12.5, rh_avg: 90, rainfall_48h: 16.0 },
      { date: "Day 6", t_avg: 17.0, t_min: 11.5, rh_avg: 87, rainfall_48h: 10.0 },
      { date: "Day 7", t_avg: 18.0, t_min: 12.0, rh_avg: 89, rainfall_48h: 14.0 },
    ];
    const dryDays = [
      { date: "Day 1", t_avg: 19.0, t_min: 12.0, rh_avg: 84, rainfall_48h: 4.0 },
      { date: "Day 2", t_avg: 23.0, t_min: 15.0, rh_avg: 65, rainfall_48h: 0.0 },
      { date: "Day 3", t_avg: 26.5, t_min: 17.0, rh_avg: 58, rainfall_48h: 0.0 },
      { date: "Day 4", t_avg: 20.5, t_min: 13.0, rh_avg: 82, rainfall_48h: 5.5 },
      { date: "Day 5", t_avg: 24.0, t_min: 16.0, rh_avg: 68, rainfall_48h: 0.1 },
      { date: "Day 6", t_avg: 21.0, t_min: 13.5, rh_avg: 83, rainfall_48h: 6.5 },
      { date: "Day 7", t_avg: 22.0, t_min: 14.0, rh_avg: 74, rainfall_48h: 0.0 },
    ];
    const days = type === "wet" ? wetDays : dryDays;
    const data = await apiJson("/api/predict/tomato-late-blight", {
      method: "POST",
      body: JSON.stringify({ days, threshold: 15.0 }),
    });
    renderTomatoSeriesSvg(data);
  }

  function renderTomatoSeriesSvg(series) {
    const rows = series.daily_results || [];
    const W = 760, H = 220, padL = 48, padR = 24, padT = 22, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = Math.max(20, ...rows.map((r) => r.cumulative_ipi)) * 1.12;

    const xOf = (i) => padL + (rows.length > 1 ? (i * plotW) / (rows.length - 1) : plotW / 2);
    const yOf = (v) => padT + plotH - (v / maxY) * plotH;

    const threshY = yOf(15.0);
    const cumPts = rows.map((r, i) => `${xOf(i).toFixed(1)},${yOf(r.cumulative_ipi).toFixed(1)}`).join(" ");
    const areaPts = `${xOf(0).toFixed(1)},${(padT + plotH).toFixed(1)} ${cumPts} ${xOf(rows.length - 1).toFixed(1)},${(padT + plotH).toFixed(1)}`;

    let bars = "";
    let dots = "";
    let labels = "";
    rows.forEach((r, i) => {
      const cx = xOf(i);
      const cy = yOf(r.cumulative_ipi);
      const barH = (r.daily_ipi / maxY) * plotH;
      bars += `<rect x="${(cx - 12).toFixed(1)}" y="${(padT + plotH - barH).toFixed(1)}" width="24" height="${barH.toFixed(1)}" rx="4" fill="#bbf7d0" stroke="#197447" stroke-opacity="0.35"/>`;
      dots += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="${r.cumulative_ipi >= 15 ? "#dc2626" : "#197447"}" stroke="#fff" stroke-width="1.8"/>`;
      dots += `<text x="${cx.toFixed(1)}" y="${(cy - 9).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#15251b">${r.cumulative_ipi.toFixed(1)}</text>`;
      labels += `<text x="${cx.toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#52675a">${esc(r.date)}</text>`;
    });

    const crossedNote = series.threshold_crossed_day
      ? `Threshold (15.0) crossed on ${series.threshold_crossed_day}`
      : `Cumulative IPI (${series.total_cumulative_ipi.toFixed(2)}) stayed below 15.0`;

    $("#tomatoSeriesChart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="7-day cumulative Tomato IPI chart">
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#dce4d8"/>
        <line x1="${padL}" y1="${threshY.toFixed(1)}" x2="${W - padR}" y2="${threshY.toFixed(1)}" stroke="#dc2626" stroke-dasharray="5 4" stroke-width="1.5"/>
        <text x="${W - padR}" y="${(threshY - 6).toFixed(1)}" text-anchor="end" font-size="11" font-weight="700" fill="#dc2626">High-Risk Alert Threshold (IPI = 15.0)</text>
        <polygon points="${areaPts}" fill="rgba(25,116,71,0.09)"/>
        ${bars}
        <polyline points="${cumPts}" fill="none" stroke="#197447" stroke-width="2.6" stroke-linejoin="round"/>
        ${dots}
        ${labels}
        <text x="${padL}" y="14" font-size="11.5" font-weight="700" fill="#15251b">${esc(crossedNote)} &bull; Bars = Daily IPI, Line = Cumulative IPI</text>
      </svg>`;
  }

  // ---------- Grapes Powdery Mildew ----------
  function formatGrapesDays(days) {
    return days.map((d) => `${d.date}: ${d.temps.join(", ")}`).join("\n");
  }

  function parseGrapesTextarea() {
    const lines = $("#grapesTextarea")
      .value.split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    return lines.map((line, idx) => {
      let label = `Day ${idx + 1}`;
      let rest = line;
      if (line.includes(":")) {
        const parts = line.split(":");
        label = parts[0].trim() || label;
        rest = parts.slice(1).join(":");
      }
      const temps = rest
        .trim()
        .split(/[,\s]+/)
        .filter(Boolean)
        .map((s) => Number(s))
        .filter((n) => !Number.isNaN(n));
      return { date: label, temps };
    });
  }

  async function runGrapesModel() {
    const days = parseGrapesTextarea();
    const initial_index = Number($("#grapesInitIdx").value) || 0;
    const already_triggered = $("#grapesTriggered").checked;
    try {
      const data = await apiJson("/api/predict/grapes-powdery-mildew", {
        method: "POST",
        body: JSON.stringify({ days, initial_index, already_triggered }),
      });
      renderGrapesResult(data);
    } catch (err) {
      $("#grapesGuidance").textContent = `Error: ${err.message}`;
    }
  }

  function renderGrapesResult(data) {
    const b = $("#grapesBadge");
    b.className = badgeClass(data.overall_risk_level);
    b.textContent = `${data.overall_risk_level} PRESSURE • Index ${data.final_risk_index}`;

    $("#grapesSummaryKpis").innerHTML = [
      ["Final Risk Index", `${data.final_risk_index} / 100`],
      ["Peak Index", `${data.peak_risk_index} / 100`],
      ["Conidial Trigger", data.conidial_stage_triggered ? (data.trigger_day || "Active") : "Not Triggered"],
    ]
      .map(([k, v]) => `<div class="mini-kpi"><div class="mk-label">${k}</div><div class="mk-val">${esc(v)}</div></div>`)
      .join("");

    $("#grapesGuidance").textContent = data.spray_guidance;

    // Trajectory SVG chart (0 - 100)
    const rows = data.daily_results || [];
    const W = 580, H = 215, padL = 42, padR = 18, padT = 16, padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const xOf = (i) => padL + (rows.length > 1 ? (i * plotW) / (rows.length - 1) : plotW / 2);
    const yOf = (v) => padT + plotH - (v / 100) * plotH;

    const pts = rows.map((r, i) => `${xOf(i).toFixed(1)},${yOf(r.risk_index).toFixed(1)}`).join(" ");
    let dots = "", xLabels = "";
    rows.forEach((r, i) => {
      const cx = xOf(i), cy = yOf(r.risk_index);
      const col = r.risk_index >= 60 ? "#dc2626" : r.risk_index >= 40 ? "#d97706" : "#197447";
      dots += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.8" fill="${col}" stroke="#fff" stroke-width="1.8"/>`;
      dots += `<text x="${cx.toFixed(1)}" y="${(cy - 9).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#15251b">${r.risk_index}</text>`;
      xLabels += `<text x="${cx.toFixed(1)}" y="${H - 9}" text-anchor="middle" font-size="11" fill="#52675a">${esc(r.date)}</text>`;
    });

    $("#grapesChart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Grapes Powdery Mildew risk index chart">
        <rect x="${padL}" y="${yOf(100)}" width="${plotW}" height="${yOf(60) - yOf(100)}" fill="rgba(220,38,38,0.08)"/>
        <rect x="${padL}" y="${yOf(60)}" width="${plotW}" height="${yOf(40) - yOf(60)}" fill="rgba(245,158,11,0.10)"/>
        <rect x="${padL}" y="${yOf(40)}" width="${plotW}" height="${yOf(0) - yOf(40)}" fill="rgba(25,116,71,0.06)"/>
        <text x="${padL + 6}" y="${yOf(90)}" font-size="10" font-weight="700" fill="#b91c1c">HIGH (60-100)</text>
        <text x="${padL + 6}" y="${yOf(48)}" font-size="10" font-weight="700" fill="#b45309">MODERATE (40-59)</text>
        <text x="${padL + 6}" y="${yOf(12)}" font-size="10" font-weight="700" fill="#197447">LOW (0-39)</text>
        ${[0, 40, 60, 100].map((v) => `<text x="${padL - 8}" y="${(yOf(v) + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#718578">${v}</text>`).join("")}
        <polyline points="${pts}" fill="none" stroke="#15251b" stroke-width="2.5" stroke-linejoin="round"/>
        ${dots}
        ${xLabels}
      </svg>`;

    $("#grapesTable tbody").innerHTML = rows
      .map((r) => `
        <tr>
          <td><strong>${esc(r.date)}</strong></td>
          <td class="mono">${r.min_temp} / ${r.avg_temp} / ${r.max_temp}</td>
          <td class="mono">${r.max_conducive_streak_hours}h ${r.conducive_day ? "✓" : ""}</td>
          <td>${r.heat_spike_35c ? '<span class="badge badge-amber">Yes (&ge;35&deg;C)</span>' : "No"}</td>
          <td class="mono">${r.delta > 0 ? "+" + r.delta : r.delta}</td>
          <td><span class="${badgeClass(r.risk_level)}">${r.risk_index}</span></td>
          <td>${esc(r.note)}</td>
        </tr>`)
      .join("");
  }

  // ---------- Potato Late Blight & Leaf Wetness ----------
  function parseNumberList(str) {
    return str
      .trim()
      .split(/[,\s]+/)
      .filter(Boolean)
      .map((s) => Number(s))
      .filter((n) => !Number.isNaN(n));
  }

  async function runPotatoAndLwd() {
    const temps = parseNumberList($("#potatoTemps").value);
    const hums = parseNumberList($("#potatoHums").value);
    const threshold = Number($("#lwdThreshold").value) || 85;
    const len = Math.min(temps.length, hums.length);
    if (len === 0) return;

    const hours = [];
    for (let i = 0; i < len; i++) {
      hours.push({ temperature: temps[i], humidity: hums[i] });
    }

    const [pot, lwd] = await Promise.all([
      apiJson("/api/predict/potato-late-blight", {
        method: "POST",
        body: JSON.stringify({ days: [{ date: "24h Window", hours }] }),
      }),
      apiJson("/api/predict/leaf-wetness", {
        method: "POST",
        body: JSON.stringify({ days: [{ date: "24h Window", humidity: hums.slice(0, len) }], rh_threshold: threshold }),
      }),
    ]);

    const pDay = pot.daily_results[0];
    const pb = $("#potatoBadge");
    pb.className = badgeClass(pDay.risk_level);
    pb.textContent = `${pDay.risk_level} RISK`;
    $("#potatoKpis").innerHTML = [
      ["Avg Temperature", `${pDay.avg_temperature} °C`],
      ["Conducive Hours", `${pDay.conducive_hours}h (>10h)`],
      ["10–23 °C Band", pDay.temp_in_range_10_23 ? "In Range" : "Outside"],
    ]
      .map(([k, v]) => `<div class="mini-kpi"><div class="mk-label">${k}</div><div class="mk-val">${esc(v)}</div></div>`)
      .join("");
    $("#potatoAdvice").textContent = pot.recommendation;

    const lDay = lwd.daily_results[0];
    const lb = $("#lwdBadge");
    lb.className = badgeClass(lDay.risk_level);
    lb.textContent = `${lDay.risk_level} WETNESS`;
    $("#lwdKpis").innerHTML = [
      ["Total Wet Hours", `${lDay.lwd_hours} / ${lDay.hours_recorded}h`],
      ["Max Wet Streak", `${lDay.max_continuous_wet_hours}h`],
      ["Peak / Avg RH", `${lDay.peak_humidity}% / ${lDay.avg_humidity}%`],
    ]
      .map(([k, v]) => `<div class="mini-kpi"><div class="mk-label">${k}</div><div class="mk-val">${esc(v)}</div></div>`)
      .join("");
    $("#lwdAdvice").textContent = lwd.recommendation;

    renderPotatoLwdSvg(temps.slice(0, len), hums.slice(0, len), threshold);
  }

  function renderPotatoLwdSvg(temps, hums, lwdThresh) {
    const W = 780, H = 225, padL = 44, padR = 44, padT = 20, padB = 30;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const n = temps.length;
    const xOf = (i) => padL + (n > 1 ? (i * plotW) / (n - 1) : plotW / 2);
    const yHum = (v) => padT + plotH - (Math.max(0, Math.min(100, v)) / 100) * plotH;
    const yTemp = (v) => padT + plotH - (Math.max(0, Math.min(40, v)) / 40) * plotH;

    let bands = "";
    const stepW = n > 1 ? plotW / (n - 1) : 20;
    for (let i = 0; i < n; i++) {
      const blightCond = temps[i] > 10 && hums[i] > 90;
      const wetCond = hums[i] >= lwdThresh;
      if (blightCond || wetCond) {
        const bx = Math.max(padL, xOf(i) - stepW / 2);
        const bw = Math.min(stepW, W - padR - bx);
        bands += `<rect x="${bx.toFixed(1)}" y="${padT}" width="${bw.toFixed(1)}" height="${plotH}" fill="${blightCond ? "rgba(220,38,38,0.12)" : "rgba(14,116,144,0.10)"}"/>`;
      }
    }

    const humPts = hums.map((v, i) => `${xOf(i).toFixed(1)},${yHum(v).toFixed(1)}`).join(" ");
    const tempPts = temps.map((v, i) => `${xOf(i).toFixed(1)},${yTemp(v).toFixed(1)}`).join(" ");
    const xLabels = Array.from({ length: n }, (_, i) => i)
      .filter((i) => i % 3 === 0 || i === n - 1)
      .map((i) => `<text x="${xOf(i).toFixed(1)}" y="${H - 9}" text-anchor="middle" font-size="10.5" fill="#52675a">${String(i).padStart(2, "0")}:00</text>`)
      .join("");

    $("#potatoLwdChart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="24-hour temperature and humidity profile">
        ${bands}
        <line x1="${padL}" y1="${yHum(lwdThresh).toFixed(1)}" x2="${W - padR}" y2="${yHum(lwdThresh).toFixed(1)}" stroke="#0e7490" stroke-dasharray="4 4" stroke-width="1.3"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#dce4d8"/>
        <polyline points="${humPts}" fill="none" stroke="#0e7490" stroke-width="2.4" stroke-linejoin="round"/>
        <polyline points="${tempPts}" fill="none" stroke="#d97706" stroke-width="2.4" stroke-linejoin="round"/>
        ${[0, 50, 85, 100].map((v) => `<text x="${padL - 6}" y="${(yHum(v) + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#0e7490">${v}%</text>`).join("")}
        ${[0, 10, 20, 30, 40].map((v) => `<text x="${W - padR + 6}" y="${(yTemp(v) + 4).toFixed(1)}" text-anchor="start" font-size="10" fill="#d97706">${v}°C</text>`).join("")}
        ${xLabels}
        <text x="${padL}" y="13" font-size="11" font-weight="700" fill="#15251b">Teal = RH (%) &bull; Amber = Temp (°C) &bull; Red Shade = Potato Blight Conducive (T&gt;10°C &amp; RH&gt;90%)</text>
      </svg>`;
  }

  // ---------- Leaf Diagnostics ----------
  async function analyzeSampleLeaf(sampleId) {
    state.activeSampleId = sampleId;
    $$(".sample-tile").forEach((t) => t.classList.toggle("active", t.dataset.sampleId === sampleId));
    const crop = $("#leafCropFilter").value;
    $("#leafSeverityBadge").className = "badge badge-neutral";
    $("#leafSeverityBadge").textContent = "Analyzing...";
    try {
      const data = await apiJson("/api/identify/leaf", {
        method: "POST",
        body: JSON.stringify({ sample: sampleId, crop }),
      });
      renderLeafResult(data);
    } catch (err) {
      $("#leafSeverityBadge").className = "badge badge-high";
      $("#leafSeverityBadge").textContent = `Error: ${err.message}`;
    }
  }

  async function analyzeUploadedFile(file) {
    if (!file) return;
    state.activeSampleId = null;
    $$(".sample-tile").forEach((t) => t.classList.remove("active"));
    const crop = $("#leafCropFilter").value;
    const fd = new FormData();
    fd.append("image", file);
    fd.append("crop", crop);

    $("#leafSeverityBadge").className = "badge badge-neutral";
    $("#leafSeverityBadge").textContent = "Processing 250×250...";
    try {
      const res = await fetch("/api/identify/leaf", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      renderLeafResult(data);
    } catch (err) {
      $("#leafSeverityBadge").className = "badge badge-high";
      $("#leafSeverityBadge").textContent = `Error: ${err.message}`;
    }
  }

  function renderLeafResult(data) {
    $("#leafEmptyState").classList.add("hidden");
    $("#leafActiveResult").classList.remove("hidden");

    const tp = data.top_prediction;
    const bio = data.biomarkers;

    const sevBadge = $("#leafSeverityBadge");
    sevBadge.className = badgeClass(tp.severity);
    sevBadge.textContent = `Severity: ${tp.severity}`;

    $("#imgPreprocessed").src = data.images.preprocessed_png;
    $("#imgOverlay").src = data.images.lesion_overlay_png;

    $("#diagCrop").textContent = `${tp.crop} • ${tp.category}`;
    $("#diagTitle").textContent = tp.display_name;
    $("#diagPathogen").textContent = `Pathogen: ${tp.pathogen}`;
    $("#diagConf").textContent = `${(tp.confidence * 100).toFixed(1)}%`;
    $("#diagAffected").textContent = `Affected leaf area: ${tp.affected_area_pct}%`;

    $("#biomarkerGrid").innerHTML = [
      ["Healthy Chlorophyll", `${bio.healthy_green_pct}%`],
      ["Dark Necrosis", `${bio.necrosis_dark_pct}%`],
      ["Yellow Chlorosis", `${bio.chlorosis_yellow_pct}%`],
      ["Interior Pale / Mold", `${bio.pale_mold_pct}%`],
      ["Detected Lesions", `${Math.round(bio.lesion_count)}`],
      ["Largest Lesion", `${bio.largest_lesion_pct}%`],
    ]
      .map(([k, v]) => `<div class="bio-card"><div class="bio-k">${k}</div><div class="bio-v">${v}</div></div>`)
      .join("");

    $("#leafTop5Bars").innerHTML = data.top_predictions
      .map((p, i) => {
        const pct = (p.confidence * 100).toFixed(1);
        const cls = i === 0 ? (p.is_healthy ? "fill-emerald" : "fill-crimson") : "fill-teal";
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span class="bar-name">${esc(p.display_name)} <span class="mono-sm">(MobileNetV1 Thesis F1: ${p.mobilenet_thesis_f1.toFixed(2)})</span></span>
              <span class="bar-val">${pct}%</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${cls}" style="width:${Math.max(2, Number(pct))}%"></div>
            </div>
          </div>`;
      })
      .join("");

    $("#diagSymptoms").innerHTML = `<strong>Symptoms:</strong> ${esc(tp.symptoms)}`;
    $("#diagWeather").innerHTML = `<strong>Favorable Weather:</strong> ${esc(tp.favorable_weather)}`;
    $("#diagManagement").innerHTML = tp.management.map((m) => `<li>${esc(m)}</li>`).join("");
  }

  function initLeafUpload() {
    const drop = $("#leafDropzone");
    const input = $("#leafFileInput");
    drop.addEventListener("click", () => input.click());
    drop.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        input.click();
      }
    });
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) analyzeUploadedFile(input.files[0]);
    });
    ["dragenter", "dragover"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.remove("dragover");
      })
    );
    drop.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) analyzeUploadedFile(f);
    });
    $("#leafCropFilter").addEventListener("change", () => {
      if (state.activeSampleId) analyzeSampleLeaf(state.activeSampleId);
    });
  }

  // ---------- Benchmarks & Repo Audit ----------
  async function ensureBenchmarksLoaded() {
    if (state.benchmarks) return;
    const data = await apiJson("/api/benchmarks");
    state.benchmarks = data;
    renderBenchmarks(data);
    renderAudit(data.repo_audit);
  }

  function renderBenchmarks(data) {
    // 1. Thesis Structured Models (Table 4.4)
    $("#structuredBenchBars").innerHTML = data.thesis.structured_models
      .map((m) => {
        const pct = (m.accuracy * 100).toFixed(1);
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span class="bar-name">${esc(m.model)}${m.selected ? " ★" : ""}</span>
              <span class="bar-val">${pct}% Acc &bull; Risk F1: ${m.class_0_risk.f1.toFixed(2)}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${m.selected ? "fill-emerald" : "fill-teal"}" style="width:${pct}%"></div>
            </div>
          </div>`;
      })
      .join("");

    // 2. Live Trained Models
    const lt = data.live_trained_models;
    $("#liveTrainedBars").innerHTML = lt.models
      .map((m) => {
        const pct = (m.metrics.accuracy * 100).toFixed(2);
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span class="bar-name">${esc(m.name)}</span>
              <span class="bar-val">${pct}% Acc &bull; Risk F1: ${m.metrics.f1_risk.toFixed(3)}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${m.id === "ann_mlp" ? "fill-emerald" : "fill-teal"}" style="width:${pct}%"></div>
            </div>
          </div>`;
      })
      .join("");

    $("#liveTrainedMeta").textContent =
      `Trained on ${lt.metadata.n_samples.toLocaleString()} Algiers-profile days (${lt.metadata.positive_class_count} risk / ${lt.metadata.negative_class_count} safe), ` +
      `80/20 stratified split, SMOTE train size ${lt.metadata.smote_train_samples.toLocaleString()}.`;

    // 3. PCA Scree Plot (Table 4.3)
    const pcs = data.thesis.pca_variance;
    const W = 540, H = 215, padL = 42, padR = 20, padT = 18, padB = 30;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const step = plotW / pcs.length;
    const yOf = (v) => padT + plotH - v * plotH;
    let bars = "", linePts = [], labels = "";
    pcs.forEach((pc, i) => {
      const cx = padL + i * step + step / 2;
      const bh = pc.variance_ratio * plotH;
      bars += `<rect x="${(cx - 12).toFixed(1)}" y="${(padT + plotH - bh).toFixed(1)}" width="24" height="${bh.toFixed(1)}" rx="4" fill="#99f6e4" stroke="#0e7490" stroke-opacity="0.5"/>`;
      linePts.push(`${cx.toFixed(1)},${yOf(pc.cumulative).toFixed(1)}`);
      labels += `<text x="${cx.toFixed(1)}" y="${H - 9}" text-anchor="middle" font-size="10.5" fill="#52675a">${pc.component}</text>`;
    });
    $("#pcaScreeChart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="PCA cumulative explained variance chart">
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#dce4d8"/>
        ${[0, 0.25, 0.5, 0.75, 1.0].map((v) => `<text x="${padL - 6}" y="${(yOf(v) + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#718578">${Math.round(v * 100)}%</text>`).join("")}
        ${bars}
        <polyline points="${linePts.join(" ")}" fill="none" stroke="#197447" stroke-width="2.5"/>
        ${pcs.map((pc, i) => {
          const cx = padL + i * step + step / 2;
          return `<circle cx="${cx.toFixed(1)}" cy="${yOf(pc.cumulative).toFixed(1)}" r="3.6" fill="#197447"/>`;
        }).join("")}
        ${labels}
        <text x="${W - padR}" y="14" text-anchor="end" font-size="11" font-weight="700" fill="#197447">Cumulative: 95.82% at PC10</text>
      </svg>`;

    // 4. Table 4.2 Logistic Regression Significance
    $("#logregSigTable tbody").innerHTML = data.thesis.logreg_significance
      .map((r) => `
        <tr>
          <td><code>${esc(r.variable)}</code></td>
          <td class="mono">${r.coef.toFixed(4)}</td>
          <td class="mono">${r.z.toFixed(3)}</td>
          <td class="mono">${r.p_value.toFixed(3)}</td>
          <td>${r.significant ? '<span class="badge badge-emerald">p &lt; 0.05</span>' : '<span class="badge badge-neutral">n.s.</span>'}</td>
        </tr>`)
      .join("");

    // 5. CNN 15-Class Grouped F1 Bar Chart & Table (Tables 4.6 & 4.7)
    const cls = data.cnn_class_comparison;
    const CW = 920, CH = 250, cPadL = 42, cPadR = 16, cPadT = 26, cPadB = 56;
    const cPlotW = CW - cPadL - cPadR, cPlotH = CH - cPadT - cPadB;
    const grpW = cPlotW / cls.length;
    let cBars = "";
    cls.forEach((c, i) => {
      const gx = cPadL + i * grpW;
      const mH = c.mobilenet.f1 * cPlotH;
      const vH = c.vgg16.f1 * cPlotH;
      const shortName = c.display_name.replace("Tomato ", "T. ").replace("Potato ", "P. ").replace("Bell Pepper ", "Pep. ");
      cBars += `<rect x="${(gx + 6).toFixed(1)}" y="${(cPadT + cPlotH - mH).toFixed(1)}" width="${(grpW * 0.36).toFixed(1)}" height="${mH.toFixed(1)}" rx="3" fill="#197447"/>`;
      cBars += `<rect x="${(gx + 6 + grpW * 0.38).toFixed(1)}" y="${(cPadT + cPlotH - vH).toFixed(1)}" width="${(grpW * 0.36).toFixed(1)}" height="${vH.toFixed(1)}" rx="3" fill="#94a3b8"/>`;
      cBars += `<text x="${(gx + grpW * 0.45).toFixed(1)}" y="${CH - 36}" font-size="9" fill="#52675a" text-anchor="end" transform="rotate(-32 ${(gx + grpW * 0.45).toFixed(1)} ${CH - 36})">${esc(shortName.slice(0, 18))}</text>`;
    });

    $("#cnnComparisonChart").innerHTML = `
      <svg viewBox="0 0 ${CW} ${CH}" role="img" aria-label="MobileNetV1 vs VGG16 F1 comparison across 15 classes">
        <line x1="${cPadL}" y1="${cPadT + cPlotH}" x2="${CW - cPadR}" y2="${cPadT + cPlotH}" stroke="#dce4d8"/>
        ${[0, 0.5, 0.8, 1.0].map((v) => `<text x="${cPadL - 6}" y="${(cPadT + cPlotH - v * cPlotH + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#718578">${v.toFixed(1)}</text>`).join("")}
        ${cBars}
        <rect x="${cPadL}" y="6" width="12" height="10" rx="2" fill="#197447"/>
        <text x="${cPadL + 17}" y="15" font-size="11.5" font-weight="700" fill="#15251b">MobileNetV1 F1 (91.71% Val Acc)</text>
        <rect x="${cPadL + 235}" y="6" width="12" height="10" rx="2" fill="#94a3b8"/>
        <text x="${cPadL + 252}" y="15" font-size="11.5" font-weight="700" fill="#52675a">VGG16 F1 (84.77% Val Acc)</text>
      </svg>`;

    $("#cnnClassTable tbody").innerHTML = cls
      .map((c) => {
        const diff = +(c.mobilenet.f1 - c.vgg16.f1).toFixed(2);
        const adv = diff > 0 ? `<span class="badge badge-emerald">+${diff.toFixed(2)} MobileNet</span>`
          : diff < 0 ? `<span class="badge badge-neutral">${diff.toFixed(2)} VGG16</span>`
          : `<span class="badge badge-neutral">Tie</span>`;
        return `
          <tr>
            <td><strong>${esc(c.display_name)}</strong></td>
            <td>${esc(c.crop)}</td>
            <td class="mono">${c.mobilenet.precision.toFixed(2)} / ${c.mobilenet.recall.toFixed(2)} / <strong>${c.mobilenet.f1.toFixed(2)}</strong></td>
            <td class="mono">${c.vgg16.precision.toFixed(2)} / ${c.vgg16.recall.toFixed(2)} / <strong>${c.vgg16.f1.toFixed(2)}</strong></td>
            <td>${adv}</td>
          </tr>`;
      })
      .join("");
  }

  function renderAudit(items) {
    $("#auditTable tbody").innerHTML = items
      .map((it) => {
        const statusCls = it.original_status.includes("Error") ? "badge badge-high"
          : it.original_status.includes("Valid") ? "badge badge-emerald"
          : "badge badge-moderate";
        const issuesHtml = it.issues_found.length
          ? `<ul style="margin:0;padding-left:16px">${it.issues_found.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`
          : "No code errors";
        return `
          <tr>
            <td><code>${esc(it.file)}</code></td>
            <td>${esc(it.category)}</td>
            <td><span class="${statusCls}">${esc(it.original_status)}</span></td>
            <td>${issuesHtml}</td>
            <td>${esc(it.resolution)}</td>
          </tr>`;
      })
      .join("");
  }

  // ---------- Live API Smoke Test ----------
  async function runApiSmokeTest() {
    const out = $("#apiSmokeOutput");
    out.textContent = "Running live endpoint verification...\n";
    const checks = [
      ["GET /api/health", () => apiJson("/api/health")],
      ["POST /api/predict/tomato-late-blight", () => apiJson("/api/predict/tomato-late-blight", {
        method: "POST",
        body: JSON.stringify({ t_avg: 18.5, t_min: 13.5, rh_avg: 93, rainfall_48h: 36, include_ml: true }),
      })],
      ["POST /api/predict/grapes-powdery-mildew", () => apiJson("/api/predict/grapes-powdery-mildew", {
        method: "POST",
        body: JSON.stringify({ days: state.presets.grapes_presets.conducive_spring_week.days }),
      })],
      ["POST /api/predict/potato-late-blight", () => {
        const p = state.presets.potato_lwd_presets.blight_epidemic_day;
        return apiJson("/api/predict/potato-late-blight", {
          method: "POST",
          body: JSON.stringify({ days: [{ date: p.date, hours: p.temperatures.map((t, i) => ({ temperature: t, humidity: p.humidities[i] })) }] }),
        });
      }],
      ["POST /api/predict/leaf-wetness", () => {
        const p = state.presets.potato_lwd_presets.blight_epidemic_day;
        return apiJson("/api/predict/leaf-wetness", {
          method: "POST",
          body: JSON.stringify({ days: [{ date: p.date, humidity: p.humidities }] }),
        });
      }],
      ["POST /api/identify/leaf (sample: tomato_late_blight)", () => apiJson("/api/identify/leaf", {
        method: "POST",
        body: JSON.stringify({ sample: "tomato_late_blight", crop: "all" }),
      })],
    ];

    const lines = [];
    for (const [name, fn] of checks) {
      const t0 = performance.now();
      try {
        const r = await fn();
        const ms = Math.round(performance.now() - t0);
        const summary =
          r.status ? `status=${r.status}, models=${r.models_loaded}`
          : r.epidemiological ? `IPI=${r.epidemiological.ipi}, risk=${r.epidemiological.risk_level}, ANN=${(r.ml_ensemble.consensus.recommended_model_probability * 100).toFixed(1)}%`
          : r.final_risk_index !== undefined ? `final_index=${r.final_risk_index}, triggered=${r.conidial_stage_triggered}`
          : r.high_risk_days !== undefined ? `high_risk_days=${r.high_risk_days}, overall=${r.overall_risk_level}`
          : r.peak_lwd_hours !== undefined ? `peak_lwd=${r.peak_lwd_hours}h, overall=${r.overall_risk_level}`
          : r.top_prediction ? `top=${r.top_prediction.id} (${(r.top_prediction.confidence * 100).toFixed(1)}%)`
          : "ok";
        lines.push(`✓ PASS [${ms}ms] ${name} -> ${summary}`);
      } catch (err) {
        lines.push(`✗ FAIL ${name} -> ${err.message}`);
      }
      out.textContent = lines.join("\n");
    }
    lines.push("\nAll live API checks completed.");
    out.textContent = lines.join("\n");
  }

  // ---------- Bootstrap Presets & Initial State ----------
  async function initPresets() {
    const presets = await apiJson("/api/presets");
    state.presets = presets;

    // 1. Weather presets
    const wRow = $("#weatherPresetRow");
    Object.entries(presets.weather_presets).forEach(([key, p], idx) => {
      const btn = document.createElement("button");
      btn.className = `preset-btn${idx === 0 ? " active" : ""}`;
      btn.textContent = p.label;
      btn.title = p.description;
      btn.addEventListener("click", () => {
        $$(".preset-btn", wRow).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const f = p.features;
        $("#inTav").value = f.temp;
        $("#inTmin").value = f.tempmin;
        $("#inRH").value = f.humidity;
        $("#inRain").value = f.precip;
        $("#extTempmax").value = f.tempmax;
        $("#extDew").value = f.dew;
        $("#extCloud").value = f.cloudcover;
        $("#extWind").value = f.windspeed;
        $("#extPressure").value = f.sealevelpressure;
        $("#extSolar").value = f.solarradiation;
        syncSliderDisplays();
        runTomatoPrediction();
      });
      wRow.appendChild(btn);
    });

    // 2. Grapes presets
    const gRow = $("#grapesPresetRow");
    Object.entries(presets.grapes_presets).forEach(([key, p], idx) => {
      const btn = document.createElement("button");
      btn.className = `preset-btn${idx === 0 ? " active" : ""}`;
      btn.textContent = p.label;
      btn.title = p.description;
      btn.addEventListener("click", () => {
        $$(".preset-btn", gRow).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        $("#grapesTextarea").value = formatGrapesDays(p.days);
        $("#grapesInitIdx").value = "0";
        $("#grapesTriggered").checked = false;
        runGrapesModel();
      });
      gRow.appendChild(btn);
    });
    const firstGrape = presets.grapes_presets.conducive_spring_week;
    $("#grapesTextarea").value = formatGrapesDays(firstGrape.days);

    // 3. Potato & LWD presets
    const pRow = $("#potatoPresetRow");
    Object.entries(presets.potato_lwd_presets).forEach(([key, p], idx) => {
      const btn = document.createElement("button");
      btn.className = `preset-btn${idx === 0 ? " active" : ""}`;
      btn.textContent = p.label;
      btn.title = p.description;
      btn.addEventListener("click", () => {
        $$(".preset-btn", pRow).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        $("#potatoTemps").value = p.temperatures.join(", ");
        $("#potatoHums").value = p.humidities.join(", ");
        runPotatoAndLwd();
      });
      pRow.appendChild(btn);
    });
    const firstPot = presets.potato_lwd_presets.blight_epidemic_day;
    $("#potatoTemps").value = firstPot.temperatures.join(", ");
    $("#potatoHums").value = firstPot.humidities.join(", ");

    // 4. Sample leaves
    const sGrid = $("#sampleLeafGrid");
    presets.sample_leaves.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-tile";
      btn.dataset.sampleId = s.id;
      btn.innerHTML = `
        <img src="${esc(s.url)}" alt="${esc(s.label)}" loading="lazy" />
        <div>
          <strong>${esc(s.label)}</strong>
          <span>${esc(s.crop)} &bull; ${esc(s.expected)}</span>
        </div>`;
      btn.addEventListener("click", () => analyzeSampleLeaf(s.id));
      sGrid.appendChild(btn);
    });

    // Run initial calculations
    syncSliderDisplays();
    await Promise.all([
      runTomatoPrediction(),
      runTomatoSeriesSim("wet"),
      runGrapesModel(),
      runPotatoAndLwd(),
    ]);
  }

  function initControls() {
    ["#inTav", "#inTmin", "#inRH", "#inRain"].forEach((sel) => {
      $(sel).addEventListener("input", syncSliderDisplays);
      $(sel).addEventListener("change", runTomatoPrediction);
    });
    $("#btnRunTomato").addEventListener("click", runTomatoPrediction);
    $("#btnSimWetWeek").addEventListener("click", () => runTomatoSeriesSim("wet"));
    $("#btnSimDryWeek").addEventListener("click", () => runTomatoSeriesSim("dry"));
    $("#btnRunGrapes").addEventListener("click", runGrapesModel);
    $("#btnRunPotatoLwd").addEventListener("click", runPotatoAndLwd);
    $("#btnTestAllApi").addEventListener("click", runApiSmokeTest);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    initControls();
    initLeafUpload();
    checkHealth();
    initPresets();
  });
})();
