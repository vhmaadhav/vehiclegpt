/* VehicleGPT live telemetry: the 1 Hz vehicle feed, the driving view, the overheat alert,
 * the needs-attention list, header chips and test fault injection. Attaches to window.VG.
 * Emits 'live' (payload) and 'fault' (boolean). Never calls the model.
 */
(function () {
  'use strict';
  const VG = (window.VG = window.VG || {});
  const POLL_MS = 1000;
  const INCIDENT_MS = 5000;
  const SPARK_W = 300;
  const SPARK_H = 40;
  const TEMP_LO = 20;
  const TEMP_HI = 60;
  const MODE_WORDS = { parked: 'Parked', driving: 'Driving', charging: 'Charging', overheat_ramp: 'Overheat ramp' };
  const FAULT_BUTTONS = ['btn-fault', 'btn-fault-reset', 'btn-fault-reset-banner'];

  const $ = VG.$;
  let es = null;
  let pollTimer = null;
  let incidentTimer = null;
  let cellsBuilt = false;
  let lastAlarm = false;
  let faultBusy = false;

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const plain = (s) => {
    if (s === null || s === undefined || s === '') return '–';
    const t = String(s).replace(/_/g, ' ').toLowerCase();
    return t.charAt(0).toUpperCase() + t.slice(1);
  };

  /* ---------------- live payload ---------------- */
  function modeWord(d) {
    const m = String(d.mode || '').toLowerCase();
    if (MODE_WORDS[m]) return MODE_WORDS[m];
    return VG.state.mode === 'driving' ? 'Driving' : 'Parked';
  }

  function sparkline(temps) {
    const svg = $('spark');
    if (!svg) return;
    VG.clear(svg);
    const ys = (temps || []).map(Number).filter((v) => !isNaN(v));
    if (ys.length < 2) return;
    let lo = Math.min(...ys);
    let hi = Math.max(...ys);
    if (hi === lo) { hi += 1; lo -= 1; }
    const n = ys.length;
    const pts = ys.map((v, i) => {
      const x = i * (SPARK_W - 2) / (n - 1) + 1;
      const y = (SPARK_H - 3) - (v - lo) / (hi - lo) * (SPARK_H - 6) + 1.5;
      return x.toFixed(1) + ',' + y.toFixed(1);
    }).join(' ');
    svg.appendChild(VG.svg('polyline', { points: pts, fill: 'none', stroke: '#0F3D33', 'stroke-width': 2, 'stroke-linejoin': 'round' }));
  }

  function onLive(d) {
    if (!d || typeof d !== 'object') return;
    setText('live-state', 'Live · 1 Hz');
    const soc = Number(d.soc_pct) || 0;
    const t = Number(d.battery_temp_c) || 0;
    const hot = !!d.alarm;

    setText('range-val', VG.fmt.num(d.range_km, 0));
    setText('soc-val', VG.fmt.num(d.soc_pct, 0));
    const cells = $('soc-cells');
    if (cells) {
      if (!cellsBuilt) {
        VG.clear(cells);
        for (let i = 0; i < 20; i++) cells.appendChild(VG.mk('i'));
        cellsBuilt = true;
      }
      const filled = clamp(Math.round(soc / 5), 0, 20);
      Array.prototype.forEach.call(cells.children, (c, i) => c.classList.toggle('on', i < filled));
    }

    setText('temp-val', VG.fmt.num(d.battery_temp_c, 1));
    const tb = $('temp-box'); if (tb) tb.classList.toggle('hot', hot);
    const fill = $('temp-fill');
    if (fill) {
      fill.style.width = (d.battery_temp_c === null || d.battery_temp_c === undefined ? 0 : clamp((t - TEMP_LO) / (TEMP_HI - TEMP_LO) * 100, 0, 100)).toFixed(1) + '%';
      fill.classList.toggle('hot', hot);
    }
    setText('energy-val', VG.fmt.num(d.energy_kwh_100km, 1));
    setText('speed-val', VG.fmt.num(d.speed_kmh, 0));
    setText('mode-chip', modeWord(d));
    const hyst = $('hyst'); if (hyst) hyst.hidden = !d.hysteresis_active || hot;
    sparkline(d.recent_temps);

    setText('d-speed', VG.fmt.num(d.speed_kmh, 0));
    setText('d-range', VG.fmt.num(d.range_km, 0));
    setText('d-soc', VG.fmt.num(d.soc_pct, 0));
    setText('d-temp', VG.fmt.num(d.battery_temp_c, 1));

    const alert = $('d-alert'); if (alert) alert.hidden = !hot;
    const normal = $('d-normal'); if (normal) normal.hidden = hot;
    if (hot && !lastAlarm && VG.voice && typeof VG.voice.chime === 'function') VG.voice.chime({ safety: true });
    lastAlarm = hot;

    VG.state.live = d;
    VG.emit('live', d);
  }

  /* ---------------- feed: EventSource with 1 s polling fallback ---------------- */
  function pollOnce() {
    VG.api.get('/api/live').then((d) => {
      if (d && d.enabled !== false) onLive(d);
      else setText('live-state', 'Live feed off');
    }).catch(() => setText('live-state', 'Live feed off'));
  }

  function startPolling() {
    if (pollTimer) return;
    pollTimer = setInterval(pollOnce, POLL_MS);
    pollOnce();
  }

  function stopPolling() {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = null;
  }

  function startStream() {
    if (!window.EventSource) { startPolling(); return; }
    try { es = new EventSource('/api/stream'); } catch (e) { startPolling(); return; }
    es.onmessage = (ev) => {
      let d = null;
      try { d = JSON.parse(ev.data); } catch (e) { return; }
      stopPolling();
      onLive(d);
    };
    es.onerror = () => {
      if (es) { es.close(); es = null; }
      startPolling();
    };
  }

  /* ---------------- needs attention + header chips ---------------- */
  function renderAttention(ov) {
    const sum = ov.summary || {};
    if (ov.summary) {
      setText('chip-health', plain(sum.vehicle_health_status));
      setText('chip-cyber', plain(sum.cyber_status));
    }
    const list = $('attn-list');
    if (!list) return;
    const okRow = () => VG.mk('div', null, VG.mk('span', { class: 'sq ok' }), VG.mk('span', { text: 'Nothing needs attention.' }));
    const rowFor = (text) => VG.mk('div', null, VG.mk('span', { class: 'sq' }), VG.mk('span', { text }));
    VG.clear(list);
    if (Array.isArray(ov.incidents)) {
      const active = ov.incidents.filter((i) => i && (i.resolved_ts === null || i.resolved_ts === undefined) && i.state !== 'RESOLVED');
      if (!active.length) list.appendChild(okRow());
      else active.forEach((i) => list.appendChild(rowFor(plain(i.incident_class || 'Incident') + ' · ' + plain(i.severity || ''))));
    } else {
      const n = Number(sum.active_incidents) || 0;
      if (!n) list.appendChild(okRow());
      else list.appendChild(rowFor(n + ' active incident' + (n === 1 ? '' : 's')));
    }
  }

  function pollIncidents() {
    if (document.hidden) return;
    VG.api.get('/api/incidents').then((ov) => { if (ov) renderAttention(ov); }).catch(() => { /* keep last view */ });
  }

  function startIncidentPolling() {
    if (incidentTimer || document.hidden) return;
    incidentTimer = setInterval(pollIncidents, INCIDENT_MS);
    pollIncidents();
  }

  function stopIncidentPolling() {
    if (incidentTimer) clearInterval(incidentTimer);
    incidentTimer = null;
  }

  /* ---------------- fault injection ---------------- */
  function setFaultBusy(b) {
    faultBusy = b;
    for (const id of FAULT_BUTTONS) { const el = $(id); if (el) el.disabled = b; }
  }

  function setFaultBanner() {
    const b = $('fault-banner'); if (b) b.hidden = !VG.state.faultActive;
  }

  function sendFault(action) {
    if (faultBusy) return;
    setFaultBusy(true);
    VG.api.post('/api/fault', { action }).then((resp) => {
      onLive(resp);
      if (action === 'overheat_ramp') {
        const persisted = !!(resp && resp.store_sync && resp.store_sync.persisted);
        VG.state.faultActive = true;
        VG.notice(persisted
          ? 'Battery overheat ramp injected and written to the store. The banner stays on until you reset it.'
          : 'Battery overheat ramp running on the live feed, but it was not written to the store.');
      } else {
        VG.state.faultActive = false;
        VG.notice('Injected faults cleared.');
      }
      setFaultBanner();
      VG.emit('fault', VG.state.faultActive);
    }).catch((e) => {
      VG.notice((e && e.message) || 'Fault request failed.');
    }).finally(() => setFaultBusy(false));
  }

  /* ---------------- Driver Insights (F1 / F7 / F17 / Safety Gate) ---------------- */
  async function loadDriverInsights() {
    const host = $('live-strip') || $('fault-banner');
    if (!host || !host.parentNode) return;
    let card = $('driver-insights-card');
    if (!card) {
      card = VG.mk('div', { id: 'driver-insights-card', class: 'cap', style: { marginTop: '6px', padding: '6px 10px', borderRadius: '6px', background: 'rgba(15, 76, 58, 0.08)' } });
      host.parentNode.insertBefore(card, host.nextSibling);
    }
    try {
      const d = await VG.api.get('/api/driver/insights?vehicle=' + encodeURIComponent(VG.state.vehicle || 'synthetic') + '&distance_km=120');
      const f1 = d.f1_trip_feasibility || {};
      const f7 = d.f7_battery_trend || {};
      const f17 = d.f17_eco_score || {};
      const sg = d.safety_gate || {};
      card.textContent =
        '120 km trip (logged driving): ' + (f1.feasible ? 'Feasible' : 'Charge advised') +
        ' · Eco-score: ' + (f17.eco_score != null ? f17.eco_score + '/100' : 'n/a') +
        ' · Battery trend (' + (f7.label || 'estimate') + '): ' + (f7.trend_direction || 'n/a') +
        ' · Safety gate: ' + (sg.severity || 'normal');
    } catch (e) { /* optional */ }
  }

  /* ---------------- proactive co-pilot alerts (/api/driver/alerts) ---------------- */
  const COPILOT_MS = 5000;
  const TIER_COLOUR = { red: '#B3261E', amber: '#B26A00', caution: '#0F4C3A' };
  const TIER_LABEL = { red: 'Stop now', amber: 'Pull over soon', caution: 'Caution' };
  const FAMILY_LABEL = { battery_temp: 'Battery temperature', range: 'Range', dtc: 'Fault code', consumption: 'Energy use' };
  let copilotTimer = null;
  const copilotSpoken = new Set();

  function trendChart(t) {
    const W = 300;
    const H = 60;
    const pts = (t.points || []).map((p) => [Number(p[0]), Number(p[1])]).filter((p) => isFinite(p[0]) && isFinite(p[1]));
    if (pts.length < 2) return null;
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    const xmin = Math.min(...xs);
    const xmax = 0;
    const thr = Number(t.threshold);
    let ymin = Math.min(...ys, thr);
    let ymax = Math.max(...ys, thr);
    if (ymax === ymin) { ymax += 1; ymin -= 1; }
    const sx = (x) => 4 + (x - xmin) / (xmax - xmin || 1) * (W - 8);
    const sy = (y) => (H - 4) - (y - ymin) / (ymax - ymin) * (H - 8);
    const svg = VG.svg('svg', { viewBox: '0 0 ' + W + ' ' + H, width: '100%', height: H, role: 'img' });
    VG.clear(svg);
    svg.appendChild(VG.svg('line', { x1: 4, x2: W - 4, y1: sy(thr), y2: sy(thr), stroke: '#B3261E', 'stroke-dasharray': '4 3', 'stroke-width': 1 }));
    svg.appendChild(VG.svg('polyline', { points: pts.map((p) => sx(p[0]).toFixed(1) + ',' + sy(p[1]).toFixed(1)).join(' '), fill: 'none', stroke: '#0F3D33', 'stroke-width': 2, 'stroke-linejoin': 'round' }));
    if (typeof t.slope === 'number' && typeof t.intercept === 'number') {
      const y0 = t.intercept + t.slope * xmin;
      const y1 = t.intercept + t.slope * xmax;
      svg.appendChild(VG.svg('line', { x1: sx(xmin).toFixed(1), x2: sx(xmax).toFixed(1), y1: sy(y0).toFixed(1), y2: sy(y1).toFixed(1), stroke: '#0F3D33', 'stroke-opacity': 0.4, 'stroke-width': 1 }));
    }
    return svg;
  }

  function alertCard(a) {
    const col = TIER_COLOUR[a.tier] || TIER_COLOUR.caution;
    const card = VG.mk('div', { class: 'copilot-alert', style: { borderLeft: '4px solid ' + col, padding: '6px 10px', margin: '6px 0', borderRadius: '6px', background: 'rgba(15, 76, 58, 0.06)' } });
    card.appendChild(VG.mk('div', { style: { fontWeight: '600', color: col }, text: (TIER_LABEL[a.tier] || 'Alert') + ' · ' + (FAMILY_LABEL[a.family] || a.family) }));
    card.appendChild(VG.mk('div', { text: a.text }));
    const why = Array.isArray(a.why) ? a.why : [];
    if (why.length) {
      const list = VG.mk('div', { style: { marginTop: '4px', fontSize: '0.9em' } }, VG.mk('div', { text: 'Why' }));
      why.forEach((w) => list.appendChild(VG.mk('div', { text: '· ' + (w.factor || '') + ': ' + (w.text || '') })));
      card.appendChild(list);
    }
    card.appendChild(VG.mk('div', { style: { marginTop: '4px', fontSize: '0.9em' }, text: 'What to do: ' + (a.what_to_do || '') }));
    if (a.trend) {
      const chart = trendChart(a.trend);
      if (chart) card.appendChild(VG.mk('div', { style: { marginTop: '4px' } }, chart));
    }
    return card;
  }

  const SUGGEST_LABEL = { reserve_watch: 'Reserve', daily_distance: 'Usual day', eco_tip: 'Eco tip' };

  // Suggestions from saved driver preferences: shown only while parked (the server returns none while
  // driving), never spoken, each one with its own numbers and source. Rendered under the alert card.
  function suggestionCard(s) {
    const card = VG.mk('div', { class: 'copilot-suggestion', style: { borderLeft: '3px dashed #0F4C3A', padding: '6px 10px', margin: '6px 0', borderRadius: '6px', background: 'rgba(15, 76, 58, 0.03)' } });
    card.appendChild(VG.mk('div', { style: { fontWeight: '600', color: '#0F4C3A' }, text: 'Suggestion · ' + (SUGGEST_LABEL[s.family] || s.family) }));
    card.appendChild(VG.mk('div', { text: s.text }));
    card.appendChild(VG.mk('div', { style: { marginTop: '4px', fontSize: '0.85em', opacity: '0.8' }, text: 'Source: logged trips and your saved preferences, on this device' }));
    return card;
  }

  function renderSuggestions(payload) {
    const anchor = $('copilot-card');
    if (!anchor || !anchor.parentNode) return;
    let box = $('copilot-suggestions');
    if (!box) {
      box = VG.mk('div', { id: 'copilot-suggestions', style: { marginTop: '4px' } });
      anchor.parentNode.insertBefore(box, anchor.nextSibling);
    }
    const sugg = (payload && Array.isArray(payload.suggestions)) ? payload.suggestions : [];
    VG.clear(box);
    box.hidden = !sugg.length;
    sugg.forEach((s) => box.appendChild(suggestionCard(s)));
  }

  function renderCopilot(payload) {
    const host = $('driver-insights-card') || $('live-strip') || $('fault-banner');
    if (!host || !host.parentNode) return;
    let box = $('copilot-card');
    if (!box) {
      box = VG.mk('div', { id: 'copilot-card', style: { marginTop: '6px' } });
      host.parentNode.insertBefore(box, host.nextSibling);
    }
    const alerts = (payload && Array.isArray(payload.alerts)) ? payload.alerts : [];
    VG.clear(box);
    box.hidden = !alerts.length;
    alerts.forEach((a) => box.appendChild(alertCard(a)));
    renderSuggestions(payload);
    for (const a of alerts) {
      const id = a.key + '@' + a.ts;
      if (a.spoken && !copilotSpoken.has(id)) {
        copilotSpoken.add(id);
        if (VG.voice && typeof VG.voice.speak === 'function') VG.voice.speak(a.text);
      }
    }
  }

  function pollCopilot() {
    if (document.hidden) return;
    VG.api.get('/api/driver/alerts?vehicle=' + encodeURIComponent(VG.state.vehicle || 'synthetic') +
      '&mode=' + encodeURIComponent(VG.state.mode || 'parked'))
      .then((d) => renderCopilot(d))
      .catch(() => { /* keep last view */ });
  }

  function startCopilotPolling() {
    if (copilotTimer || document.hidden) return;
    copilotTimer = setInterval(pollCopilot, COPILOT_MS);
    pollCopilot();
  }

  function stopCopilotPolling() {
    if (copilotTimer) clearInterval(copilotTimer);
    copilotTimer = null;
  }

  /* ---------------- wiring ---------------- */
  const bFault = $('btn-fault');
  if (bFault) bFault.addEventListener('click', () => sendFault('overheat_ramp'));
  for (const id of ['btn-fault-reset', 'btn-fault-reset-banner']) {
    const b = $(id);
    if (b) b.addEventListener('click', () => sendFault('reset'));
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { stopIncidentPolling(); stopCopilotPolling(); } else { startIncidentPolling(); startCopilotPolling(); }
  });

  VG.on('vehicle', () => { loadDriverInsights(); pollCopilot(); });
  startStream();
  startIncidentPolling();
  startCopilotPolling();
  loadDriverInsights();
})();
