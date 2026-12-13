/* Fleet operator view: local store summary, one row per car, report links.
 * Reads only GET /api/fleet/summary (and VG.state.health for labels and report keys).
 * No data is typed by hand; every number comes from the response.
 */
(function () {
  'use strict';
  const VG = (window.VG = window.VG || {});

  // Server catalogue (demo/catalogue.py VEHICLES): vehicle_id -> /api/health vehicle key.
  // /api/health lists keys and labels only, so the id-to-key link is held here.
  // A report is offered only when the key also appears in health.vehicles.
  const REPORT_KEY = {
    'SYN-FLEET-01': 'synthetic',
    'MACH-E-REC': 'mach_e',
    'EV-DIAG-01': 'ev_diag',
    'BRIEF5-DEMO-01': 'brief5'
  };

  let seq = 0;

  function healthVehicles() {
    const h = VG.state.health;
    return h && Array.isArray(h.vehicles) ? h.vehicles : [];
  }
  function labelFor(key) {
    const v = healthVehicles().find((x) => x && x.key === key);
    return v ? v.label : null;
  }
  function count(v) {
    const n = Number(v);
    return isNaN(n) ? '–' : n.toLocaleString('en-GB');
  }

  function renderKpis(data) {
    const box = VG.$('fleet-kpis'); if (!box) return;
    VG.clear(box);
    const fleets = data && Array.isArray(data.fleets) ? data.fleets : null;
    const sum = (k) => fleets ? fleets.reduce((a, f) => a + (Number(f[k]) || 0), 0) : null;
    let from = null, to = null;
    if (fleets) for (const f of fleets) {
      if (f.logged_from && (from === null || String(f.logged_from) < from)) from = String(f.logged_from);
      if (f.logged_to && (to === null || String(f.logged_to) > to)) to = String(f.logged_to);
    }
    const span = from || to ? VG.fmt.day(from) + ' → ' + VG.fmt.day(to) : '–';
    const cells = [
      ['Cars', fleets ? count(data.fleet_count) : '–'],
      ['Samples stored', fleets ? count(sum('samples')) : '–'],
      ['Events', fleets ? count(sum('events')) : '–'],
      ['Data span', span]
    ];
    for (const [cap, big] of cells) {
      box.appendChild(VG.mk('div', null, VG.mk('span', { class: 'cap', text: cap }), VG.mk('div', { class: 'big', text: big })));
    }
  }

  function reportButton(vehicleId) {
    const key = REPORT_KEY[vehicleId];
    const known = key && labelFor(key) !== null;
    if (!known) return VG.mk('button', { class: 'btn quiet', attrs: { type: 'button', disabled: true } }, 'No report');
    return VG.mk('button', {
      class: 'btn quiet', attrs: { type: 'button' },
      on: { click: () => window.open('/api/report?vehicle=' + encodeURIComponent(key), '_blank', 'noopener') }
    }, 'Open report');
  }

  function renderRows(data) {
    const body = VG.$('fleet-rows'); if (!body) return;
    VG.clear(body);
    const fleets = data && Array.isArray(data.fleets) ? data.fleets : [];
    if (!fleets.length) {
      body.appendChild(VG.mk('tr', null, VG.mk('td', { attrs: { colspan: 6 }, text: 'No cars in the local store yet.' })));
      return;
    }
    for (const f of fleets) {
      const id = String(f.vehicle_id || '–');
      const key = REPORT_KEY[id];
      const label = key ? labelFor(key) : null;
      const nSrc = Number(f.sources) || 0;
      // The summary returns a source count only, not source names.
      const srcTag = nSrc ? VG.mk('span', { class: 'src', text: nSrc + (nSrc === 1 ? ' source' : ' sources') }) : VG.mk('span', { class: 'cap', text: 'none' });
      body.appendChild(VG.mk('tr', null,
        VG.mk('td', null,
          VG.mk('span', { class: 'mono', style: { 'font-weight': '600' }, text: id }),
          label ? VG.mk('div', { class: 'cap', style: { 'text-transform': 'none', 'letter-spacing': '0' }, text: label }) : null),
        VG.mk('td', null, srcTag),
        VG.mk('td', { class: 'num', text: count(f.samples) }),
        VG.mk('td', { class: 'num', text: count(f.events) }),
        VG.mk('td', null, VG.fmt.day(f.logged_from) + ' → ' + VG.fmt.day(f.logged_to)),
        VG.mk('td', null, reportButton(id))));
    }
  }

  function renderMorningBrief(brief) {
    const body = VG.$('fleet-brief-body'); if (!body) return;
    VG.clear(body);
    if (!brief || brief.error) {
      body.appendChild(VG.mk('p', { text: 'Morning brief unavailable. Next step: verify local SQLite store is readable.' }));
      return;
    }
    const ex = Array.isArray(brief.exceptions) ? brief.exceptions : [];
    if (!ex.length) {
      body.appendChild(VG.mk('p', { text: 'No active fleet exceptions (0 overheat warnings, 0 ADAS takeovers, no vehicles <= 20% SoC).' }));
    } else {
      for (const item of ex) {
        const parts = [item.vehicle_id + ':'];
        if (item.overheat_warnings) parts.push(item.overheat_warnings + ' overheat warn');
        if (item.adas_disengagements) parts.push(item.adas_disengagements + ' ADAS disengage');
        if (item.latest_soc_pct !== null && item.latest_soc_pct !== undefined) parts.push('SoC ' + item.latest_soc_pct + '%');
        body.appendChild(VG.mk('div', { class: 'mono', text: '• ' + parts.join(' · ') }));
      }
    }
  }

  async function runFleetAsk(evt) {
    if (evt) evt.preventDefault();
    const inp = VG.$('fleet-q');
    const ans = VG.$('fleet-nl-answer');
    const qbox = VG.$('fleet-nl-query');
    if (!inp || !ans || !qbox) return;
    const q = (inp.value || '').trim();
    if (!q) {
      ans.textContent = 'Enter a question first (for example: "daily average battery temperature last week").';
      return;
    }
    ans.textContent = 'Querying local telemetry…';
    qbox.hidden = true;
    try {
      const veh = (VG.state && VG.state.vehicle) || 'synthetic';
      const resp = await VG.api.post('/api/ask', { question: q, vehicle: veh, role: 'fleet' });
      ans.textContent = resp.spoken || resp.answer || 'No answer returned. Next step: try a wider date range.';
      const dr = resp.evidence_drawer || {};
      const shown = dr.template_sql || ((resp.family || 'tool') + ' ' + JSON.stringify(resp.args || {}));
      qbox.textContent = 'Query run: ' + shown + (dr.row_count !== undefined ? ' (' + dr.row_count + ' rows)' : '');
      qbox.hidden = false;
    } catch (e) {
      ans.textContent = 'Fleet query failed. Next step: check that the local VehicleGPT server is running.';
    }
  }

  async function load() {
    const my = ++seq;
    let data = null, brief = null;
    try { data = await VG.api.get('/api/fleet/summary'); } catch (e) { data = null; }
    try { brief = await VG.api.get('/api/fleet/morning_brief'); } catch (e) { brief = null; }
    if (my !== seq) return;
    renderKpis(data);
    renderMorningBrief(brief);
    renderRows(data);
  }

  const fform = VG.$('fleet-form');
  if (fform) fform.addEventListener('submit', runFleetAsk);

  VG.on('persona', (p) => { if (p === 'fleet') load(); });
  VG.on('health', () => { if (VG.state.persona === 'fleet') load(); });
})();
