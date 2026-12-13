/* Validation team view: brief-question run, Pi speed table, proofs, build line.
 * Reads GET /api/validation/pirun, GET /api/proofs, GET /api/health (via VG.state.health).
 * Brief questions are run only on click (POST /api/ask, one at a time).
 * No number is typed by hand: missing data shows the placeholder "[8 Dec run]".
 */
(function () {
  'use strict';
  const VG = (window.VG = window.VG || {});

  // The eight brief questions (engineer phrasing from the brief-5 sample set).
  const BRIEF_QS = [
    'Why has my driving range reduced over the last two weeks?',
    'When did energy efficiency show the largest drop?',
    'Show all ADAS disengagement events from yesterday.',
    'What happened before the battery overheating warning?',
    'Compare energy consumption between city and highway driving.',
    'Which fault codes are active and what do they mean?',
    'Were there any SOME/IP service outages today?',
    'Any system log errors before the overheat warning?'
  ];

  // Speed table rows. A pirun route matches when its `route` equals one of these keys.
  const PERF_ROWS = [
    { label: 'Rules path (no model)', keys: ['rules', 'rules_path', 'rules-only', 'rules only', 'Rules path (no model)'] },
    { label: 'Model, warm cache', keys: ['model_warm', 'model-warm', 'warm', 'Model, warm cache'] },
    { label: 'Model, cold cache', keys: ['model_cold', 'model-cold', 'cold', 'Model, cold cache'] },
    { label: 'Multi-step cause', keys: ['multi_step', 'multi-step', 'multistep', 'Multi-step cause'] }
  ];

  // Honest hardware boundaries that remain unverified until physical bench hardware is attached.
  const FIXED_PROOFS = [
    { name: 'Physical CAN transceiver listen-only (No ACK)', state: 'UNVERIFIED [U]', cls: 'pending', source: 'Two-node physical CAN bus bench pending' }
  ];

  const PH = '[8 Dec run]';
  const $ = VG.$;

  function ph() { return VG.mk('span', { class: 'ph', text: PH }); }
  function num(v, fmt) { return v === null || v === undefined || isNaN(Number(v)) ? ph() : (fmt ? fmt(Number(v)) : String(v)); }

  /* ---------- car label + run ---------- */
  function vehicleLabel() {
    const h = VG.state.health;
    const v = h && Array.isArray(h.vehicles) ? h.vehicles.find((x) => x && x.key === VG.state.vehicle) : null;
    return v ? v.label : String(VG.state.vehicle);
  }

  function plainStatus(status) {
    if (status === 'ok') return 'Answered';
    if (status === 'signal_unreliable') return 'Abstained: unreliable signal';
    if (!status) return 'No status';
    return String(status).replace(/_/g, ' ');
  }

  function resultMark(res) {
    if (res.kind === 'error') return { cls: 'fail', text: 'Not answered' };
    if (res.status === 'ok' && res.passed === true) return { cls: 'pass', text: 'Answered and verified' };
    if (res.status === 'ok') return { cls: 'part', text: res.passed === false ? 'Answered, verifier flagged it' : 'Answered, verifier not run' };
    return { cls: 'fail', text: 'Not answered' };
  }

  function briefRow(question, res) {
    const mark = resultMark(res);
    return VG.mk('tr', null,
      VG.mk('td', null, question),
      VG.mk('td', null, VG.mk('span', { class: 'grid-mark ' + mark.cls, attrs: { 'aria-hidden': 'true' } }), VG.mk('span', { class: 'sr', text: mark.text })),
      VG.mk('td', null, res.kind === 'error' ? res.message : plainStatus(res.status)),
      VG.mk('td', { class: 'mono', text: res.tool || '–' }),
      VG.mk('td', { class: 'num', text: res.ms === null || res.ms === undefined ? '–' : VG.fmt.ms(res.ms) }));
  }

  let running = false;

  async function runBrief() {
    if (running) return;
    running = true;
    const btn = $('val-run'), body = $('val-brief5'), sum = $('val-sum');
    if (btn) btn.disabled = true;
    VG.clear(body);
    const session = 'validation-' + Date.now();
    const vehicle = VG.state.vehicle;
    let passed = 0;
    try {
      for (let i = 0; i < BRIEF_QS.length; i++) {
        const q = BRIEF_QS[i];
        if (sum) sum.textContent = (i + 1) + ' of ' + BRIEF_QS.length + '…';
        let res;
        try {
          const r = await VG.api.post('/api/ask', { question: q, vehicle, role: 'engineer', session_id: session });
          const ver = r && r.cel_verification;
          res = {
            kind: 'answer',
            status: r && r.status,
            passed: !!(ver && ver.passed === true),
            tool: r && r.trace && r.trace.tool,
            ms: r && r.timings ? r.timings.total_ms : null
          };
        } catch (e) {
          res = { kind: 'error', message: 'Request failed' + (e && e.status ? ' (' + e.status + ')' : ''), ms: null };
        }
        if (res.kind === 'answer' && res.status === 'ok' && res.passed) passed++;
        if (body) body.appendChild(briefRow(q, res));
      }
      if (sum) sum.textContent = passed + ' of ' + BRIEF_QS.length + ' answered and verified on ' + vehicleLabel();
    } finally {
      running = false;
      if (btn) btn.disabled = false;
    }
  }

  /* ---------- Pi speed table ---------- */
  function fillPerf(routes) {
    const body = $('val-perf'); if (!body) return;
    VG.clear(body);
    for (const row of PERF_ROWS) {
      let m = null;
      if (routes) {
        m = routes.find((r) => r && row.keys.includes(String(r.route)) ) || null;
      }
      const ok = !!m;
      body.appendChild(VG.mk('tr', null,
        VG.mk('td', null, row.label),
        VG.mk('td', { class: 'num' }, ok ? num(m.n, (v) => String(Math.round(v))) : ph()),
        VG.mk('td', { class: 'num' }, ok ? num(m.first_token_ms, VG.fmt.ms) : ph()),
        VG.mk('td', { class: 'num' }, ok ? num(m.p50_ms, VG.fmt.ms) : ph()),
        VG.mk('td', { class: 'num' }, ok ? num(m.p95_ms, VG.fmt.ms) : ph())));
    }
  }
  async function loadPerf() {
    let routes = null;
    try {
      const d = await VG.api.get('/api/validation/pirun');
      routes = d && Array.isArray(d.routes) ? d.routes : null;
    } catch (e) { routes = null; }
    fillPerf(routes);
  }

  /* ---------- proofs ---------- */
  function proofRow(name, stateText, cls, source) {
    return VG.mk('div', null,
      VG.mk('div', { style: { flex: '1 1 auto', minWidth: '0' } },
        VG.mk('div', { text: name }),
        VG.mk('span', { class: 'cap', style: { 'text-transform': 'none', 'letter-spacing': '0' }, text: source })),
      VG.mk('span', { class: 'state ' + cls, text: stateText }));
  }
  function stateFor(status) {
    const s = String(status || '').toUpperCase();
    if (s === 'PASS') return ['PASS', 'pass'];
    if (s === 'FAIL') return ['FAIL', 'fail'];
    return [s || 'UNKNOWN', 'pending'];
  }
  async function loadProofs() {
    const box = $('val-proofs'); if (!box) return;
    VG.clear(box);
    let data = null, hidden = false;
    try { data = await VG.api.get('/api/proofs'); } catch (e) { hidden = true; }
    if (data && Array.isArray(data.proofs)) {
      for (const p of data.proofs) {
        const [t, c] = stateFor(p.status);
        box.appendChild(proofRow(String(p.name || '–'), t, c, String(p.source || '')));
      }
    } else hidden = true;
    try {
      const av = await VG.api.get('/api/audit/verify');
      if (av && typeof av.ok === 'boolean') {
        box.appendChild(proofRow(
          'Live SHA-256 hash-chained audit log',
          av.ok ? 'PASS' : 'FAIL',
          av.ok ? 'pass' : 'fail',
          String(av.message || '/api/audit/verify')
        ));
      }
    } catch (e) { /* audit endpoint optional */ }
    for (const f of FIXED_PROOFS) box.appendChild(proofRow(f.name, f.state, f.cls, f.source));
    if (hidden) box.appendChild(VG.mk('div', null, VG.mk('span', { class: 'cap', text: 'Proof files not exposed by this server' })));
  }

  /* ---------- build line ---------- */
  function renderBuild() {
    const el = $('val-dl'); if (!el) return;
    const h = VG.state.health || {};
    const gguf = h.gguf_sha256 ? String(h.gguf_sha256).slice(0, 12) : 'n/a';
    el.textContent = 'Build: ' + (h.build || 'unknown') + ' · Model: ' + (h.model ? 'on' : 'rules only') + ' · GGUF ' + gguf;
  }

  function onEnter() {
    renderBuild();
    loadPerf();
    loadProofs();
  }

  VG.on('persona', (p) => { if (p === 'validation') onEnter(); });
  VG.on('health', () => { renderBuild(); });

  const go = $('btn-go-cpi');
  if (go) go.addEventListener('click', () => VG.emit('open-incidents'));
  const run = $('val-run');
  if (run) run.addEventListener('click', () => { runBrief(); });
})();
