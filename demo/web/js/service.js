/* Service view: ARIA tabs, incidents (CPI) and the cause lab (EAVR). Attaches to window.VG.
 * Markup is built with VG.mk only. Ids kept: cpi-status, cpi-list, cpi-detail, cpi-q, cpi-ask,
 * cpi-answer, eavr-scenes, eavr-result. Lazy: each pane is built on first open.
 * Polling is deliberately absent: lists refresh when their tab is opened or an action runs.
 */
(function () {
  'use strict';
  const VG = (window.VG = window.VG || {});
  const $ = (id) => VG.$(id);
  const mk = (tag, props, ...kids) => VG.mk(tag, props, ...kids);

  const TABS = [['tab-ask', 'pane-ask'], ['tab-cpi', 'pane-cpi'], ['tab-eavr', 'pane-eavr']];
  const Q_FLAG = 'If the battery temperature reading is compromised, how do we know the cooling system is actually failing?';
  const Q_CAUSE = 'What is the most likely cause?';
  const PLAIN = {
    CONCURRENT_CYBER_AND_PHYSICAL: 'A sensor reading looks tampered with while the system is failing',
    NORMAL: 'No incident: the data and the vehicle agree'
  };

  /* ---------- small helpers ---------- */
  function human(s) {
    const t = String(s === null || s === undefined ? '' : s).replace(/_+/g, ' ').trim().toLowerCase();
    return t ? t.charAt(0).toUpperCase() + t.slice(1) : '–';
  }
  function pct(v) {
    const n = Number(v);
    if (v === null || v === undefined || v === '' || isNaN(n)) return '–';
    return Math.round(n * 100) + '%';
  }
  function errMsg(err) { return (err && err.message) || 'Something went wrong. Try again.'; }
  function sevColor(sev) {
    if (sev === 'CRITICAL' || sev === 'HIGH') return 'var(--signal)';
    if (sev === 'MEDIUM') return 'var(--brass)';
    return 'var(--green)';
  }
  function showInline(container, msg) {
    if (!container) return;
    VG.clear(container);
    container.appendChild(mk('p', { class: 'cap', attrs: { role: 'alert' }, text: msg }));
  }
  function fail(err, container) {
    const msg = errMsg(err);
    VG.notice(msg);
    showInline(container, msg);
  }
  function tagGroup(label, items) {
    return mk('div', { class: 'chips', style: { 'align-items': 'center' } },
      mk('span', { class: 'cap', style: { 'flex-basis': '100%' }, text: label }),
      items && items.length ? items.map((s) => mk('span', { class: 'src', text: String(s) })) : mk('span', { class: 'cap', text: 'none' }));
  }
  const pMuted = (text) => mk('p', { style: { margin: '0', 'font-size': '15.5px', 'line-height': '1.5' }, text });

  /* ---------- tabs ---------- */
  function selectTab(tabId, focus) {
    for (const [t, p] of TABS) {
      const on = t === tabId;
      const tb = $(t), pn = $(p);
      if (tb) { tb.setAttribute('aria-selected', String(on)); tb.tabIndex = on ? 0 : -1; if (on && focus) tb.focus(); }
      if (pn) pn.hidden = !on;
    }
    if (tabId === 'tab-cpi') ensureIncidents();
    if (tabId === 'tab-eavr') ensureEavr();
  }
  function initTabs() {
    TABS.forEach(([t], i) => {
      const tb = $(t);
      if (!tb) return;
      tb.addEventListener('click', () => selectTab(t, false));
      tb.addEventListener('keydown', (e) => {
        let n = null;
        if (e.key === 'ArrowRight') n = (i + 1) % TABS.length;
        else if (e.key === 'ArrowLeft') n = (i - 1 + TABS.length) % TABS.length;
        else if (e.key === 'Home') n = 0;
        else if (e.key === 'End') n = TABS.length - 1;
        if (n === null) return;
        e.preventDefault();
        selectTab(TABS[n][0], true);
      });
    });
  }

  /* ---------- incidents (CPI) ---------- */
  const cpi = { built: false, selected: null, incidents: [], buttons: {}, replaying: false };

  function setStatus(text) { const s = $('cpi-status'); if (s) s.textContent = text || ''; }

  function buildIncidents() {
    const pane = $('pane-cpi');
    if (!pane) return false;
    const rail = mk('aside', { class: 'lrail', attrs: { 'aria-label': 'Replays and incidents' } },
      mk('div', { class: 'box-h', style: { border: '0', padding: '20px 20px 12px' } },
        mk('h2', { class: 'h-badge', text: 'Replay a session' })),
      mk('div', { id: 'cpi-replays', style: { display: 'flex', 'flex-direction': 'column' } }),
      mk('div', { class: 'box-h', style: { 'border-top': '1.5px solid var(--ink)' } },
        mk('h2', { class: 'h-badge', text: 'Incidents' }),
        mk('span', { class: 'cap', id: 'cpi-count', text: '0' })),
      mk('div', { id: 'cpi-list', style: { display: 'flex', 'flex-direction': 'column' } }));

    const askBox = mk('section', { class: 'box shadow', id: 'cpi-ask-box', hidden: true, attrs: { 'aria-label': 'Ask about this incident' } },
      mk('form', {
        id: 'cpi-form', class: 'composer',
        style: { border: '0', 'border-bottom': '1px solid var(--rule)', 'border-radius': '0' },
        on: { submit: (e) => { e.preventDefault(); ask(($('cpi-q').value || '').trim()); } }
      },
        mk('label', { class: 'cap', attrs: { for: 'cpi-q' }, style: { 'white-space': 'nowrap' }, text: 'Ask about this incident' }),
        mk('input', { id: 'cpi-q', type: 'text', attrs: { maxlength: '500', placeholder: 'Ask about this incident', autocomplete: 'off' } }),
        mk('button', { type: 'submit', id: 'cpi-ask', class: 'btn primary', text: 'Ask' })),
      mk('div', { class: 'chips', style: { padding: '12px 18px 0' } },
        mk('button', { type: 'button', class: 'chip', id: 'cpi-flag', text: Q_FLAG, on: { click: () => askPreset(Q_FLAG) } }),
        mk('button', { type: 'button', class: 'chip', id: 'cpi-why', text: Q_CAUSE, on: { click: () => askPreset(Q_CAUSE) } })),
      mk('div', { class: 'ans', id: 'cpi-answer-box', hidden: true, style: { margin: '14px 18px 18px', 'box-shadow': 'none' } },
        mk('div', { class: 'ans-top' },
          mk('span', { class: 'cap', id: 'cpi-src' }),
          mk('span', { id: 'cpi-cel' })),
        mk('div', { class: 'ans-body' },
          mk('p', { id: 'cpi-answer', class: 'ans-text' })),
        mk('div', { class: 'ans-extra' },
          mk('span', { class: 'cap', id: 'cpi-llm' }))));

    const detail = mk('div', { id: 'cpi-detail', style: { flex: '999 1 420px', 'min-width': '0', display: 'flex', 'flex-direction': 'column', gap: '18px' } },
      mk('div', { id: 'cpi-view', style: { display: 'flex', 'flex-direction': 'column', gap: '18px' } },
        mk('p', { class: 'cap', text: 'Select an incident to see its evidence.' })),
      askBox);

    pane.appendChild(mk('div', { style: { display: 'flex', 'flex-wrap': 'wrap', gap: '24px', 'align-items': 'flex-start' } }, rail, detail));
    return true;
  }

  async function loadSessions() {
    const box = $('cpi-replays');
    if (!box) return;
    try {
      const data = await VG.api.get('/api/incidents/sessions');
      VG.clear(box);
      const list = (data && data.sessions) || [];
      if (!list.length) box.appendChild(mk('p', { class: 'cap', style: { padding: '14px 20px', margin: '0' }, text: 'No replay sessions available.' }));
      list.forEach((s) => {
        box.appendChild(mk('button', {
          type: 'button', class: 'inc-item', attrs: { 'data-session': s.session_id },
          on: { click: (e) => replay(s, e.currentTarget) }
        },
          mk('b', { text: s.title || s.session_id }),
          mk('span', { style: { 'font-size': '13.5px', color: 'var(--ink-2)', 'line-height': '1.45' }, text: s.description || '' })));
      });
    } catch (err) {
      fail(err, box);
    }
  }

  function markSelected() {
    Object.keys(cpi.buttons).forEach((id) => {
      const b = cpi.buttons[id];
      if (id === cpi.selected) b.setAttribute('aria-current', 'true');
      else b.removeAttribute('aria-current');
    });
  }

  function renderList() {
    const list = $('cpi-list');
    if (!list) return;
    VG.clear(list);
    cpi.buttons = {};
    const n = cpi.incidents.length;
    const count = $('cpi-count');
    if (count) count.textContent = String(n);
    if (!n) {
      list.appendChild(mk('p', { class: 'cap', style: { padding: '14px 20px', margin: '0' }, text: 'No incidents yet. Replay a session to see one.' }));
      return;
    }
    cpi.incidents.forEach((inc) => {
      const id = inc.op_incident_id;
      const b = mk('button', { type: 'button', class: 'inc-item', on: { click: () => selectIncident(id) } },
        mk('div', { style: { display: 'flex', gap: '10px', 'align-items': 'flex-start' } },
          mk('span', { class: 'sq', style: { background: sevColor(inc.severity) } }),
          mk('div', { style: { display: 'flex', 'flex-direction': 'column', gap: '4px', 'min-width': '0' } },
            mk('b', { text: human(inc.incident_class) }),
            mk('span', { class: 'cap', text: (inc.severity || '–') + ' · ' + (inc.state || '–') }))));
      cpi.buttons[id] = b;
      list.appendChild(b);
    });
    markSelected();
  }

  function resetDetail() {
    const view = $('cpi-view');
    if (view) { VG.clear(view); view.appendChild(mk('p', { class: 'cap', text: 'Select an incident to see its evidence.' })); }
    const box = $('cpi-ask-box');
    if (box) box.hidden = true;
  }

  function renderIncident(det) {
    const inc = det.incident || {};
    const latest = det.latest_cpi || {};
    const ranked = Array.isArray(latest.ranked_hypotheses) ? latest.ranked_hypotheses : [];
    const top = ranked[0] || {};
    const ax = inc.latest_axes || latest.axes || {};
    const timeline = Array.isArray(det.timeline) ? det.timeline : [];
    const evidence = Array.isArray(inc.evidence_summary) ? inc.evidence_summary.slice(0, 3) : [];
    const missing = Array.isArray(top.missing_evidence) ? top.missing_evidence : [];
    const axRows = [
      ['Target measurement trust', pct(ax.measurement_trust)],
      ['Cyber integrity', human(ax.cyber_integrity_status || 'UNKNOWN')],
      ['Cyber confidence', pct(ax.cyber_confidence)],
      ['Independent physical abnormality', pct(ax.independent_physical_abnormality)],
      ['Diagnostic support', pct(ax.diagnostic_support)],
      ['Contradictory links', String(inc.contradictory_evidence_count === undefined ? '–' : inc.contradictory_evidence_count)]
    ];

    const view = $('cpi-view');
    if (!view) return;
    VG.clear(view);

    view.appendChild(mk('section', { class: 'box shadow' },
      mk('div', { class: 'box-h' },
        mk('span', { class: 'cap' },
          mk('span', { id: 'cpi-sev', text: inc.severity || 'UNKNOWN' }), ' · ',
          mk('span', { id: 'cpi-state', text: (inc.state || '–') + ' · ' + (inc.observation_count || 0) + ' obs' }), ' · ',
          mk('span', { id: 'cpi-class', text: human(inc.incident_class) }))),
      mk('div', { class: 'ans-body' },
        mk('h2', { class: 'ans-head', id: 'cpi-title', text: PLAIN[inc.incident_class] || human(inc.incident_class) }),
        mk('div', { style: { 'overflow-x': 'auto' } },
          mk('table', { class: 'tbl', id: 'cpi-axes' },
            mk('tbody', null, axRows.map((r) => mk('tr', null,
              mk('td', { text: r[0] }),
              mk('td', { class: 'num', text: r[1] })))))),
        mk('div', { id: 'cpi-channels', style: { display: 'flex', 'flex-direction': 'column', gap: '12px' } },
          tagGroup('Compromised channels', inc.compromised_channels),
          tagGroup('Trustworthy channels', inc.trustworthy_channels)))));

    view.appendChild(mk('div', { id: 'cpi-cause', class: 'cause' },
      mk('span', { class: 'cap', text: 'Most likely cause' }),
      mk('div', { class: 'h', text: top.title || human(inc.top_hypothesis) }),
      evidence.map((t) => mk('p', { text: String(t) })),
      missing.length ? mk('p', { text: 'Still missing: ' + missing.map(String).join(', ') }) : null));

    const others = ranked.slice(1);
    if (others.length) {
      view.appendChild(mk('section', { class: 'box', id: 'cpi-others' },
        mk('div', { class: 'box-h' }, mk('span', { class: 'cap', text: 'Other hypotheses' })),
        mk('div', { class: 'list' }, others.map((h) => mk('div', null,
          mk('span', { class: 'sq', style: { background: 'var(--grey-mark)' } }),
          mk('div', { style: { display: 'flex', 'flex-direction': 'column', gap: '4px', 'min-width': '0' } },
            mk('b', { text: h.title || human(h.hypothesis_id) }),
            mk('span', { class: 'cap', text: pct(h.support) + ' support' })))))));
    }

    view.appendChild(mk('div', { id: 'cpi-next', class: 'dashed' },
      mk('span', { class: 'cap', text: 'Next best action' }),
      pMuted(inc.next_best_action || 'Continue monitoring.')));

    view.appendChild(mk('section', { class: 'box' },
      mk('div', { class: 'box-h' }, mk('span', { class: 'cap', text: 'Timeline' })),
      timeline.length
        ? mk('div', { class: 'seq', id: 'cpi-tl', style: { padding: '0 16px' } }, timeline.map((e) => mk('div', { class: 'seq-row' },
          mk('span', { class: 't', text: VG.fmt.time(e.event_ts) }),
          mk('span', { class: 'mk' + (e.to_state === 'CONFIRMED' ? '' : ' b') }),
          mk('div', { style: { 'min-width': '0' } },
            mk('b', { text: human(e.event_type) + ' → ' + human(e.to_state) }),
            mk('p', { style: { margin: '4px 0 0', 'font-size': '14px', color: 'var(--ink-2)' }, text: e.summary || '' })),
          mk('span', { class: 'src', text: e.cel_claim_id ? 'CEL ' + e.cel_claim_id : 'Log' }))))
        : mk('p', { class: 'cap', style: { padding: '14px 16px', margin: '0' }, text: 'No timeline entries yet.' })));
  }

  async function selectIncident(id) {
    cpi.selected = id;
    markSelected();
    const box = $('cpi-ask-box');
    const ans = $('cpi-answer-box');
    if (ans) ans.hidden = true;
    try {
      const det = await VG.api.get('/api/incidents/' + encodeURIComponent(id));
      if (!det || !det.incident) throw new Error('That incident is not in the store.');
      if (cpi.selected !== id) return;
      renderIncident(det);
      if (box) box.hidden = false;
    } catch (err) {
      if (cpi.selected !== id) return;
      fail(err, $('cpi-view'));
    }
  }

  async function refreshIncidents(selectId) {
    try {
      const ov = await VG.api.get('/api/incidents');
      const sm = (ov && ov.summary) || {};
      setStatus('Health: ' + (sm.vehicle_health_status || 'NOMINAL') +
        ' · Cyber: ' + (sm.cyber_status || 'NOMINAL') +
        ' · Active: ' + (sm.active_incidents || 0) +
        ' (critical: ' + (sm.critical_active || 0) + ')');
      cpi.incidents = (ov && ov.incidents) || [];
      renderList();
      const ids = cpi.incidents.map((i) => i.op_incident_id);
      const want = selectId || (ids.indexOf(cpi.selected) >= 0 ? cpi.selected : ids[0]);
      if (want) await selectIncident(want);
      else { cpi.selected = null; resetDetail(); }
    } catch (err) {
      setStatus('Incidents are unavailable right now.');
      fail(err, $('cpi-list'));
    }
  }

  async function replay(sess, btn) {
    if (cpi.replaying) return;
    cpi.replaying = true;
    const container = $('cpi-replays');
    const buttons = container ? Array.prototype.slice.call(container.querySelectorAll('button')) : [];
    const label = btn ? btn.querySelector('b') : null;
    const prev = label ? label.textContent : '';
    buttons.forEach((b) => { b.disabled = true; });
    if (label) label.textContent = 'Replaying…';
    setStatus('Replaying…');
    try {
      const res = await VG.api.post('/api/incidents/replay', { session_id: sess.session_id });
      const firstId = (res && res.incidents && res.incidents[0] && res.incidents[0].op_incident_id) || null;
      await refreshIncidents(firstId);
    } catch (err) {
      VG.notice(errMsg(err) || 'The replay could not start.');
      setStatus('The replay could not start.');
    } finally {
      cpi.replaying = false;
      buttons.forEach((b) => { b.disabled = false; });
      if (label) label.textContent = prev;
    }
  }

  function askPreset(q) {
    const inp = $('cpi-q');
    if (inp) inp.value = q;
    ask(q);
  }

  async function ask(q) {
    if (!cpi.selected || !q) return;
    const box = $('cpi-answer-box'), txt = $('cpi-answer');
    if (box) box.hidden = false;
    if (txt) txt.textContent = 'Checking the evidence…';
    ['cpi-src', 'cpi-cel', 'cpi-llm'].forEach((i) => { const e = $(i); if (e) VG.clear(e); });
    try {
      const res = await VG.api.post('/api/incidents/ask', { op_incident_id: cpi.selected, question: q });
      if (txt) txt.textContent = (res && res.answer) || 'No answer was returned.';
      const src = $('cpi-src');
      if (src) src.textContent = 'Source: ' + String((res && res.answer_source) || 'unknown').replace(/_/g, ' ');
      const ok = !!(res && res.cel_verification && res.cel_verification.passed);
      const cel = $('cpi-cel');
      if (cel) cel.appendChild(mk('span', { class: 'tag ' + (ok ? 'ok' : 'warn'), text: ok ? '✓ CEL verified' : '! CEL check failed' }));
      const llm = $('cpi-llm');
      if (llm) llm.textContent = (res && res.llm_used ? 'Language model used' : 'No language model used') +
        (res && res.llm_fallback_reason ? ' · fallback: ' + res.llm_fallback_reason : '');
    } catch (err) {
      if (txt) txt.textContent = 'The incident assistant could not answer that. Try rephrasing.';
      VG.notice(errMsg(err));
    }
  }

  function ensureIncidents() {
    if (!cpi.built) {
      cpi.built = buildIncidents();
      if (cpi.built) loadSessions();
    }
    if (cpi.built) refreshIncidents(null);
  }

  /* ---------- cause lab (EAVR) ---------- */
  const eavr = { built: false, scenes: {}, buttons: {}, revealed: {}, current: null };

  function markScene(id) {
    Object.keys(eavr.buttons).forEach((k) => {
      const b = eavr.buttons[k];
      if (k === id) b.setAttribute('aria-current', 'true');
      else b.removeAttribute('aria-current');
    });
  }

  function buildEavr() {
    const pane = $('pane-eavr');
    if (!pane) return false;
    const list = mk('div', { id: 'eavr-scenes', style: { display: 'flex', 'flex-direction': 'column' } });
    const result = mk('div', { id: 'eavr-result', style: { flex: '999 1 420px', 'min-width': '0', display: 'flex', 'flex-direction': 'column', gap: '18px' } },
      mk('p', { class: 'cap', text: 'Pick a scene to run a hidden-fault diagnosis.' }));
    const rail = mk('aside', { class: 'lrail', attrs: { 'aria-label': 'Scenes' } },
      mk('div', { class: 'box-h', style: { border: '0', padding: '20px 20px 12px' } }, mk('h2', { class: 'h-badge', text: 'Scenes' })),
      list);
    pane.appendChild(mk('div', { style: { display: 'flex', 'flex-wrap': 'wrap', gap: '24px', 'align-items': 'flex-start' } }, rail, result));
    return true;
  }

  async function loadScenes() {
    const list = $('eavr-scenes');
    if (!list) return;
    try {
      const data = await VG.api.get('/api/eavr/scenes');
      VG.clear(list);
      const scenes = (data && data.scenes) || [];
      if (!scenes.length) list.appendChild(mk('p', { class: 'cap', style: { padding: '14px 20px', margin: '0' }, text: 'No scenes available.' }));
      scenes.forEach((sc) => {
        eavr.scenes[sc.scene_id] = sc;
        const b = mk('button', {
          type: 'button', class: 'inc-item', attrs: { 'data-scene': sc.scene_id },
          on: { click: () => { eavr.revealed[sc.scene_id] = []; runScene(sc.scene_id); } }
        },
          mk('b', { text: sc.title || sc.scene_id }),
          mk('span', { class: 'src', style: { 'align-self': 'flex-start' }, text: sc.provenance_badge || 'EAVR' }));
        eavr.buttons[sc.scene_id] = b;
        list.appendChild(b);
      });
    } catch (err) {
      fail(err, list);
    }
  }

  function reveal(id, sig) {
    const cur = eavr.revealed[id] || [];
    if (cur.indexOf(sig) < 0) eavr.revealed[id] = cur.concat([sig]);
    runScene(id);
  }

  async function runScene(id) {
    eavr.current = id;
    markScene(id);
    const out = $('eavr-result');
    if (!out) return;
    VG.clear(out);
    out.appendChild(mk('p', { class: 'cap', text: 'Diagnosing…' }));
    try {
      const res = await VG.api.post('/api/eavr/diagnose', { scene_id: id, reveal_signals: eavr.revealed[id] || [] });
      if (eavr.current !== id) return;
      if (!res || res.error) throw new Error('That scene is not available.');
      renderEavr(id, res);
    } catch (err) {
      if (eavr.current !== id) return;
      VG.notice(errMsg(err));
      showInline(out, 'The hidden-fault diagnosis did not finish. Try again.');
    }
  }

  function renderEavr(id, res) {
    const out = $('eavr-result');
    if (!out) return;
    const sc = eavr.scenes[id] || res.scene || {};
    const da = res.dual_axis || {};
    const dg = res.diagnosis || {};
    const nbe = res.next_best_evidence || {};
    const observed = Array.isArray(res.observed_signals) ? res.observed_signals : [];
    const celOk = !!(res.cel_verification && res.cel_verification.passed);
    const hyps = Array.isArray(dg.ranked_hypotheses) ? dg.ranked_hypotheses.slice(0, 4) : [];
    const numeric = hyps.length > 0 && hyps.every((h) => typeof h.confidence === 'number');

    const dlRows = [
      ['Source', sc.provenance_detail || '–'],
      ['Operating state', da.operating_state || '–'],
      ['Measurement trust / abnormality', pct(da.measurement_trust) + ' / ' + pct(da.vehicle_abnormality)],
      ['Shannon entropy', VG.fmt.num(nbe.current_entropy_bits, 2) + ' bits']
    ];

    const hypEl = hyps.length
      ? (numeric
        ? VG.chart.bars(hyps.map((h) => ({ label: h.title || human(h.hypothesis_id), value: Math.round(Number(h.confidence) * 100), unit: '%' })),
          { title: 'Ranked hypotheses', digits: 0 })
        : mk('div', { class: 'list' }, hyps.map((h, i) => mk('div', null,
          mk('span', { class: 'cap', text: (i + 1) + '.' }),
          mk('span', { text: h.title || human(h.hypothesis_id) })))))
      : null;

    const revealable = (sc.revealable_signals || []).filter((s) => observed.indexOf(s) < 0);
    const rec = nbe.recommended_signal;
    const next = rec && revealable.indexOf(rec) >= 0 ? rec : revealable[0];
    const canReveal = !!sc.supports_reveal && revealable.length > 0;

    VG.clear(out);
    out.appendChild(mk('section', { class: 'box shadow' },
      mk('div', { class: 'box-h', style: { 'flex-wrap': 'wrap' } },
        mk('span', { class: 'src', id: 'eavr-prov', text: sc.provenance_badge || 'EAVR' }),
        mk('span', { class: 'state ' + (da.should_abstain ? 'fail' : 'pass'), id: 'eavr-quad', text: da.quad_state || 'UNKNOWN' }),
        mk('span', { class: 'tag ' + (celOk ? 'ok' : 'warn'), id: 'eavr-cel', text: celOk ? '✓ CEL verified' : '! CEL check failed' })),
      mk('div', { class: 'ans-body' },
        mk('h2', { class: 'ans-head', text: sc.question || sc.title || '' }),
        mk('p', { id: 'eavr-spoken', class: 'ans-text', text: res.spoken || '' })),
      mk('div', { class: 'ans-extra' },
        mk('div', { style: { 'overflow-x': 'auto' } },
          mk('table', { class: 'tbl', id: 'eavr-dl' },
            mk('tbody', null, dlRows.map((r) => mk('tr', null, mk('td', { text: r[0] }), mk('td', { class: 'num', text: r[1] })))))),
        hypEl ? mk('div', { id: 'eavr-hyps' }, hypEl) : mk('div', { id: 'eavr-hyps', hidden: true }),
        tagGroup('Observed signals', observed)),
      mk('div', { class: 'ans-extra', style: { 'padding-top': '0' } },
        mk('div', { id: 'eavr-next', class: 'dashed' },
          mk('span', { class: 'cap', text: 'Next best evidence' }),
          pMuted(nbe.rationale || (nbe.needed === false ? 'No further evidence needed.' : '–')),
          canReveal ? mk('div', { id: 'eavr-reveal', class: 'chips' }, revealable.map((sig) => mk('button', {
            type: 'button', class: sig === next ? 'btn primary' : 'chip',
            attrs: { 'data-signal': sig },
            text: (sig === next ? 'Reveal next-best: ' : 'Reveal ') + sig,
            on: { click: () => reveal(id, sig) }
          }))) : mk('div', { id: 'eavr-reveal', hidden: true }))),
      mk('p', { class: 'cap', id: 'eavr-timing', style: { padding: '0 22px 16px', margin: '0' },
        text: 'Diagnostic latency ' + VG.fmt.ms(res.wall_ms) + ' · CEL claim ' + ((res.cel && res.cel.claim_id) || 'n/a') })));
  }

  function ensureEavr() {
    if (!eavr.built) {
      eavr.built = buildEavr();
      if (eavr.built) loadScenes();
    }
  }

  /* ---------- live F4/F5/F6/F8/F9 Service Workbench card ---------- */
  async function loadWorkbench() {
    const pane = $('pane-cpi');
    if (!pane) return;
    let card = $('svc-workbench-card');
    if (!card) {
      card = VG.mk('section', { id: 'svc-workbench-card', class: 'card', style: { marginTop: '14px' } });
      pane.appendChild(card);
    }
    VG.clear(card);
    card.appendChild(VG.mk('div', { class: 'cap', text: 'Service Workbench · F4 Time Machine · F5 Guided Fault · F6 Watch List · F9 Matrix Profile' }));
    try {
      const wb = await VG.api.get('/api/service/workbench?vehicle=' + encodeURIComponent(VG.state.vehicle || 'synthetic') + '&role=engineer');
      const wl = (wb.f6_dtc_watch_list && (wb.f6_dtc_watch_list.items || wb.f6_dtc_watch_list.watch_list)) || [];
      const f5 = wb.f5_guided_fault_finding || {};
      const ff = f5.freeze_frame || {};
      const causes = Array.isArray(f5.likely_causes) ? f5.likely_causes.slice(0, 3) : [];
      const steps = Array.isArray(f5.next_checks) ? f5.next_checks.slice(0, 3) : [];
      card.appendChild(VG.mk('div', { style: { marginTop: '6px', fontSize: '13px' }, text:
        'Watch list: ' + (wl.length ? wl.map((x) => (x.dtc || x.code) + ' (' + (x.occurrences || x.count) + 'x)').join(', ') : 'No recurring DTCs') +
        ' · PELT changepoints: ' + ((wb.changepoint_indices || []).length) +
        ' · Camera triggers (0 px stored): ' + (wb.camera_trigger_metadata_events || 0) }));
      const ffSummary = Object.keys(ff)
        .filter((k) => k !== 'source' && k !== 'dtc_source' && k !== 'sample_ts')
        .map((k) => k + '=' + ff[k])
        .join(', ');
      if (ffSummary) {
        card.appendChild(VG.mk('div', { style: { marginTop: '4px', fontSize: '12px', opacity: '0.85' }, text:
          'Freeze-frame (' + (f5.dtc || 'n/a') + ', ' + (f5.source || 'store') + '): ' + ffSummary }));
      }
      if (causes.length) {
        card.appendChild(VG.mk('div', { style: { marginTop: '4px', fontSize: '12px' }, text:
          'Ranked causes: ' + causes.map((c) => '#' + c.rank + ' ' + c.cause + ' [' + c.evidence + ']').join(' | ') }));
      }
      if (f5.next_diagnostic_step || steps.length) {
        card.appendChild(VG.mk('div', { style: { marginTop: '4px', fontSize: '12px', opacity: '0.85' }, text:
          'Next step (' + (f5.dtc || 'n/a') + '): ' + (f5.next_diagnostic_step || steps.join(' → ')) }));
      }
      const btn = VG.mk('button', { class: 'btn', type: 'button', style: { marginTop: '8px' }, text: 'Export Redacted Triage JSON (F8)' });
      btn.addEventListener('click', () => {
        // Server-side redaction only: if the server did not attach redacted_export, do NOT
        // fabricate a "redacted" object client-side — label and refuse instead (issue #17 A4).
        if (!f5.redacted_export) {
          btn.disabled = true;
          btn.textContent = 'Server-side redaction unavailable';
          card.appendChild(VG.mk('div', { class: 'cap', style: { marginTop: '4px' }, text:
            'No server-side redacted export was attached to this freeze-frame; nothing was exported.' }));
          return;
        }
        const exportObj = f5.redacted_export;
        const blob = new Blob([JSON.stringify(exportObj, null, 2)], { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'vehiclegpt_redacted_triage_' + (exportObj.vehicle_pseudonym || 'vehicle') + '.json';
        a.click();
      });
      card.appendChild(btn);
    } catch (e) {
      card.appendChild(VG.mk('div', { class: 'cap', text: 'Service workbench unavailable' }));
    }
  }

  /* ---------- wiring ---------- */
  function init() {
    if (!$('pane-cpi') || !$('pane-eavr')) return;
    initTabs();
    const rb = $('btn-report');
    if (rb) rb.addEventListener('click', () => {
      window.open('/api/report?vehicle=' + encodeURIComponent(VG.state.vehicle || ''), '_blank', 'noopener');
    });
    VG.on('open-incidents', () => {
      VG.setPersona('engineer');
      selectTab('tab-cpi', false);
      loadWorkbench();
    });
    VG.on('persona', (p) => { if (p === 'engineer') loadWorkbench(); });
    VG.on('vehicle', () => { if (VG.state.persona === 'engineer') loadWorkbench(); });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
