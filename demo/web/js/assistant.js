/* VehicleGPT assistant: suggestion chips, the ask flow (SSE with a plain-POST fallback),
 * answer cards with the evidence rail, and the driving-mode answer. Attaches to window.VG.
 * Pure helpers (no DOM) are exported on VG._assistant so they can be checked offline.
 * Text only ever goes in through textContent or VG.mk; no innerHTML, no inline handlers. */
(function () {
  'use strict';
  const VG = (window.VG = window.VG || {});

  /* ---------------- static lists ---------------- */
  const DRIVER_Q = [
    'Why has my driving range reduced over the last two weeks?',
    'When did energy efficiency show the largest drop?',
    'Show all ADAS disengagement events from yesterday.',
    'What happened before the battery overheating warning?',
    'Compare energy consumption between city and highway driving.'
  ];
  const ENGINEER_Q = [
    'Which fault codes are active and what do they mean?',
    'Were there any SOME/IP service outages today?',
    'Any system log errors before the overheat warning?'
  ].concat(DRIVER_Q);
  const DRIVER_SUB = 'Ask about your car in plain words, or in Hinglish.';
  const ENGINEER_SUB = 'Ask about fault codes, system logs and service outages.';

  /* ---------------- pure helpers ---------------- */
  const fmtMs = (ms) => (VG.fmt && VG.fmt.ms ? VG.fmt.ms(ms) : Math.round(ms) + ' ms');
  const fmtNum = (v, d) => (VG.fmt && VG.fmt.num ? VG.fmt.num(v, d) : String(v));
  const dayStr = (iso) => (VG.fmt && VG.fmt.day ? VG.fmt.day(iso) : String(iso || '').slice(0, 10));
  const humanize = (s) => String(s === null || s === undefined ? '' : s).replace(/_/g, ' ').trim();

  /* Split text into sentences. Only [.!?] followed by whitespace or the end ends a sentence,
   * so "0.0%" stays intact. */
  function splitSentences(text) {
    const s = String(text || '').replace(/\s+/g, ' ').trim();
    if (!s) return [];
    const out = [];
    let start = 0;
    const re = /[.!?]+(?=\s|$)/g;
    let m;
    while ((m = re.exec(s))) {
      const end = m.index + m[0].length;
      out.push(s.slice(start, end).trim());
      start = end;
    }
    const rest = s.slice(start).trim();
    if (rest) out.push(rest);
    return out.filter(Boolean);
  }

  /* Server bug: spoken can start with an empty subject (" is not recorded for ..."). */
  function fixSpoken(spoken, a) {
    const s = String(spoken || '').replace(/^\s+/, '');
    if (!/^is\b/.test(s)) return s.trim();
    const x = a || {};
    const env = x.envelope || {};
    const trace = x.trace || {};
    const args = x.args || {};
    const label = env.signal_label || env.event_label || trace.resolved_signal || args.signal || args.event || '';
    const name = label ? humanize(label) : 'That';
    return (name.charAt(0).toUpperCase() + name.slice(1) + ' ' + s).trim();
  }

  /* status + verifier -> tag. Green only when the status is ok and the verifier passed.
     Statuses come from demo/tools.py (ok, partial_coverage, unsupported, signal_unavailable,
     outside_retention, no_data_in_window), demo/pipeline.py (safety_escalation) and
     demo/preferences.py (saved, recall, empty, forgotten, rejected). Only the genuinely
     not-stored statuses fall through to "Not in the stored data". */
  function statusTag(status, cel) {
    const st = String(status || 'ok');
    if (st === 'ok') {
      if (cel && cel.passed === true) return { cls: 'ok', text: '✓ Checked against stored data' };
      if (cel && cel.passed === false) return { cls: 'warn', text: 'Verifier flagged this answer' };
      return { cls: 'muted', text: 'Computed from stored data' };
    }
    if (st === 'partial_coverage') return { cls: 'warn', text: 'Partial window coverage — computed from the logged part' };
    if (st === 'safety_escalation') return { cls: 'warn', text: 'Safety escalation — advisory answer from the safety policy' };
    if (st === 'saved') return { cls: 'ok', text: 'Saved on this device only' };
    if (st === 'recall') return { cls: 'ok', text: 'Recalled from preferences stored on this device' };
    if (st === 'empty') return { cls: 'muted', text: 'No saved preferences yet' };
    if (st === 'forgotten') return { cls: 'muted', text: 'Preferences forgotten on this device' };
    if (st === 'rejected') return { cls: 'warn', text: 'Not saved — rejected by the preference rules' };
    if (st === 'signal_unavailable' || st === 'signal_unreliable') return { cls: 'warn', text: 'Sensor not trusted right now' };
    return { cls: 'warn', text: 'Not in the stored data' };
  }

  function routeLabel(a) {
    const kind = (a && a.path && a.path.kind) || (a && a.trace && a.trace.route) || '';
    if (kind === 'model') return 'Model path';
    if (kind === 'rules') return 'Rules path';
    return '';
  }

  /* Measured first-word time only shows on the model path; total comes from the server timings
   * when present, otherwise from the client clock. Nothing is computed beyond that. */
  function metaText(a, firstMs, totalMs) {
    const parts = [];
    const route = routeLabel(a);
    if (route) parts.push(route);
    if (route === 'Model path' && typeof firstMs === 'number') parts.push('first word ' + fmtMs(firstMs));
    if (typeof totalMs === 'number') parts.push('total ' + fmtMs(totalMs));
    return parts.join(' · ');
  }

  function periodOf(a) {
    const trace = (a && a.trace) || {};
    const args = (a && a.args) || {};
    if (trace.period && trace.period.start) return trace.period;
    if (args.start_day) return { start: args.start_day, end: args.end_day || args.start_day };
    return null;
  }

  /* The window to show under a non-ok answer. envelope.covered is engineer-only; trace.period is
   * the window that was asked, so it is labelled as such rather than as coverage. */
  function coveredWindow(a) {
    const x = a || {};
    const cov = (x.envelope || {}).covered;
    if (typeof cov === 'string' && cov) return { label: 'Covered', text: cov };
    if (cov && typeof cov === 'object' && cov.start) {
      return { label: 'Covered', text: dayStr(cov.start) + ' → ' + dayStr(cov.end || cov.start) };
    }
    const p = periodOf(x);
    if (p) return { label: 'Window asked', text: dayStr(p.start) + (p.end && p.end !== p.start ? ' → ' + dayStr(p.end) : '') };
    return null;
  }

  /* Card rows for display. Driver view drops the internal rows (SQL, query, answer path). */
  function cardRows(card, persona) {
    const rows = (Array.isArray(card) ? card : []).filter((r) => r && r.k !== 'Sources');
    return persona === 'engineer' ? rows : rows.filter((r) => !/sql|template|^query$|answer path/i.test(String(r.k)));
  }

  function sourcesOf(card) {
    const s = (Array.isArray(card) ? card : []).find((r) => r && r.k === 'Sources');
    return s && Array.isArray(s.items) ? s.items : [];
  }

  const PROTO_LABEL = { can_fd: 'CAN-FD', uds: 'UDS', someip: 'SOME/IP', 'some/ip': 'SOME/IP', vhal: 'VHAL', qnx: 'QNX', adas: 'ADAS', camera: 'Camera' };
  function protoLabel(p) {
    const k = String(p || '');
    return PROTO_LABEL[k.toLowerCase()] || k.toUpperCase();
  }

  /* The four evidence cells: Understood, Ran, Used, Verified. A missing field shows an em dash. */
  function railCells(a) {
    const x = a || {};
    const trace = x.trace || {};
    const env = x.envelope || {};
    const args = x.args || {};
    const rows = Array.isArray(x.card) ? x.card : [];
    const cell = (k) => {
      const r = rows.find((row) => row && row.k === k);
      return r ? r.v : null;
    };

    const label = env.event_label || env.signal_label || trace.resolved_event || trace.resolved_signal || args.signal || args.event || '';
    const p = periodOf(x);
    const understood = [];
    if (label) understood.push(humanize(label));
    if (p) understood.push(dayStr(p.start) + (p.end && p.end !== p.start ? ' → ' + dayStr(p.end) : ''));

    const tool = trace.tool || env.tool || '';
    const argText = Object.keys(args).map((k) => k + '=' + args[k]).join(', ');
    const ran = tool ? (argText ? tool + ' · ' + argText : tool) : '';

    const used = [];
    if (Array.isArray(x.protocols) && x.protocols.length) used.push(x.protocols.map(protoLabel).join(', '));
    const samples = cell('Samples');
    if (samples !== null && Number(samples) > 0) used.push(samples + ' samples');
    const cov = cell('Coverage');
    if (cov !== null && parseFloat(cov) > 0) used.push('coverage ' + cov);

    let verified;
    const cv = x.cel_verification;
    if (!cv) {
      verified = { title: 'Verified', n: '–', cls: '', text: 'verifier not run on this path' };
    } else if (cv.passed === true) {
      const n = Object.keys(cv.checks || {}).length;
      verified = { title: 'Verified', n: '✓', cls: 'ok', text: n ? n + ' checks passed' : 'Checks passed' };
    } else {
      const v = Array.isArray(cv.violations) ? cv.violations.length : 0;
      verified = { title: 'Verified', n: '✓', cls: 'warn', text: v ? v + ' violation' + (v === 1 ? '' : 's') : 'Checks failed' };
    }

    const evDrawer = x.evidence_drawer || {};
    const drawerTool = evDrawer.tool || tool || '—';
    const drawerSql = evDrawer.template_sql || ran || '—';
    const drawerRows = (evDrawer.row_count !== undefined && evDrawer.row_count !== null)
      ? String(evDrawer.row_count) + ' rows'
      : (samples !== null ? String(samples) + ' rows' : '—');
    const drawerWin = evDrawer.window || (p ? dayStr(p.start) + (p.end && p.end !== p.start ? ' → ' + dayStr(p.end) : '') : '—');

    return [
      { title: 'Tool', n: '1', cls: '', text: drawerTool },
      { title: 'Template / SQL', n: '2', cls: '', text: drawerSql },
      { title: 'Row count', n: '3', cls: '', text: drawerRows },
      { title: 'Window', n: '4', cls: '', text: drawerWin },
      verified
    ];
  }

  function toolFromCall(call) {
    let c = call;
    if (typeof c === 'string') {
      try { c = JSON.parse(c); } catch (e) {
        const m = /([a-z_]+)\s*\(/.exec(c);
        return m ? m[1] : '';
      }
    }
    if (c && typeof c === 'object') return String(c.tool || c.name || c.function || '');
    return '';
  }

  function toolFromRows(rows) {
    const q = (Array.isArray(rows) ? rows : []).find((r) => r && r.k === 'Query');
    const m = q ? /^([a-z_]+)\(/.exec(String(q.v || '')) : null;
    return m ? m[1] : '';
  }

  /* SSE block -> {kind, payload}. Ported from the old pump/onBlock. */
  function parseBlock(block) {
    let kind = 'message';
    let data = '';
    String(block || '').split('\n').forEach((line) => {
      if (line.indexOf('event:') === 0) kind = line.slice(6).trim();
      else if (line.indexOf('data:') === 0) {
        const d = line.slice(5);
        data += (data ? '\n' : '') + (d.charAt(0) === ' ' ? d.slice(1) : d);
      }
    });
    if (!data) return null;
    let payload;
    try { payload = JSON.parse(data); } catch (e) { return null; }
    return { kind, payload };
  }

  function suggestionsFor(persona) {
    return persona === 'engineer' ? ENGINEER_Q.slice() : DRIVER_Q.slice();
  }

  const H = {
    DRIVER_Q, ENGINEER_Q, splitSentences, fixSpoken, statusTag, routeLabel, metaText,
    coveredWindow, cardRows, sourcesOf, railCells, toolFromCall, toolFromRows, parseBlock, suggestionsFor
  };
  VG._assistant = H;
  if (typeof document === 'undefined') return;

  /* ---------------- DOM ---------------- */
  const $ = (id) => document.getElementById(id);
  const setText = (id, t) => { const el = $(id); if (el) el.textContent = t; };
  const reduceMotion = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const now = () => performance.now();
  const turns = [];
  let busy = false;
  let currentCtl = null;

  function thread() { return $('thread-inner'); }

  function setBusy(on) {
    busy = on;
    const b = $('btn-send');
    if (b) b.disabled = on;
    VG.emit('busy', on);
  }

  function reveal(el, block) {
    if (!el || !el.scrollIntoView) return;
    try { el.scrollIntoView({ behavior: reduceMotion() ? 'auto' : 'smooth', block: block || 'nearest' }); } catch (e) { /* ignore */ }
  }

  function newTurn(question, persona) {
    const q = VG.mk('div', { class: 'qbubble', text: question });
    const ans = VG.mk('article', { class: 'ans' });
    thread().appendChild(q);
    thread().appendChild(ans);
    const T = {
      question, persona, q, ans, driving: false, dead: false,
      text: '', textEl: null, thinking: null, t0: 0, tFirst: null, totalMs: null,
      call: null, rows: null, final: null, failed: false
    };
    turns.push(T);
    return T;
  }

  function buildLoading(T) {
    VG.clear(T.ans);
    T.thinking = VG.mk('div', { class: 'thinking', text: 'Working out what you asked…' });
    T.textEl = VG.mk('p', { class: 'ans-text' });
    T.ans.appendChild(VG.mk('div', { class: 'ans-top' }, VG.mk('span', { class: 'tag muted', text: 'Working' })));
    T.ans.appendChild(VG.mk('div', { class: 'ans-body' }, T.thinking, T.textEl));
  }

  function buildError(T, msg) {
    VG.clear(T.ans);
    const retry = VG.mk('button', { class: 'btn', type: 'button', text: 'Try again', on: { click: () => ask(T.question, T) } });
    T.ans.appendChild(VG.mk('div', { class: 'ans-top' }, VG.mk('span', { class: 'tag warn', text: 'Could not answer' })));
    T.ans.appendChild(VG.mk('div', { class: 'ans-body' }, VG.mk('p', { class: 'ans-text', text: msg })));
    T.ans.appendChild(VG.mk('div', { class: 'ans-act' }, retry));
  }

  function setThinking(T, text) {
    if (!T.thinking || T.final || T.text) return;
    T.thinking.textContent = text;
    T.thinking.hidden = false;
  }

  function markFirst(T) {
    if (T.tFirst === null) T.tFirst = now() - T.t0;
  }

  /* ---------- chart shapes (old drawChart, rebuilt on VG.chart) ---------- */
  function ptLabel(p, type) {
    if (p.t !== undefined && p.t !== null) return String(p.t) + ' s';
    return String(p.day || p.label || '');
  }

  function chartFigure(c) {
    if (!c || typeof c !== 'object') return null;
    const title = c.title || '';
    if (c.type === 'attribution_bars' && Array.isArray(c.items) && c.items.length) {
      const items = c.items.map((it) => ({
        label: String(it.label),
        value: Number(it.value) || 0,
        unit: it.unit || c.unit || '',
        rest: /^(unexplained|residual|rest)\b/i.test(String(it.label))
      }));
      if (typeof c.unexplained === 'number' && c.unexplained !== 0) {
        items.push({ label: 'Unexplained rest', value: c.unexplained, unit: c.unit || '', rest: true });
      }
      return VG.mk('figure', { class: 'fig' },
        VG.mk('figcaption', null, VG.mk('span', { class: 'cap', text: 'What explains it' }), VG.mk('span', { class: 'cap', text: title })),
        VG.chart.bars(items, { digits: 1 }));
    }
    if ((c.type === 'pre_event_trace' || c.type === 'daily_line' || c.type === 'cusum_line') && Array.isArray(c.points) && c.points.length >= 2) {
      const pts = c.points;
      const first = ptLabel(pts[0], c.type);
      const last = ptLabel(pts[pts.length - 1], c.type) + (c.type === 'pre_event_trace' ? ' (event)' : '');
      const thr = typeof c.threshold === 'number' ? c.threshold : null;
      const svg = VG.chart.line(pts.map((p, i) => ({ x: i, y: Number(p.y) })), {
        unit: c.unit || '',
        title,
        threshold: thr,
        thresholdLabel: thr !== null ? thr + ' ' + (c.unit || '') : undefined,
        xLabels: [first, last],
        height: 150
      });
      if (!svg) return null;
      return VG.mk('figure', { class: 'fig' },
        VG.mk('figcaption', null, VG.mk('span', { class: 'cap', text: title }), VG.mk('span', { class: 'cap', text: first + ' to ' + last })),
        svg);
    }
    if (c.type === 'trip_bars' && Array.isArray(c.items) && c.items.length) {
      const items = c.items.map((it) => ({
        label: String(it.label) + (typeof it.speed === 'number' ? ' (' + Math.round(it.speed) + ' km/h)' : ''),
        value: Number(it.count) || 0,
        unit: 'trips',
        rest: false
      }));
      return VG.mk('figure', { class: 'fig' },
        VG.mk('figcaption', null, VG.mk('span', { class: 'cap', text: title || 'Trips' })),
        VG.chart.bars(items, { digits: 0 }));
    }
    return null;
  }

  function reasonList(reasons) {
    return VG.mk('div', null,
      VG.mk('span', { class: 'cap', text: 'Why the sensor is not trusted' }),
      VG.mk('ul', { class: 'seq' }, reasons.map((r, i) => VG.mk('li', { class: 'seq-row' },
        VG.mk('span', { class: 't', text: String(i + 1) }),
        VG.mk('span', { class: 'mk s' }),
        VG.mk('span', { text: String(r) })))));
  }

  function factsTable(rows) {
    return VG.mk('table', { class: 'tbl' },
      VG.mk('thead', null, VG.mk('tr', null, VG.mk('th', { text: 'Fact' }), VG.mk('th', { text: 'Value' }))),
      VG.mk('tbody', null, rows.map((r) => VG.mk('tr', null,
        VG.mk('td', { text: String(r.k) }),
        VG.mk('td', { text: r.v === null || r.v === undefined ? '' : String(r.v) })))));
  }

  function sourceList(sources) {
    return sources.map((s) => VG.mk('p', null,
      VG.mk('span', { class: 'src', text: s && s.kind === 'recorded' ? 'Recorded' : 'Synthetic' }),
      ' ',
      String((s && s.text) || '')));
  }

  function fmtVal(v) {
    if (v === null || v === undefined) return '';
    if (typeof v === 'object') return JSON.stringify(v);
    return String(v);
  }

  /* Engineer only: the driver view never builds this panel. */
  function howPanel(a) {
    const env = a.envelope || {};
    const cel = a.cel || {};
    const cv = a.cel_verification || {};
    const q = a.qsig || {};
    const claim = cv.claim_id || cel.claim_id;
    const digest = cel.sha256_digest;
    const kids = [
      VG.mk('span', { class: 'cap', text: 'Decision' }),
      VG.mk('p', null, 'Decision: ' + (q.decision || '–') + ' · overall reliability ' +
        (q.overall_reliability !== undefined && q.overall_reliability !== null ? fmtNum(q.overall_reliability, 2) : '–')),
      VG.mk('p', null, 'Claim ' + (claim || '–') + (digest ? ' · sha256 ' + String(digest).slice(0, 12) : ''))
    ];
    if (env.sql_template) {
      kids.push(VG.mk('span', { class: 'cap', text: 'SQL template' }));
      kids.push(VG.mk('pre', { class: 'code', text: String(env.sql_template) }));
    }
    if (a.path && typeof a.path === 'object') {
      kids.push(VG.mk('span', { class: 'cap', text: 'Answer path' }));
      kids.push(VG.mk('table', { class: 'tbl' }, Object.keys(a.path).map((k) => VG.mk('tr', null,
        VG.mk('th', { text: k }),
        VG.mk('td', { text: fmtVal(a.path[k]) })))));
    }
    return VG.mk('div', { class: 'how', hidden: true }, kids);
  }

  function toggleBtn(openText, closeText, panel) {
    const b = VG.mk('button', { class: 'btn quiet', type: 'button', text: openText, attrs: { 'aria-expanded': 'false' } });
    b.addEventListener('click', () => {
      panel.hidden = !panel.hidden;
      b.textContent = panel.hidden ? openText : closeText;
      b.setAttribute('aria-expanded', String(!panel.hidden));
    });
    return b;
  }

  function readAloud(text) {
    if (VG.voice && typeof VG.voice.speak === 'function') VG.voice.speak(text);
    else VG.notice('Read aloud is not available on this page.');
  }

  /* Full answer card, built from the final payload. */
  function renderAnswer(T, a, info) {
    VG.clear(T.ans);
    const persona = T.persona;
    const rows = cardRows(T.rows || a.card, persona);
    const sources = sourcesOf(T.rows || a.card);
    const parts = splitSentences(info.spoken);

    const top = VG.mk('div', { class: 'ans-top' },
      VG.mk('span', { class: 'tag ' + info.tag.cls, text: info.tag.text }),
      VG.state.faultActive ? VG.mk('span', { class: 'tag inj', text: 'Test fault active' }) : null,
      VG.mk('span', { class: 'meta', text: metaText(a, T.tFirst, info.total) }));

    const covered = info.status !== 'ok' ? coveredWindow(a) : null;
    const body = VG.mk('div', { class: 'ans-body' },
      VG.mk('p', { class: 'ans-head', text: parts[0] || '' }),
      parts.length > 1 ? VG.mk('p', { class: 'ans-text', text: parts.slice(1).join(' ') }) : null,
      covered ? VG.mk('p', { class: 'cap', text: covered.label + ': ' + covered.text }) : null);

    if (a && a.clarify && Array.isArray(a.clarify.options) && a.clarify.options.length) {
      const chipWrap = VG.mk('div', { class: 'clarify-chips', attrs: { role: 'group', 'aria-label': 'Clarification options' } },
        a.clarify.options.map((opt) => VG.mk('button', {
          class: 'clarify-chip', type: 'button', text: opt.label || opt.question,
          on: { click: () => ask(opt.question || opt.label) }
        })));
      body.appendChild(chipWrap);
    }

    const extras = [];
    const fig = chartFigure(a.chart);
    if (fig) extras.push(fig);
    const reasons = a.qsig && Array.isArray(a.qsig.reasons) ? a.qsig.reasons : [];
    if (info.status === 'signal_unreliable' && reasons.length) extras.push(reasonList(reasons));
    const extra = VG.mk('div', { class: 'ans-extra' }, extras);

    const rail = VG.mk('div', { class: 'rail4' }, railCells(a).map((c) => VG.mk('div', null,
      VG.mk('div', { class: 'k' },
        VG.mk('span', { class: 'n' + (c.cls ? ' ' + c.cls : ''), text: c.n }),
        VG.mk('span', { class: 'cap', text: c.title })),
      VG.mk('div', { class: 'v', text: c.text }))));

    const facts = VG.mk('div', { class: 'facts', hidden: true },
      factsTable(rows), sourceList(sources));
    const how = persona === 'engineer' ? howPanel(a) : null;

    const actions = VG.mk('div', { class: 'ans-act' });
    if (rows.length || sources.length) actions.appendChild(toggleBtn('Show the data', 'Hide the data', facts));
    actions.appendChild(VG.mk('button', { class: 'btn quiet', type: 'button', text: 'Read aloud', on: { click: () => readAloud(info.spoken) } }));
    if (how) actions.appendChild(toggleBtn('How I got this', 'Hide how I got this', how));

    if (info.status !== 'ok') {
      const alt = suggestionsFor(persona).filter((q) => q !== T.question).slice(0, 2);
      if (alt.length) body.appendChild(VG.mk('div', { class: 'chips' }, alt.map((q) =>
        VG.mk('button', { class: 'chip', type: 'button', text: q, on: { click: () => ask(q) } }))));
    }

    [top, body, extra, rail, actions, facts, how].forEach((n) => { if (n) T.ans.appendChild(n); });
  }

  /* ---------- driving mode ---------- */
  function showDrivingQuestion(question) {
    setText('d-q', question);
    const d = $('d-ans');
    if (d) d.hidden = true;
  }

  function showDrivingAnswer(spoken, tag) {
    const parts = splitSentences(spoken);
    setText('d-ans-h', parts[0] || '');
    setText('d-ans-b', parts[1] || '');
    const t = $('d-ans-t');
    if (t) {
      t.textContent = tag.cls === 'ok' ? '✓ Checked against stored data · spoken aloud' : tag.text;
      t.classList.toggle('warn', tag.cls !== 'ok');
    }
    const d = $('d-ans');
    if (d) d.hidden = false;
  }

  function resetDriving() {
    setText('d-q', 'Ask a short question. I’ll answer out loud.');
    const d = $('d-ans');
    if (d) d.hidden = true;
  }

  /* ---------- turn lifecycle ---------- */
  function fail(T, msg) {
    if (T.dead || T.final || T.failed) return;
    T.failed = true;
    buildError(T, msg);
    if (T.driving) {
      setText('d-ans-h', msg);
      setText('d-ans-b', '');
      setText('d-ans-t', 'Could not answer');
      const t = $('d-ans-t');
      if (t) t.classList.add('warn');
      const d = $('d-ans');
      if (d) d.hidden = false;
    }
    reveal(T.ans, 'nearest');
  }

  function onFinal(T, a) {
    if (T.dead || T.failed || T.final) return;
    T.final = a;
    T.totalMs = now() - T.t0;
    const apiTotal = a.timings && typeof a.timings.total_ms === 'number' ? a.timings.total_ms : null;
    const total = apiTotal !== null ? apiTotal : T.totalMs;
    if (T.rows === null && Array.isArray(a.card)) T.rows = a.card;
    const spoken = fixSpoken(a.spoken || a.answer || T.text || '', a);
    const status = a.status || (a.trace && a.trace.status) || 'ok';
    const tag = statusTag(status, a.cel_verification);

    renderAnswer(T, a, { spoken, status, tag, total });

    const lat = $('lat');
    if (lat) lat.textContent = 'Last answer: ' + fmtMs(total);
    const empty = $('empty');
    if (empty) empty.hidden = true;

    if (T.driving) {
      showDrivingAnswer(spoken, tag);
      if (VG.voice && typeof VG.voice.speak === 'function') VG.voice.speak(spoken);
    }
    reveal(T.ans, 'nearest');
    VG.emit('answer', { question: T.question, final: a, spoken, status, firstMs: T.tFirst, totalMs: total, persona: T.persona });
  }

  function onBlock(T, block) {
    if (T.dead) return;
    const ev = parseBlock(block);
    if (!ev) return;
    const p = ev.payload || {};
    if (ev.kind === 'card') {
      if (T.failed) return;
      markFirst(T);
      T.rows = Array.isArray(p.card) ? p.card : [];
      const tool = toolFromRows(T.rows);
      if (tool) setThinking(T, 'Ran ' + tool);
    } else if (ev.kind === 'token') {
      if (T.failed) return;
      markFirst(T);
      T.text += String(p.text || '');
      if (T.textEl) T.textEl.textContent = T.text;
      if (T.thinking) T.thinking.hidden = true;
    } else if (ev.kind === 'call') {
      T.call = p.call;
      const tool = toolFromCall(p.call);
      if (tool) setThinking(T, 'Ran ' + tool);
    } else if (ev.kind === 'final') {
      onFinal(T, p);
    } else if (ev.kind === 'error') {
      fail(T, 'Something went wrong while answering. Please try again.');
    }
  }

  async function pump(reader, T) {
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const chunk = await reader.read();
      if (T.dead) { try { reader.cancel(); } catch (e) { /* ignore */ } return; }
      if (chunk.value) buf += dec.decode(chunk.value, { stream: !chunk.done });
      else if (chunk.done) buf += dec.decode();
      buf = buf.replace(/\r\n/g, '\n');
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, i);
        buf = buf.slice(i + 2);
        onBlock(T, block);
      }
      if (chunk.done) {
        if (buf.trim()) onBlock(T, buf);
        return;
      }
    }
  }

  async function viaPlainAsk(T, body) {
    const res = await VG.api.post('/api/ask', body);
    if (!res || typeof res !== 'object') { fail(T, 'The answer could not be produced. Try again.'); return; }
    onFinal(T, res);
  }

  async function run(T, body, ctl) {
    let r;
    try {
      r = await fetch('/api/ask/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
        body: JSON.stringify(body),
        signal: ctl.signal
      });
    } catch (e) {
      if (e && e.name === 'AbortError') throw e;
      throw new Error('I could not reach the VehicleGPT server on this car.');
    }
    if (r.status === 404 || r.status === 405) return viaPlainAsk(T, body);
    if (!r.ok || !r.body) {
      const j = await r.json().catch(() => ({}));
      const msg = r.status === 400 && j && typeof j.error === 'string' ? j.error : 'The answer could not be produced. Try again.';
      fail(T, msg);
      return;
    }
    await pump(r.body.getReader(), T);
    if (!T.final && !T.failed && !T.dead) fail(T, 'The answer stopped early. Try again.');
  }

  function ask(question, reuse, voice) {
    const text = String(question || '').trim();
    if (!text) return;
    if (busy) { VG.notice('Still answering the last question.'); return; }
    const persona = VG.state.persona === 'engineer' ? 'engineer' : 'driver';
    const T = reuse || newTurn(text, persona);
    T.persona = persona;
    T.driving = VG.state.mode === 'driving' && persona === 'driver';
    T.final = null;
    T.failed = false;
    T.text = '';
    T.tFirst = null;
    T.rows = null;
    T.call = null;
    T.totalMs = null;
    buildLoading(T);

    const empty = $('empty');
    if (empty) empty.hidden = true;
    if (!reuse) reveal(T.q, 'start');
    if (T.driving) showDrivingQuestion(text);

    T.t0 = now();
    const ctl = new AbortController();
    currentCtl = ctl;
    setBusy(true);
    const body = { question: text, vehicle: VG.state.vehicle, role: persona, session_id: VG.state.sessionId };
    if (VG.state.voiceStyle === 'jarvis') body.persona = 'jarvis';
    if (voice && voice.input_mode === 'voice') {
      body.input_mode = 'voice';
      body.asr_confidence = voice.asr_confidence;
      body.asr_parseable = voice.asr_parseable;
    }
    run(T, body, ctl).catch((err) => {
      if (err && err.name === 'AbortError') return;
      fail(T, (err && err.message) || 'The answer could not be produced. Try again.');
    }).then(() => {
      if (currentCtl === ctl) { currentCtl = null; setBusy(false); }
    });
  }

  function newConversation() {
    if (currentCtl) { try { currentCtl.abort(); } catch (e) { /* ignore */ } currentCtl = null; }
    turns.forEach((T) => { T.dead = true; });
    turns.length = 0;
    setBusy(false);
    VG.clear(thread());
    const empty = $('empty');
    if (empty) empty.hidden = false;
    setText('lat', '');
    resetDriving();
    if (VG.voice && typeof VG.voice.stop === 'function') VG.voice.stop();
    VG.newSession();
    VG.notice('');
  }

  /* ---------- suggestions ---------- */
  function buildSuggestions() {
    const box = $('sugg');
    const persona = VG.state.persona === 'engineer' ? 'engineer' : 'driver';
    if (box) {
      VG.clear(box);
      suggestionsFor(persona).forEach((q) => box.appendChild(
        VG.mk('button', { class: 'chip', type: 'button', text: q, on: { click: () => ask(q) } })));
    }
    setText('greet-sub', persona === 'engineer' ? ENGINEER_SUB : DRIVER_SUB);
  }

  function setGreeting() {
    const h = new Date().getHours();
    setText('greet', h < 12 ? 'Good morning.' : h < 17 ? 'Good afternoon.' : 'Good evening.');
  }

  /* ---------- public API ---------- */
  /* voice: { input_mode: 'voice', asr_confidence, asr_parseable } from the push-to-talk transcript; omitted when typed */
  VG.ask = (text, voice) => {
    if (busy) { VG.notice('Still answering the last question.'); return; }
    ask(String(text || '').trim().slice(0, 500), null, voice);
  };

  function bind() {
    const form = $('composer');
    if (form) {
      form.addEventListener('submit', (e) => {
        e.preventDefault();
        const input = $('q');
        const v = input ? input.value.trim() : '';
        if (!v) return;
        if (busy) { VG.notice('Still answering the last question.'); return; }
        if (input) input.value = '';
        ask(v);
      });
    }
    const nb = $('btn-new');
    if (nb) nb.addEventListener('click', newConversation);
    /* Co-pilot spoken-line style: clinical (default) / jarvis. Render-layer only
       (demo/render.py): safety answers (DTCs, faults, ABSTAIN, CLARIFY) always stay clinical. */
    const vs = $('btn-voicestyle');
    if (vs) {
      const paint = () => {
        const jarvis = VG.state.voiceStyle === 'jarvis';
        vs.textContent = 'Co-pilot voice: ' + (jarvis ? 'Jarvis' : 'Clinical');
        vs.setAttribute('aria-pressed', jarvis ? 'true' : 'false');
      };
      vs.addEventListener('click', () => {
        VG.state.voiceStyle = VG.state.voiceStyle === 'jarvis' ? 'clinical' : 'jarvis';
        try { localStorage.setItem('vgpt.voiceStyle', VG.state.voiceStyle); } catch (e) { /* private mode */ }
        paint();
      });
      paint();
    }
    VG.on('persona', buildSuggestions);
    setGreeting();
    buildSuggestions();
  }

  bind();
})();
