/* VehicleGPT UI core: shared helpers, API client, state and persona routing.
 * Contract for the other modules (all attach to window.VG):
 *   VG.$(id)                     -> element or null
 *   VG.mk(tag, props, ...kids)   -> element. props: {class, text, attrs:{}, style:{}, on:{event:fn}, hidden}
 *                                   kids: nodes or strings (strings become text nodes; never HTML)
 *   VG.svg(tag, attrs, ...kids)  -> SVG element
 *   VG.clear(el)                 -> removes all children
 *   VG.api.get(path) / VG.api.post(path, body) -> Promise<json>; rejects with Error{status, body}
 *   VG.state                     -> {persona, mode, vehicle, sessionId, health, faultActive, live}
 *   VG.on(name, fn) / VG.emit(name, data)
 *       events: 'persona' 'mode' 'vehicle' 'health' 'live' 'fault' 'answer' 'ready'
 *   VG.notice(text)              -> transient status line
 *   VG.fmt.num(v, digits) / VG.fmt.ms(ms) / VG.fmt.day(iso) / VG.fmt.time(ts)
 *   VG.chart.line(points[{x,y}], opts) -> <svg>; VG.chart.bars(items[{label,value,unit}], opts) -> element
 *   VG.setPersona(p) / VG.setMode(m) / VG.mountAssistant()
 * No module may use innerHTML with data, inline event attributes, or external URLs.
 */
(function () {
  'use strict';
  const VG = (window.VG = window.VG || {});
  const SVGNS = 'http://www.w3.org/2000/svg';

  VG.$ = (id) => document.getElementById(id);

  function apply(el, props) {
    if (!props) return el;
    for (const [k, v] of Object.entries(props)) {
      if (v === undefined || v === null) continue;
      if (k === 'class') el.setAttribute('class', v);
      else if (k === 'text') el.textContent = String(v);
      else if (k === 'attrs') for (const [a, av] of Object.entries(v)) { if (av !== undefined && av !== null && av !== false) el.setAttribute(a, av === true ? '' : String(av)); }
      else if (k === 'style') for (const [s, sv] of Object.entries(v)) el.style.setProperty(s, String(sv));
      else if (k === 'on') for (const [e, fn] of Object.entries(v)) el.addEventListener(e, fn);
      else if (k === 'hidden') el.hidden = !!v;
      else el.setAttribute(k, String(v));
    }
    return el;
  }
  function append(el, kids) {
    for (const kid of kids.flat(Infinity)) {
      if (kid === undefined || kid === null || kid === false) continue;
      el.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  VG.mk = (tag, props, ...kids) => append(apply(document.createElement(tag), props), kids);
  VG.svg = (tag, attrs, ...kids) => {
    const el = document.createElementNS(SVGNS, tag);
    if (attrs) for (const [a, v] of Object.entries(attrs)) if (v !== undefined && v !== null) el.setAttribute(a, String(v));
    return append(el, kids);
  };
  VG.clear = (el) => { if (el) while (el.firstChild) el.removeChild(el.firstChild); return el; };

  /* ---------------- events ---------------- */
  const handlers = {};
  VG.on = (name, fn) => { (handlers[name] = handlers[name] || []).push(fn); };
  VG.emit = (name, data) => { (handlers[name] || []).forEach((fn) => { try { fn(data); } catch (e) { console.error('[VG]', name, e); } }); };

  /* ---------------- api ---------------- */
  async function req(method, path, body) {
    const opt = { method, headers: { 'Accept': 'application/json' } };
    if (body !== undefined) { opt.headers['Content-Type'] = 'application/json'; opt.body = JSON.stringify(body); }
    /* The server issues a per-process CSRF token via /api/health; state-changing POSTs carry it. */
    const tok = VG.state && VG.state.health && VG.state.health.csrf_token;
    if (method === 'POST' && tok) opt.headers['X-VehicleGPT-CSRF'] = tok;
    let r;
    try { r = await fetch(path, opt); } catch (e) {
      const err = new Error('I could not reach the VehicleGPT server on this car.'); err.status = 0; throw err;
    }
    let data = null;
    const ct = r.headers.get('Content-Type') || '';
    if (ct.includes('json')) { try { data = await r.json(); } catch (e) { data = null; } }
    if (!r.ok) {
      const msg = (data && (data.error || data.message)) || ('Request failed (' + r.status + ')');
      const err = new Error(String(msg)); err.status = r.status; err.body = data; throw err;
    }
    return data;
  }
  VG.api = { get: (p) => req('GET', p), post: (p, b) => req('POST', p, b || {}) };

  /* ---------------- state ---------------- */
  function sessionId() {
    try {
      let s = sessionStorage.getItem('vgpt-session');
      if (!s) { s = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2)); sessionStorage.setItem('vgpt-session', s); }
      return s;
    } catch (e) { return 'tab-' + Date.now(); }
  }
  VG.state = { persona: 'driver', mode: 'parked', vehicle: 'synthetic', sessionId: sessionId(), health: null, faultActive: false, live: null,
               voiceStyle: (function () { try { return localStorage.getItem('vgpt.voiceStyle') === 'jarvis' ? 'jarvis' : 'clinical'; } catch (e) { return 'clinical'; } })() };
  VG.newSession = () => {
    try { sessionStorage.removeItem('vgpt-session'); } catch (e) { /* ignore */ }
    VG.state.sessionId = sessionId();
  };

  /* ---------------- notice ---------------- */
  let noticeTimer = null;
  VG.notice = (text) => {
    const n = VG.$('notice'); if (!n) return;
    n.textContent = text || '';
    clearTimeout(noticeTimer);
    if (text) noticeTimer = setTimeout(() => { n.textContent = ''; }, 6000);
  };

  /* ---------------- formatting ---------------- */
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  VG.fmt = {
    num(v, d) { if (v === null || v === undefined || v === '' || isNaN(Number(v))) return '–'; return Number(v).toFixed(d === undefined ? 1 : d).replace('-', '−'); },
    ms(ms) { if (ms === null || ms === undefined || isNaN(ms)) return '–'; return ms < 1000 ? Math.round(ms) + ' ms' : (ms / 1000).toFixed(1) + ' s'; },
    day(iso) { if (!iso) return '–'; const m = String(iso).match(/^(\d{4})-(\d{2})-(\d{2})/); return m ? Number(m[3]) + ' ' + MONTHS[Number(m[2]) - 1] : String(iso); },
    time(ts) {
      if (ts === null || ts === undefined) return '–';
      const d = typeof ts === 'number' ? new Date(ts * 1000) : new Date(ts);
      if (isNaN(d.getTime())) return String(ts);
      return String(d.getHours()).padStart(2, '0') + ':' + String(d.getMinutes()).padStart(2, '0');
    },
    dateTime(ts) {
      const d = typeof ts === 'number' ? new Date(ts * 1000) : new Date(ts);
      if (isNaN(d.getTime())) return String(ts);
      return d.getDate() + ' ' + MONTHS[d.getMonth()] + ' ' + VG.fmt.time(ts);
    }
  };

  /* ---------------- charts (SVG, no libraries) ---------------- */
  VG.chart = {
    /* points: [{x:number|label, y:number}], opts: {unit, title, threshold, thresholdLabel, xLabels:[first,last], height} */
    line(points, opts) {
      opts = opts || {};
      const W = 600, H = opts.height || 150, top = 16, bot = H - 22, left = 6, right = W - 10;
      const ys = points.map((p) => Number(p.y)).filter((v) => !isNaN(v));
      if (!ys.length) return null;
      let lo = Math.min(...ys), hi = Math.max(...ys);
      if (opts.threshold !== undefined && opts.threshold !== null) { lo = Math.min(lo, opts.threshold); hi = Math.max(hi, opts.threshold); }
      if (hi === lo) { hi += 1; lo -= 1; }
      const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
      const n = points.length;
      const X = (i) => left + (n === 1 ? 0 : i * (right - left) / (n - 1));
      const Y = (v) => bot - (v - lo) / (hi - lo) * (bot - top);
      const pts = points.map((p, i) => [X(i), Y(Number(p.y))]);
      const line = pts.map((p) => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');
      const svg = VG.svg('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': opts.title || 'Chart' });
      svg.appendChild(VG.svg('line', { x1: 0, y1: bot, x2: W, y2: bot, stroke: '#1A1916', 'stroke-width': 1.2 }));
      svg.appendChild(VG.svg('line', { x1: 0, y1: top, x2: W, y2: top, stroke: '#D9D1C2', 'stroke-dasharray': '2 4' }));
      if (opts.threshold !== undefined && opts.threshold !== null) {
        const ty = Y(opts.threshold);
        svg.appendChild(VG.svg('line', { x1: 0, y1: ty, x2: W, y2: ty, stroke: '#D9541E', 'stroke-width': 1.5, 'stroke-dasharray': '5 4' }));
        svg.appendChild(VG.svg('text', { x: W - 12, y: ty - 6, fill: '#A8410F', 'font-size': 12, 'font-family': 'IBM Plex Mono, monospace', 'text-anchor': 'end' }, opts.thresholdLabel || ('limit ' + opts.threshold)));
      }
      svg.appendChild(VG.svg('polyline', { points: line + ' ' + pts[n - 1][0].toFixed(1) + ',' + bot + ' ' + pts[0][0].toFixed(1) + ',' + bot, fill: '#DCE6DF', stroke: 'none' }));
      svg.appendChild(VG.svg('polyline', { points: line, fill: 'none', stroke: '#0F3D33', 'stroke-width': 2.6, 'stroke-linejoin': 'round' }));
      const f = pts[0], l = pts[n - 1];
      svg.appendChild(VG.svg('rect', { x: f[0] - 1, y: f[1] - 4.5, width: 9, height: 9, fill: '#FBF8F2', stroke: '#0F3D33', 'stroke-width': 2 }));
      svg.appendChild(VG.svg('rect', { x: l[0] - 9, y: l[1] - 5.5, width: 11, height: 11, fill: '#B8913F', stroke: '#1A1916', 'stroke-width': 1.5 }));
      const unit = opts.unit ? ' ' + opts.unit : '';
      const lab = (p, anchor, x) => VG.svg('text', { x, y: p[1] < 40 ? p[1] + 26 : p[1] - 12, fill: '#1A1916', 'font-size': 13, 'font-family': 'IBM Plex Mono, monospace', 'text-anchor': anchor }, VG.fmt.num(points[anchor === 'start' ? 0 : n - 1].y, opts.digits === undefined ? 1 : opts.digits) + unit);
      svg.appendChild(lab(f, 'start', f[0] + 2));
      svg.appendChild(lab(l, 'end', l[0] - 12));
      if (opts.xLabels) {
        svg.appendChild(VG.svg('text', { x: left, y: H - 4, fill: '#4A463E', 'font-size': 11.5, 'font-family': 'IBM Plex Mono, monospace' }, opts.xLabels[0] || ''));
        svg.appendChild(VG.svg('text', { x: right, y: H - 4, fill: '#4A463E', 'font-size': 11.5, 'font-family': 'IBM Plex Mono, monospace', 'text-anchor': 'end' }, opts.xLabels[1] || ''));
      }
      return svg;
    },
    /* items: [{label, value, unit, rest:bool}] -> horizontal factor bars, scaled to max |value| */
    bars(items, opts) {
      opts = opts || {};
      const max = Math.max(...items.map((i) => Math.abs(Number(i.value) || 0)), 1e-9);
      return VG.mk('div', { class: 'factors' },
        opts.title ? VG.mk('span', { class: 'cap', text: opts.title }) : null,
        items.map((i) => VG.mk('div', { class: 'factor' + (i.rest ? ' rest' : '') },
          VG.mk('span', { text: i.label }),
          VG.mk('span', { class: 'v', text: (opts.signed && Number(i.value) > 0 ? '+' : '') + VG.fmt.num(i.value, opts.digits === undefined ? 1 : opts.digits) + (i.unit ? ' ' + i.unit : '') }),
          VG.mk('div', { class: 'bar' }, VG.mk('i', { style: { width: Math.round(Math.abs(Number(i.value) || 0) / max * 100) + '%' } })))));
    }
  };

  /* ---------------- persona + mode routing ---------------- */
  const PERSONAS = { driver: 'role-driver', engineer: 'role-engineer', fleet: 'role-fleet', validation: 'role-validation' };
  VG.mountAssistant = () => {
    const a = VG.$('assistant'); if (!a) return;
    const target = VG.state.persona === 'engineer' ? VG.$('slot-service') : VG.$('slot-driver');
    if (target && a.parentNode !== target) target.appendChild(a);
  };
  VG.setPersona = (p) => {
    if (!PERSONAS[p]) return;
    VG.state.persona = p;
    document.body.dataset.persona = p;
    for (const [k, id] of Object.entries(PERSONAS)) { const b = VG.$(id); if (b) b.setAttribute('aria-pressed', String(k === p)); }
    VG.mountAssistant();
    VG.emit('persona', p);
  };
  VG.setMode = (m) => {
    if (m !== 'parked' && m !== 'driving') return;
    VG.state.mode = m;
    document.body.dataset.mode = m;
    const pk = VG.$('mode-parked'), dr = VG.$('mode-driving');
    if (pk) pk.setAttribute('aria-pressed', String(m === 'parked'));
    if (dr) dr.setAttribute('aria-pressed', String(m === 'driving'));
    VG.emit('mode', m);
  };

  function wireShell() {
    for (const [p, id] of Object.entries(PERSONAS)) { const b = VG.$(id); if (b) b.addEventListener('click', () => VG.setPersona(p)); }
    const pk = VG.$('mode-parked'), dr = VG.$('mode-driving');
    if (pk) pk.addEventListener('click', () => VG.setMode('parked'));
    if (dr) dr.addEventListener('click', () => VG.setMode('driving'));
    const sel = VG.$('vehicle');
    if (sel) {
      VG.state.vehicle = sel.value;
      sel.addEventListener('change', () => { VG.state.vehicle = sel.value; VG.emit('vehicle', sel.value); });
    }
    const ff = VG.$('fleet-form'); if (ff) ff.addEventListener('submit', (e) => e.preventDefault());
  }

  async function loadHealth() {
    try {
      const h = await VG.api.get('/api/health');
      VG.state.health = h;
      const net = VG.$('st-net'), model = VG.$('st-model'), dataNet = VG.$('data-net');
      if (h && h.network_route === false) { if (net) net.textContent = 'No network route'; if (dataNet) dataNet.textContent = 'None (checked)'; }
      else if (h && h.network_route === true) { if (net) { net.textContent = 'Network route present'; } if (dataNet) dataNet.textContent = 'Present'; }
      else { if (net) net.textContent = 'Network: not checked'; if (dataNet) dataNet.textContent = 'Not checked'; }
      if (model) model.textContent = h && h.model ? 'Model on' : 'Rules only (no model)';
      VG.emit('health', h);
    } catch (e) {
      VG.notice(e.message);
    }
  }

  VG.boot = () => {
    wireShell();
    VG.setPersona('driver');
    VG.setMode('parked');
    loadHealth().then(() => VG.emit('ready'));
  };
})();
