// DOM overlay layer: big typography ("beats"), animated stats, 3D-anchored callouts, chapter nav, hover tips.
// Everything is scrubbed by scroll progress (not by time), so scrolling backwards plays it backwards.
import * as THREE from 'three';
import { clamp, range, smooth, easeOutCubic } from './kit.js';

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
/** "*word*" becomes a volt highlighter band behind the word */
const rich = (s) => esc(s).replace(/\*([^*]+)\*/g, '<mark>$1</mark>');
const fmt = (v, decimals = 0) => v.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };

export function createUI() {
  const overlay = document.getElementById('overlay');
  const navEl = document.getElementById('chapters');
  const nowEl = document.getElementById('chapter-now');
  const tipEl = document.getElementById('tip');
  const cue = document.getElementById('scroll-cue');
  const perScene = new Map(); // sceneIndex -> { beats, callouts }
  const v = new THREE.Vector3();

  function addScene(index, { beats = [], callouts = [], root }) {
    const bs = beats.map((b) => buildBeat(b));
    const cs = callouts.map((c) => buildCallout(c));
    [...bs, ...cs].forEach((x) => overlay.appendChild(x.node));
    perScene.set(index, { beats: bs, callouts: cs, root });
  }

  function buildBeat(spec) {
    const node = el('section', `beat align-${spec.align || 'left'} size-${spec.size || 'l'}${spec.dark ? ' dark' : ''}`);
    const parts = [];
    if (spec.kicker) { const k = el('div', 'kicker', esc(spec.kicker)); node.appendChild(k); parts.push(k); }
    if (spec.title) {
      const h = el('h2', 'title');
      String(spec.title).split('\n').forEach((line) => { const ln = el('span', 'ln', `<span>${rich(line)}</span>`); h.appendChild(ln); parts.push(ln); });
      node.appendChild(h);
    }
    if (spec.body) { const b = el('p', 'body', rich(spec.body)); node.appendChild(b); parts.push(b); }
    const stats = [];
    if (spec.stats && spec.stats.length) {
      const row = el('div', `stats n${spec.stats.length}`);
      spec.stats.forEach((s) => {
        const sn = el('div', `stat ${s.tone || ''}`, `<div class="val"><span class="pre">${esc(s.prefix || '')}</span><span class="num"></span><span class="unit">${esc(s.unit || '')}</span></div><div class="lbl">${rich(s.label || '')}</div>`);
        row.appendChild(sn); parts.push(sn); stats.push({ spec: s, num: sn.querySelector('.num') });
      });
      node.appendChild(row);
    }
    if (spec.note) { const n = el('div', 'note', esc(spec.note)); node.appendChild(n); parts.push(n); }
    return { spec, node, parts, stats, hidden: true };
  }

  function buildCallout(spec) {
    const node = el('div', `callout ${spec.tone || ''}`, `<i class="leader"></i><i class="dot"></i><div class="card"><b>${esc(spec.title || '')}</b>${spec.body ? `<span>${rich(spec.body)}</span>` : ''}</div>`);
    return { spec, node, leader: node.querySelector('.leader'), card: node.querySelector('.card'), pos: new THREE.Vector3(...spec.at), hidden: true };
  }

  function updateBeat(b, t) {
    const { from, to } = b.spec;
    if (t < from || t > to) { if (!b.hidden) { b.node.style.visibility = 'hidden'; b.hidden = true; } return; }
    if (b.hidden) { b.node.style.visibility = 'visible'; b.hidden = false; }
    const fin = Math.min(0.07, (to - from) * 0.35), fout = Math.min(0.06, (to - from) * 0.3);
    const e = range(t, from, from + fin), x = smooth(range(t, to - fout, to));
    const n = b.parts.length;
    b.parts.forEach((p, i) => {
      const ei = smooth(clamp(e * 1.7 - i * 0.16));
      p.style.opacity = String(ei * (1 - x));
      p.style.transform = `translate3d(0, ${(1 - ei) * 34 - x * 26}px, 0)`;
    });
    // count-up stats
    const c = easeOutCubic(range(t, from + fin * 0.6, from + (to - from) * 0.5));
    b.stats.forEach(({ spec, num }) => {
      if (typeof spec.value === 'number') {
        const a = spec.from !== undefined ? spec.from : 0;
        num.textContent = fmt(a + (spec.value - a) * c, spec.decimals || 0);
      } else num.textContent = spec.value;
    });
    void n;
  }

  function updateCallout(c, t, root, camera, W, H) {
    const { from, to } = c.spec;
    const vis = t >= from && t <= to;
    if (!vis) { if (!c.hidden) { c.node.style.opacity = '0'; c.node.style.visibility = 'hidden'; c.hidden = true; } return; }
    v.copy(c.pos); root.localToWorld(v); v.project(camera);
    if (v.z > 1 || Math.abs(v.x) > 1.15 || Math.abs(v.y) > 1.15) { c.node.style.visibility = 'hidden'; c.hidden = true; return; }
    c.hidden = false; c.node.style.visibility = 'visible';
    const a = smooth(range(t, from, from + 0.05)) * (1 - smooth(range(t, to - 0.05, to)));
    const x = (v.x * 0.5 + 0.5) * W, y = (-v.y * 0.5 + 0.5) * H;
    const dx = c.spec.dx ?? 70, dy = c.spec.dy ?? -50;
    c.node.style.opacity = String(a);
    c.node.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    const len = Math.hypot(dx, dy), ang = Math.atan2(dy, dx);
    c.leader.style.width = `${len * a}px`;
    c.leader.style.transform = `rotate(${ang}rad)`;
    c.card.style.transform = `translate3d(${dx}px, ${dy}px, 0) translate(${dx < 0 ? '-100%' : '0'}, -50%)`;
  }

  function update(index, t, camera, W, H) {
    const s = perScene.get(index); if (!s) return;
    s.beats.forEach((b) => updateBeat(b, t));
    s.callouts.forEach((c) => updateCallout(c, t, s.root, camera, W, H));
  }
  function hideScene(index) {
    const s = perScene.get(index); if (!s) return;
    s.beats.forEach((b) => { if (!b.hidden) { b.node.style.visibility = 'hidden'; b.hidden = true; } });
    s.callouts.forEach((c) => { if (!c.hidden) { c.node.style.visibility = 'hidden'; c.hidden = true; } });
  }

  /* chapter navigation */
  let navItems = [];
  function buildNav(chapters, onPick) {
    navEl.innerHTML = '';
    navItems = chapters.map((c, i) => {
      const b = el('button', 'nav-item', `<i></i><span>${esc(c)}</span>`);
      b.setAttribute('aria-label', c); b.addEventListener('click', () => onPick(i));
      navEl.appendChild(b); return b;
    });
  }
  let activeChapter = -1;
  function setActiveChapter(i, label) {
    if (i === activeChapter) return;
    activeChapter = i;
    navItems.forEach((n, k) => n.classList.toggle('on', k === i));
    nowEl.classList.remove('in'); void nowEl.offsetWidth;
    nowEl.textContent = label || ''; nowEl.classList.add('in');
  }
  function setCue(visible) { cue.classList.toggle('gone', !visible); }

  /* hover tips */
  function showTip(info, x, y) {
    tipEl.innerHTML = `<b>${esc(info.title || '')}</b>${info.body ? `<span>${rich(info.body)}</span>` : ''}`;
    tipEl.classList.add('on');
    const w = tipEl.offsetWidth, h = tipEl.offsetHeight;
    const px = Math.min(window.innerWidth - w - 16, x + 18), py = Math.min(window.innerHeight - h - 16, y + 18);
    tipEl.style.transform = `translate3d(${px}px, ${py}px, 0)`;
  }
  function hideTip() { tipEl.classList.remove('on'); }

  return { addScene, update, hideScene, buildNav, setActiveChapter, setCue, showTip, hideTip };
}
