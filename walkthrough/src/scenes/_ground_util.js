// Private helpers for src/scenes/s3_ground.js. Nobody else imports this file.
import * as THREE from 'three';
import { PAL, mat, rbox, label, range, easeOutCubic, easeOutBack } from '../core/kit.js';

const MONO = '"JetBrains Mono", ui-monospace, monospace';
const SANS = '"Inter Tight", system-ui, sans-serif';
let _c2d = null;
/** world width of `text` set at font size `size` (same font stack as kit.label) */
export function measure(text, size, isMono = false, weight = 600) {
  if (!_c2d) _c2d = document.createElement('canvas').getContext('2d');
  _c2d.font = `${weight} 112px ${isMono ? MONO : SANS}`;
  return (_c2d.measureText(text).width / 112) * size;
}

/** give every mesh below obj its own (cloned) materials, transparent so they can be faded. Labels already own theirs. */
export function own(obj) {
  if (Array.isArray(obj)) { obj.forEach(own); return obj; }
  obj.traverse((o) => {
    if (!o.material || o.userData._owned) return;
    if (!o.userData.redraw) o.material = Array.isArray(o.material) ? o.material.map((m) => m.clone()) : o.material.clone();
    (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { m.transparent = true; });
    o.userData._owned = true;
  });
  return obj;
}

/** fade an owned group/mesh. a = 0 hides it (and removes it from raycasts and the draw list) */
export function alpha(obj, a) {
  obj.visible = a > 0.004;
  if (!obj.visible) return;
  obj.traverse((n) => {
    const ms = n.material; if (!ms) return;
    (Array.isArray(ms) ? ms : [ms]).forEach((m) => {
      if (m.userData.a0 === undefined) m.userData.a0 = m.opacity;
      m.opacity = m.userData.a0 * a;
    });
  });
}

/** flat unlit rectangle: hairlines, inlays, highlighter bands */
export function flat(w, h, color = PAL.ink, opacity = 1) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, toneMapped: false }));
  m.renderOrder = 6;
  return m;
}

/** rounded flat band (unlit) */
export function band(w, h, color = PAL.volt, opacity = 1) {
  const r = Math.min(h / 2, 0.06);
  const s = new THREE.Shape();
  const x = -w / 2, y = -h / 2;
  s.moveTo(x + r, y); s.lineTo(x + w - r, y); s.quadraticCurveTo(x + w, y, x + w, y + r); s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h); s.lineTo(x + r, y + h); s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r); s.quadraticCurveTo(x, y, x + r, y);
  const m = new THREE.Mesh(new THREE.ShapeGeometry(s, 6), new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, toneMapped: false }));
  m.renderOrder = 6;
  return m;
}

/** a check mark from two rounded strokes. s = overall size */
export function checkGlyph(color = PAL.ink, s = 0.2, thick = 0.035) {
  const m = mat.basic(color);
  const g = new THREE.Group();
  const a = rbox(s * 0.42, thick, 0.02, thick / 2, m); a.rotation.z = -Math.PI / 4; a.position.set(-s * 0.2, -s * 0.06, 0);
  const b = rbox(s * 0.85, thick, 0.02, thick / 2, m); b.rotation.z = Math.PI / 4; b.position.set(s * 0.12, s * 0.06, 0);
  g.add(a, b);
  g.traverse((o) => { o.castShadow = false; });
  return g;
}

/** a small padlock: body, shackle, keyhole. Faces +z. */
export function lockGlyph(s = 1) {
  const g = new THREE.Group();
  const body = rbox(0.46 * s, 0.36 * s, 0.16 * s, 0.07 * s, mat.ink());
  body.position.y = 0;
  const shackle = new THREE.Mesh(new THREE.TorusGeometry(0.115 * s, 0.032 * s, 10, 28, Math.PI), mat.metal('#8A8D92', 0.3));
  shackle.position.y = 0.17 * s; shackle.castShadow = true;
  const legL = new THREE.Mesh(new THREE.CylinderGeometry(0.032 * s, 0.032 * s, 0.07 * s, 10), mat.metal('#8A8D92', 0.3)); legL.position.set(-0.115 * s, 0.155 * s, 0);
  const legR = legL.clone(); legR.position.x = 0.115 * s;
  const hole = new THREE.Mesh(new THREE.CircleGeometry(0.035 * s, 16), mat.basic('#F7F6F3')); hole.position.set(0, 0.02 * s, 0.082 * s);
  const slot = new THREE.Mesh(new THREE.PlaneGeometry(0.02 * s, 0.09 * s), mat.basic('#F7F6F3')); slot.position.set(0, -0.045 * s, 0.082 * s);
  g.add(body, shackle, legL, legR, hole, slot);
  return g;
}

/**
 * One line of text, split at the given figures so each figure is its own label (lights up on its own).
 * Segments are placed at measured offsets, so kerning matches one continuous line.
 * Returns { group, segs: [{ mesh, fig (index or -1), x, w }], width, relayout() }. group origin = left edge of the line box.
 */
export function textLine(text, figs, { size = 0.3, color = PAL.ink, weight = 600, mono = false } = {}) {
  const group = new THREE.Group();
  const marks = [];
  let from = 0;
  figs.forEach((f, i) => { const k = text.indexOf(f, from); if (k >= 0) { marks.push([k, k + f.length, i]); from = k + f.length; } });
  const parts = []; let pos = 0;
  marks.forEach(([a, b, i]) => { if (a > pos) parts.push({ s: text.slice(pos, a), a: pos, fig: -1 }); parts.push({ s: text.slice(a, b), a, fig: i }); pos = b; });
  if (pos < text.length) parts.push({ s: text.slice(pos), a: pos, fig: -1 });
  const pad = 0.12 * size;
  const segs = parts.map((p) => {
    const mesh = label(p.s, { size, color, weight, mono, align: 'left' });
    group.add(mesh);
    return { mesh, fig: p.fig, a: p.a, s: p.s, x: 0, w: 0 };
  });
  const out = { group, segs, pad, width: 0 };
  out.relayout = () => {
    segs.forEach((sg) => { const x = measure(text.slice(0, sg.a), size, mono, weight); sg.mesh.position.x = x; sg.x = x + pad; sg.w = measure(sg.s, size, mono, weight); });
    out.width = measure(text, size, mono, weight);
  };
  out.relayout();
  return out;
}

/** a thin tube from a to b that extends, then snaps taut with a small overshoot. set(p), p in 0..1 */
export class Tether {
  constructor(a, b, { radius = 0.014, color = PAL.ink, opacity = 0.9 } = {}) {
    this.a = a.clone(); this.b = b.clone(); this.radius = radius; this.p = -1;
    this.mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color, transparent: true, opacity, toneMapped: false }));
    this.mesh.renderOrder = 5; this.mesh.visible = false; this.mesh.frustumCulled = false;
    this.dir = new THREE.Vector3(1, 0, 0.35);
    this._e = new THREE.Vector3(); this._m = new THREE.Vector3();
  }
  setEnds(a, b) { this.a.copy(a); this.b.copy(b); this.p = -1; }
  set(p) {
    if (Math.abs(p - this.p) < 0.0012) return;
    this.p = p;
    const on = p > 0.002;
    this.mesh.visible = on;
    if (!on) return;
    const grow = easeOutCubic(range(p, 0, 0.55));
    const snap = easeOutBack(range(p, 0.42, 0.95), 2.4);
    const e = this._e.copy(this.a).lerp(this.b, grow);
    const len = this.a.distanceTo(e);
    const m = this._m.copy(this.a).add(e).multiplyScalar(0.5).addScaledVector(this.dir, 0.42 * len * (1 - snap));
    const c = new THREE.QuadraticBezierCurve3(this.a, m, e);
    const g = new THREE.TubeGeometry(c, 22, this.radius, 5, false);
    this.mesh.geometry.dispose();
    this.mesh.geometry = g;
  }
}

/** greedy word wrap on spaces, returns the text with \n breaks */
export function wrap(text, maxChars) {
  const words = text.split(' '); const lines = []; let cur = '';
  words.forEach((w) => { if ((cur + ' ' + w).trim().length > maxChars && cur) { lines.push(cur); cur = w; } else cur = (cur + ' ' + w).trim(); });
  if (cur) lines.push(cur);
  return lines.join('\n');
}
