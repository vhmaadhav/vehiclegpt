// Visual parts for chapter s2 (Four layers): gates, counters, demo cards, fast lane, tally sheet.
import * as THREE from 'three';
import { PAL, mat, rbox, label, tube, shade, setOpacity, billboards, range, smooth, easeOutCubic, easeOutBack } from '../core/kit.js';
import { GX, SHEET, LANE_Y } from './_layers_model.js';

export const HOOP = { w: 2.9, h: 3.9, b: 0.28, r: 0.62, depth: 0.28, cy: 2.5 };
const PAPER = PAL.paper;

/* ───────────── small helpers ───────────── */
function rrPath(path, w, h, r) {
  const x = -w / 2, y = -h / 2;
  path.moveTo(x + r, y);
  path.lineTo(x + w - r, y); path.absarc(x + w - r, y + r, r, -Math.PI / 2, 0, false);
  path.lineTo(x + w, y + h - r); path.absarc(x + w - r, y + h - r, r, 0, Math.PI / 2, false);
  path.lineTo(x + r, y + h); path.absarc(x + r, y + h - r, r, Math.PI / 2, Math.PI, false);
  path.lineTo(x, y + r); path.absarc(x + r, y + r, r, Math.PI, Math.PI * 1.5, false);
}
function rrPoints(w, h, r, n = 7) {
  const pts = [], hw = w / 2, hh = h / 2;
  [[hw - r, hh - r, 0], [-(hw - r), hh - r, Math.PI / 2], [-(hw - r), -(hh - r), Math.PI], [hw - r, -(hh - r), Math.PI * 1.5]].forEach(([cx, cy, a0]) => {
    for (let i = 0; i <= n; i++) { const a = a0 + (i / n) * (Math.PI / 2); pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]); }
  });
  return pts;
}
/** closed ink loop around a rounded rect lying in the YZ plane at x offset */
function inkLoop(w, h, r, x, radius, material) {
  const pts = rrPoints(w, h, r).map(([a, b]) => new THREE.Vector3(x, b, -a));
  const m = tube(pts, radius, material, { segments: pts.length * 2, radial: 5, closed: true });
  m.castShadow = false;
  return m;
}
/** an own (cloneable, fadeable) card surface */
const cardMat = (opacity = 0.94) => new THREE.MeshStandardMaterial({ color: PAL.card, roughness: 0.55, metalness: 0, transparent: true, opacity });
function cardSlab(w, h, r = 0.14, opacity = 0.94) { const m = rbox(w, h, 0.04, r, cardMat(opacity)); shade(m, false, false); m.renderOrder = 5; return m; }
function checkIcon(color = PAL.paper, s = 1, radius = 0.02) {
  const m = tube([[-0.07 * s, 0.0, 0.01], [-0.02 * s, -0.06 * s, 0.01], [0.085 * s, 0.075 * s, 0.01]], radius * s, own(color), { segments: 12, radial: 6 });
  m.castShadow = false; m.renderOrder = 7; return m;
}
/** card decals own their material: setOpacity() mutates materials, and mat.* is a shared cache */
const own = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
const decal = (geo, color, opacity = 1) => { const m = new THREE.Mesh(geo, own(color, opacity)); m.renderOrder = 6; return m; };
const L = (text, o) => label(text, { mono: true, ...o });
/** dynamic labels keep a constant character count (mono font), so their canvas never changes size */
export const padN = (v, n) => String(v).padStart(n, ' ');
const fade = (g, o) => { setOpacity(g, o); g.visible = o > 0.004; };

/* ───────────── the gate ───────────── */
export function buildGate(k, info) {
  const { w, h, b, r, depth, cy } = HOOP;
  const g = new THREE.Group(); g.position.set(GX[k], 0, 0);

  // frosted frame
  const shape = new THREE.Shape(); rrPath(shape, w, h, r);
  const hole = new THREE.Path(); rrPath(hole, w - 2 * b, h - 2 * b, Math.max(0.16, r - b));
  shape.holes.push(hole);
  const geo = new THREE.ExtrudeGeometry(shape, { depth: depth - 0.06, bevelEnabled: true, bevelThickness: 0.03, bevelSize: 0.03, bevelSegments: 3, curveSegments: 18 });
  geo.translate(0, 0, -(depth - 0.06) / 2); geo.rotateY(Math.PI / 2);
  const hoopMat = new THREE.MeshPhysicalMaterial({ color: '#FFFFFF', transparent: true, opacity: 0.62, roughness: 0.2, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.1, envMapIntensity: 1.25, depthWrite: false });
  const hoop = new THREE.Mesh(geo, hoopMat); hoop.position.y = cy; hoop.castShadow = true; hoop.receiveShadow = false; hoop.renderOrder = 3;
  g.add(hoop);

  // slim ink edge: the aperture on both faces, the outline on both faces
  const hx = depth / 2 + 0.002;
  const inkMat = new THREE.MeshBasicMaterial({ color: PAL.ink, transparent: true }), lineMat = new THREE.MeshBasicMaterial({ color: '#C9C7C2', transparent: true });
  [-1, 1].forEach((s) => {
    const a = inkLoop(w - 2 * b, h - 2 * b, Math.max(0.16, r - b), s * hx, 0.0055, inkMat); a.position.y = cy; g.add(a);
    const o = inkLoop(w, h, r, s * hx, 0.004, lineMat); o.position.y = cy; g.add(o);
  });

  // light-sheet inside the aperture: faint at rest, it lights as dots resolve at this gate
  const mShape = new THREE.Shape(); rrPath(mShape, w - 2 * b, h - 2 * b, Math.max(0.16, r - b));
  const mGeo = new THREE.ShapeGeometry(mShape, 16); mGeo.rotateY(Math.PI / 2);
  const memMat = new THREE.MeshBasicMaterial({ color: '#DCE3EC', transparent: true, opacity: 0.0, depthWrite: false, side: THREE.DoubleSide });
  const membrane = new THREE.Mesh(mGeo, memMat); membrane.position.y = cy; membrane.renderOrder = 2; g.add(membrane);

  // two slim legs and feet (the fast lane at L3 runs underneath)
  [-1, 1].forEach((s) => {
    const leg = rbox(0.17, cy - h / 2 + 0.04, 0.17, 0.05, mat.ink()); leg.position.set(0, (cy - h / 2 + 0.04) / 2, s * (w / 2 - b / 2)); g.add(leg);
    const foot = rbox(0.6, 0.04, 0.6, 0.02, mat.satin('#E9E7E2', 0.6, 0.0)); foot.position.set(0, 0.02, s * (w / 2 - b / 2)); g.add(foot);
    const screw = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.012, 14), mat.metal(PAL.alloy, 0.3)); screw.position.set(0, 0.046, s * (w / 2 - b / 2) + 0.2); shade(screw, false, false); g.add(screw);
  });
  // silkscreen ticks along the inner edge of both side posts, on both faces
  const tickMat = mat.basic(PAL.ink, 0.5);
  for (let j = 0; j < 9; j++) {
    const len = j % 4 === 0 ? 0.12 : 0.06;
    [-1, 1].forEach((s) => [-1, 1].forEach((f) => {
      const tk = new THREE.Mesh(new THREE.BoxGeometry(0.004, 0.011, len), tickMat);
      tk.position.set(f * (depth / 2 + 0.002), cy - h / 2 + 0.95 + j * 0.27, s * (w / 2 - b + 0.04 + len / 2)); tk.castShadow = false; g.add(tk);
    }));
  }

  // counters + tag, screen-aligned as one group
  const panel = new THREE.Group(); panel.position.set(0, 5.5, 0); billboards.add(panel); g.add(panel);
  const numE = L('  –', { size: 0.58, color: PAL.ink, align: 'right', weight: 600 }); numE.position.set(-0.06, 0.74, 0);
  const capE = L('exact', { size: 0.23, color: PAL.muted, align: 'left', weight: 500 }); capE.position.set(0.1, 0.74 - 0.13, 0);
  const numS = L('  –', { size: 0.58, color: PAL.ember, align: 'right', weight: 600 }); numS.position.set(-0.06, 0.03, 0);
  const capS = L('silent-wrong', { size: 0.23, color: PAL.muted, align: 'left', weight: 500 }); capS.position.set(0.1, 0.03 - 0.13, 0);
  const pill = L(info.id, { size: 0.22, color: PAPER, bg: PAL.ink, weight: 600, pad: 0.1, radius: 0.34 });
  const name = L(info.name, { size: 0.21, color: PAL.ink2, align: 'left', weight: 500 });
  const pw = pill.userData.size.w, nw = name.userData.size.w, tot = pw + 0.12 + nw;
  pill.position.set(-tot / 2 + pw / 2, -0.62, 0); name.position.set(-tot / 2 + pw + 0.12, -0.62, 0);
  panel.add(numE, capE, numS, capS, pill, name);

  return { group: g, hoop, hoopMat, inkMat, lineMat, membrane, memMat, panel, numE, numS, capE, capS, pill, name };
}

/* ───────────── demo cards (billboards) ───────────── */
function cardGroup(w, h) {
  const g = new THREE.Group(); billboards.add(g);
  g.add(cardSlab(w, h));
  return g;
}

/** L0: the call forms as a mono ticket */
export function buildTicket(call) {
  const w = 3.35, h = 1.85;
  const g = cardGroup(w, h);
  const x0 = -w / 2 + 0.24;
  const head = L('tool call', { size: 0.14, color: PAL.muted, align: 'left', weight: 500 }); head.position.set(x0, h / 2 - 0.22, 0.03); g.add(head);
  const rule = decal(new THREE.BoxGeometry(w - 0.48, 0.008, 0.004), PAL.line); rule.position.set(0, h / 2 - 0.4, 0.025); g.add(rule);
  const rows = [['tool', call.tool], ['signal', call.signal], ['start', call.start], ['end', call.end]];
  const keys = [], vals = [];
  rows.forEach(([k, v], j) => {
    const y = h / 2 - 0.66 - j * 0.28;
    const kl = L(k, { size: 0.165, color: PAL.muted, align: 'left', weight: 500 }); kl.position.set(x0, y, 0.03);
    const vl = L(v, { size: 0.185, color: PAL.ink, align: 'left', weight: 600 }); vl.position.set(x0 + 0.86, y, 0.03);
    g.add(kl, vl); keys.push(kl); vals.push([vl, v]);
  });
  const foot = new THREE.Group(); foot.position.set(0, -h / 2 + 0.2, 0.03);
  const fl = L('valid tool call', { size: 0.15, color: PAL.ink, align: 'left', weight: 600 }); fl.position.set(-0.78, 0, 0);
  const disc = decal(new THREE.CircleGeometry(0.115, 24), PAL.ink); disc.position.set(-1.0, 0, 0); const ck = checkIcon(PAPER, 1.0, 0.018); ck.position.set(-1.0, 0, 0.003);
  foot.add(fl, disc, ck); g.add(foot);
  // perforation notches
  [-1, 1].forEach((s) => { const n = decal(new THREE.CircleGeometry(0.075, 20), PAPER); n.position.set(s * w / 2, h / 2 - 0.4, 0.024); g.add(n); });
  g.userData.update = (p) => {
    const vis = smooth(range(p, 0, 0.12)) * (1 - smooth(range(p, 0.88, 1)));
    fade(g, vis);
    g.scale.setScalar(0.55 + 0.45 * easeOutBack(range(p, 0, 0.18)));
    keys.forEach((kl, j) => { kl.material.opacity = smooth(range(p, 0.1 + j * 0.15, 0.2 + j * 0.15)) * vis; });
    vals.forEach(([vl, v], j) => { const u = range(p, 0.14 + j * 0.15, 0.3 + j * 0.15); vl.userData.setText(v.slice(0, Math.ceil(v.length * u)).padEnd(v.length, ' ')); vl.material.opacity = (u > 0 ? 1 : 0) * vis; });
    const f = smooth(range(p, 0.8, 0.92)); foot.visible = f > 0.01; foot.traverse((n) => { if (n.material) { n.material.transparent = true; n.material.opacity = f * vis; } });
    head.material.opacity = vis; rule.material.opacity = vis;
  };
  return g;
}

/** L1: a confidence bar passes a threshold line; a low-confidence call is held back (no threshold number is printed) */
export function buildGauge() {
  const w = 3.35, h = 1.75;
  const g = cardGroup(w, h);
  const x0 = -w / 2 + 0.26, tw = w - 0.52;
  const title = L('confidence', { size: 0.14, color: PAL.muted, align: 'left', weight: 500 }); title.position.set(x0, h / 2 - 0.2, 0.03); g.add(title);
  const thrX = x0 + tw * 0.66;
  const thr = decal(new THREE.BoxGeometry(0.014, h - 0.62, 0.006), PAL.ink); thr.position.set(thrX, -0.1, 0.03); g.add(thr);
  const thrL = L('threshold', { size: 0.13, color: PAL.ink, align: 'center', weight: 500 }); thrL.position.set(thrX, h / 2 - 0.2, 0.03); g.add(thrL);
  const mk = (y, name, color) => {
    const cap = L(name, { size: 0.14, color: PAL.muted, align: 'left', weight: 500 }); cap.position.set(x0, y + 0.2, 0.03);
    const track = rbox(tw, 0.1, 0.02, 0.05, own('#E6E4DF')); track.position.set(x0 + tw / 2, y, 0.026); shade(track, false, false); track.renderOrder = 6;
    const fill = rbox(1, 0.1, 0.03, 0.05, own(color)); shade(fill, false, false); fill.renderOrder = 7; fill.position.set(x0, y, 0.034); fill.scale.x = 0.001;
    const stat = L('passes the line', { size: 0.15, color: PAL.ink, align: 'left', weight: 600 }); stat.position.set(x0, y - 0.22, 0.03);
    g.add(cap, track, fill, stat); return { cap, fill, track, stat };
  };
  const a = mk(0.3, 'this question', PAL.ink), bb = mk(-0.42, 'a low-confidence call', '#8D9096');
  g.userData.update = (p) => {
    const vis = smooth(range(p, 0, 0.12)) * (1 - smooth(range(p, 0.88, 1)));
    fade(g, vis);
    g.scale.setScalar(0.6 + 0.4 * easeOutBack(range(p, 0, 0.18)));
    const fa = easeOutCubic(range(p, 0.14, 0.6)) * 0.88, fb = easeOutCubic(range(p, 0.2, 0.56)) * 0.38;
    a.fill.scale.x = Math.max(0.001, tw * fa); a.fill.position.x = x0 + tw * fa / 2;
    bb.fill.scale.x = Math.max(0.001, tw * fb); bb.fill.position.x = x0 + tw * fb / 2;
    a.stat.userData.setText((fa > 0.66 ? 'passes the line' : '').padEnd(15, ' ')); bb.stat.userData.setText((fb >= 0.37 ? 'held back' : '').padEnd(15, ' '));
    a.stat.material.opacity = vis * smooth(range(p, 0.55, 0.66)); bb.stat.material.opacity = vis * smooth(range(p, 0.5, 0.62));
  };
  return g;
}

/** L2: precondition ticks appear one by one before any SQL runs */
export function buildChecks(call) {
  const w = 3.45, h = 2.05;
  const g = cardGroup(w, h);
  const x0 = -w / 2 + 0.3;
  const title = L('preconditions', { size: 0.14, color: PAL.muted, align: 'left', weight: 500 }); title.position.set(x0 - 0.06, h / 2 - 0.2, 0.03); g.add(title);
  const defs = [['signal exists', call.signal], ['dates in range', `${call.start} to ${call.end}`], ['SQL runs', 'only after the checks']];
  const rows = defs.map(([main, sub], j) => {
    const y = h / 2 - 0.66 - j * 0.5;
    const ring = decal(new THREE.TorusGeometry(0.115, 0.012, 8, 36), PAL.ink); ring.position.set(x0 + 0.06, y, 0.03);
    const fill = decal(new THREE.CircleGeometry(0.115, 28), PAL.ink); const fillM = fill.material; fill.position.set(x0 + 0.06, y, 0.028); fill.scale.setScalar(0.001);
    const ck = checkIcon(PAPER, 1.0, 0.019); ck.position.set(x0 + 0.06, y, 0.034);
    const t1 = L(main, { size: 0.185, color: PAL.ink, align: 'left', weight: 600 }); t1.position.set(x0 + 0.3, y + 0.06, 0.03);
    const t2 = L(sub, { size: 0.125, color: PAL.muted, align: 'left', weight: 500 }); t2.position.set(x0 + 0.3, y - 0.14, 0.03);
    g.add(ring, fill, ck, t1, t2); return { ring, fill, ck, t1, t2, fillM };
  });
  g.userData.update = (p) => {
    const vis = smooth(range(p, 0, 0.1)) * (1 - smooth(range(p, 0.88, 1)));
    fade(g, vis);
    g.scale.setScalar(0.6 + 0.4 * easeOutBack(range(p, 0, 0.16)));
    const starts = [0.14, 0.38, 0.66];
    rows.forEach((r, j) => {
      const a = smooth(range(p, starts[j] - 0.06, starts[j])), c = easeOutBack(range(p, starts[j], starts[j] + 0.1));
      const lit = j < 2 || p > 0.76;
      [r.ring, r.t1, r.t2].forEach((n) => { n.material.transparent = true; n.material.opacity = vis * (0.35 + 0.65 * a); });
      r.fill.scale.setScalar(Math.max(0.001, lit ? c : 0)); r.fillM.opacity = vis;
      r.ck.visible = lit && c > 0.5; r.ck.material.transparent = true; r.ck.material.opacity = vis;
    });
    title.material.opacity = vis;
  };
  return g;
}

/* ───────────── the fast lane (L3) ───────────── */
export function buildLane() {
  const g = new THREE.Group();
  const x0 = GX[3] - 3.7, x1 = GX[3] + 3.4, len = x1 - x0, cx = (x0 + x1) / 2;
  const deck = rbox(len, 0.03, 1.0, 0.05, new THREE.MeshStandardMaterial({ color: '#FFFFFF', roughness: 0.7, transparent: true })); deck.position.set(cx, 0.016, 0); shade(deck, false, true); g.add(deck);
  [-1, 1].forEach((s) => { const e = new THREE.Mesh(new THREE.BoxGeometry(len, 0.012, 0.012), own(PAL.ink)); e.position.set(cx, 0.036, s * 0.5); g.add(e); });
  for (let j = 0; j < 22; j++) { const d = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.008, 0.012), own(PAL.ink, 0.35)); d.position.set(x0 + 0.5 + j * (len - 0.8) / 21, 0.034, 0); g.add(d); }
  const word = L('FAST LANE', { size: 0.17, color: PAL.muted, weight: 500, letterSpacing: 0.18 }); word.rotation.x = -Math.PI / 2; word.position.set(GX[3] - 2.35, 0.04, 0.0); g.add(word);
  // router counter (screen-aligned)
  const panel = new THREE.Group(); panel.position.set(GX[3] - 0.9, 0.62, 2.0); billboards.add(panel); g.add(panel);
  const n1 = L(' 0', { size: 0.5, color: PAL.ink, align: 'right', weight: 600 }); n1.position.set(-0.05, 0.3, 0);
  const c1 = L('questions in the fast lane', { size: 0.15, color: PAL.muted, align: 'left', weight: 500 }); c1.position.set(0.08, 0.3 - 0.11, 0);
  const n2 = L(' 0', { size: 0.5, color: PAL.ink, align: 'right', weight: 600 }); n2.position.set(-0.05, -0.28, 0);
  const c2 = L('wrong accepts', { size: 0.15, color: PAL.muted, align: 'left', weight: 500 }); c2.position.set(0.08, -0.28 - 0.11, 0);
  panel.add(n1, c1, n2, c2);
  return { group: g, deck, panel, n1, n2, word };
}

/* ───────────── the final tally sheet ───────────── */
export function buildSheet() {
  const g = new THREE.Group();
  const w = SHEET.cols * SHEET.pitch + 0.3, h = SHEET.rows * SHEET.pitch + 0.3;
  const plateMat = new THREE.MeshPhysicalMaterial({ color: '#FFFFFF', transparent: true, opacity: 0.5, roughness: 0.2, clearcoat: 1, clearcoatRoughness: 0.1, envMapIntensity: 1.2, depthWrite: false });
  const plate = rbox(w, h, 0.04, 0.12, plateMat); plate.position.set(SHEET.cx, SHEET.cy, SHEET.z - 0.07); plate.castShadow = true; plate.renderOrder = 1; g.add(plate);
  const rim = new THREE.Mesh(new THREE.BoxGeometry(w, 0.008, 0.008), mat.basic(PAL.line));
  // legend + caption under the sheet
  const cap = L('616 blind questions', { size: 0.15, color: PAL.muted, align: 'left', weight: 500 }); cap.position.set(SHEET.cx - w / 2 + 0.1, SHEET.cy - h / 2 - 0.2, SHEET.z - 0.02); g.add(cap);
  // hovering summary (screen-aligned)
  const sum = new THREE.Group(); sum.position.set(SHEET.cx + 0.75, SHEET.cy + h / 2 + 1.1, SHEET.z + 0.2); billboards.add(sum); g.add(sum);
  const s1 = L('00.00%', { size: 0.5, color: PAL.ink, align: 'right', weight: 600 }); s1.position.set(0.45, 0.38, 0);
  const t1 = L('exact', { size: 0.21, color: PAL.muted, align: 'left', weight: 500 }); t1.position.set(0.58, 0.38 - 0.11, 0);
  const s2 = L('00.00%', { size: 0.5, color: PAL.ink, align: 'right', weight: 600 }); s2.position.set(0.45, -0.3, 0);
  const t2 = L('claim-safe', { size: 0.21, color: PAL.muted, align: 'left', weight: 500 }); t2.position.set(0.58, -0.3 - 0.11, 0);
  sum.add(s1, t1, s2, t2);
  void rim;
  return { group: g, plate, plateMat, caption: cap, summary: sum, s1, s2, w, h };
}
