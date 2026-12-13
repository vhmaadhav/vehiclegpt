// Private helper for s0_prologue.js and s7_finale.js (nobody else imports it).
// A procedural electric car (about 4.4 long, 1.5 high, facing +X, wheels on y = 0) whose paint shell can be
// switched from solid to ghost, plus a compact compute puck and a bare Raspberry Pi board.
// Everything is illustrative geometry. No numbers are drawn here.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { PAL, mat, rbox, label, tube, shade, setOpacity, clamp, lerp, blobShadow } from '../core/kit.js';

const TAU = Math.PI * 2;
const spow = (x, p) => Math.sign(x) * Math.pow(Math.abs(x), p);

/** smooth, overshoot-free interpolation through (x, y) keys (monotone cubic Hermite) */
function pchip(pts) {
  const n = pts.length, xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const h = [], d = [], m = new Array(n);
  for (let i = 0; i < n - 1; i++) { h[i] = xs[i + 1] - xs[i]; d[i] = (ys[i + 1] - ys[i]) / h[i]; }
  m[0] = d[0]; m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (2 * d[i - 1] * d[i]) / (d[i - 1] + d[i]);
  return (x) => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let i = 0; while (x > xs[i + 1]) i++;
    const t = (x - xs[i]) / h[i], t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h[i] * m[i] + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h[i] * m[i + 1];
  };
}

/** loft a surface along X through rings. ringFn(station, angle) -> [y, z]. closed ring or open arc.
 *  With `pick(k, j) -> group | -1` the faces are split into several geometries that share one vertex buffer
 *  (so a roof panel sits exactly flush with the glass, no z-fighting). Returns an array in that case. */
function loft(stations, R, ringFn, { open = false, a0 = 0, a1 = TAU, pick = null, groups = 1 } = {}) {
  const N = stations.length, verts = [], all = [], by = Array.from({ length: groups }, () => []);
  for (let k = 0; k < N; k++) {
    for (let j = 0; j < R; j++) {
      const a = open ? a0 + ((a1 - a0) * j) / (R - 1) : a0 + ((a1 - a0) * j) / R;
      const [y, z] = ringFn(stations[k], a);
      verts.push(stations[k].x, y, z);
    }
  }
  const Rj = open ? R - 1 : R;
  for (let k = 0; k < N - 1; k++) {
    for (let j = 0; j < Rj; j++) {
      const j2 = open ? j + 1 : (j + 1) % R;
      const a = k * R + j, b = k * R + j2, c = (k + 1) * R + j, d = (k + 1) * R + j2;
      const f = [a, c, b, b, c, d];
      all.push(...f);
      const g = pick ? pick(k, j) : 0;
      if (g >= 0) by[g].push(...f);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  g.setIndex(all); g.computeVertexNormals();
  if (!pick) return g;
  return by.map((ix) => { const h = new THREE.BufferGeometry(); h.setAttribute('position', g.getAttribute('position')); h.setAttribute('normal', g.getAttribute('normal')); h.setIndex(ix); return h; });
}

// materials that must fade are created transparent from the start (three bakes an OPAQUE define into the
// shader when a material is first compiled as opaque, so flipping `transparent` later would be ignored)
const stdT = (o) => new THREE.MeshStandardMaterial({ transparent: true, ...o });
const physT = (o) => new THREE.MeshPhysicalMaterial({ transparent: true, ...o });
const std = (o) => new THREE.MeshStandardMaterial(o);

/* ──────────────────────────────── Raspberry Pi 5 board ──────────────────────────────── */
/** A bare board, about 0.85 long and 0.56 deep before scaling. Owns its materials. */
export function buildPiBoard({ scale = 1, labelText = 'Raspberry Pi 5' } = {}) {
  const root = new THREE.Group();
  const pcb = std({ color: PAL.pcb, roughness: 0.5, metalness: 0.05 });
  const dark = std({ color: '#17181B', roughness: 0.55, metalness: 0.2 });
  const metal = std({ color: '#C8CCD2', roughness: 0.3, metalness: 1 });
  const gold = std({ color: PAL.copper, roughness: 0.3, metalness: 1 });
  const board = rbox(0.85, 0.016, 0.56, 0.02, pcb); board.position.y = 0.008; root.add(board);
  const top = 0.016;
  const soc = rbox(0.15, 0.02, 0.15, 0.008, metal); soc.position.set(-0.1, top + 0.01, 0.0); root.add(soc);
  const socPlate = rbox(0.11, 0.004, 0.11, 0.004, std({ color: '#9EA3AB', roughness: 0.25, metalness: 1 })); socPlate.position.set(-0.1, top + 0.021, 0); root.add(socPlate);
  const ram = rbox(0.1, 0.012, 0.07, 0.004, dark); ram.position.set(-0.27, top + 0.006, -0.03); root.add(ram);
  const rp1 = rbox(0.09, 0.012, 0.09, 0.004, dark); rp1.position.set(0.1, top + 0.006, 0.06); root.add(rp1);
  const pmic = rbox(0.05, 0.01, 0.045, 0.003, dark); pmic.position.set(0.17, top + 0.005, -0.12); root.add(pmic);
  // GPIO header (dark body + gold pins, merged)
  const hdr = rbox(0.5, 0.022, 0.05, 0.004, dark); hdr.position.set(-0.04, top + 0.011, -0.235); root.add(hdr);
  const pinGeos = [];
  for (let i = 0; i < 20; i++) for (let r = 0; r < 2; r++) {
    const g = new THREE.BoxGeometry(0.0055, 0.014, 0.0055); g.translate(-0.275 + i * 0.0253, top + 0.026, -0.235 + (r === 0 ? -0.011 : 0.011)); pinGeos.push(g);
  }
  const pins = shade(new THREE.Mesh(mergeGeometries(pinGeos), gold), true, false); root.add(pins);
  // edge connectors: USB-A stack, USB-A stack, Ethernet on the right end; USB-C, two micro-HDMI on the near edge
  [[0.4, -0.15, 0.06], [0.4, 0.0, 0.06], [0.4, 0.15, 0.075]].forEach(([x, z, d], i) => {
    const c = rbox(0.085, 0.055, d + 0.05, 0.004, metal); c.position.set(x, top + 0.0275, z); root.add(c);
    const hole = rbox(0.004, 0.03, d - 0.01, 0.002, dark); hole.position.set(x + 0.0425, top + 0.0275, z); root.add(hole);
    void i;
  });
  [[-0.2, 0.034], [-0.07, 0.034], [0.06, 0.034]].forEach(([x], i) => {
    const w = i === 0 ? 0.03 : 0.028;
    const c = rbox(w, 0.016, 0.04, 0.003, metal); c.position.set(x, top + 0.008, 0.27); root.add(c);
    const hole = rbox(w - 0.008, 0.008, 0.004, 0.001, dark); hole.position.set(x, top + 0.008, 0.292); root.add(hole);
  });
  // mounting holes + silkscreen label
  const holeM = std({ color: '#0B0C0E', roughness: 0.9 });
  [[-0.39, -0.245], [0.34, -0.245], [-0.39, 0.245], [0.34, 0.245]].forEach(([x, z]) => {
    const h = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.002, 18), holeM); h.position.set(x, top + 0.0005, z); root.add(h);
  });
  const lbl = label(labelText, { size: 0.036, mono: true, color: PAL.silk, weight: 500 });
  lbl.rotation.x = -Math.PI / 2; lbl.position.set(0.04, top + 0.0012, 0.2); lbl.material.opacity = 0.9; lbl.renderOrder = 4; root.add(lbl);
  root.scale.setScalar(scale);
  root.userData.top = (top + 0.02) * scale;
  return { root, board, soc };
}

/* ──────────────────────────────── the car ──────────────────────────────── */
export function buildEV({ quality = 'high' } = {}) {
  const hi = quality === 'high';
  const root = new THREE.Group(); root.name = 'ev';
  const chassis = new THREE.Group(); chassis.name = 'ev-chassis';
  const shell = new THREE.Group(); shell.name = 'ev-shell';
  const bodyG = new THREE.Group(), glassG = new THREE.Group(), trimG = new THREE.Group(), lightG = new THREE.Group();
  shell.add(bodyG, glassG, trimG, lightG);
  root.add(chassis, shell);

  /* materials (all owned by this car: clone-free, nothing shared with kit.mat) */
  const paint = physT({ color: '#D3D1CC', roughness: 0.36, metalness: 0.1, clearcoat: 0.9, clearcoatRoughness: 0.22, envMapIntensity: 1.05 });
  const glassM = physT({ color: '#0B0D10', roughness: 0.05, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.03, opacity: 0.88, depthWrite: false, envMapIntensity: 0.9, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  const gapM = stdT({ color: '#43464B', roughness: 0.8 });
  const archM = stdT({ color: '#0B0C0E', roughness: 0.9 });
  const trimM = stdT({ color: '#25272B', roughness: 0.5, metalness: 0.25 });
  const lightM = stdT({ color: '#F2F6FF', emissive: '#DCE8FF', emissiveIntensity: 2.4, roughness: 0.3 });
  const lightDimM = stdT({ color: '#E8EEF8', emissive: '#CFDCF2', emissiveIntensity: 0.9, roughness: 0.3 });
  const bodyMats = [paint], glassMats = [glassM];

  /* ───── paint body: a lofted lower body ───── */
  const XF = 2.12, XR = -2.2, H = 2.2;   // nose and tail x
  const topY = pchip([[-2.2, 0.86], [-1.9, 0.95], [-1.4, 0.975], [-0.4, 0.97], [0.4, 0.955], [0.95, 0.91], [1.5, 0.8], [1.95, 0.69], [2.2, 0.63]]);
  const botY = pchip([[-2.2, 0.4], [-1.9, 0.31], [-1.5, 0.23], [1.5, 0.23], [1.9, 0.3], [2.2, 0.36]]);
  const halfW = pchip([[-2.2, 0.88], [-1.9, 0.9], [-1.4, 0.915], [-0.2, 0.925], [0.9, 0.925], [1.5, 0.915], [1.9, 0.9], [2.2, 0.88]]);
  const NT = 4.4, NB = 3.4;
  // plan view: a flat nose/tail face with round corners; side view: a short, firm round-over of the face
  const edge = (x) => (x > 0 ? XF - x : x - XR);
  const planHW = (x) => { const e = edge(x), r = x > 0 ? 0.3 : 0.34; if (e >= r) return halfW(x); const d = 1 - e / r; return halfW(x) - r + r * Math.pow(Math.max(0, 1 - Math.pow(d, 3)), 1 / 3); };
  const hTaper = (x) => { const e = edge(x), r = x > 0 ? 0.11 : 0.08; if (e >= r) return 1; const d = 1 - e / r; return Math.pow(Math.max(0, 1 - Math.pow(d, 3.2)), 1 / 3.2); };
  const sec = (x) => { const yb = botY(x), yt = topY(x), mid = (yb + yt) / 2; return { x, mid, hh: ((yt - yb) / 2) * hTaper(x), hw: planHW(x) }; };
  const bodyRing = (st, a) => { const c = Math.cos(a), s = Math.sin(a), n = s >= 0 ? NT : NB; return [st.mid + st.hh * spow(s, 2 / n), st.hw * spow(c, 2 / n)]; };
  const isoPt = (x, v, off = 0) => { const s = sec(x), n = v >= 0 ? NT : NB; return [x, s.mid + s.hh * v, s.hw * Math.pow(Math.max(0, 1 - Math.pow(Math.abs(v), n)), 1 / n) + off]; };
  const NSB = hi ? 60 : 36;
  const bodyStations = Array.from({ length: NSB }, (_, k) => sec((XF + XR) / 2 + ((XF - XR) / 2) * Math.sin(-Math.PI / 2 + (Math.PI * k) / (NSB - 1))));
  const body = shade(new THREE.Mesh(loft(bodyStations, hi ? 56 : 32, bodyRing), paint)); body.renderOrder = 1;
  bodyG.add(body);

  /* ───── smoked-glass canopy + pearl roof panel ───── */
  const roofY = pchip([[-1.64, 0.9], [-1.52, 1.01], [-1.3, 1.14], [-1.0, 1.28], [-0.7, 1.39], [-0.4, 1.45], [-0.05, 1.46], [0.25, 1.435], [0.55, 1.31], [0.8, 1.12], [0.97, 1.0], [1.04, 0.92]]);
  const wBase = pchip([[-1.64, 0.5], [-1.4, 0.72], [-1.0, 0.8], [0.4, 0.81], [0.9, 0.78], [1.04, 0.72]]);
  const wTop = pchip([[-1.64, 0.3], [-1.4, 0.44], [-1.0, 0.6], [-0.5, 0.66], [0.2, 0.66], [0.7, 0.64], [1.04, 0.7]]);
  const Y0C = 0.88, NC = 3.6;
  const cabSt = (x) => ({ x, y1: Math.max(Y0C + 0.002, roofY(x)), wb: wBase(x), wt: wTop(x) });
  const cabinRing = (st, a, off = 0) => {
    const c = Math.cos(a), s = Math.sin(a), px = spow(c, 2 / NC), py = spow(s, 2 / NC), v = (py + 1) / 2;
    return [Y0C + v * (st.y1 - Y0C), px * lerp(st.wb, st.wt, v)];
  };
  const NCX = hi ? 64 : 40;
  const cabX = Array.from({ length: NCX }, (_, k) => lerp(-1.64, 1.04, k / (NCX - 1)));
  const NCR = hi ? 40 : 24, dA = TAU / NCR;
  const jLo = Math.ceil(0.25 / dA), jHi = Math.floor((Math.PI - 0.25) / dA) - 1;
  const cabGeos = loft(cabX.map(cabSt), NCR, cabinRing, { groups: 2, pick: (k, j) => (cabX[k] >= -1.12 && cabX[k + 1] <= 0.46 && j >= jLo && j <= jHi ? 1 : 0) });
  const canopy = shade(new THREE.Mesh(cabGeos[0], glassM), true, false); canopy.renderOrder = 3;
  glassG.add(canopy);
  // pearl roof panel: the same surface, flush with the glass
  const roof = shade(new THREE.Mesh(cabGeos[1], paint)); roof.renderOrder = 2; bodyG.add(roof);
  // B-pillar: a slim paint post on each side of the glass
  [1, -1].forEach((sd) => {
    const pts = [];
    for (let k = 0; k <= 12; k++) { const u = k / 12, a = lerp(0.0, 0.5, u); const st = cabSt(-0.3); const p = cabinRing(st, a); pts.push(new THREE.Vector3(-0.3, p[0] + 0.004, sd * (p[1] + 0.004))); }
    const t = tube(pts, 0.014, paint, { segments: 24, radial: 8 }); t.castShadow = false; t.renderOrder = 2; bodyG.add(t);
  });

  /* ───── wheel arches: a true circular hole in the paint (fragment discard in car space) + a dark liner ───── */
  const WX = [1.37, -1.33], WZ = 0.8, WY = 0.345, ARCH_R = 0.41;
  const hole = (cx) => `dot(vOP.xy - vec2(${cx.toFixed(3)}, ${WY.toFixed(3)}), vOP.xy - vec2(${cx.toFixed(3)}, ${WY.toFixed(3)})) < ${(ARCH_R * ARCH_R).toFixed(4)}`;
  const holeChunk = `if (abs(vOP.z) > 0.5 && (${hole(WX[0])} || ${hole(WX[1])})) discard;`;
  const hookHole = (m, key) => {
    m.onBeforeCompile = (sh) => {
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vOP;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvOP = position;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vOP;').replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>\n${holeChunk}`);
    };
    m.customProgramCacheKey = () => key;
  };
  hookHole(paint, 'ev-hole-paint');
  { const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking }); hookHole(dm, 'ev-hole-depth'); body.customDepthMaterial = dm; }
  function linerGeo(cx, cy, r, yMin, z0, z1) {
    const S = 40, pos = [], idx = [], p0 = Math.asin(clamp((yMin - cy) / r, -1, 1));
    for (let j = 0; j <= S; j++) { const a = lerp(p0, Math.PI - p0, j / S), x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r; pos.push(x, y, z0, x, y, z1); }
    for (let j = 0; j < S; j++) { const a = j * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx); g.computeVertexNormals(); return g;
  }
  archM.side = THREE.DoubleSide;
  WX.forEach((x) => [1, -1].forEach((sd) => {
    const g = linerGeo(x, WY, ARCH_R + 0.004, 0.245, 0.5, 0.93); if (sd < 0) g.scale(1, 1, -1);
    const a = new THREE.Mesh(g, archM); a.renderOrder = 2; trimG.add(a);
  }));

  /* ───── panel gaps, handles, sill ───── */
  const lineMeshes = [];
  const addLine = (pts, r = 0.0032, m = gapM) => { const t = tube(pts.map((p) => new THREE.Vector3(...p)), r, m, { segments: Math.max(8, pts.length * 3), radial: 5 }); t.castShadow = false; t.renderOrder = 3; trimG.add(t); lineMeshes.push(t); return t; };
  [1, -1].forEach((sd) => {
    [0.6, -0.3, -0.88].forEach((x) => {
      const pts = []; for (let k = 0; k <= 10; k++) { const v = lerp(-0.76, 0.8, k / 10); const p = isoPt(x, v, 0.0025); pts.push([p[0], p[1], sd * p[2]]); }
      addLine(pts);
    });
    // sill line and belt crease
    const sill = []; for (let k = 0; k <= 12; k++) { const x = lerp(-0.84, 0.5, k / 12); const p = isoPt(x, -0.8, 0.0025); sill.push([p[0], p[1], sd * p[2]]); } addLine(sill, 0.0035, trimM);
    const crease = []; for (let k = 0; k <= 30; k++) { const x = lerp(-1.75, 1.7, k / 30); const p = isoPt(x, 0.66, 0.002); crease.push([p[0], p[1], sd * p[2]]); } addLine(crease, 0.0022, gapM);
    // flush door handles
    [-0.1, -0.62].forEach((x) => { const p = isoPt(x, 0.5, 0.004); const h = rbox(0.17, 0.022, 0.012, 0.006, trimM); h.position.set(p[0], p[1], sd * p[2]); h.castShadow = false; h.renderOrder = 3; trimG.add(h); });
    // mirror
    const mx = 0.74, mz = sd * 0.99;
    const stalk = rbox(0.05, 0.03, 0.12, 0.012, paint); stalk.position.set(mx, 1.0, sd * 0.93); bodyG.add(stalk);
    const mir = rbox(0.17, 0.082, 0.07, 0.03, paint); mir.position.set(mx - 0.03, 1.035, mz); bodyG.add(mir);
    const mirFace = rbox(0.15, 0.062, 0.008, 0.02, stdT({ color: '#2A2D32', roughness: 0.1, metalness: 1 })); mirFace.position.set(mx - 0.035, 1.035, sd * (0.99 - 0.036)); mirFace.rotation.y = 0.0; trimG.add(mirFace);
  });

  /* ───── light strips: cool white, wrap the nose and tail ───── */
  function wrapStrip(x0, x1, v, off, m, r, grp = lightG) {
    const R = [], Lf = [], n = 36;
    for (let k = 0; k <= n; k++) { const x = lerp(x0, x1, Math.pow(k / n, 0.9)); const p = isoPt(x, v, off); R.push([p[0], p[1], p[2]]); Lf.push([p[0], p[1], -p[2]]); }
    const pts = [...R, ...Lf.reverse().slice(1)];
    const t = tube(pts.map((p) => new THREE.Vector3(...p)), r, m, { segments: 140, radial: 6 }); t.castShadow = false; t.renderOrder = 4; grp.add(t);
    return t;
  }
  wrapStrip(1.5, XF - 0.0005, 0.3, 0.0, trimM, 0.0125, trimG);
  wrapStrip(1.5, XF - 0.0005, 0.3, 0.008, lightM, 0.0072);
  wrapStrip(-1.56, XR + 0.0005, 0.5, 0.0, trimM, 0.012, trimG);
  wrapStrip(-1.56, XR + 0.0005, 0.5, 0.007, lightDimM, 0.0066);
  
  /* ───── chassis: wheels, axles, battery floor ───── */
  const tyreM = std({ color: '#141518', roughness: 0.78, metalness: 0.05, side: THREE.DoubleSide });
  const alloyM = std({ color: '#B4B8BF', roughness: 0.28, metalness: 1, side: THREE.DoubleSide });
  const discM = std({ color: '#3A3C41', roughness: 0.5, metalness: 0.85 });
  const calM = std({ color: '#25272B', roughness: 0.45, metalness: 0.3 });
  const seg = hi ? 64 : 36;
  const tyreProf = new THREE.SplineCurve([[0.228, -0.082], [0.242, -0.098], [0.275, -0.104], [0.312, -0.1], [0.335, -0.08], [0.345, -0.045], [0.347, 0], [0.345, 0.045], [0.335, 0.08], [0.312, 0.1], [0.275, 0.104], [0.242, 0.098], [0.228, 0.082]].map((p) => new THREE.Vector2(p[0], p[1]))).getPoints(48);
  const tyreGeo = new THREE.LatheGeometry(tyreProf, seg); tyreGeo.rotateX(Math.PI / 2);
  const parts = [];
  for (let i = 0; i < 5; i++) for (const s of [-1, 1]) {
    const g = new RoundedBoxGeometry(0.22, 0.03, 0.022, 2, 0.008); g.translate(0.13, 0, 0); g.rotateZ(s * 0.14); g.rotateZ((i * TAU) / 5); g.translate(0, 0, 0.066); parts.push(g);
  }
  const lip = new THREE.TorusGeometry(0.232, 0.012, 8, seg); lip.translate(0, 0, 0.09); parts.push(lip);
  const lipIn = new THREE.TorusGeometry(0.205, 0.008, 8, seg); lipIn.translate(0, 0, 0.068); parts.push(lipIn);
  const hub = new THREE.CylinderGeometry(0.058, 0.066, 0.05, 28); hub.rotateX(Math.PI / 2); hub.translate(0, 0, 0.07); parts.push(hub);
  const alloyGeo = mergeGeometries(parts.map((g) => (g.index ? g.toNonIndexed() : g)));
  const capGeo = new THREE.CylinderGeometry(0.034, 0.034, 0.012, 24); capGeo.rotateX(Math.PI / 2); capGeo.translate(0, 0, 0.096);
  const discGeo = new THREE.CylinderGeometry(0.19, 0.19, 0.012, 40); discGeo.rotateX(Math.PI / 2); discGeo.translate(0, 0, 0.025);
  const calGeo = new RoundedBoxGeometry(0.085, 0.07, 0.04, 2, 0.012); calGeo.translate(-0.005, 0.15, 0.05);
  const wheels = [];
  WX.forEach((x) => [1, -1].forEach((sd) => {
    const w = new THREE.Group();
    w.add(shade(new THREE.Mesh(tyreGeo, tyreM)), shade(new THREE.Mesh(alloyGeo, alloyM)), shade(new THREE.Mesh(discGeo, discM)), shade(new THREE.Mesh(calGeo, calM)), shade(new THREE.Mesh(capGeo, calM)));
    w.position.set(x, WY, sd * WZ); if (sd < 0) w.rotation.y = Math.PI; w.rotation.z = x > 0 ? 0.3 : 0.1; // vary the spoke phase
    chassis.add(w); wheels.push(w);
  }));
  WX.forEach((x) => { const ax = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 1.5, 16), calM); ax.rotation.x = Math.PI / 2; ax.position.set(x, WY, 0); shade(ax, true, false); chassis.add(ax); });

  const packM = std({ color: '#6E7279', roughness: 0.45, metalness: 0.55 });
  const pack = rbox(2.5, 0.1, 1.46, 0.05, packM); pack.position.set(0.0, 0.29, 0); chassis.add(pack);
  const ribM = std({ color: '#585B61', roughness: 0.5, metalness: 0.6 });
  for (let i = 0; i < 7; i++) { const rb = rbox(0.02, 0.006, 1.3, 0.003, ribM); rb.position.set(-1.0 + i * 0.33, 0.343, 0); rb.castShadow = false; chassis.add(rb); }
  const floorM = std({ color: '#DAD9D5', roughness: 0.7, metalness: 0 });
  const floor = rbox(2.1, 0.012, 1.3, 0.02, floorM); floor.position.set(-0.12, 0.349, 0); floor.castShadow = false; chassis.add(floor);

  /* ───── interior silhouettes (read when the shell goes ghost) ───── */
  const seatM = std({ color: '#26282C', roughness: 0.6, metalness: 0.1 });
  const seatAccM = std({ color: '#3C3F45', roughness: 0.6, metalness: 0.1 });
  function makeSeat() {
    const g = new THREE.Group();
    const cush = rbox(0.5, 0.11, 0.5, 0.05, seatM); cush.position.set(0.02, 0, 0); g.add(cush);
    const base = rbox(0.28, 0.1, 0.3, 0.03, seatAccM); base.position.set(0, -0.09, 0); g.add(base);
    const back = rbox(0.1, 0.62, 0.48, 0.05, seatM); back.position.set(-0.22, 0.34, 0); back.rotation.z = 0.2; g.add(back);
    const inset = rbox(0.02, 0.4, 0.32, 0.01, seatAccM); inset.position.set(-0.165, 0.34, 0); inset.rotation.z = 0.2; g.add(inset);
    const head = rbox(0.09, 0.2, 0.28, 0.04, seatM); head.position.set(-0.325, 0.74, 0); head.rotation.z = 0.2; g.add(head);
    return g;
  }
  const seatD = makeSeat(), seatP = makeSeat();
  seatD.position.set(-0.42, 0.47, 0.38); seatP.position.set(-0.42, 0.47, -0.38);
  chassis.add(seatD, seatP);
  const console_ = rbox(0.62, 0.17, 0.2, 0.05, seatM); console_.position.set(-0.36, 0.44, 0); chassis.add(console_);
  // steering wheel on a column, tilted toward the driver
  const sw = new THREE.Group();
  const swRing = shade(new THREE.Mesh(new THREE.TorusGeometry(0.165, 0.017, 10, 48), seatM)); sw.add(swRing);
  const swHub = rbox(0.06, 0.06, 0.04, 0.02, seatAccM); sw.add(swHub);
  const swBar = rbox(0.3, 0.026, 0.02, 0.01, seatM); sw.add(swBar);
  sw.rotation.set(0, Math.PI / 2, 0); const swTilt = new THREE.Group(); swTilt.add(sw); swTilt.rotation.z = -0.42; swTilt.position.set(0.5, 1.04, 0.38); chassis.add(swTilt);
  const col = shade(new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.3, 14), seatAccM)); col.rotation.z = -Math.PI / 2 - 0.42; col.position.set(0.59, 0.995, 0.38); chassis.add(col);
  // dash: low bar + a floating display card (the bright thing)
  const dash = rbox(0.32, 0.15, 1.56, 0.06, seatM); dash.position.set(0.72, 0.86, 0); chassis.add(dash);
  const cluster = rbox(0.012, 0.085, 0.2, 0.01, std({ color: '#C9D4E6', emissive: '#AFC2E0', emissiveIntensity: 0.5, roughness: 0.3 }));
  cluster.position.set(0.585, 1.015, 0.38); cluster.rotation.z = 0.0; chassis.add(cluster);
  const dispM = std({ color: '#F4F8FF', emissive: '#DCE8FF', emissiveIntensity: 0.85, roughness: 0.25, metalness: 0 });
  const display = rbox(0.4, 0.22, 0.022, 0.02, dispM);
  const dispPivot = new THREE.Group(); dispPivot.add(display); dispPivot.rotation.set(0, -Math.PI / 2, 0); dispPivot.position.set(0.7, 1.07, 0); chassis.add(dispPivot);
  const dispStalk = rbox(0.04, 0.12, 0.05, 0.015, seatAccM); dispStalk.position.set(0.74, 0.97, 0); chassis.add(dispStalk);
  const dispLabel = label('range_km', { size: 0.036, mono: true, color: '#17181B', weight: 500 }); dispLabel.position.set(0, 0.0, 0.0125); dispLabel.renderOrder = 6; display.add(dispLabel);
  const dispFrame = rbox(0.416, 0.236, 0.012, 0.024, seatAccM); dispFrame.position.set(0, 0, -0.011); display.add(dispFrame);

  /* ───── the compute puck on the floor pan ───── */
  const puck = new THREE.Group(); puck.position.set(0.12, 0.355, 0);
  const bracket = rbox(0.34, 0.01, 0.25, 0.01, std({ color: '#9A9EA5', roughness: 0.35, metalness: 1 })); bracket.position.y = 0.005; puck.add(bracket);
  const pcbM = std({ color: PAL.pcb, roughness: 0.5, metalness: 0.05 });
  const pPcb = rbox(0.3, 0.012, 0.21, 0.01, pcbM); pPcb.position.y = 0.016; puck.add(pPcb);
  const caseM = std({ color: '#17181B', roughness: 0.42, metalness: 0.35 });
  const pCase = rbox(0.262, 0.05, 0.176, 0.016, caseM); pCase.position.y = 0.047; puck.add(pCase);
  const finM = std({ color: '#2C2E33', roughness: 0.4, metalness: 0.7 });
  for (let i = 0; i < 5; i++) { const f = rbox(0.012, 0.008, 0.07, 0.004, finM); f.position.set(-0.09 + i * 0.045, 0.075, -0.045); f.castShadow = false; puck.add(f); }
  const pLabel = label('Raspberry Pi 5', { size: 0.021, mono: true, color: '#E9ECEF', weight: 500 }); pLabel.rotation.x = -Math.PI / 2; pLabel.position.set(0.0, 0.0735, 0.035); puck.add(pLabel);
  const portM = std({ color: '#C8CCD2', roughness: 0.3, metalness: 1 });
  [-0.06, 0.0, 0.06].forEach((z) => { const p = rbox(0.03, 0.022, 0.046, 0.003, portM); p.position.set(0.158, 0.034, z); puck.add(p); });
  const usbc = rbox(0.022, 0.012, 0.03, 0.004, portM); usbc.position.set(-0.06, 0.03, 0.118); puck.add(usbc);
  chassis.add(puck);
  // power/data lead from the puck up to the display
  { const c = tube([[0.28, 0.37, 0.0], [0.5, 0.4, -0.05], [0.66, 0.6, -0.04], [0.74, 0.85, 0.0], [0.745, 0.94, 0.0]], 0.012, std({ color: '#1D1F23', roughness: 0.7 }), { segments: 32, radial: 8 }); c.castShadow = false; chassis.add(c); }

  /* ───── soft grounding shadow ───── */
  const blob = blobShadow(2.9, 0.16); blob.scale.set(1.0, 0.68, 1); root.add(blob);

  /* ───── state, ghosting ───── */
  const st = { s: -1, g: -1 };
  const shellMeshes = []; shell.traverse((o) => { if (o.isMesh) shellMeshes.push(o); });
  const GHOST_BODY = 0.05, GHOST_GLASS = 0.14;
  /** 1 = solid paint and glass, 0 = ghost (interior and compute puck read through) */
  function setShell(s, g = s) {
    s = clamp(s); g = clamp(g); if (Math.abs(s - st.s) < 5e-4 && Math.abs(g - st.g) < 5e-4) return; st.s = s; st.g = g;
    setOpacity(bodyG, lerp(GHOST_BODY, 1, s));
    setOpacity(glassG, lerp(GHOST_GLASS, 1, g));
    setOpacity(trimG, Math.max(0, (s - 0.2) / 0.8) * 0.9 + 0.0);
    setOpacity(lightG, lerp(0.3, 1, s));
    const solid = s > 0.985;
    bodyMats.forEach((m) => { m.depthWrite = solid; });
    [gapM, archM, trimM, lightM, lightDimM].forEach((m) => { m.depthWrite = solid; });
    shellMeshes.forEach((m) => { m.castShadow = s > 0.35 && m.material !== glassM; });
    trimG.visible = s > 0.21;
  }
  // the enclosing surfaces must not swallow hover rays when the shell is a ghost
  [body, canopy, roof].forEach((m) => { const r = m.raycast; m.raycast = function (rc, hits) { if (st.s > 0.55) r.call(this, rc, hits); }; });
  setShell(1);

  function setDash(k = 0.85, text) { dispM.emissiveIntensity = 0.35 + 1.1 * clamp(k); if (text !== undefined && text !== dispLabel.userData.last) { dispLabel.userData.last = text; dispLabel.userData.setText(text); dispLabel.material.map.dispose(); } }
  function update() {}

  return {
    root, shell, chassis, setShell, setDash, update,
    wheels, halfLen: H,
    parts: { body, canopy, roof, puck, puckCase: pCase, display, seat: seatD, seatPassenger: seatP, pack, wheel: wheels[0], steering: swTilt, dash },
    dispLabel,
    anchors: {
      seatDriver: new THREE.Vector3(-0.38, 0.8, 0.38),
      puckTop: new THREE.Vector3(0.12, 0.44, 0),
      dash: new THREE.Vector3(0.7, 1.07, 0),
      dashFace: new THREE.Vector3(0.66, 1.07, 0),
      roofTop: new THREE.Vector3(-0.2, 1.5, 0),
    },
  };
}
