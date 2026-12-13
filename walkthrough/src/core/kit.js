// Shared design system + building blocks for every scene. Light theme, "paper" world.
// Units are metres-ish. The ground plane is y = 0. Materials from `mat` are CACHED AND SHARED:
// call `.clone()` before animating a material's colour, opacity or emissive.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';

/* ───────────────────────────── palette (the product's own tokens) ───────────────────────────── */
export const PAL = {
  paper: '#F7F6F3',   // world ground / background
  card: '#FEFDFC',    // white surfaces
  line: '#DFDEDB',    // hairlines
  ink: '#17181B',     // text, structural dark
  ink2: '#3A3C40',
  muted: '#66696E',   // secondary text
  volt: '#DDF84D',    // THE accent: one focus per view (the query, the verified thing, the headline number)
  voltInk: '#587502', // volt for thin lines / small text on paper
  ember: '#D74840',   // error only: a wrong or blocked thing
  alloy: '#535559',   // metal
  paint: '#9DA5B0',   // cool grey paint
  steel: '#7C93AE',   // secondary cool tint for data categories
  pcb: '#1E5E3F',     // Raspberry Pi board only
  copper: '#C9A15A',
  silk: '#F2F2EE',
};

/* ───────────────────────────── math + easing ───────────────────────────── */
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
/** normalised progress of t inside [a, b], clamped to 0..1 */
export const range = (t, a, b) => clamp((t - a) / (b - a));
export const smooth = (x) => { x = clamp(x); return x * x * (3 - 2 * x); };
export const smoother = (x) => { x = clamp(x); return x * x * x * (x * (x * 6 - 15) + 10); };
export const easeOutCubic = (x) => 1 - Math.pow(1 - clamp(x), 3);
export const easeInCubic = (x) => Math.pow(clamp(x), 3);
export const easeOutExpo = (x) => (x >= 1 ? 1 : 1 - Math.pow(2, -10 * clamp(x)));
export const easeOutBack = (x, s = 1.70158) => { x = clamp(x) - 1; return 1 + (s + 1) * x * x * x + s * x * x; };
export const damp = (a, b, lambda, dt) => lerp(a, b, 1 - Math.exp(-lambda * dt));
/** deterministic PRNG so layouts are identical every load */
export function rng(seed = 1) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
export const V3 = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const asV3 = (p) => (Array.isArray(p) ? new THREE.Vector3(p[0], p[1], p[2]) : p);

/* ───────────────────────────── materials (cached, shared) ───────────────────────────── */
const cache = new Map();
const cached = (key, make) => { let m = cache.get(key); if (!m) { m = make(); cache.set(key, m); } return m; };
export const mat = {
  matte: (color = PAL.card, rough = 0.72) => cached(`matte|${color}|${rough}`, () => new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0 })),
  satin: (color = PAL.card, rough = 0.42, metalness = 0.12) => cached(`satin|${color}|${rough}|${metalness}`, () => new THREE.MeshStandardMaterial({ color, roughness: rough, metalness })),
  metal: (color = PAL.alloy, rough = 0.34) => cached(`metal|${color}|${rough}`, () => new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 1 })),
  /** frosted-glass look that stays cheap: transparent clearcoat, no transmission pass */
  glass: (opacity = 0.22, tint = '#FFFFFF') => cached(`glass|${opacity}|${tint}`, () => new THREE.MeshPhysicalMaterial({ color: tint, transparent: true, opacity, roughness: 0.08, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.06, envMapIntensity: 1.1, depthWrite: false })),
  emissive: (color = PAL.volt, intensity = 0.9) => cached(`emi|${color}|${intensity}`, () => new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: intensity, roughness: 0.45, metalness: 0 })),
  basic: (color = PAL.ink, opacity = 1) => cached(`basic|${color}|${opacity}`, () => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 })),
  paper: () => mat.matte(PAL.paper, 0.9),
  card: () => mat.matte(PAL.card, 0.6),
  ink: () => mat.satin(PAL.ink, 0.5, 0.2),
  volt: () => mat.emissive(PAL.volt, 0.55),
  ember: () => mat.emissive(PAL.ember, 0.4),
  alloy: () => mat.metal(PAL.alloy, 0.34),
  pcb: () => mat.satin(PAL.pcb, 0.55, 0.05),
  copper: () => mat.metal(PAL.copper, 0.3),
};

/* ───────────────────────────── shapes ───────────────────────────── */
/** apply cast/receive shadow flags to every mesh below obj */
export function shade(obj, cast = true, receive = true) { obj.traverse((o) => { if (o.isMesh || o.isInstancedMesh) { o.castShadow = cast; o.receiveShadow = receive; } }); return obj; }
/** rounded box: w,h,d full sizes; r corner radius */
export function rbox(w, h, d, r = 0.05, material = mat.card(), segments = 3) {
  const rr = Math.max(0.0005, Math.min(r, w / 2 - 1e-4, h / 2 - 1e-4, d / 2 - 1e-4));
  return shade(new THREE.Mesh(new RoundedBoxGeometry(w, h, d, segments, rr), material));
}
export const box = (w, h, d, material = mat.card()) => shade(new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material));
export const cyl = (rTop, rBottom, h, material = mat.card(), seg = 48) => shade(new THREE.Mesh(new THREE.CylinderGeometry(rTop, rBottom, h, seg), material));
export const sphere = (r, material = mat.card(), seg = 40) => shade(new THREE.Mesh(new THREE.SphereGeometry(r, seg, Math.ceil(seg * 0.6)), material));
export const plane = (w, h, material = mat.card()) => shade(new THREE.Mesh(new THREE.PlaneGeometry(w, h), material), false, true);
export const ring = (radius, tube = 0.02, material = mat.ink(), seg = 96) => shade(new THREE.Mesh(new THREE.TorusGeometry(radius, tube, 12, seg), material), false, false);
export const at = (obj, x = 0, y = 0, z = 0) => { obj.position.set(x, y, z); return obj; };
export const group = (...children) => { const g = new THREE.Group(); children.forEach((c) => c && g.add(c)); return g; };
/** smooth curve through points (arrays or Vector3) */
export const curve = (points, closed = false, tension = 0.5) => new THREE.CatmullRomCurve3(points.map(asV3), closed, 'catmullrom', tension);
/** a pipe through points. mesh.userData.curve holds the CatmullRomCurve3 (use curve.getPointAt(u) to ride along it) */
export function tube(points, radius = 0.03, material = mat.ink(), { segments = 96, radial = 10, closed = false } = {}) {
  const c = curve(points, closed);
  const m = new THREE.Mesh(new THREE.TubeGeometry(c, segments, radius, radial, closed), material);
  m.userData.curve = c;
  return shade(m, true, false);
}
/** thin straight or curved line as a flat ribbon-free tube (cheap, always visible on light ground) */
export const line = (points, color = PAL.ink, radius = 0.012, opacity = 1) => tube(points, radius, mat.basic(color, opacity), { segments: Math.max(8, points.length * 12), radial: 6 });

/* ───────────────────────────── instanced dots ───────────────────────────── */
const _m4 = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _s = new THREE.Vector3();
const _p = new THREE.Vector3();
const _c = new THREE.Color();
/** many small spheres in one draw call. Set each with setDot(). Colour per instance with setDotColor(). */
export function dots(count, radius = 0.05, material = new THREE.MeshStandardMaterial({ color: '#FFFFFF', roughness: 0.5, metalness: 0 }), seg = 12) {
  const m = new THREE.InstancedMesh(new THREE.SphereGeometry(radius, seg, Math.max(6, seg - 4)), material, count);
  m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  m.castShadow = true; m.frustumCulled = false;
  for (let i = 0; i < count; i++) { setDot(m, i, 0, 0, 0, 1); setDotColor(m, i, PAL.ink); }
  return m;
}
export function setDot(mesh, i, x, y, z, scale = 1) { _p.set(x, y, z); _s.setScalar(scale); _m4.compose(_p, _q.identity(), _s); mesh.setMatrixAt(i, _m4); mesh.instanceMatrix.needsUpdate = true; }
export function setDotColor(mesh, i, color) { _c.set(color); mesh.setColorAt(i, _c); if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true; }

/* ───────────────────────────── text + glow ───────────────────────────── */
export const billboards = new Set();      // label meshes that always face the camera (the director updates them)
const labels = new Set();                  // all labels, so they can be redrawn once fonts are ready
let fontsReady = false;
export function markFontsReady() { fontsReady = true; labels.forEach((m) => m.userData.redraw()); }

/**
 * Crisp 3D text. `size` is the world height of ONE line. Returns a Mesh (a textured plane).
 *   label('range_km', { size: 0.3, mono: true, color: PAL.ink, align: 'left', billboard: true })
 * Update later with mesh.userData.setText('new text') and mesh.userData.setColor('#hex'). Opacity: mesh.material.opacity.
 * Fade a whole label group by traversing and setting material.opacity (labels own their materials).
 */
export function label(text, { size = 0.4, color = PAL.ink, weight = 600, mono = false, align = 'center', lineHeight = 1.18, letterSpacing = 0, billboard = false, opacity = 1, depthTest = true, bg = null, pad = 0.14, radius = 0.22 } = {}) {
  const family = mono ? '"JetBrains Mono", ui-monospace, monospace' : '"Inter Tight", system-ui, sans-serif';
  const state = { text: String(text), color };
  const canvas = document.createElement('canvas');
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8; tex.minFilter = THREE.LinearMipmapLinearFilter;
  const material = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity, depthWrite: false, depthTest, toneMapped: false, fog: false });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), material);
  mesh.renderOrder = 10;
  const F = 112; // font px used for rasterising (world size comes from `size`)
  function draw() {
    const lines = state.text.split('\n');
    const ctx = canvas.getContext('2d');
    ctx.font = `${weight} ${F}px ${family}`;
    if ('letterSpacing' in ctx) ctx.letterSpacing = `${letterSpacing * F}px`;
    const widths = lines.map((l) => ctx.measureText(l).width);
    const padPx = bg ? pad * F * 1.6 : F * 0.12;
    const w = Math.ceil(Math.max(...widths, 4) + padPx * 2);
    const lh = F * lineHeight;
    const h = Math.ceil(lines.length * lh + padPx * 2 - (lh - F));
    canvas.width = w; canvas.height = h;
    const c2 = canvas.getContext('2d');
    c2.font = `${weight} ${F}px ${family}`;
    if ('letterSpacing' in c2) c2.letterSpacing = `${letterSpacing * F}px`;
    c2.textBaseline = 'alphabetic';
    if (bg) { c2.fillStyle = bg; const rr = radius * F * 1.6; c2.beginPath(); c2.roundRect(0, 0, w, h, rr); c2.fill(); }
    c2.fillStyle = state.color;
    lines.forEach((l, i) => {
      const y = padPx + F * 0.82 + i * lh;
      let x = padPx;
      if (align === 'center') x = (w - widths[i]) / 2; else if (align === 'right') x = w - padPx - widths[i];
      c2.fillText(l, x, y);
    });
    tex.needsUpdate = true;
    const worldH = (h / F) * size;
    mesh.geometry.dispose();
    mesh.geometry = new THREE.PlaneGeometry((w / h) * worldH, worldH);
    // anchor: left aligned text grows to the right from the origin, right aligned to the left
    if (align === 'left') mesh.geometry.translate((w / h) * worldH * 0.5, 0, 0);
    else if (align === 'right') mesh.geometry.translate(-(w / h) * worldH * 0.5, 0, 0);
    mesh.userData.size = { w: (w / h) * worldH, h: worldH };
  }
  mesh.userData.redraw = draw;
  mesh.userData.setText = (t) => { if (t !== state.text) { state.text = String(t); draw(); } };
  mesh.userData.setColor = (c) => { state.color = c; draw(); };
  draw();
  labels.add(mesh);
  if (billboard) billboards.add(mesh);
  return mesh;
}

let _glowTex = null;
function glowTexture() {
  if (_glowTex) return _glowTex;
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'); const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, 'rgba(255,255,255,1)'); grd.addColorStop(0.35, 'rgba(255,255,255,0.45)'); grd.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 128, 128);
  _glowTex = new THREE.CanvasTexture(c); _glowTex.colorSpace = THREE.SRGBColorSpace;
  return _glowTex;
}
/** soft round halo sprite (billboards by itself). size is world diameter. */
export function glow(color = PAL.volt, size = 1.2, opacity = 0.55) {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), color, transparent: true, opacity, depthWrite: false, fog: false }));
  s.scale.set(size, size, 1); s.renderOrder = 5;
  return s;
}
/** soft contact shadow blob on the ground under a floating object: a cheap, always-pretty depth cue */
export function blobShadow(radius = 1, opacity = 0.22) {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'); const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, `rgba(40,34,26,${opacity})`); grd.addColorStop(1, 'rgba(40,34,26,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(radius * 2, radius * 2), new THREE.MeshBasicMaterial({ map: t, transparent: true, depthWrite: false, toneMapped: false }));
  m.rotation.x = -Math.PI / 2; m.position.y = 0.004; m.renderOrder = 1;
  return m;
}

/* ───────────────────────────── scene helpers ───────────────────────────── */
/** walk obj and set every material's opacity (clones nothing: only pass objects that own their materials) */
export function setOpacity(obj, o) { obj.traverse((n) => { if (n.material) { const ms = Array.isArray(n.material) ? n.material : [n.material]; ms.forEach((m) => { if (m.userData.baseOpacity === undefined) m.userData.baseOpacity = m.opacity; m.transparent = true; m.opacity = m.userData.baseOpacity * o; }); } }); }
/** place objects on a circle/arc. returns array of {x,z,angle} */
export function arc(n, radius, from = 0, to = Math.PI * 2, y = 0) { const out = []; for (let i = 0; i < n; i++) { const a = n === 1 ? (from + to) / 2 : from + ((to - from) * i) / (n - 1); out.push({ x: Math.cos(a) * radius, y, z: Math.sin(a) * radius, angle: a }); } return out; }
export function disposeTree(obj) { obj.traverse((n) => { if (n.geometry) n.geometry.dispose(); }); }
export { THREE };
