// Packet streams for chapter s1: seven lanes (one per vehicle data source) that run
//   port -> curved tube -> ingest cell (normalise into columns) -> raw slab -> U-turn (compress) -> rollup slab.
// Every dot sits on a per-lane lattice that slides along the lane. Lattice spacings are multiples of one column pitch P,
// so once inside the cell every lane's dots line up in the same columns. Rollups are made by pulling the dots of one
// time window together while they turn the corner, then showing one larger dot (1-minute rollup).
import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { PAL, mat, dots, glow, range, smooth, lerp, rng, shade } from '../core/kit.js';
import { NL, Y_L, X_C0, laneZ, srcZ, portX, PORT_Y, RU, Y0, Y1, XR0, XL1 } from './_capture_const.js';

export const P = 0.36;               // column pitch
const OM1 = 4 * P;                   // one rollup window (illustrative)
const WI = 108 * P;                  // lattice period (multiple of every spacing below)
const K = 200;                       // samples in each tube lookup table

// path of a lane after the cell entry, measured as q (arc length from the entry wall)
const L0 = XR0 - X_C0;
const LU = Math.PI * RU;
const L1 = XR0 - XL1;
const Q_U1 = L0, Q_T1 = L0 + LU, Q_END = L0 + LU + L1;
const ZC = 2.8;
const Z1a = Q_U1 - 0.6, Z1b = Z1a + ZC;

const tmp = { x: 0, y: 0 };
function pathXY(q, o) {
  if (q <= Q_U1) { o.x = X_C0 + q; o.y = Y0; }
  else if (q <= Q_T1) { const a = (q - Q_U1) / RU; o.x = XR0 + RU * Math.sin(a); o.y = Y0 - RU + RU * Math.cos(a); }
  else { o.x = XR0 - (q - Q_T1); o.y = Y1; }
}
/** the same path as a polyline, for the hairline guides drawn in the slabs */
export function guidePoints(z) {
  const pts = [];
  const push = (q) => { pathXY(q, tmp); pts.push(new THREE.Vector3(tmp.x, tmp.y, z)); };
  push(0); push(Q_U1);
  for (let k = 1; k <= 14; k++) push(Q_U1 + (LU * k) / 14);
  push(Q_END);
  return pts;
}

/** per-protocol rhythm. spacing D is in column pitches P; r is the raw packet radius; f stretches the tube speed */
const SPEC = [
  { id: 'can',    D: 0.5 * P, r: 0.030, f: 1.5,  shape: 'dot',   col: PAL.ink2 },   // dense, fast, tiny
  { id: 'someip', D: 2 * P,   r: 0.056, f: 1.0,  shape: 'dot',   col: PAL.ink },    // medium
  { id: 'uds',    D: P,       r: 0.048, f: 1.0,  shape: 'burst', col: PAL.steel },  // bursts of three
  { id: 'vhal',   D: 3 * P,   r: 0.054, f: 0.85, shape: 'dot',   col: PAL.ink2 },   // steady
  { id: 'qnx',    D: 4 * P,   r: 0.046, f: 1.0,  shape: 'line',  col: PAL.alloy },  // log lines
  { id: 'adas',   D: 12 * P,  r: 0.075, f: 1.2,  shape: 'flash', col: PAL.ink },    // rare event flashes
  { id: 'camera', D: 6 * P,   r: 0.04,  f: 1.0,  shape: 'tick',  col: PAL.steel },  // metadata tick only: no pixels
];

const RN = 0.044;                    // every normalised packet shares one size: tidy rows

function laneCurve(i) {
  const p0 = new THREE.Vector3(portX(i), PORT_Y, srcZ(i));
  const e = new THREE.Vector3(X_C0, Y_L, laneZ(i));
  const pts = [
    p0,
    new THREE.Vector3(p0.x + 0.9, PORT_Y + 0.02, p0.z),
    new THREE.Vector3(lerp(p0.x, e.x, 0.5), lerp(PORT_Y, Y_L, 0.45), lerp(p0.z, e.z, 0.62)),
    new THREE.Vector3(e.x - 1.2, Y_L, e.z),
    e,
  ];
  return new THREE.CatmullRomCurve3(pts, false, 'centripetal');
}

export function createStreams(ctx, root) {
  const low = ctx.quality === 'low';
  const lanes = [];
  const geos = [];
  for (let i = 0; i < NL; i++) {
    const spec = { ...SPEC[i] };
    if (low && spec.id === 'can') spec.D = P;
    const c = laneCurve(i);
    const Lt = c.getLength();
    const sp = c.getSpacedPoints(K);
    const lut = new Float32Array((K + 1) * 3);
    sp.forEach((p, j) => { lut[j * 3] = p.x; lut[j * 3 + 1] = p.y; lut[j * 3 + 2] = p.z; });
    geos.push(new THREE.TubeGeometry(c, 110, 0.016, 8, false));
    lanes.push({ i, spec, Lt, lut, f: spec.f, a: Lt / spec.f + 0.8, z: laneZ(i), dots: [], roll: [], col: new THREE.Color(spec.col), rawCol: new THREE.Color(spec.col).lerp(new THREE.Color('#9FA2A8'), 0.45) });
  }
  // the seven tubes are one merged mesh
  const tubes = shade(new THREE.Mesh(mergeGeometries(geos), mat.matte('#D2CFC9', 0.5)), true, false);
  root.add(tubes);

  // lattice dots + rollup windows
  let nDots = 0, nRoll = 0;
  lanes.forEach((L) => {
    const r = rng(310 + L.i * 17);
    const ms = [];
    const { spec } = L;
    if (spec.shape === 'burst') { for (let g = 0; g < WI / (9 * P); g++) for (let n = 0; n < 3; n++) ms.push(g * 9 * P + n * P); }
    else { for (let k = 0; k < WI / spec.D - 1e-6; k++) ms.push(k * spec.D); }
    const counts = new Map();
    ms.forEach((m) => {
      const w1 = Math.floor(m / OM1 + 1e-9);
      counts.set(w1, (counts.get(w1) || 0) + 1);
      const amp = spec.id === 'can' ? 0.05 : 0.1;
      L.dots.push({ m, w1, off1: (w1 + 0.5) * OM1 - m, thr: spec.shape === 'burst' ? rng(900 + Math.floor(m / (9 * P)) + L.i * 31)() : r(), jq: (r() - 0.5) * Math.min(0.4, spec.D * 0.8), jy: (r() - 0.5) * amp, jz: (r() - 0.5) * amp, js: 0.8 + 0.55 * r(), idx: nDots++ });
    });
    counts.forEach((n, w1) => { L.roll.push({ w1, m1: (w1 + 0.5) * OM1, n, thr: r(), idx: nRoll++ }); });
  });

  // one InstancedMesh for every raw packet, one for every rollup
  const dotMat = new THREE.MeshStandardMaterial({ color: '#FFFFFF', roughness: 0.42, metalness: 0.05 });
  const A = dots(nDots, 1, dotMat, 8); A.castShadow = false;
  const rollMat = new THREE.MeshStandardMaterial({ color: '#FFFFFF', roughness: 0.3, metalness: 0.12 });
  const B = dots(nRoll, 1, rollMat, 12); B.castShadow = true;
  root.add(A, B);
  const flash = glow(PAL.steel, 1.1, 0); root.add(flash);

  const M = new THREE.Matrix4(), Pv = new THREE.Vector3(), Sv = new THREE.Vector3(), Qd = new THREE.Quaternion(), Qt = new THREE.Quaternion(), X1 = new THREE.Vector3(1, 0, 0), Tv = new THREE.Vector3();
  const col = new THREE.Color(), cVolt = new THREE.Color(PAL.volt), cRoll = new THREE.Color(PAL.steel);
  const o = { x: 0, y: 0, z: 0, tx: 1, ty: 0, tz: 0, d: 0 };
  let tau = 0;

  /** position of lane L at distance q from the entry wall (q<0 = still in the tube). false = not yet out of its port */
  function lanePos(L, q, out) {
    if (q < 0) {
      const d = L.Lt + q * L.f;
      if (d < 0) return false;
      const u = Math.min(K - 1e-6, (d / L.Lt) * K), j = Math.floor(u), f = u - j, a = L.lut, b = j * 3;
      out.x = a[b] + (a[b + 3] - a[b]) * f; out.y = a[b + 1] + (a[b + 4] - a[b + 1]) * f; out.z = a[b + 2] + (a[b + 5] - a[b + 2]) * f;
      out.tx = a[b + 3] - a[b]; out.ty = a[b + 4] - a[b + 1]; out.tz = a[b + 5] - a[b + 2]; out.d = d;
      return true;
    }
    pathXY(q, tmp); out.x = tmp.x; out.y = tmp.y; out.z = L.z; out.tx = 1; out.ty = 0; out.tz = 0; out.d = L.Lt + q;
    return true;
  }
  const put = (mesh, idx, x, y, z, sx, sy, sz, qt) => { Pv.set(x, y, z); Sv.set(sx, sy, sz); M.compose(Pv, qt || Qd, Sv); mesh.setMatrixAt(idx, M); };
  const hide = (mesh, idx) => put(mesh, idx, 0, -5, 0, 0, 0, 0);
  const endFade = (q) => 1 - smooth(range(q, Q_END - 0.7, Q_END + 0.1));

  return {
    tubes,
    /** t = chapter progress. orb = the query orb in local coordinates (rollups near it light up: it is READING them) */
    update(t, dt, time, orb) {
      const ramp = smooth(range(t, 0.0, 0.3));
      const dens = lerp(0.28, 1, ramp);
      const rate = (0.55 + 0.75 * ramp) * (ctx.reduced ? 0.3 : 1);
      tau += Math.min(dt, 0.05) * rate;
      let fl = 0, flx = 0, fly = 0, flz = 0;

      for (const L of lanes) {
        const { spec } = L;
        for (const r of L.dots) {
          const q = ((r.m + tau + L.a) % WI) - L.a;
          const act = smooth(range(dens - r.thr, 0, 0.06));
          const n = smooth(range(q, 0.1, 1.8));                    // 0 = raw packet, 1 = normalised signal
          const qj = q + r.jq * (1 - n);
          const c1 = smooth(range(qj, Z1a, Z1b));                  // gathering at the sink
          const qm = qj + r.off1 * c1;
          if (act < 0.002 || !lanePos(L, qm, o)) { hide(A, r.idx); continue; }
          let sx, sy, sz, qt = Qd;
          switch (spec.shape) {
            case 'line': {
              const raw = spec.r;
              sx = lerp(raw * 3.6, RN, n); sy = sz = lerp(raw * 0.8, RN, n);
              Tv.set(o.tx, o.ty, o.tz).normalize(); Qt.setFromUnitVectors(X1, Tv); qt = Qt;
              break;
            }
            case 'flash': {
              const pulse = Math.pow(Math.max(0, 1 - o.d / 1.3), 2);
              sx = sy = sz = lerp(spec.r * (1 + 1.7 * pulse), RN * 1.15, n);
              if (pulse > fl) { fl = pulse; flx = o.x; fly = o.y; flz = o.z; }
              break;
            }
            case 'tick': sx = sz = lerp(0.015, 0.014, n); sy = lerp(0.17, 0.12, n); break;
            default: sx = sy = sz = lerp(spec.r * r.js * 0.8, spec.id === 'can' ? 0.04 : RN, n);
          }
          const k = act * (1 - smooth(range(c1, 0.8, 1.0))) * endFade(qm);
          if (k < 0.002) { hide(A, r.idx); continue; }
          put(A, r.idx, o.x, o.y + r.jy * (1 - n), o.z + r.jz * (1 - n), sx * k, sy * k, sz * k, qt);
          col.copy(L.rawCol).lerp(L.col, n);
          A.setColorAt(r.idx, col);
        }
        // 1-minute rollups: appear as the dots of a window finish gathering, then travel the lower slab
        for (const R of L.roll) {
          const qc = ((R.m1 + tau + L.a) % WI) - L.a;
          const act = smooth(range(dens - R.thr, 0, 0.06));
          const grow = smooth(range(qc, Z1a + 0.3 * ZC, Z1b + OM1 * 0.5));
          const s = (0.066 * (1 + 0.1 * Math.min(R.n - 1, 8))) * grow * act * endFade(qc);
          if (qc < 0 || s < 0.003 || !lanePos(L, qc, o)) { hide(B, R.idx); continue; }
          let hi = 0;
          if (orb) { const dx = o.x - orb.x, dy = o.y - orb.y, dz = o.z - orb.z; hi = 1 - smooth(range(Math.sqrt(dx * dx + dy * dy + dz * dz), 0.3, 1.2)); }
          const sc = s * (1 + 0.45 * hi);
          put(B, R.idx, o.x, o.y, o.z, sc, sc, sc);
          col.copy(cRoll).lerp(cVolt, hi);
          B.setColorAt(R.idx, col);
        }
      }
      A.instanceMatrix.needsUpdate = true; if (A.instanceColor) A.instanceColor.needsUpdate = true;
      B.instanceMatrix.needsUpdate = true; if (B.instanceColor) B.instanceColor.needsUpdate = true;
      flash.position.set(flx, fly, flz); flash.material.opacity = 0.55 * fl;
    },
    counts: { nDots, nRoll },
  };
}

