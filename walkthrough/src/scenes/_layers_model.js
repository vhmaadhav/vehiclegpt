// Pure data + motion model for chapter s2 (Four layers). No three.js in here.
// Every count below is DERIVED from FACTS (no literal numbers for counts), so the dots cannot drift from the evidence.
import { FACTS } from '../facts.js';

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const range = (t, a, b) => clamp((t - a) / (b - a));
const smooth = (x) => { x = clamp(x); return x * x * (3 - 2 * x); };
const lerp = (a, b, t) => a + (b - a) * t;
function rng(seed = 1) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

/* ───────────── layout + timeline constants (local coordinates, metres) ───────────── */
export const GX = [-8.4, -2.8, 2.8, 8.4];        // gate planes along +X
export const TK = [0.20, 0.35, 0.50, 0.675];     // dot clock (tau) at which a dot crosses gate k
export const BONUS = 0.03;                       // fast-lane time advance (the lane is quicker than the full path)
export const LAG = [0.012, 0.11];                // how far (in t) the cohort trails the query orb
export const RIVER_Y = 2.05;                     // river centre line height
export const HOLD_LEAD = 0.012;                  // held-back dots resolve a hair before the gate plane
export const LANE_Y = 0.3;                       // fast lane height (under the L3 frame)
// final tally sheet: 28 x 22 = 616 slots, standing behind the exit line
export const SHEET = { cx: 11.45, cy: 2.3, z: -0.85, cols: 28, rows: 22, pitch: 0.112 };

/** Dot states */
export const ST = { U: 0, X: 1, G: 2, E: 3 };    // unscored (before L0), exact, safe miss, silent-wrong

/* ───────────── monotone cubic (PCHIP) so the cohort never doubles back ───────────── */
function pchip(xs, ys) {
  const n = xs.length, h = [], d = [], m = new Array(n);
  for (let i = 0; i < n - 1; i++) { h[i] = xs[i + 1] - xs[i]; d[i] = (ys[i + 1] - ys[i]) / h[i]; }
  m[0] = d[0]; m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) m[i] = 0;
    else { const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1]; m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]); }
  }
  return (x) => {
    if (x <= xs[0]) return ys[0] + m[0] * (x - xs[0]);
    if (x >= xs[n - 1]) return ys[n - 1] + m[n - 1] * (x - xs[n - 1]);
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid; }
    const s = (x - xs[lo]) / h[lo], s2 = s * s, s3 = s2 * s;
    return (2 * s3 - 3 * s2 + 1) * ys[lo] + (s3 - 2 * s2 + s) * h[lo] * m[lo] + (-2 * s3 + 3 * s2) * ys[hi] + (s3 - s2) * h[lo] * m[hi];
  };
}
const xKeysT = [0], xKeysX = [-11.0];
GX.forEach((gx, k) => { xKeysT.push(TK[k] - 0.03, TK[k], TK[k] + 0.03); xKeysX.push(gx - 0.45, gx, gx + 0.45); });
xKeysT.push(1.0 + BONUS); xKeysX.push(11.0);   // the orb's clock runs BONUS ahead after the fast lane
/** the river's spine: x as a function of the dot clock. Slow through every gate, quick in between. */
export const X = pchip(xKeysT, xKeysX);

/* ───────────── the cohort: who is what, at every stage ───────────── */
export function designCohort(seed = 616) {
  const L = FACTS.layers, N = FACTS.cohort.n;
  const e = L.map((l) => l.silentWrong), x = L.map((l) => l.exact);
  const g0 = N - e[0] - x[0];
  // Minimal, nested transitions (ember sets: E0 > E1 > E2 > E3):
  const nB = e[0] - e[1];            // L1: confident-wrong held back -> safe miss
  const nE = x[0] - x[1];            // L1: a few exact answers are held back too (the gate's cost) -> safe miss
  const nC = e[1] - e[2];            // L2: typed checks stop the wrong calls -> correct clarify/abstain (exact)
  const nD = e[2] - e[3];            // L3: one more wrong call becomes exact
  const nF = x[3] - x[2] - nD;       // L3: safe misses answered exactly
  const nA = e[3];                   // stays confidently wrong
  const nH = x[0] - nE;              // exact all the way
  const nG = g0 - nF;                // safe miss all the way
  if (x[2] - x[1] !== nC || [nB, nE, nC, nD, nF, nA, nH, nG].some((v) => v < 0)) throw new Error('layer facts are not nested-consistent');

  const r = rng(seed);
  const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  const ids = shuffle([...Array(N).keys()]);
  let p = 0; const take = (n) => ids.slice(p, (p += n));
  // [pre-L0 state, state after L0, L1, L2, L3]
  const classes = [
    ['a', nA, ST.E, [ST.E, ST.E, ST.E, ST.E]],
    ['b', nB, ST.E, [ST.E, ST.G, ST.G, ST.G]],
    ['c', nC, ST.E, [ST.E, ST.E, ST.X, ST.X]],
    ['d', nD, ST.E, [ST.E, ST.E, ST.E, ST.X]],
    ['e', nE, ST.U, [ST.X, ST.G, ST.G, ST.G]],
    ['f', nF, ST.U, [ST.G, ST.G, ST.G, ST.X]],
    ['g', nG, ST.U, [ST.G, ST.G, ST.G, ST.G]],
    ['h', nH, ST.U, [ST.X, ST.X, ST.X, ST.X]],
  ];
  const pre = new Uint8Array(N), st = [0, 1, 2, 3].map(() => new Uint8Array(N));
  const cls = new Array(N);
  const held = new Uint8Array(N), fast = new Uint8Array(N);
  const members = {};
  classes.forEach(([name, n, p0, seq]) => {
    members[name] = take(n);
    members[name].forEach((i) => { cls[i] = name; pre[i] = p0; seq.forEach((s, k) => { st[k][i] = s; }); });
  });
  members.b.forEach((i) => { held[i] = 1; });
  members.e.forEach((i) => { held[i] = 1; });
  // router fast lane: dots that are exact throughout (a bypass is only ever a correct answer)
  members.h.slice(0, FACTS.shipped.routerBypasses).forEach((i) => { fast[i] = 1; });

  // cross-section slots (sunflower disc). Ember dots sit toward the rim so the eye finds them.
  const ranks = shuffle([...Array(N).keys()]);
  const outerPool = ranks.filter((k) => k >= N * 0.42);
  const e0Ids = ids.filter((i) => pre[i] === ST.E);
  const rankOf = new Int32Array(N), used = new Set();
  e0Ids.forEach((i) => { const k = outerPool.pop(); rankOf[i] = k; used.add(k); });
  const restRanks = shuffle(ranks.filter((k) => !used.has(k)));
  let ri = 0;
  ids.forEach((i) => { if (pre[i] !== ST.E) rankOf[i] = restRanks[ri++]; });
  const rho = new Float32Array(N), th = new Float32Array(N), lag = new Float32Array(N), jx = new Float32Array(N), jy = new Float32Array(N), jz = new Float32Array(N);
  const side = new Float32Array(N), laneY = new Float32Array(N), laneZ = new Float32Array(N), slot = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    const k = rankOf[i];
    rho[i] = Math.sqrt((k + 0.5) / N); th[i] = k * 2.399963229728653;
    lag[i] = lerp(LAG[0], LAG[1], Math.pow(r(), 1.1));
    jx[i] = r() * 2 - 1; jy[i] = r() * 2 - 1; jz[i] = r() * 2 - 1;
    side[i] = r() < 0.5 ? -1 : 1;
    laneY[i] = LANE_Y - 0.06 + r() * 0.14; laneZ[i] = (r() * 2 - 1) * 0.36;
  }
  // final sheet: exact first, then safe misses, then silent-wrong; inside a group the earlier dots take earlier slots
  const order = [...Array(N).keys()].sort((a, b) => {
    const ra = st[3][a] === ST.X ? 0 : st[3][a] === ST.G ? 1 : 2, rb = st[3][b] === ST.X ? 0 : st[3][b] === ST.G ? 1 : 2;
    return ra - rb || lag[a] - lag[b] || a - b;
  });
  order.forEach((i, s) => { slot[i] = s; });

  return { N, pre, st, cls, held, fast, rho, th, lag, jx, jy, jz, side, laneY, laneZ, slot, members, sizes: { nA, nB, nC, nD, nE, nF, nG, nH } };
}

/** counts straight from the state arrays (what the 3D counters sum) */
export function stageCounts(m, k) {
  let exact = 0, silentWrong = 0, safeMiss = 0;
  for (let i = 0; i < m.N; i++) { const s = m.st[k][i]; if (s === ST.X) exact++; else if (s === ST.E) silentWrong++; else if (s === ST.G) safeMiss++; }
  return { exact, silentWrong, safeMiss };
}

/* ───────────── motion ───────────── */
const pinchAt = (x) => { let d = 9; for (let k = 0; k < 4; k++) d = Math.min(d, Math.abs(x - GX[k])); return Math.exp(-((d / 0.95) ** 2)); };
export const swellAt = (x) => 0.55 * smooth(range(-x, 10.4, 12.6));
export const riverY = (x) => RIVER_Y + 0.08 * Math.sin(0.6 * x + 0.7) * (1 - pinchAt(x));
export const riverZ = (x) => 0.3 * Math.sin(0.42 * x + 1.1) * (1 - pinchAt(x));
const radAt = (x) => 0.78 * (1 - 0.3 * pinchAt(x)) + swellAt(x);

export const fastBonus = (tau) => BONUS * smooth(range(tau, TK[3] - 0.085, TK[3] - 0.015));
const laneFactor = (tau) => smooth(range(tau, TK[3] - 0.095, TK[3] - 0.04)) * (1 - smooth(range(tau, TK[3] + 0.02, TK[3] + 0.075)));
/** fast dots stay low in the lane until they rise into their slot in the tally sheet */
const laneHold = (tau) => smooth(range(tau, TK[3] - 0.095, TK[3] - 0.04));
const holdBump = (tau) => smooth(range(tau, TK[1] - 0.04, TK[1] - 0.012)) * (1 - smooth(range(tau, TK[1] + 0.025, TK[1] + 0.07)));
export const resolveAt = (m, i, k) => TK[k] - (k === 1 && m.held[i] ? HOLD_LEAD : 0);

/** where the query orb is at scroll progress t (it takes the fast lane at L3) */
export function orbAt(t, out = [0, 0, 0]) {
  const te = t + fastBonus(t);
  const x = X(te);
  const lf = laneFactor(t);
  const intro = smooth(range(t, 0, 0.14)), outro = smooth(range(t, 0.84, 1.0));
  const yRiver = lerp(lerp(1.5, riverY(x), intro), 1.5, outro);
  out[0] = x; out[1] = lerp(yRiver, LANE_Y + 0.08, lf); out[2] = lerp(riverZ(x) * 0.4, 0, lf) * (1 - outro);
  return out;
}

/**
 * Evaluate every dot at scroll progress t.
 * out.pos (N*3), out.scale (N), out.col (N: 0..3 state to draw), out.flash (N), out.stage (N: gates passed 0..4), out.from (N: state before the last gate)
 * counts[k] = {exact, silentWrong} of the dots that have passed gate k so far (summed from the arrays).
 */
export function evalDots(m, t, time, out) {
  const N = m.N;
  const counts = out.counts, fire = out.fire, emberFire = out.emberFire;
  for (let k = 0; k < 4; k++) { counts[k].exact = 0; counts[k].silentWrong = 0; fire[k] = 0; emberFire[k] = 0; out.passed[k] = 0; }
  out.fastLaneNow = 0; out.fastPassed = 0; out.fastWrong = 0;
  for (let i = 0; i < N; i++) {
    const tau = t - m.lag[i];
    const fast = m.fast[i] === 1;
    const tc = fast ? tau + fastBonus(tau) : tau;       // the clock that decides which gates have been crossed
    // stage
    let stage = 0;
    for (let k = 0; k < 4; k++) if (tc >= resolveAt(m, i, k)) stage = k + 1;
    for (let k = 0; k < stage; k++) { out.passed[k]++; const s = m.st[k][i]; if (s === ST.X) counts[k].exact++; else if (s === ST.E) counts[k].silentWrong++; }
    const state = stage === 0 ? m.pre[i] : m.st[stage - 1][i];
    const before = stage === 0 ? m.pre[i] : (stage === 1 ? m.pre[i] : m.st[stage - 2][i]);
    out.col[i] = state; out.stage[i] = stage; out.from[i] = before;
    if (fast && stage === 4) { out.fastPassed++; if (state !== ST.X) out.fastWrong++; }
    // flash
    let flash = 0;
    out.age[i] = -1;
    if (stage > 0) {
      const u = tc - resolveAt(m, i, stage - 1);
      out.age[i] = u;
      const changed = state !== before;
      if (changed && u >= 0) { flash = Math.exp(-u / 0.016) * smooth(range(u, 0, 0.0035)); fire[stage - 1] += flash; if (before === ST.E) emberFire[stage - 1] += flash; }
    }
    out.flash[i] = flash;
    // position
    let stall = 0, bump = 0;
    if (m.held[i]) { bump = holdBump(tc); stall = 0.018 * bump; }
    const tp = tc - stall;
    const x0 = X(tp);
    const rho = m.rho[i];
    const th = m.th[i] + 5.0 * (1.25 - 0.7 * rho) * tp;
    const swell = swellAt(x0), rad = radAt(x0);
    let px = x0 + m.jx[i] * (0.1 + 0.45 * swell);
    let py = riverY(x0) + rad * 0.78 * rho * Math.sin(th) + m.jy[i] * 0.22 * swell + 0.02 * Math.sin(time * 1.1 + i * 1.7);
    let pz = riverZ(x0) + rad * 1.05 * rho * Math.cos(th) + m.jz[i] * 0.25 * swell + 0.02 * Math.cos(time * 0.9 + i * 2.3);
    if (bump > 0) pz += m.side[i] * 2.25 * bump;
    if (fast) {
      const lf = laneHold(tau);
      if (lf > 0) { py = lerp(py, m.laneY[i], lf); pz = lerp(pz, m.laneZ[i], lf); out.fastLaneNow += lf > 0.5 ? 1 : 0; }
    }
    // settle into the final tally sheet
    let sc = state === ST.E ? 1.35 : 1.0;
    const ff = smooth(range(tc, TK[3] + 0.015, TK[3] + 0.06));
    if (ff > 0) {
      const s = m.slot[i], col = s % SHEET.cols, row = Math.floor(s / SHEET.cols);
      const sx = SHEET.cx + (col - (SHEET.cols - 1) / 2) * SHEET.pitch + 0.004 * Math.sin(time * 0.9 + i);
      const sy = SHEET.cy + ((SHEET.rows - 1) / 2 - row) * SHEET.pitch;
      px = lerp(px, sx, ff); py = lerp(py, sy, ff); pz = lerp(pz, SHEET.z, ff);
      sc *= lerp(1, state === ST.E ? 0.95 : 0.8, ff);
    }
    sc *= 1 + (before === ST.E && state !== ST.E ? 1.5 : 0.85) * flash;
    out.pos[i * 3] = px; out.pos[i * 3 + 1] = py; out.pos[i * 3 + 2] = pz; out.scale[i] = sc;
  }
  return out;
}

export function makeEvalBuffers(N) {
  return {
    pos: new Float32Array(N * 3), scale: new Float32Array(N), col: new Uint8Array(N), flash: new Float32Array(N), age: new Float32Array(N), stage: new Uint8Array(N), from: new Uint8Array(N),
    counts: [0, 1, 2, 3].map(() => ({ exact: 0, silentWrong: 0 })), fire: [0, 0, 0, 0], emberFire: [0, 0, 0, 0], passed: [0, 0, 0, 0], fastLaneNow: 0, fastPassed: 0, fastWrong: 0,
  };
}
