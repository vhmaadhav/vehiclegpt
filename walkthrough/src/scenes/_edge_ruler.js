// The latency ruler for chapter 04: 0 to 2000 ms laid on the floor, with the 2 second budget line, and pins that
// drop onto it at the measured values from FACTS.pi5. Positions are to scale (6 cm per second). Also the plaque.
import * as THREE from 'three';
import { PAL, label, range, smooth, easeOutCubic, lerp } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { Strips, Fader } from './_edge_util.js';

export const RX0 = -2, RX1 = 10;                    // x of 0 ms and 2000 ms
const MS_MAX = 2000;
export const xAt = (ms) => RX0 + (ms * (RX1 - RX0)) / MS_MAX;
export const LANE = { pooled: 4.3, routine: 5.2, demo: 6.1 };
export const TICK_Z = 7.2;
export const ORB_Z = 6.75, ORB_Y = 0.42;
const SLAB = { x0: RX0 - 0.5, x1: RX1 + 0.55, z0: 3.7, z1: 8.05, h: 0.08 };
const TOP = SLAB.h;

const std = (color, rough = 0.5, metal = 0) => new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: metal });
const basic = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity });
const CHIP = 'rgba(254,253,252,0.94)';

/** the pins: exact values from FACTS. `at` is the t where the query reaches that value (the pulse path is keyed to these). */
export function pinSpecs() {
  const P = FACTS.pi5, n = FACTS.cohort.n;
  return [
    { id: 'routineP50', ms: P.routine.p50Ms, lane: LANE.routine, text: `p50 ${P.routine.p50Ms.toFixed(2)} ms`, kind: 'p50', h: 1.2, align: 'center', at: 0.648,
      tip: { title: 'routine telemetry mix · p50', body: `${P.routine.p50Ms.toFixed(2)} ms. ${P.routine.n} routine questions, ${P.routine.bypassed} took the router fast path.` } },
    { id: 'demo', ms: P.liveDemoFastPathMs, lane: LANE.demo, text: `${P.liveDemoFastPathMs} ms`, kind: 'p50', h: 0.5, align: 'center', at: 0.656,
      tip: { title: 'live demo fast-path answer', body: `${P.liveDemoFastPathMs} ms, from the live demo run on the Pi 5.` } },
    { id: 'pooledP50', ms: P.pooled.p50Ms, lane: LANE.pooled, text: `p50 ${P.pooled.p50Ms.toFixed(2)} ms`, kind: 'p50', h: 0.8, align: 'center', at: 0.82,
      tip: { title: `all ${n} blind questions · p50`, body: `${P.pooled.p50Ms.toFixed(2)} ms end to end, measured on the Pi 5.` } },
    { id: 'pooledP95', ms: P.pooled.p95Ms, lane: LANE.pooled, text: `p95 ${P.pooled.p95Ms.toFixed(2)} ms`, kind: 'p95', h: 1.6, align: 'right', at: 0.905,
      tip: { title: `all ${n} blind questions · p95`, body: `${P.pooled.p95Ms.toFixed(2)} ms end to end. Inside the 2 second budget.` } },
    { id: 'routineP95', ms: P.routine.p95Ms, lane: LANE.routine, text: `p95 ${P.routine.p95Ms.toFixed(2)} ms`, kind: 'p95', h: 3.1, align: 'right', at: 0.925,
      tip: { title: 'routine telemetry mix · p95', body: `${P.routine.p95Ms.toFixed(2)} ms. Inside the 2 second budget.` } },
  ];
}

export function makeRuler(ctx) {
  const P = FACTS.pi5;
  const g = new THREE.Group();
  const fader = new Fader();
  const base = new THREE.Group(); g.add(base);       // slab, ticks, captions, gate: fades in as one

  /* slab with a hairline border, 100 ms ticks, 500 ms ticks + gridlines, lane baselines */
  const sw = SLAB.x1 - SLAB.x0, sd = SLAB.z1 - SLAB.z0;
  const slab = new THREE.Mesh(new THREE.BoxGeometry(sw, SLAB.h, sd), std('#FEFDFC', 0.55));
  slab.position.set((SLAB.x0 + SLAB.x1) / 2, SLAB.h / 2, (SLAB.z0 + SLAB.z1) / 2); slab.castShadow = true; slab.receiveShadow = true;
  base.add(slab);
  const light = new Strips(0.003), ink = new Strips(0.004);
  light.rect((SLAB.x0 + SLAB.x1) / 2, (SLAB.z0 + SLAB.z1) / 2, sw - 0.14, sd - 0.14, 0.014);
  Object.values(LANE).forEach((z) => light.seg(RX0, z, RX1, z, 0.016));
  for (let k = 0; k <= 4; k++) light.seg(xAt(k * 500), SLAB.z0 + 0.1, xAt(k * 500), TICK_Z, 0.012);
  for (let k = 0; k <= 20; k++) ink.seg(xAt(k * 100), TICK_Z, xAt(k * 100), TICK_Z + (k % 5 === 0 ? 0.36 : 0.18), k % 5 === 0 ? 0.034 : 0.02);
  ink.seg(RX0, TICK_Z, RX1, TICK_Z, 0.022);
  const lightM = light.mesh(basic('#D2D1CD'), TOP + 0.003), inkM = ink.mesh(basic(PAL.ink), TOP + 0.004);
  base.add(lightM, inkM);
  ['0', '500', '1000', '1500', '2000 ms'].forEach((s, k) => {
    const l = label(s, { size: 0.32, mono: true, weight: 500, color: PAL.muted, billboard: true }); l.position.set(xAt(k * 500) + (k === 4 ? 0.28 : 0), 0.3, TICK_Z + 0.78); base.add(l);
  });
  const caption = (text, lane) => { const l = label(text, { size: 0.34, mono: false, weight: 600, color: PAL.ink2, align: 'left', billboard: true }); l.position.set(RX0 + 1.6, 0.34, lane - 0.02); base.add(l); return l; };
  const capA = caption(`all ${FACTS.cohort.n} blind questions end to end`, LANE.pooled);
  const capB = caption('routine telemetry mix', LANE.routine);
  const capC = caption('live demo fast-path answer', LANE.demo);

  /* the 2 second budget: a crisp ink line, a glass gate, a flag with the words */
  const gate = new THREE.Group(); gate.position.set(RX1, 0, 0); base.add(gate);
  const zc = (SLAB.z0 + SLAB.z1) / 2, zlen = sd - 0.2;
  const line = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.012, SLAB.z1 - SLAB.z0), std(PAL.ink, 0.5)); line.position.set(0, TOP + 0.006, zc);
  const paneMat = new THREE.MeshPhysicalMaterial({ color: '#FFFFFF', transparent: true, opacity: 0.16, roughness: 0.08, clearcoat: 1, depthWrite: false });
  const pane = new THREE.Mesh(new THREE.BoxGeometry(0.02, 1.3, zlen), paneMat); pane.position.set(0, TOP + 0.65, zc);
  const rail = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.04, zlen + 0.1), std(PAL.ink, 0.45, 0.2)); rail.position.set(0, TOP + 1.3, zc); rail.castShadow = true;
  const post = (z) => { const p = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1.3, 12), std(PAL.ink, 0.45, 0.2)); p.position.set(0, TOP + 0.65, z); p.castShadow = true; return p; };
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 2.8, 8), basic(PAL.ink)); pole.position.set(0, TOP + 1.3 + 1.4, 5.2);
  const gateLabel = label('the 2 second budget', { size: 0.44, mono: false, weight: 650, color: PAL.ink, billboard: true });
  gateLabel.position.set(0, TOP + 4.3, 5.2);
  gate.add(line, pane, rail, post(SLAB.z0 + 0.1), post(SLAB.z1 - 0.1), pole, gateLabel);
  ctx.tip(pane, { title: 'The 2 second budget', body: 'The line from the brief. Every value on this ruler sits inside it.' });
  ctx.tip(slab, { title: 'Latency ruler', body: '0 to 2000 ms, to scale. Measured on the Pi 5 with the language model on-device.' });
  fader.reg(base);

  /* the elapsed line that trails the query as it rides the ruler */
  const elapsed = new THREE.Mesh(new THREE.BoxGeometry(1, 0.02, 0.05), basic(PAL.ink)); elapsed.position.set(RX0, TOP + 0.012, ORB_Z); elapsed.scale.x = 0.001;
  g.add(elapsed);

  /* pins that drop onto the ruler */
  const specs = pinSpecs();
  const pins = specs.map((s) => {
    const pg = new THREE.Group(); pg.position.set(xAt(s.ms), TOP, s.lane); g.add(pg);
    const f = new Fader();
    const headMat = std(s.kind === 'p95' ? PAL.ink : PAL.steel, 0.4, 0.15);
    const needleMat = std(PAL.ink, 0.5, 0.3);
    const ringGeo = new THREE.RingGeometry(0.1, 0.135, 28); ringGeo.rotateX(-Math.PI / 2);
    const foot = new THREE.Mesh(ringGeo, basic(PAL.ink)); foot.position.y = 0.006;
    const needle = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, s.h, 8), needleMat); needle.position.y = s.h / 2; needle.castShadow = true;
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.2, 0.2), headMat); head.position.y = s.h + 0.1; head.castShadow = true;
    const drop = new THREE.Group(); drop.add(needle, head);
    pg.add(foot, drop);
    f.reg(drop); f.reg(foot);
    const txt = label(s.text, { size: 0.36, mono: true, weight: 600, color: PAL.ink, align: s.align, billboard: true, bg: CHIP, pad: 0.1, radius: 0.3 });
    txt.position.set(s.align === 'right' ? 0.18 : 0, s.h + 0.7, 0); pg.add(txt);
    const ringG = new THREE.RingGeometry(0.97, 1, 48); ringG.rotateX(-Math.PI / 2);
    const impact = new THREE.Mesh(ringG, basic(PAL.ink, 0.6)); impact.position.y = 0.012; impact.renderOrder = 4; pg.add(impact);
    ctx.tip(drop, s.tip); ctx.tip(txt, s.tip);
    return { s, pg, drop, f, txt, impact };
  });

  /* per frame */
  const _col = new THREE.Color();
  function update(t, o) {
    const rv = smooth(range(t, 0.54, 0.62));
    g.visible = rv > 0.002;
    if (!g.visible) return;
    fader.set(rv);
    paneMat.opacity = 0.16 * rv * (1 + 1.2 * smooth(range(t, 0.945, 0.965)) * (1 - smooth(range(t, 0.97, 1))));

    pins.forEach(({ s, pg, drop, f, txt, impact }) => {
      const u = range(t, s.at - 0.05, s.at);
      pg.visible = u > 0;
      if (!pg.visible) return;
      const e = u * u;
      drop.position.y = 3.4 * (1 - e);
      f.set(smooth(range(u, 0, 0.3)));
      const v = range(t, s.at, s.at + 0.045);
      impact.visible = v > 0 && v < 1;
      impact.scale.setScalar(0.12 + 0.9 * easeOutCubic(v));
      impact.material.opacity = 0.6 * (1 - v) * (1 - v);
      txt.material.opacity = smooth(range(t, s.at - 0.005, s.at + 0.03));
      txt.visible = txt.material.opacity > 0.002;
    });

    // elapsed line
    const on = t > 0.632;
    const L = on ? Math.min(RX1 - RX0, Math.max(0, o.x - RX0)) : 0;
    elapsed.visible = L > 0.01;
    elapsed.scale.x = Math.max(L, 0.001); elapsed.position.x = RX0 + L / 2;
    void _col; void lerp;
  }

  const A = (x, y, z) => [x, y, z];
  const anchors = {
    start: A(RX0, TOP, LANE.routine), gate: A(RX1, TOP + 0.9, 5.2),
    pins: Object.fromEntries(specs.map((s) => [s.id, A(xAt(s.ms), TOP + s.h + 0.2, s.lane)])),
  };
  return { group: g, update, anchors, specs };
}

/* ───────────────────────── the honest plaque ───────────────────────── */
const LIMIT = FACTS.limits.find((l) => l.includes('Cortex-A55'));
export function makePlaque(ctx, pos = [11.4, 0, 1.4]) {
  const g = new THREE.Group(); g.position.set(...pos);
  const fader = new Fader();
  const plate = new THREE.Mesh(new THREE.BoxGeometry(3.4, 1.5, 0.1), std('#FEFDFC', 0.55)); plate.position.y = 0.2 + 0.75; plate.castShadow = true; plate.receiveShadow = true;
  const bar = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.06, 0.12), std(PAL.ink, 0.5, 0.2)); bar.position.y = 0.2 + 1.5 - 0.03;
  const leg = (x) => { const l = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.2, 0.1), std('#B8BCC3', 0.35, 1)); l.position.set(x, 0.1, 0); l.castShadow = true; return l; };
  g.add(plate, bar, leg(-1.2), leg(1.2));
  const a = label(`measured on Cortex-A76`, { size: 0.2, mono: true, weight: 500, color: PAL.muted, align: 'left' });
  a.position.set(-1.5, 0.2 + 1.5 - 0.36, 0.062);
  const b = label('Cortex-A55-class\nhardware: pending.', { size: 0.3, mono: false, weight: 650, color: PAL.ink, align: 'left', lineHeight: 1.12 });
  b.position.set(-1.5, 0.2 + 0.62, 0.062);
  g.add(a, b);
  fader.reg(g);
  ctx.tip(plate, { title: 'An honest limit', body: LIMIT });
  const A = (x, y, z) => [pos[0] + x, pos[1] + y, pos[2] + z];
  return {
    group: g, anchors: { plate: A(1.5, 1.2, 0.06) },
    update(t) { const f = smooth(range(t, 0.86, 0.93)); g.visible = f > 0.002; fader.set(f); },
  };
}
