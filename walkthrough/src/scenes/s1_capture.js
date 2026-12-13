// Chapter 1: The vehicle speaks.
// Seven vehicle data sources flow into one searchable, encrypted history; the AI side can read it but never touch the bus.
//   sources (x -12..-6)  ->  ingest cell 'vgpt_cap' (x -4..1)  ->  storage strata, TWO tiers (x 1.5..7.5)  ->  isolation wall (x 9).
// Numbers and claims come only from src/facts.js. Illustrative: dot positions and the number of dots in a rollup (no count is printed).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { PAL, mat, rbox, label, glow, range, smooth, lerp, shade } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { NL, Y_L, X_C0, X_C1, LANE_DZ, laneZ, srcX, srcZ, MOD_W, TIER_H, Y0, Y1, SLAB_X0, SLAB_X1, SLAB_D, X_W, Y_G } from './_capture_const.js';
import { createStreams, guidePoints } from './_capture_streams.js';
import { createGate } from './_capture_gate.js';

const SRC = FACTS.sources;
const fadeIO = (t, a0, a1, b0, b1) => smooth(range(t, a0, a1)) * (1 - smooth(range(t, b0, b1)));
const ST = FACTS.storage;
const ISO = FACTS.isolation;
const GW = ISO.gateway;

/** colour every vertex of a geometry so a whole module merges into ONE draw call */
const paint = (geo, hex) => { const c = new THREE.Color(hex), n = geo.attributes.position.count, a = new Float32Array(n * 3); for (let i = 0; i < n; i++) { a[i * 3] = c.r; a[i * 3 + 1] = c.g; a[i * 3 + 2] = c.b; } geo.setAttribute('color', new THREE.BufferAttribute(a, 3)); return geo; };
const RB = (w, h, d, r, seg = 2) => new RoundedBoxGeometry(w, h, d, seg, r);
const BX = (w, h, d) => new THREE.BoxGeometry(w, h, d);
const mv = (geo, x, y, z) => geo.translate(x, y, z);
/** merge after making every part non-indexed (RoundedBoxGeometry and BoxGeometry differ in this three build) */
const merge = (geos) => mergeGeometries(geos.map((g) => (g.index ? g.toNonIndexed() : g)));

/** a refined rounded port-module. A small glyph on the top plate tells the protocols apart. */
function moduleGeometry(id) {
  const parts = [];
  const add = (geo, hex, x, y, z) => parts.push(paint(mv(geo, x, y, z), hex));
  add(RB(MOD_W, 0.54, 1.0, 0.15, 3), '#FEFDFC', 0, 0.27, 0);                      // body
  add(RB(1.0, 0.08, 0.76, 0.035), '#25272B', 0, 0.58, 0);                          // top plate
  add(RB(0.1, 0.22, 0.5, 0.03), '#17181B', MOD_W / 2 + 0.0, 0.27, 0);             // port socket
  for (let k = 0; k < 5; k++) add(BX(0.04, 0.05, 0.03), PAL.copper, MOD_W / 2 + 0.065, 0.27, -0.16 + k * 0.08);
  add(new THREE.SphereGeometry(0.028, 10, 8), PAL.steel, -0.46, 0.64, 0.3);        // status LED
  const silk = '#E9E8E4', y = 0.628;
  const bar = (w, d, x, z) => add(BX(w, 0.006, d), silk, x, y, z);
  switch (id) {
    case 'can': bar(0.56, 0.022, 0.05, -0.06); bar(0.56, 0.022, 0.05, 0.06); break;                                   // CAN_H / CAN_L
    case 'someip': [-0.22, 0, 0.22].forEach((x) => add(BX(0.12, 0.006, 0.12), silk, x, y, 0)); break;                 // services
    case 'uds': [0.1, 0.2, 0.14, 0.26].forEach((h, k) => add(BX(0.07, 0.006, h), silk, -0.24 + k * 0.16, y, 0)); break; // freeze-frame bars
    case 'vhal': for (let a = 0; a < 2; a++) for (let b = 0; b < 3; b++) add(BX(0.1, 0.006, 0.1), silk, -0.2 + b * 0.2, y, -0.1 + a * 0.2); break; // signal grid
    case 'qnx': [0.6, 0.42, 0.52].forEach((w, k) => bar(w, 0.03, -0.05 - (0.6 - w) / 2 + 0.04, -0.16 + k * 0.16)); break; // log lines
    case 'adas': add(new THREE.TorusGeometry(0.19, 0.013, 6, 36).rotateX(Math.PI / 2), silk, 0, y, 0); add(new THREE.TorusGeometry(0.09, 0.013, 6, 28).rotateX(Math.PI / 2), silk, 0, y, 0); break; // radar rings
    case 'camera': { // a lens, and a pixel grid that is struck out: no image is stored
      add(new THREE.TorusGeometry(0.17, 0.02, 8, 32).rotateX(Math.PI / 2), silk, -0.22, y, 0);
      add(new THREE.CylinderGeometry(0.095, 0.095, 0.008, 24), '#0C0D0F', -0.22, y + 0.004, 0);
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) add(BX(0.05, 0.006, 0.05), '#8A8C91', 0.14 + b * 0.075, y, -0.075 + a * 0.075);
      add(BX(0.34, 0.012, 0.02).rotateY(0.9), '#FEFDFC', 0.215, y + 0.006, 0);
      break;
    }
    default: break;
  }
  return merge(parts);
}

export default {
  id: 's1',
  chapter: 'The vehicle speaks',
  pages: 3.4,
  build(ctx) {
    const root = new THREE.Group();
    const modMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.5, metalness: 0.08 });
    const ink = mat.satin(PAL.ink, 0.5, 0.2);
    const sansMuted = PAL.muted;

    /* ───────── 1. SOURCES: seven port modules on a gentle arc ───────── */
    // a low rack plate under them
    const rack = rbox(6.0, 0.06, 10.4, 0.1, mat.matte('#EFEEEA', 0.85)); rack.position.set(-12.75, 0.03, 0); shade(rack, false, true); root.add(rack);
    const srcLabels = [], cellLabels = [], strataLabels = [];
    SRC.forEach((s, i) => {
      const m = shade(new THREE.Mesh(moduleGeometry(s.id), modMat));
      m.position.set(srcX(i), 0.06, srcZ(i));
      root.add(m);
      const name = label(s.name, { size: 0.17, mono: true, billboard: true, color: PAL.ink, weight: 600, align: 'right' });
      name.position.set(srcX(i) - 0.82, 0.62, srcZ(i)); root.add(name);
      const pill = label(s.tier, { size: 0.11, mono: true, billboard: true, color: PAL.ink2, weight: 500, bg: '#E7E6E1', pad: 0.12, radius: 0.55, align: 'right' });
      pill.position.set(srcX(i) - 0.82, 0.33, srcZ(i)); root.add(pill);
      srcLabels.push(name, pill);
      ctx.tip(m, { title: s.name, body: `${s.tier}. ${s.detail}.` });
    });

    /* streams: tubes + packets (instanced) */
    const streams = createStreams(ctx, root);

    /* ───────── 2. INGEST CELL 'vgpt_cap' ───────── */
    const cell = new THREE.Group(); root.add(cell);
    const cx = (X_C0 + X_C1) / 2, CW = X_C1 - X_C0, CD = 5.4, CY0 = 0.3, CH = 2.5;
    const base = rbox(CW + 0.5, 0.3, CD + 0.5, 0.12, mat.matte('#E8E6E1', 0.7)); base.position.set(cx, 0.15, 0); cell.add(base);
    const chamber = rbox(CW, CH, CD, 0.1, mat.glass(0.18)); chamber.position.set(cx, CY0 + CH / 2, 0); shade(chamber, false, false); cell.add(chamber);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(CW - 0.06, CH - 0.06, CD - 0.06)), new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.32 }));
    edges.position.set(cx, CY0 + CH / 2, 0); cell.add(edges);
    // seven signal rows (shelves) the packets settle onto
    const shelfGeos = []; for (let i = 0; i < NL; i++) shelfGeos.push(RB(CW - 0.2, 0.03, 0.34, 0.012).translate(cx, Y_L - 0.1, laneZ(i)));
    const shelves = shade(new THREE.Mesh(merge(shelfGeos), mat.matte('#F3F2EE', 0.6)), false, true); cell.add(shelves);
    // column ticks on the shelves
    const tickPts = []; for (let k = 0; k <= 12; k++) { const x = X_C0 + 0.9 + k * 0.36 * 1; tickPts.push(x, Y_L - 0.084, -2.3, x, Y_L - 0.084, 2.3); }
    const tg = new THREE.BufferGeometry(); tg.setAttribute('position', new THREE.Float32BufferAttribute(tickPts, 3));
    cell.add(new THREE.LineSegments(tg, new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.1 })));
    // the comb where packets are normalised
    const combGeos = []; for (let j = 0; j < NL + 1; j++) combGeos.push(RB(0.05, 0.6, 0.05, 0.02).translate(X_C0 + 1.0, Y_L, (3.5 - j) * LANE_DZ));
    combGeos.push(RB(0.05, 0.05, NL * LANE_DZ + 0.1, 0.02).translate(X_C0 + 1.0, Y_L + 0.32, 0));
    cell.add(shade(new THREE.Mesh(merge(combGeos), ink), true, false));
    // intake and exit collars
    const colGeos = []; for (let i = 0; i < NL; i++) { colGeos.push(new THREE.TorusGeometry(0.14, 0.022, 8, 24).rotateY(Math.PI / 2).translate(X_C0, Y_L, laneZ(i))); colGeos.push(new THREE.TorusGeometry(0.14, 0.022, 8, 24).rotateY(Math.PI / 2).translate(X_C1, Y_L, laneZ(i))); }
    cell.add(shade(new THREE.Mesh(merge(colGeos), mat.metal(PAL.alloy, 0.4)), true, false));
    const capName = FACTS.isolation.namespaces[0].split(' (')[0];
    const lbCap = label(capName, { size: 0.3, mono: true, billboard: true, color: PAL.ink }); lbCap.position.set(cx, CY0 + CH + 0.34, 2.4); cell.add(lbCap);
    const badge = label('Receive-only', { size: 0.15, mono: true, billboard: true, color: '#FEFDFC', weight: 600, bg: PAL.ink, pad: 0.12, radius: 0.55 }); badge.position.set(cx, CY0 + CH + 0.0, 2.4); cell.add(badge); cellLabels.push(lbCap, badge);
    ctx.tip(chamber, { title: capName, body: `Capture namespace. ${SRC[0].detail}.` });
    ctx.tip(base, { title: 'Receive-only', body: 'The capture process listens to the bus and never transmits.' });

    /* ───────── 3. STORAGE STRATA: two slabs ───────── */
    const strata = new THREE.Group(); root.add(strata);
    const sx = (SLAB_X0 + SLAB_X1) / 2, SW = SLAB_X1 - SLAB_X0;
    const tierSpec = [
      { y: Y0, op: 0.2, tint: '#FFFFFF', name: ST.tiers[0], tipTitle: 'Raw samples', tipBody: `Raw samples are kept for ${ST.rawDays} days.` },
      { y: Y1, op: 0.32, tint: '#DCE4EE', name: ST.tiers[1], tipTitle: '1-minute rollups', tipBody: `Older samples are summarised into 1-minute rollups, kept ${ST.rollupDays} days (8 weeks).` },
    ];
    const plinth = rbox(SW + 0.3, 0.08, SLAB_D + 0.3, 0.04, mat.matte('#E8E6E1', 0.7)); plinth.position.set(sx, 0.04, 0); strata.add(plinth);
    const tierGlow = tierSpec.map((ts, k) => {
      const slab = rbox(SW, TIER_H, SLAB_D, 0.12, mat.glass(ts.op, ts.tint)); slab.position.set(sx, ts.y, 0); shade(slab, false, false); strata.add(slab);
      ctx.tip(slab, { title: ts.tipTitle, body: ts.tipBody });
      const em = new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.28 });
      const ed = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(SW - 0.05, TIER_H - 0.05, SLAB_D - 0.05)), em); ed.position.set(sx, ts.y, 0); strata.add(ed);
      const lb = label(ts.name, { size: 0.2, mono: true, align: 'left', color: PAL.ink2, weight: 600 }); lb.position.set(SLAB_X0 + 0.28, ts.y, SLAB_D / 2 + 0.012); strata.add(lb); strataLabels.push(lb);
      return { em, lb, on: false, k };
    });
    // hairline guides for the seven lanes, through the raw slab, round the corner, and into the rollup slab
    const gp = []; for (let i = 0; i < NL; i++) { const pts = guidePoints(laneZ(i)); for (let k = 0; k < pts.length - 1; k++) gp.push(pts[k].x, pts[k].y - 0.075, pts[k].z, pts[k + 1].x, pts[k + 1].y - 0.075, pts[k + 1].z); }
    const gg = new THREE.BufferGeometry(); gg.setAttribute('position', new THREE.Float32BufferAttribute(gp, 3));
    strata.add(new THREE.LineSegments(gg, new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.1 })));
    // encrypted volume: a dashed outline around both slabs, a lock, and the storage engine
    const ob = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(SW + 0.5, 2.45, SLAB_D + 0.45)), new THREE.LineDashedMaterial({ color: PAL.ink, dashSize: 0.14, gapSize: 0.1, transparent: true, opacity: 0.5 }));
    ob.computeLineDistances(); ob.position.set(sx, 1.2, 0); strata.add(ob);
    const lock = new THREE.Group(); lock.position.set(SLAB_X0 - 0.1, 0.22, SLAB_D / 2 + 0.55); strata.add(lock);
    const lockBody = rbox(0.4, 0.32, 0.22, 0.06, ink); lock.add(lockBody);
    const shackle = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.032, 10, 24, Math.PI), mat.metal(PAL.alloy, 0.3)); shackle.position.y = 0.16; shade(shackle); lock.add(shackle);
    const keyhole = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.02, 14).rotateX(Math.PI / 2), mat.basic('#F2F2EE')); keyhole.position.set(0, 0.02, 0.115); lock.add(keyhole);
    const lockLb = label(ST.encryption, { size: 0.22, mono: true, billboard: true, align: 'left', color: PAL.ink, weight: 600 }); lockLb.position.set(SLAB_X0 + 0.3, 0.3, SLAB_D / 2 + 0.55); strata.add(lockLb); strataLabels.push(lockLb);
    ctx.tip(lock, { title: ST.encryption, body: 'The history volume is encrypted with LUKS2 when the vehicle is off.' });
    const engine = label(ST.engine, { size: 0.2, mono: true, billboard: true, color: '#FEFDFC', weight: 600, bg: PAL.ink, pad: 0.12, radius: 0.55 }); engine.position.set(SLAB_X0 + 1.0, Y0 + TIER_H / 2 + 0.34, SLAB_D / 2 + 0.05); strata.add(engine); strataLabels.push(engine);
    ctx.tip(engine, { title: ST.engine, body: `Storage engine. Raw samples for ${ST.rawDays} days, then 1-minute rollups kept ${ST.rollupDays} days.` });

    /* ───────── 4 + 5. ISOLATION WALL, one-way slot, the awe moment ───────── */
    const gate = createGate(ctx, root);

    /* ───────── orb reading: slabs light when the query is inside ───────── */
    const orbL = new THREE.Vector3();
    const cInk = new THREE.Color(PAL.ink), cVoltInk = new THREE.Color(PAL.voltInk), tc = new THREE.Color();

    const detail = (i) => `${SRC[i].tier}. ${SRC[i].detail}.`;
    void detail; void sansMuted; void glow; void lerp;

    const update = (t, dt, time) => {
      root.updateWorldMatrix(true, false);
      orbL.copy(ctx.pulse.pos); root.worldToLocal(orbL);
      streams.update(t, dt, time, orbL);
      gate.update(t, dt, time, orbL);
      tierGlow.forEach((tg, k) => {
        const inX = smooth(range(orbL.x, SLAB_X0 - 0.4, SLAB_X0 + 0.4)) * (1 - smooth(range(orbL.x, SLAB_X1 - 0.4, SLAB_X1 + 0.4)));
        const near = (1 - smooth(range(Math.abs(orbL.y - tierSpec[k].y), 0.2, 0.7))) * inX;
        tc.copy(cInk).lerp(cVoltInk, near); tg.em.color.copy(tc); tg.em.opacity = 0.28 + 0.6 * near;
        const on = near > 0.5; if (on !== tg.on) { tg.on = on; tg.lb.userData.setColor(on ? PAL.voltInk : PAL.ink2); }
      });
      // labels belong to their moment: they fade in as the camera arrives and out before the next beat
      const sl = 1 - smooth(range(t, 0.10, 0.17)); srcLabels.forEach((m) => { m.material.opacity = sl; m.visible = sl > 0.01; });
      const cl = fadeIO(t, 0.12, 0.2, 0.46, 0.54); cellLabels.forEach((m) => { m.material.opacity = cl; m.visible = cl > 0.01; });
      const stl = fadeIO(t, 0.3, 0.4, 0.64, 0.7); strataLabels.forEach((m) => { m.material.opacity = stl; m.visible = stl > 0.01; });
      // the orb squeezes through the narrow slot
      const slot = 1 - smooth(range(Math.abs(orbL.x - X_W), 0.2, 1.0));
      ctx.pulse.scale = 1 - 0.28 * slot;
    };
    update(0, 0, 0);

    /* ───────── camera, orb path, beats, callouts ───────── */
    const cam = [
      { t: 0.00, pos: [-7.0, 7.4, 12.0], look: [-14.2, 0.6, 0.0], fov: 36 },
      { t: 0.10, pos: [-6.4, 7.3, 11.8], look: [-13.2, 0.7, 0.0], fov: 36 },
      { t: 0.20, pos: [-5.2, 7.2, 11.8], look: [-11.8, 0.9, 0.0], fov: 36 },
      { t: 0.30, pos: [-2.0, 7.0, 12.4], look: [-5.5, 1.2, 0.0], fov: 36 },
      { t: 0.40, pos: [1.0, 7.4, 14.4], look: [3.0, 1.0, 0.0], fov: 36 },
      { t: 0.50, pos: [3.4, 7.4, 15.0], look: [6.8, 0.8, 0.0], fov: 36 },
      { t: 0.60, pos: [4.0, 6.8, 15.0], look: [7.2, 1.0, 0.0], fov: 36 },
      { t: 0.70, pos: [4.4, 6.0, 14.6], look: [8.0, 1.4, 0.0], fov: 36 },
      { t: 0.82, pos: [4.4, 5.2, 13.8], look: [8.3, 1.6, 0.0], fov: 35 },
      { t: 0.93, pos: [5.4, 4.6, 12.6], look: [9.2, 1.7, 0.0], fov: 35 },
      { t: 1.00, pos: [7.8, 3.8, 10.4], look: [11.6, 1.6, 0.0], fov: 36 },
    ];
    const pulse = [
      { t: 0.00, pos: [-11.0, 1.5, 0.0] },
      { t: 0.12, pos: [-9.0, 2.2, 0.4] },
      { t: 0.28, pos: [-4.8, 3.6, 0.3] },
      { t: 0.40, pos: [-0.5, 3.8, 0.3] },
      { t: 0.50, pos: [2.6, 3.0, 0.3] },
      { t: 0.56, pos: [3.8, 1.5, 0.3] },
      { t: 0.62, pos: [5.0, 0.55, 0.3] },
      { t: 0.68, pos: [6.8, 1.0, 0.2] },
      { t: 0.76, pos: [8.4, 1.72, 0.05] },
      { t: 0.80, pos: [9.0, 1.7, 0.0] },
      { t: 0.90, pos: [10.2, 1.6, 0.0] },
      { t: 1.00, pos: [11.0, 1.5, 0.0] },
    ];

    const beats = [
      { from: 0.03, to: 0.19, kicker: '01 · SOURCES', title: 'Seven sources.\nOne *searchable* history.', body: 'CAN, SOME/IP, diagnostics, VHAL, QNX, ADAS and camera metadata, normalised on arrival.', align: 'left', size: 'l' },
      { from: 0.40, to: 0.63, kicker: '01 · STORAGE', title: 'Raw for a week.\n*Eight weeks*\nof summaries.', body: `${ST.engine} keeps raw samples for ${ST.rawDays} days, then 1-minute rollups for ${ST.rollupDays} days. ${ST.encryption}.`, align: 'right', size: 'l' },
      {
        from: 0.69, to: 0.96, kicker: '01 · ISOLATION', title: 'The AI can read\nthe log. It can’t\n*touch the bus.*', body: 'One narrow slot carries frames forward. Reverse attempts stop at the wall.',
        stats: [
          { value: GW.framesForwarded, from: 0, decimals: 0, label: 'frames forwarded' },
          { value: `${GW.reverseLeaked} of ${GW.reverseAttempts}`, label: 'reverse attempts got through', tone: 'volt' },
          { value: `${GW.passed}/${GW.assertions}`, label: 'assertions passed' },
        ],
        note: `${GW.topology.charAt(0).toUpperCase()}${GW.topology.slice(1)}.`, align: 'left', size: 'm',
      },
    ];

    const camMod = 6, someMod = 1, XR0_CALL = 7.1;
    const callouts = [
      { from: 0.05, to: 0.17, at: [srcX(camMod), 0.62, srcZ(camMod)], dx: 60, dy: -80, title: 'Camera: metadata only', body: SRC[camMod].detail },
      { from: 0.08, to: 0.18, at: [srcX(someMod), 0.62, srcZ(someMod)], dx: 150, dy: 70, title: 'Real captures', body: SRC[someMod].detail },
      { from: 0.27, to: 0.40, at: [X_C0 + 0.2, Y_L + 0.5, 1.0], dx: -60, dy: -90, title: capName, body: SRC[0].detail },
      { from: 0.29, to: 0.40, at: [X_C0 + 2.6, Y_L + 0.1, -1.0], dx: 40, dy: 110, title: 'Normalised on arrival', body: 'Raw packets settle into tidy rows of signals.' },
      { from: 0.43, to: 0.55, at: [XR0_CALL, Y1 + 0.48, SLAB_D / 2], dx: -80, dy: -230, title: 'Compressed as they sink', body: 'Many small dots become fewer, larger rollups. Illustrative.' },
      { from: 0.50, to: 0.63, at: [SLAB_X0 + 0.1, 0.3, SLAB_D / 2 + 0.55], dx: -20, dy: 70, title: 'Encrypted at rest', body: ST.encryption },
      { from: 0.52, to: 0.64, at: [SLAB_X1, Y1, SLAB_D / 2], dx: 30, dy: 110, title: 'Weeks of history', body: ST.retention },
      { from: 0.73, to: 0.87, at: [X_W - 0.4, Y_G + 0.4, 0.45], dx: -10, dy: -130, title: 'One-way slot', body: `${GW.topology.charAt(0).toUpperCase()}${GW.topology.slice(1)}.` },
      { from: 0.78, to: 0.92, at: [10.5, 0.7, 2.7], dx: 80, dy: -30, title: 'AI side: no bus', body: ISO.aiSideCanBind },
      { from: 0.84, to: 0.95, at: [9.17, 2.4, -1.2], dx: 150, dy: 0, tone: 'ember', title: 'Blocked at the wall', body: `${GW.reverseLeaked} of ${GW.reverseAttempts} reverse attempts got through.` },
    ];

    return { root, cam, pulse, beats, callouts, update };
  },
};

