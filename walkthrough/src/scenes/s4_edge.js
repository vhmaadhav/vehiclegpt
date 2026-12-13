// Chapter 04 · Raspberry Pi 5.
// All of it runs on one Raspberry Pi 5: 2 pinned Cortex-A76 cores inside an enforced 2 GiB memory cap, no swap, no network,
// no thermal throttling, and the answers come back inside the 2 second budget. Everything here is measured (FACTS.pi5).
//
// Left to right: THE BOARD (assembles from an exploded view, the query passes through the SoC) ->
// THE MEMORY TANK (a tall glass cap with a calm level at the measured peak) -> THE LATENCY RULER (0 to 2000 ms on the floor).
import * as THREE from 'three';
import { PAL, range, smooth } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { makeBoard, BOARD_POS, SOC, T } from './_edge_board.js';
import { makeTank, SURFACE_Y, TANK_POS, BEAT2 } from './_edge_tank.js';
import { makeRuler, makePlaque, xAt, RX0, RX1, ORB_Y, ORB_Z } from './_edge_ruler.js';

const P = FACTS.pi5;

export default {
  id: 's4',
  chapter: 'Raspberry Pi 5',
  pages: 3.4,
  build(ctx) {
    const root = new THREE.Group();
    const board = makeBoard(ctx);
    const tank = makeTank(ctx);
    const ruler = makeRuler(ctx);
    const plaque = makePlaque(ctx);
    root.add(board.group, tank.group, ruler.group, plaque.group);

    /* ───────── the query orb: arrives at the board, passes through the SoC, drops into the tank, rides the ruler ───────── */
    const socX = BOARD_POS[0] + SOC[0], socY = BOARD_POS[1] + T + 0.6, socZ = SOC[1];
    const [TX, , TZ] = TANK_POS;
    const pulse = [
      { t: 0.0, pos: [-11, 1.5, 0] },
      { t: 0.07, pos: [-9.7, 1.9, 0.5] },
      { t: 0.12, pos: [-8.3, 1.6, 0.2] },
      { t: 0.16, pos: [-7.3, 1.3, 0.0] },
      { t: 0.19, pos: [socX, socY, socZ] },                     // through the SoC
      { t: 0.215, pos: [-5.4, 1.3, -0.15] },
      { t: 0.26, pos: [-3.7, 2.4, -0.3] },
      { t: 0.33, pos: [-1.2, 4.6, -0.5] },
      { t: 0.4, pos: [0.5, 7.0, TZ] },
      { t: 0.455, pos: [TX, 8.1, TZ] },                          // above the lid band
      { t: 0.478, pos: [TX, 5.5, TZ] },
      { t: 0.5, pos: [TX, SURFACE_Y, TZ] },                      // enters the liquid (ripple)
      { t: 0.525, pos: [TX, 1.3, TZ] },
      { t: 0.55, pos: [TX, SURFACE_Y, TZ] },                     // leaves the liquid (ripple)
      { t: 0.58, pos: [TX - 0.15, 3.2, TZ + 0.4] },
      { t: 0.605, pos: [1.0, 2.0, 1.8] },
      { t: 0.625, pos: [-0.2, 1.0, 4.6] },
      { t: 0.64, pos: [RX0, ORB_Y, ORB_Z] },                     // 0 ms
      { t: 0.7, pos: [0.6, ORB_Y, ORB_Z] },
      { t: 0.77, pos: [3.3, ORB_Y, ORB_Z] },
      { t: 0.82, pos: [xAt(P.pooled.p50Ms), ORB_Y, ORB_Z] },     // pooled p50
      { t: 0.87, pos: [7.6, ORB_Y, ORB_Z] },
      { t: 0.905, pos: [xAt(P.pooled.p95Ms), ORB_Y, ORB_Z] },    // pooled p95
      { t: 0.925, pos: [xAt(P.routine.p95Ms), ORB_Y, ORB_Z] },   // routine p95
      { t: 0.955, pos: [RX1, ORB_Y, ORB_Z] },                    // the 2 second line
      { t: 0.985, pos: [10.9, 1.0, 5.6] },
      { t: 1.0, pos: [11.2, 1.6, 4.4] },
    ];

    /* ───────── camera: crane around the board, up the tank, then low over the ruler ───────── */
    const cam = [
      { t: 0.0, pos: [-10.0, 7.0, 17.5], look: [-7.4, 1.6, 0], fov: 34 },
      { t: 0.1, pos: [-9.0, 6.3, 17.5], look: [-7.4, 1.4, 0], fov: 34 },
      { t: 0.2, pos: [-7.2, 5.6, 17.6], look: [-7.3, 1.2, 0], fov: 34 },
      { t: 0.3, pos: [-3.4, 5.8, 17.5], look: [-1.6, 2.3, -0.4], fov: 35 },
      { t: 0.4, pos: [0.0, 6.2, 17.2], look: [6.4, 3.3, -0.7], fov: 36 },
      { t: 0.5, pos: [0.8, 6.0, 17.0], look: [6.7, 3.2, -0.7], fov: 36 },
      { t: 0.58, pos: [1.6, 6.6, 17.6], look: [4.6, 2.6, 0.8], fov: 36 },
      { t: 0.66, pos: [2.6, 9.0, 21.5], look: [4.0, 2.5, 4.8], fov: 36 },
      { t: 0.8, pos: [3.4, 9.0, 21.5], look: [4.4, 2.5, 4.8], fov: 36 },
      { t: 0.92, pos: [6.0, 8.2, 20.0], look: [7.0, 2.3, 4.4], fov: 36 },
      { t: 1.0, pos: [8.0, 6.6, 18.5], look: [10.0, 1.9, 3.5], fov: 36 },
    ];

    /* ───────── beats ───────── */
    const beats = [
      {
        from: 0.05, to: 0.27, align: 'left', size: 'l',
        kicker: '04 · Raspberry Pi 5',
        title: 'All of it runs on\none *Raspberry Pi 5.*',
        body: '2 pinned Cortex-A76 cores. A 2 GiB cap. No network.',
        stats: [{ value: 'none', label: 'network', tone: '' }],
      },
      {
        from: BEAT2.from, to: BEAT2.to, align: 'right', size: 'l',
        kicker: '04 · The memory cap',
        title: 'A fraction of\nthe memory.',
        stats: [{ value: P.cgroupPeakMiB, from: 0, decimals: 2, unit: 'MiB', label: `of a ${P.capMiB} MiB cap`, tone: 'volt' }],
        note: `llama-server cgroup peak; process VmHWM ${P.vmHwmMiB.toFixed(2)} MiB; swap ${P.swapMiB}.`,
      },
      {
        from: 0.62, to: 0.9, align: 'tl', size: 'l',
        kicker: '04 · The latency budget',
        title: 'Inside the\n*two second* budget.',
        stats: [
          { value: P.pooled.p95Ms / 1000, from: 0, decimals: 2, unit: 's', label: `p95 · ${FACTS.cohort.n} blind questions`, tone: 'volt' },
          { value: P.routine.p50Ms, from: 0, decimals: 2, unit: 'ms', label: 'routine telemetry p50', tone: '' },
        ],
      },
    ];

    /* ───────── callouts: the small real facts, pinned to the parts they are about ───────── */
    const pin = ruler.anchors.pins;
    // The engine sizes callout cards to their longest unbreakable word, so phrases are joined with no-break spaces.
    const ph = (...p) => p.map((x) => x.replace(/ /g, '\u00A0')).join(' ');
    const n = FACTS.cohort.n;
    const callouts = [
      { from: 0.07, to: 0.15, at: board.anchors.eth, dx: -130, dy: 100, title: ph('Network: none'), body: ph('The session ran offline.') },
      { from: 0.13, to: 0.23, at: board.anchors.plate, dx: 60, dy: 110, title: ph('Passive cooling plate'), body: ph('Illustrative.', 'Measured:', 'throttled=0x0.') },
      { from: 0.15, to: 0.23, at: board.anchors.usbc, dx: 50, dy: 70, title: ph('USB-C power'), body: ph('The session reported', 'throttled=0x0.') },
      { from: 0.2, to: 0.28, at: board.anchors.cores, dx: 130, dy: -90, title: ph('Two pinned cores'), body: ph('Cortex-A76.', `cpu0 ran at ${P.cpuMhz} MHz.`) },
      { from: 0.37, to: 0.5, at: tank.anchors.band, dx: 90, dy: -70, title: ph(`Lid: swap ${P.swapMiB}`), body: ph('No swap in', 'the measured run.') },
      { from: 0.72, to: 0.83, at: pin.pooledP50, dx: -90, dy: -130, title: ph('Median, end to end'), body: ph(`All ${n} blind questions,`, 'on-device.') },
      { from: 0.84, to: 0.93, at: pin.pooledP95, dx: 60, dy: 90, title: ph('95th percentile'), body: ph(`${P.pooled.p95Ms.toFixed(2)} ms across`, `all ${n} questions.`) },
      { from: 0.9, to: 1.0, at: plaque.anchors.plate, dx: 40, dy: 90, title: ph('An honest limit'), body: ph('Measured on Cortex-A76;', 'Cortex-A55-class hardware', 'is pending.') },
    ];

    /* ───────── per frame ───────── */
    const _o = new THREE.Vector3();
    function update(t, dt, time) {
      root.updateWorldMatrix(true, false);
      _o.copy(ctx.pulse.pos); root.worldToLocal(_o);
      const prox = board.update(t, _o, time);
      const tk = tank.update(t, _o, time);
      ruler.update(t, _o);
      plaque.update(t);
      // the query swells as it passes through the SoC and while it is submerged, so it stays readable
      let s = 1 + 0.55 * smooth(range(prox, 0.55, 1));
      if (tk && tk.inside) s = Math.max(s, 1.5);
      ctx.pulse.scale = s;
    }

    return { root, cam, pulse, beats, callouts, update };
  },
};
