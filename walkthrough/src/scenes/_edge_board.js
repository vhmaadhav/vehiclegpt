// The Raspberry Pi 5 board for chapter 04: PCB, SoC with passive cooling plate, RAM, shield can, ports,
// GPIO header, silkscreen, traces. It ASSEMBLES from an exploded arrangement as t advances.
// Scale: 1 unit = 1 cm (the board is 8.5 x 5.6). Geometry is illustrative; the facts come from FACTS.pi5.
import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { PAL, mat, rbox, label, glow, range, smooth, smoother, easeOutBack, rng } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { Strips, boxesMerged, flat } from './_edge_util.js';

export const BOARD_POS = [-5.4, 0.55, 0];   // scene-local position of the PCB bottom centre
export const BW = 8.5, BD = 5.6, T = 0.16;  // board width (x), depth (z), PCB thickness
export const SOC = [-0.95, -0.1];           // SoC centre, board-local (x, z)
export const CORE_Y = T + 1.72;             // height of the two core tiles above the PCB bottom

const SILK = '#EDEEE8';

export function makeBoard(ctx) {
  const P = FACTS.pi5;
  const low = ctx.quality === 'low';
  const g = new THREE.Group();
  g.position.set(...BOARD_POS);

  const M = {
    silver: mat.metal('#C9CCD2', 0.28),
    alloy: mat.metal('#B8BCC3', 0.4),
    ic: mat.satin('#1E2023', 0.42, 0.22),
    pkg: mat.satin('#34373C', 0.5, 0.1),
    plastic: mat.satin('#15161A', 0.5, 0.1),
    gold: mat.metal('#D2B36A', 0.26),
    ivory: mat.matte('#E7E2D2', 0.6),
    hole: mat.basic('#0C0D0F'),
    tongue: mat.satin('#4A4D54', 0.5, 0.2),
    card: mat.satin('#1B2027', 0.5, 0.2),
  };

  /* ───────── PCB: rounded corners, four real mounting holes ───────── */
  const hw = BW / 2, hd = BD / 2, r = 0.3;
  const shape = new THREE.Shape();
  shape.moveTo(-hw + r, -hd);
  shape.lineTo(hw - r, -hd); shape.absarc(hw - r, -hd + r, r, -Math.PI / 2, 0, false);
  shape.lineTo(hw, hd - r); shape.absarc(hw - r, hd - r, r, 0, Math.PI / 2, false);
  shape.lineTo(-hw + r, hd); shape.absarc(-hw + r, hd - r, r, Math.PI / 2, Math.PI, false);
  shape.lineTo(-hw, -hd + r); shape.absarc(-hw + r, -hd + r, r, Math.PI, Math.PI * 1.5, false);
  const HOLES = [[-3.9, -2.45], [1.9, -2.45], [-3.9, 2.45], [1.9, 2.45]];
  HOLES.forEach(([x, z]) => { const h = new THREE.Path(); h.absarc(x, -z, 0.135, 0, Math.PI * 2, true); shape.holes.push(h); });
  const pcbGeo = new THREE.ExtrudeGeometry(shape, { depth: T - 0.024, bevelEnabled: true, bevelThickness: 0.012, bevelSize: 0.012, bevelSegments: 2, curveSegments: 24 });
  pcbGeo.rotateX(-Math.PI / 2); pcbGeo.translate(0, 0.012, 0);
  const pcb = new THREE.Mesh(pcbGeo, [mat.pcb(), mat.satin('#143D2B', 0.6, 0.05)]);
  pcb.castShadow = true; pcb.receiveShadow = true;
  g.add(pcb);

  // copper rings around the mounting holes + standoffs under the board
  const ringGeos = HOLES.map(([x, z]) => { const rg = new THREE.RingGeometry(0.15, 0.27, 32); rg.rotateX(-Math.PI / 2); rg.translate(x, T + 0.0015, z); return rg; });
  const rings = new THREE.Mesh(mergeGeometries(ringGeos, false), mat.metal('#C9A15A', 0.32));
  g.add(rings);
  const standGeos = HOLES.map(([x, z]) => { const c = new THREE.CylinderGeometry(0.17, 0.17, BOARD_POS[1] - 0.02, 20); c.translate(x, -BOARD_POS[1] / 2 + 0.01, z); return c; });
  const standoffs = new THREE.Mesh(mergeGeometries(standGeos, false), M.silver);
  standoffs.castShadow = true;
  g.add(standoffs);

  /* ───────── footprints (so small parts and silkscreen avoid the big ones) ───────── */
  const FP = {
    soc: [SOC[0], SOC[1], 2.0, 2.0],
    ram: [0.95, -0.55, 1.3, 0.95],
    io: [1.6, 0.95, 1.3, 1.3],
    can: [-3.05, -0.95, 1.4, 1.2],
    gpio: [-0.99, -2.45, 5.2, 0.55],
    pcie: [0.85, 2.3, 1.4, 0.5],
    usbc: [-3.13, 2.44, 0.9, 0.72],
    hdmi0: [-1.65, 2.49, 0.7, 0.62],
    hdmi1: [-0.3, 2.49, 0.7, 0.62],
    usbA: [3.55, -1.925, 1.7, 1.45],
    usbB: [3.55, -0.275, 1.7, 1.45],
    eth: [3.4, 1.45, 2.0, 1.6],
  };

  /* ───────── silkscreen outlines (footprints stay visible while parts hover) ───────── */
  const silk = new Strips(0.003);
  [FP.soc, FP.ram, FP.io, FP.can, FP.pcie].forEach(([cx, cz, w, d]) => silk.rect(cx, cz, w + 0.14, d + 0.14, 0.014));
  // corner ticks around the SoC footprint
  const sx = FP.soc[0], sz = FP.soc[1];
  [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([a, b]) => { silk.seg(sx + a * 1.15, sz + b * 1.15, sx + a * 1.15 - a * 0.3, sz + b * 1.15, 0.02); silk.seg(sx + a * 1.15, sz + b * 1.15, sx + a * 1.15, sz + b * 1.15 - b * 0.3, 0.02); });
  // pin-1 square at the GPIO header
  silk.rect(-3.5, -2.45, 0.16, 0.16, 0.012);
  const silkMesh = silk.mesh(mat.basic(SILK, 0.8), T + 0.0045);
  g.add(silkMesh);

  /* ───────── hairline traces: parallel buses between the real parts ───────── */
  const tr = new Strips(0.004);
  tr.bus([[0.1, -0.35], [0.28, -0.35]], 8, 0.085, 0.018);                                              // SoC <> RAM (short, fat)
  tr.bus([[0.15, 0.12], [0.5, 0.12], [0.8, 0.42], [0.95, 0.42]], 6, 0.07, 0.016);                      // SoC <> I/O chip
  tr.bus([[1.9, 0.3], [2.3, 0.3], [2.5, 0.1], [2.62, 0.1]], 4, 0.07, 0.016);                          // I/O <> USB B
  tr.bus([[2.0, 1.6], [2.3, 1.6], [2.35, 1.45], [2.4, 1.45]], 4, 0.07, 0.016);                        // I/O <> Ethernet
  tr.bus([[-1.9, -1.2], [-1.9, -1.7], [-2.2, -2.0], [-3.2, -2.0], [-3.4, -1.8]], 5, 0.07, 0.016);     // SoC <> GPIO
  tr.bus([[-1.99, -0.3], [-2.3, -0.3], [-2.45, -0.5]], 4, 0.07, 0.016);                                // SoC <> shield can
  tr.bus([[-1.5, 0.9], [-1.5, 1.7], [-1.9, 2.05]], 4, 0.07, 0.016);                                    // SoC <> HDMI0
  tr.bus([[-0.5, 0.9], [-0.5, 1.75], [-0.3, 2.05]], 4, 0.07, 0.016);                                   // SoC <> HDMI1
  tr.bus([[-2.6, 0.1], [-3.0, 0.1], [-3.2, 0.3], [-3.2, 1.9]], 3, 0.07, 0.016);                        // SoC <> USB-C power
  tr.bus([[0.55, 1.2], [0.55, 1.95], [0.85, 2.05]], 5, 0.065, 0.014);                                  // I/O <> PCIe
  const traceMat = new THREE.MeshStandardMaterial({ color: '#3D8F68', roughness: 0.4, metalness: 0.35, emissive: PAL.volt, emissiveIntensity: 0 });
  const traces = tr.mesh(traceMat, T + 0.003);
  g.add(traces);

  // vias: tiny copper discs at trace ends
  {
    const rnd = rng(7);
    const vp = [[0.28, -0.35], [0.5, 0.12], [2.62, 0.1], [2.4, 1.45], [-3.4, -1.8], [-2.45, -0.5], [-1.9, 2.05], [-0.3, 2.05], [-3.2, 1.9], [0.85, 2.05]];
    const n = vp.length * 3;
    const im = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.034, 0.034, 0.006, 10), mat.metal('#D9B45E', 0.3), n);
    const m4 = new THREE.Matrix4();
    let k = 0;
    vp.forEach(([x, z]) => { for (let j = 0; j < 3; j++) { m4.makeTranslation(x + (rnd() - 0.5) * 0.35, T + 0.006, z + (rnd() - 0.5) * 0.25); im.setMatrixAt(k++, m4); } });
    g.add(im);
  }

  /* ───────── flat silkscreen text (all neutral labels; only FACTS.pi5.board carries a name) ───────── */
  const addFlat = (text, x, z, o) => { const m = flat(text, o); m.position.set(x, T + 0.0075, z); g.add(m); return m; };
  addFlat(P.board, -2.35, 1.2, { size: 0.24, mono: false, weight: 650, opacity: 0.92, color: SILK });
  addFlat('GPIO', -0.99, -1.85, { size: 0.12 });
  addFlat('PCIe', 0.85, 1.83, { size: 0.11 });
  addFlat('PWR', -3.13, 1.9, { size: 0.11 });
  addFlat('HDMI0', -1.65, 1.95, { size: 0.11 });
  addFlat('HDMI1', -0.3, 1.95, { size: 0.11 });
  addFlat('ETH', 3.4, 2.5, { size: 0.11 });
  addFlat('microSD', -3.55, 0.75, { size: 0.11 });

  /* ───────── small SMD parts: instanced, laid out deterministically around the big ones ───────── */
  const smdList = [];
  {
    const rnd = rng(2026);
    const free = (x, z, pad = 0.14) => Math.abs(x) < 3.95 && Math.abs(z) < 2.55
      && !Object.values(FP).some(([cx, cz, w, d]) => Math.abs(x - cx) < w / 2 + pad && Math.abs(z - cz) < d / 2 + pad)
      && !HOLES.some(([hx, hz]) => Math.hypot(x - hx, z - hz) < 0.4)
      && !(x > -3.1 && x < -1.6 && z > 1.0 && z < 1.45)            // the "Raspberry Pi 5" legend
      && !(x > -3.9 && x < -3.1 && z > 0.5 && z < 0.9);            // "microSD" legend
    const COL = ['#2C2E33', '#BFA77D', '#8E9197', '#3A3D42'];
    const row = (x, z, dx, dz, n, w, h, d) => {
      for (let i = 0; i < n; i++) { const px = x + dx * i, pz = z + dz * i; if (free(px, pz)) smdList.push({ x: px, z: pz, w, h, d, c: COL[(i + Math.floor(rnd() * 3)) % 4] }); }
    };
    row(-2.2, 0.55, 0.24, 0, 7, 0.16, 0.06, 0.1);
    row(-1.95, 1.2, 0, 0.0, 1, 0.16, 0.06, 0.1);
    row(-0.1, 1.45, 0.22, 0, 5, 0.16, 0.06, 0.1);
    row(0.2, 0.55, 0, 0.2, 5, 0.1, 0.06, 0.16);
    row(2.9, 2.0, 0, 0.0, 1, 0.16, 0.06, 0.1);
    row(-3.7, 1.2, 0, 0.22, 4, 0.1, 0.06, 0.16);
    row(-1.7, -1.55, 0.2, 0, 5, 0.16, 0.06, 0.1);
    row(0.9, -1.3, 0.22, 0, 6, 0.16, 0.06, 0.1);
    row(1.7, -1.95, 0.22, 0, 4, 0.16, 0.06, 0.1);
    row(2.4, -0.95, 0, 0.2, 4, 0.1, 0.06, 0.16);
    row(-3.3, 0.2, 0.2, 0, 3, 0.16, 0.06, 0.1);
    const extra = low ? 8 : 18;
    for (let i = 0; i < extra * 6 && smdList.length < (low ? 40 : 80); i++) {
      const x = (rnd() - 0.5) * 7.6, z = (rnd() - 0.5) * 4.8;
      if (free(x, z, 0.22)) smdList.push({ x, z, w: 0.14 + rnd() * 0.12, h: 0.05 + rnd() * 0.05, d: 0.1 + rnd() * 0.1, c: COL[Math.floor(rnd() * 4)] });
    }
    // a few IC-style packages (dark, a bit bigger)
    [[-2.5, 1.95, 0.5, 0.3], [2.35, -2.1, 0.45, 0.3], [-3.3, -2.05, 0.3, 0.3]].forEach(([x, z, w, d]) => { if (free(x, z, 0.05)) smdList.push({ x, z, w, h: 0.09, d, c: '#1E2023' }); });
  }
  const smd = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: '#FFFFFF', roughness: 0.5, metalness: 0.15 }), smdList.length);
  smd.castShadow = true; smd.frustumCulled = false;
  const smdRnd = rng(99);
  smdList.forEach((s, i) => { s.lift = 0.5 + smdRnd() * 0.9; s.delay = smdRnd() * 0.04; smd.setColorAt(i, new THREE.Color(s.c)); });
  g.add(smd);
  const _m = new THREE.Matrix4(), _p = new THREE.Vector3(), _q = new THREE.Quaternion(), _s = new THREE.Vector3();
  let smdLast = -1;
  function layoutSmd(t) {
    const u = Math.round(t * 2000) / 2000;
    if (u === smdLast) return; smdLast = u;
    smdList.forEach((s, i) => {
      const e = smoother(range(t, 0.015 + s.delay, 0.115 + s.delay));
      _p.set(s.x, T + s.h / 2 + s.lift * (1 - e), s.z); _s.set(s.w, s.h, s.d);
      _m.compose(_p, _q.identity(), _s); smd.setMatrixAt(i, _m);
    });
    smd.instanceMatrix.needsUpdate = true;
  }

  /* ───────── the big parts (each is a group whose origin is its base centre; lifted while exploded) ───────── */
  const parts = [];
  const part = (grp, home, lift, a, dur = 0.1, tip = null, guide = true) => {
    grp.position.set(...home); g.add(grp);
    parts.push({ g: grp, home, lift, a, dur, guide });
    if (tip) ctx.tip(grp, tip);
    return grp;
  };
  const put = (grp, mesh, x, y, z) => { mesh.position.set(x, y, z); grp.add(mesh); return mesh; };

  // SoC: package, silver heat spreader, passive cooling plate with fins (all separate layers)
  const socPkg = new THREE.Group(); put(socPkg, rbox(1.5, 0.09, 1.5, 0.05, M.pkg), 0, 0.045, 0);
  part(socPkg, [SOC[0], T, SOC[1]], [0, 0.9, 0], 0.0, 0.1, { title: 'The SoC', body: 'Held to 2 pinned Cortex-A76 cores. cpu0 ran at 1600 MHz.' });
  const spreader = new THREE.Group(); put(spreader, rbox(1.32, 0.1, 1.32, 0.06, M.silver), 0, 0.05, 0);
  const socLabel = flat('SoC', { size: 0.13, color: '#5B5F66', opacity: 0.95 }); put(spreader, socLabel, 0, 0.1015, 0);
  part(spreader, [SOC[0], T + 0.09, SOC[1]], [0, 1.65, 0], 0.02, 0.1, { title: 'Silver heat spreader', body: 'Sits on the SoC package. Etched label: SoC.' });
  const plate = new THREE.Group();
  put(plate, rbox(2.0, 0.1, 2.0, 0.05, M.alloy), 0, 0.05, 0);
  {
    const fins = [];
    for (let i = 0; i < 9; i++) { const f = new RoundedBoxGeometry(0.12, 0.36, 1.8, 2, 0.03); f.translate(-0.84 + i * 0.21, 0.1 + 0.18, 0); fins.push(f); }
    const fm = new THREE.Mesh(mergeGeometries(fins, false), M.alloy); fm.castShadow = true; fm.receiveShadow = true; plate.add(fm);
  }
  part(plate, [SOC[0], T + 0.19, SOC[1]], [0, 2.6, 0], 0.045, 0.1, { title: 'Passive cooling plate', body: 'Illustrative. The measured thermal fact is throttled=0x0.' });

  // RAM and the wireless shield can
  const ram = new THREE.Group(); put(ram, rbox(1.3, 0.1, 0.95, 0.04, M.ic), 0, 0.05, 0);
  put(ram, flat('RAM', { size: 0.11, color: '#8D9097', opacity: 0.95 }), -0.35, 0.1015, 0.28);
  part(ram, [0.95, T, -0.55], [0.7, 1.15, -0.5], 0.01, 0.1, { title: 'Memory', body: 'The run was held inside a 2048 MiB cap, with swap 0.' });
  const can = new THREE.Group(); put(can, rbox(1.4, 0.15, 1.2, 0.05, mat.metal('#C3C7CD', 0.34)), 0, 0.075, 0);
  const canRib = new Strips(0.003); canRib.rect(0, 0, 1.12, 0.92, 0.02); canRib.seg(-0.56, 0, 0.56, 0, 0.016); canRib.seg(0, -0.46, 0, 0.46, 0.016);
  { const rm = canRib.mesh(mat.basic('#8A8E95', 0.9), 0.1515); can.add(rm); }
  part(can, [-3.05, T, -0.95], [-0.7, 1.5, -0.6], 0.03, 0.1, { title: 'Wireless shield can', body: 'Measured with network: none (offline).' });
  const io = new THREE.Group(); put(io, rbox(1.3, 0.1, 1.3, 0.05, M.ic), 0, 0.05, 0);
  part(io, [1.6, T, 0.95], [0.4, 0.8, 0.7], 0.02, 0.1, { title: 'I/O controller', body: 'Board detail, drawn for orientation.' });

  // GPIO header: 2 x 20 pins as instanced cylinders
  const gpio = new THREE.Group(); put(gpio, rbox(5.2, 0.25, 0.54, 0.03, M.plastic), 0, 0.125, 0);
  {
    const pins = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.03, 0.03, 0.62, 8), M.gold, 40);
    const m4 = new THREE.Matrix4(); let k = 0;
    for (let row = 0; row < 2; row++) for (let i = 0; i < 20; i++) { m4.makeTranslation(-2.413 + i * 0.254, 0.25 + 0.31 - 0.04, (row - 0.5) * 0.254); pins.setMatrixAt(k++, m4); }
    pins.castShadow = true; pins.frustumCulled = false; gpio.add(pins);
  }
  part(gpio, [-0.99, T, -2.45], [0, 1.7, -1.5], 0.0, 0.1, { title: '40-pin GPIO header', body: '2 rows of 20 pins. Board detail.' });

  // PCIe flat-cable connector
  const pcie = new THREE.Group(); put(pcie, rbox(1.4, 0.22, 0.5, 0.03, M.ivory), 0, 0.11, 0);
  put(pcie, rbox(1.3, 0.09, 0.2, 0.02, M.plastic), 0, 0.235, 0.05);
  put(pcie, boxesMerged([[1.2, 0.035, 0.03, 0, 0.1, 0.255]], M.hole), 0, 0, 0);
  part(pcie, [0.85, T, 2.3], [0, 0.95, 1.3], 0.04, 0.1, { title: 'PCIe connector', body: 'Flat-cable connector. Board detail.' });

  // front-edge ports: USB-C power and two micro-HDMI
  const usbc = new THREE.Group(); put(usbc, rbox(0.9, 0.32, 0.72, 0.14, M.silver), 0, 0.16, 0);
  put(usbc, rbox(0.7, 0.14, 0.04, 0.07, M.hole), 0, 0.16, 0.36);
  put(usbc, boxesMerged([[0.5, 0.03, 0.03, 0, 0.16, 0.37]], M.tongue), 0, 0, 0);
  part(usbc, [-3.13, T, 2.44], [0, 0.45, 1.8], 0.05, 0.1, { title: 'USB-C power', body: 'Power input. The session reported throttled=0x0.' });
  const hdmi = (x, a) => {
    const h = new THREE.Group(); put(h, rbox(0.7, 0.28, 0.62, 0.04, M.silver), 0, 0.14, 0);
    put(h, rbox(0.52, 0.12, 0.04, 0.02, M.hole), 0, 0.14, 0.31);
    put(h, boxesMerged([[0.4, 0.03, 0.03, 0, 0.14, 0.32]], M.tongue), 0, 0, 0);
    part(h, [x, T, 2.49], [0, 0.55, 2.2], a, 0.1, { title: 'micro-HDMI', body: 'Board detail. Illustrative geometry.' });
  };
  hdmi(-1.65, 0.06); hdmi(-0.3, 0.075);

  // right-edge ports: two USB-A stacks and the Ethernet jack
  const usbStack = (z, a) => {
    const s = new THREE.Group(); put(s, rbox(1.7, 1.6, 1.45, 0.05, M.silver), 0, 0.8, 0);
    put(s, boxesMerged([[0.04, 0.5, 1.15, 0.85, 0.45, 0], [0.04, 0.5, 1.15, 0.85, 1.12, 0]], M.hole), 0, 0, 0);
    put(s, boxesMerged([[0.03, 0.1, 1.0, 0.86, 0.45, 0], [0.03, 0.1, 1.0, 0.86, 1.12, 0]], M.tongue), 0, 0, 0);
    put(s, boxesMerged([[1.3, 0.004, 0.03, 0, 1.602, -0.4], [1.3, 0.004, 0.03, 0, 1.602, 0.4]], mat.basic('#8D9197', 0.9)), 0, 0, 0);
    part(s, [3.55, T, z], [1.45, 0.5, z < -1 ? -0.2 : 0], a, 0.1, { title: 'USB-A stack', body: 'Two ports. Board detail, illustrative geometry.' });
  };
  usbStack(-1.925, 0.03); usbStack(-0.275, 0.045);
  const eth = new THREE.Group(); put(eth, rbox(2.0, 1.35, 1.6, 0.05, M.silver), 0, 0.675, 0);
  put(eth, boxesMerged([[0.04, 0.95, 1.2, 1.0, 0.55, 0]], M.hole), 0, 0, 0);
  {
    const contacts = []; for (let i = 0; i < 8; i++) contacts.push([0.025, 0.1, 0.028, 0.99, 0.92, (i - 3.5) * 0.13]);
    put(eth, boxesMerged(contacts, M.gold), 0, 0, 0);
    put(eth, boxesMerged([[0.03, 0.09, 0.2, 1.0, 1.22, -0.55], [0.03, 0.09, 0.2, 1.0, 1.22, 0.55]], M.tongue), 0, 0, 0); // indicator windows: dark, nothing plugged in
  }
  part(eth, [3.4, T, 1.45], [1.7, 0.5, 0.4], 0.055, 0.1, { title: 'Ethernet', body: 'Measured with network: none (offline).' });

  // microSD slot on the underside, with a card
  const sd = new THREE.Group();
  put(sd, rbox(1.2, 0.12, 1.2, 0.03, M.silver), 0, -0.08, 0);
  put(sd, rbox(1.3, 0.03, 1.1, 0.04, M.card), -0.3, -0.07, 0);
  put(sd, boxesMerged([[0.5, 0.005, 0.7, -0.6, -0.052, 0]], M.gold), 0, 0, 0);
  part(sd, [-3.85, 0, 0.1], [-1.5, -0.25, 0], 0.05, 0.1, { title: 'microSD slot', body: 'On the underside of the board.' }, false);

  // tip the PCB itself
  ctx.tip(pcb, { title: P.board, body: 'The board this whole chapter was measured on. 8.5 by 5.6 cm.' });

  /* ───────── exploded-view guide lines: footprint to part, fading as it settles ───────── */
  const guided = parts.filter((p) => p.guide);
  const gArr = new Float32Array(guided.length * 6);
  const gGeo = new THREE.BufferGeometry(); gGeo.setAttribute('position', new THREE.BufferAttribute(gArr, 3));
  const gMat = new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.28 });
  const guides = new THREE.LineSegments(gGeo, gMat); guides.frustumCulled = false;
  g.add(guides);

  /* ───────── the two core tiles: the volt accent of this view ───────── */
  const cores = new THREE.Group();
  const coreMat = new THREE.MeshStandardMaterial({ color: PAL.volt, emissive: PAL.volt, emissiveIntensity: 0.7, roughness: 0.4, metalness: 0 });
  const coreX = [SOC[0] - 0.55, SOC[0] + 0.55];
  const tiles = coreX.map((x) => {
    const tile = rbox(0.9, 0.1, 0.9, 0.09, coreMat); tile.position.set(x, CORE_Y, SOC[1]); cores.add(tile);
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, CORE_Y - (T + 0.65), 6), mat.basic(PAL.ink, 0.5)); stem.position.set(x, (CORE_Y + T + 0.65) / 2, SOC[1]); cores.add(stem);
    const halo = glow(PAL.volt, 2.0, 0.3); halo.position.set(x, CORE_Y, SOC[1]); cores.add(halo);
    return { tile, halo };
  });
  const coreLabel = label(`pinned Cortex-A76 · cpu0 ${P.cpuMhz} MHz`, { size: 0.24, mono: true, weight: 600, color: PAL.ink, billboard: true, bg: 'rgba(254,253,252,0.9)', pad: 0.1, radius: 0.28 });
  coreLabel.position.set(SOC[0], CORE_Y + 0.75, SOC[1]); cores.add(coreLabel);
  ctx.tip(cores, { title: 'Two Cortex-A76 cores', body: 'Pinned. cpu0 at 1600 MHz. The only glowing thing on the board.' });
  g.add(cores);

  /* ───────── soft board glow as the query passes: a flat additive halo + an expanding trace-light ring ───────── */
  const haloTex = glow().material.map;
  const flatGlow = new THREE.Mesh(new THREE.PlaneGeometry(8.6, 8.6), new THREE.MeshBasicMaterial({ map: haloTex, color: PAL.volt, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  flatGlow.rotation.x = -Math.PI / 2; flatGlow.position.set(SOC[0] + 1.0, T + 0.02, SOC[1]); flatGlow.renderOrder = 3;
  g.add(flatGlow);
  const waveGeo = new THREE.RingGeometry(0.96, 1, 96); waveGeo.rotateX(-Math.PI / 2);
  const wave = new THREE.Mesh(waveGeo, new THREE.MeshBasicMaterial({ color: PAL.volt, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
  wave.position.set(SOC[0], T + 0.02, SOC[1]); wave.renderOrder = 3;
  g.add(wave);

  /* ───────── dissolve support: every material becomes the board's own copy, so the whole board can fade out ───────── */
  const skip = new Set([gMat, flatGlow.material, wave.material, ...tiles.map((k) => k.halo.material)]);
  const clones = new Map([[traceMat, traceMat], [coreMat, coreMat]]);
  g.traverse((n) => {
    if (!n.material) return;
    const swap = (m) => { if (skip.has(m)) return m; let c = clones.get(m); if (!c) { c = m.clone(); clones.set(m, c); } return c; };
    n.material = Array.isArray(n.material) ? n.material.map(swap) : swap(n.material);
  });
  const fadeList = [...new Set(clones.values())].map((m) => { m.transparent = true; return { m, base: m.opacity }; });
  let lastF = -1;

  /* ───────── per-frame ───────── */
  const _v = new THREE.Vector3();
  function update(t, o, time) {
    const f = 1 - smooth(range(t, 0.58, 0.66));
    g.visible = f > 0.003;
    if (!g.visible) return 0;
    if (f !== lastF) { fadeList.forEach(({ m, base }) => { m.opacity = base * f; }); lastF = f; }
    // exploded -> assembled
    parts.forEach((p) => {
      const e = smoother(range(t, p.a, p.a + p.dur));
      p.g.position.set(p.home[0] + p.lift[0] * (1 - e), p.home[1] + p.lift[1] * (1 - e), p.home[2] + p.lift[2] * (1 - e));
    });
    layoutSmd(t);
    guided.forEach((p, i) => {
      gArr[i * 6] = p.home[0]; gArr[i * 6 + 1] = Math.max(p.home[1], T); gArr[i * 6 + 2] = p.home[2];
      gArr[i * 6 + 3] = p.g.position.x; gArr[i * 6 + 4] = p.g.position.y; gArr[i * 6 + 5] = p.g.position.z;
    });
    gGeo.attributes.position.needsUpdate = true;
    gMat.opacity = 0.3 * (1 - smooth(range(t, 0.1, 0.17)));
    guides.visible = gMat.opacity > 0.004;

    // cores pop above the assembled SoC, then idle softly
    const cp = easeOutBack(range(t, 0.13, 0.21), 1.4);
    cores.visible = cp > 0.001;
    const cs = Math.max(cp, 0.001);
    cores.scale.setScalar(cs);
    cores.position.set(SOC[0] * (1 - cs), CORE_Y * (1 - cs), SOC[1] * (1 - cs)); // scale about the tile centre

    // proximity of the query to the SoC
    _v.set(o.x - BOARD_POS[0], o.y - BOARD_POS[1], o.z - BOARD_POS[2]);
    let prox = 0;
    if (_v.y < 3.2 && Math.abs(_v.z) < 3.5) prox = smooth(1 - Math.abs(_v.x - SOC[0]) / 3.6);
    const idle = 0.5 + 0.5 * Math.sin(time * 1.7);
    coreMat.emissiveIntensity = 0.5 + 0.55 * prox + 0.12 * idle;
    tiles.forEach((k) => { k.halo.material.opacity = (0.22 + 0.3 * prox + 0.05 * idle) * f; });
    traceMat.emissiveIntensity = 0.7 * prox;
    flatGlow.material.opacity = 0.5 * prox * f;
    const wu = range(t, 0.185, 0.29);
    wave.scale.setScalar(0.4 + wu * 5.2);
    wave.material.opacity = wu > 0 && wu < 1 ? 0.55 * (1 - wu) * (1 - wu) * f : 0;
    return prox;
  }

  // anchors in SCENE-LOCAL coordinates, for callouts and camera
  const A = (x, y, z) => [BOARD_POS[0] + x, BOARD_POS[1] + y, BOARD_POS[2] + z];
  const anchors = {
    soc: A(SOC[0], T + 0.35, SOC[1]),
    cores: A(SOC[0], CORE_Y, SOC[1]),
    plate: A(SOC[0] + 0.95, T + 0.5, SOC[1] + 0.9),
    eth: A(4.4, 0.9, 1.45),
    usb: A(4.4, 0.95, -0.275),
    gpio: A(-0.99, T + 0.6, -2.45),
    usbc: A(-3.13, T + 0.3, 2.8),
    sd: A(-4.8, 0.0, 0.1),
    ram: A(0.95, T + 0.12, -0.55),
    can: A(-3.05, T + 0.2, -0.95),
  };
  return { group: g, update, anchors };
}
