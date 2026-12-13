// s5 · Cyber versus physical.
// Two lanes (a CAN bus carrying one spoofed frame; a coolant loop with a real fault) merge into one verdict
// slab with two separate findings. Evidence follows as objects: three towers of 14 cubes (Pi 5 lab), the
// 7.4 ms incident replay on a Pi 5, the AutoHack CAN IDS console (laptop replay), and one honest hairline boundary.
// Lane geometry is illustrative; every count and score comes from FACTS.cyber.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { PAL, mat, rbox, box, cyl, label, tube, line, glow, ring, setDot, setDotColor, dots, range, smooth, easeOutCubic, easeOutBack, clamp, lerp } from '../core/kit.js';
import { FACTS } from '../facts.js';

const CY = FACTS.cyber, LAB = CY.lab, AH = CY.autohack;
const WARM = '#D79A45';          // soft heat tint derived from the copper token (a fault, not an attack)
const PALE = '#E4E3DF';
const COOL = '#7C93AE';
const fmt = (n, d = 0) => n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const frac = (x) => x - Math.floor(x);

const lab = (parent, text, x, y, z, o = {}) => { const m = label(text, o); m.position.set(x, y, z); parent.add(m); return m; };
const flat = (parent, text, x, z, o = {}) => { const m = label(text, o); m.rotation.x = -Math.PI / 2; m.position.set(x, o.y ?? 0.108, z); parent.add(m); return m; };
/** per-label opacity factor (labels inside a faded group are multiplied by the group's k in fade()) */
const setA = (m, a) => { m.userData.fa = a; if (!m.userData.owned) m.material.opacity = a; m.visible = a > 0.01; };
/** change a label's text. Its canvas can change size, so the GPU texture is released and re-created. */
const setTxt = (m, s) => { if (m.userData.last !== s) { m.userData.last = s; m.userData.setText(s); m.material.map.dispose(); } };
/** give every mesh below obj its own materials so a whole group can be faded without touching shared ones */
function own(obj) { obj.traverse((n) => { if (n.material) { n.material = n.material.clone(); n.material.transparent = true; n.material.userData.bo = n.material.opacity; n.userData.owned = true; } }); return obj; }
/** fade a group made with own(): opacity = base * k * the per-label factor set by setA */
function fade(obj, k) {
  obj.visible = k > 0.004;
  if (!obj.visible) return;
  const sh = k > 0.7;
  const shadowChange = obj.userData.sh !== sh; obj.userData.sh = sh;
  obj.traverse((n) => {
    if (n.material) { n.material.opacity = n.material.userData.bo * k * (n.userData.fa ?? 1); if (n.userData.fa !== undefined) n.visible = n.userData.fa > 0.01; }
    if (shadowChange && n.isMesh && n.userData.cs !== false) n.castShadow = sh;
  });
}
function mergedBoxes(specs, material) {
  const geos = specs.map((s) => { const g = new THREE.BoxGeometry(s.w, s.h, s.d); if (s.rz) g.rotateZ(s.rz); if (s.ry) g.rotateY(s.ry); g.translate(s.x, s.y, s.z); return g; });
  const m = new THREE.Mesh(mergeGeometries(geos), material); m.castShadow = true; m.receiveShadow = true; return m;
}
// dial helpers: sweep of 270 degrees starting at the lower left
const A0 = Math.PI * 1.25, SW = Math.PI * 1.5;
const dialAng = (u) => A0 - SW * u;
function arcPts(r, u0, u1, n = 40) { const p = []; for (let i = 0; i <= n; i++) { const a = dialAng(lerp(u0, u1, i / n)); p.push(V(Math.cos(a) * r, Math.sin(a) * r, 0)); } return p; }

/** a small round instrument: white face, ink bezel, ticks without numbers, a warm upper zone and an ink needle */
function makeGauge(r) {
  const g = new THREE.Group();
  const face = cyl(r, r, 0.07, mat.matte('#FFFFFF', 0.55), 64); face.rotation.x = Math.PI / 2; g.add(face);
  const bezel = ring(r, r * 0.07, mat.ink(), 64); bezel.position.z = 0.03; g.add(bezel);
  const zone = tube(arcPts(r * 0.68, 0.72, 1, 24), r * 0.04, mat.matte(WARM, 0.6), { segments: 24, radial: 6 }); zone.position.z = 0.045; g.add(zone);
  const ticks = [];
  for (let i = 0; i <= 10; i++) { const a = dialAng(i / 10); const long = i % 5 === 0; ticks.push({ x: Math.cos(a) * r * 0.86, y: Math.sin(a) * r * 0.86, z: 0.045, w: r * 0.03, h: r * (long ? 0.2 : 0.11), d: 0.01, rz: a - Math.PI / 2 }); }
  g.add(mergedBoxes(ticks, mat.ink()));
  const needle = new THREE.Group(); needle.position.z = 0.08;
  const blade = rbox(r * 0.84, r * 0.055, 0.02, 0.008, mat.ink()); blade.position.x = r * 0.3; needle.add(blade);
  const hub = cyl(r * 0.1, r * 0.1, 0.05, mat.ink(), 20); hub.rotation.x = Math.PI / 2; needle.add(hub);
  g.add(needle); g.userData.needle = needle;
  return g;
}

export default {
  id: 's5',
  chapter: 'Cyber vs physical',
  pages: 3.4,
  build(ctx) {
    const low = ctx.quality === 'low';
    const root = new THREE.Group();
    const tip = ctx.tip;
    const opL = new THREE.Vector3();

    /* ═════════ LANES ═════════ */
    const laneMat = mat.matte('#FFFFFF', 0.62);
    const plateCan = rbox(6.4, 0.1, 3.3, 0.16, laneMat); plateCan.position.set(-9.7, 0.05, -3.0); root.add(plateCan);
    const plateCool = rbox(6.4, 0.1, 3.3, 0.16, laneMat); plateCool.position.set(-9.7, 0.05, 3.0); root.add(plateCool);
    flat(root, 'CAN BUS  ·  WHAT THE WIRE SAYS', -12.7, -1.62, { size: 0.2, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    flat(root, 'COOLANT LOOP  ·  WHAT THE METAL DOES', -12.7, 4.46, { size: 0.2, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    tip(plateCan, { title: 'Top lane: the wire', body: 'Illustrative CAN bus. Ordinary frames carry signals; one forged frame carries a normal-looking coolant reading.' });
    tip(plateCool, { title: 'Bottom lane: the metal', body: 'Illustrative coolant loop. A real fault is building here whatever the wire reports.' });

    /* ── CAN ribbon, nodes and packets ── */
    const XA = -11.55, XB = -7.55, ZC = -3.0;
    const ribbon = rbox(4.9, 0.07, 0.66, 0.03, mat.satin('#2B2D31', 0.5, 0.2)); ribbon.position.set(-9.55, 0.135, ZC); root.add(ribbon);
    root.add(line([V(XA - 0.3, 0.178, ZC - 0.12), V(XB + 0.3, 0.178, ZC - 0.12)], COOL, 0.014));
    root.add(line([V(XA - 0.3, 0.178, ZC + 0.12), V(XB + 0.3, 0.178, ZC + 0.12)], '#F2F2EE', 0.014));
    tip(ribbon, { title: 'CAN bus ribbon', body: 'Two-wire differential bus. Any node on it can send a frame that claims to be a sensor reading.' });
    const ecu = rbox(0.8, 0.5, 0.95, 0.1, mat.card()); ecu.position.set(-12.3, 0.35, ZC); root.add(ecu);
    tip(ecu, { title: 'Sensor node', body: 'An ordinary ECU on the bus. Illustrative: no vendor or ID is implied.' });
    const dash = rbox(0.7, 0.35, 0.9, 0.09, mat.card()); dash.position.set(-7.0, 0.275, ZC); root.add(dash);
    const gaugeCan = makeGauge(0.52); gaugeCan.position.set(-7.0, 0.94, ZC + 0.18); root.add(gaugeCan);
    tip(gaugeCan, { title: 'What the wire reports', body: 'The reported coolant reading stays in the normal band, because the spoofed frame says so.' });

    // ordinary frames: one instanced mesh
    const NPK = low ? 7 : 14;
    const pk = new THREE.InstancedMesh(new RoundedBoxGeometry(0.44, 0.12, 0.3, 2, 0.04), mat.matte('#FFFFFF', 0.5), NPK);
    pk.castShadow = true; pk.receiveShadow = true; pk.frustumCulled = false;
    for (let i = 0; i < NPK; i++) setDot(pk, i, XA, 0.24, ZC, 0);
    root.add(pk);
    tip(pk, { title: 'Ordinary frame', body: 'A genuine frame from the bus. Illustrative: the packet count is not a measurement.' });
    // the spoofed frame: ember outline around a white body
    const spoof = new THREE.Group();
    const spOuter = rbox(0.56, 0.1, 0.42, 0.05, mat.matte(PAL.ember, 0.5));
    const spInner = rbox(0.44, 0.13, 0.3, 0.04, mat.matte('#FFFFFF', 0.5)); spInner.position.y = 0.012;
    spoof.add(spOuter, spInner);
    const spLab = lab(spoof, 'coolant: normal', 0, 0.62, 0, { size: 0.24, mono: true, weight: 600, color: PAL.ember, billboard: true });
    spoof.position.set(XA, 1.6, ZC); root.add(spoof);
    tip(spoof, { title: 'Spoofed frame', body: 'Ember outline: a forged frame that reports a normal coolant reading while the coolant is not normal.' });

    /* ── coolant loop ── */
    const ZW = 3.0, LCX = -10.1, LHX = 1.95, LHZ = 0.95, LY = 0.23;
    const loopPts = (() => {
      const pts = [], r = 0.5;
      const arc = (cx, cz, a0, a1, n = 6) => { for (let i = 0; i <= n; i++) { const a = lerp(a0, a1, i / n); pts.push(V(cx + Math.cos(a) * r, LY, cz + Math.sin(a) * r)); } };
      pts.push(V(LCX - LHX, LY, ZW));
      arc(LCX - LHX + r, ZW - LHZ + r, Math.PI, 1.5 * Math.PI);
      arc(LCX + LHX - r, ZW - LHZ + r, 1.5 * Math.PI, 2 * Math.PI);
      pts.push(V(LCX + LHX, LY, ZW));
      arc(LCX + LHX - r, ZW + LHZ - r, 0, 0.5 * Math.PI);
      arc(LCX - LHX + r, ZW + LHZ - r, 0.5 * Math.PI, Math.PI);
      return pts;
    })();
    const loop = tube(loopPts, 0.085, mat.glass(0.34, '#E9EDF3'), { segments: 160, radial: 12, closed: true });
    root.add(loop);
    tip(loop, { title: 'Coolant loop', body: 'Illustrative loop: engine, radiator and pump. Warmer beads show heat building up.' });
    const lc = loop.userData.curve;
    const NFL = low ? 14 : 28;
    const flow = dots(NFL, 0.052, new THREE.MeshStandardMaterial({ color: '#FFFFFF', roughness: 0.45 }), 10); flow.castShadow = false; root.add(flow);
    const cCool = new THREE.Color(COOL), cWarm = new THREE.Color(WARM), cTmp = new THREE.Color();

    // engine block (where the heat is)
    const engMat = mat.satin('#6C6E73', 0.5, 0.35).clone();
    const engine = rbox(0.95, 0.72, 1.5, 0.12, engMat); engine.position.set(LCX - LHX - 0.05, 0.46, ZW); root.add(engine);
    for (let i = 0; i < 4; i++) { const h = cyl(0.11, 0.11, 0.18, mat.metal('#8A8D93', 0.35), 20); h.position.set(LCX - LHX - 0.05, 0.9, ZW - 0.5 + i * 0.333); root.add(h); }
    tip(engine, { title: 'Heat source', body: 'Where the real fault builds a soft warm shimmer. Illustrative: no cause is claimed.' });
    const shimmer = [0, 1, 2, 3].map((i) => { const g = glow(WARM, 1.5 + i * 0.35, 0); g.position.set(LCX - LHX - 0.05 + (i % 2 ? 0.12 : -0.1), 1.2 + i * 0.42, ZW + (i - 1.5) * 0.12); root.add(g); return g; });
    // radiator: frame + merged fins
    const radMat = mat.metal('#C9CDD3', 0.4).clone();
    const finSpecs = []; for (let i = 0; i < 13; i++) finSpecs.push({ x: LCX + LHX + 0.02, y: 0.5, z: ZW - 0.72 + i * 0.12, w: 0.42, h: 0.78, d: 0.035 });
    const radFins = mergedBoxes(finSpecs, radMat); root.add(radFins);
    const radFrame = rbox(0.58, 0.86, 1.62, 0.08, mat.glass(0.22)); radFrame.position.set(LCX + LHX + 0.02, 0.52, ZW); root.add(radFrame);
    tip(radFins, { title: 'Radiator', body: 'Finned heat exchanger. Illustrative geometry.' });
    // pump with a visible impeller
    const pump = new THREE.Group(); pump.position.set(LCX, 0.0, ZW + LHZ);
    const pBody = cyl(0.36, 0.4, 0.3, mat.metal('#A9ADB3', 0.35), 40); pBody.position.y = 0.25; pump.add(pBody);
    const pCap = cyl(0.3, 0.3, 0.12, mat.glass(0.4), 40); pCap.position.y = 0.46; pump.add(pCap);
    const imp = new THREE.Group(); imp.position.y = 0.44;
    for (let i = 0; i < 6; i++) { const b = box(0.24, 0.07, 0.025, mat.ink()); b.position.x = 0.13; const arm = new THREE.Group(); arm.rotation.y = (i / 6) * Math.PI * 2; arm.add(b); imp.add(arm); }
    pump.add(imp); root.add(pump);
    tip(pump, { title: 'Coolant pump', body: 'The impeller turns as you scroll. Illustrative.' });
    // the physical gauge
    const pedC = rbox(0.7, 0.35, 0.9, 0.09, mat.card()); pedC.position.set(-7.0, 0.275, ZW); root.add(pedC);
    const gaugeFix = makeGauge(0.52); gaugeFix.position.set(-7.0, 0.94, ZW + 0.18); root.add(gaugeFix);
    tip(gaugeFix, { title: 'What the metal does', body: 'The real gauge climbs into the warm zone. No number is shown: the point is the direction.' });
    lab(root, 'real temperature', -7.0, 1.82, ZW, { size: 0.26, mono: true, weight: 600, color: PAL.ink2, billboard: true });
    lab(root, 'reported temperature', -7.0, 1.82, ZC, { size: 0.26, mono: true, weight: 600, color: PAL.ink2, billboard: true });

    /* ═════════ MERGE ═════════ */
    const conMat = mat.matte('#D9D9D6', 0.6);
    const conTop = tube([V(-6.55, 0.22, ZC), V(-6.0, 0.22, -2.7), V(-5.55, 0.22, -1.7), V(-5.3, 0.22, -0.85), V(-5.15, 0.22, -0.8)], 0.07, conMat, { segments: 48, radial: 10 });
    const conBot = tube([V(-6.55, 0.22, ZW), V(-6.0, 0.22, 2.7), V(-5.55, 0.22, 1.7), V(-5.3, 0.22, 0.85), V(-5.15, 0.22, 0.8)], 0.07, conMat, { segments: 48, radial: 10 });
    root.add(conTop, conBot);
    const NCD = low ? 5 : 9;
    const cdots = dots(NCD * 2, 0.058, new THREE.MeshBasicMaterial({ color: '#FFFFFF' }), 8); cdots.castShadow = false; root.add(cdots);
    for (let i = 0; i < NCD; i++) { setDotColor(cdots, i, PAL.ember); setDotColor(cdots, NCD + i, WARM); }

    const plinth = rbox(5.0, 0.45, 3.0, 0.12, mat.card()); plinth.position.set(-2.7, 0.225, 0); root.add(plinth);
    flat(root, 'VERDICT', -5.0, 1.22, { size: 0.2, mono: true, weight: 600, color: PAL.muted, align: 'left', y: 0.462 });
    const strip = box(4.7, 0.03, 0.06, mat.emissive(PAL.volt, 0.4).clone()); strip.position.set(-2.7, 0.455, 1.38); strip.castShadow = false; root.add(strip);
    tip(plinth, { title: 'One verdict, two findings', body: 'The wire and the metal are checked against each other. The result is two separate findings, not one blended alarm.' });
    const mkCard = (x, name, kicker, toneCol, body) => {
      const g = new THREE.Group();
      const slab = rbox(2.1, 1.5, 0.09, 0.08, mat.glass(0.9, '#FFFFFF')); g.add(slab);
      const edge = rbox(2.1, 0.07, 0.11, 0.03, mat.matte(toneCol, 0.5)); edge.position.y = 0.72; g.add(edge);
      lab(g, kicker, -0.93, 0.42, 0.06, { size: 0.17, mono: true, weight: 500, color: PAL.muted, align: 'left' });
      lab(g, name, -0.93, -0.08, 0.06, { size: 0.31, weight: 650, color: PAL.ink, align: 'left', lineHeight: 1.1 });
      g.position.set(x, 0.45 + 0.7, -0.1); g.rotation.x = -0.14;
      tip(g, { title: kicker === 'FINDING 1' ? 'Finding 1: spoofed channel' : 'Finding 2: real cooling fault', body });
      root.add(g); return g;
    };
    const cardA = mkCard(-3.95, 'Spoofed\nchannel', 'FINDING 1', PAL.ember, 'The CAN reading cannot be trusted: its content disagrees with the physics.');
    const cardB = mkCard(-1.45, 'Real cooling\nfault', 'FINDING 2', WARM, 'The coolant loop shows a genuine fault building, independent of what the bus claims.');

    /* ═════════ TOWERS (Pi 5 lab, 14 scenarios) ═════════ */
    const TX = [1.4, 3.6, 5.8];
    const CUBE = 0.46, PITCH = 0.52, TBASE = 0.9, NC = LAB.total;
    const defs = [
      { name: 'Full\nsystem', n: LAB.full, litMat: new THREE.MeshStandardMaterial({ color: PAL.volt, emissive: PAL.volt, emissiveIntensity: 0.32, roughness: 0.4 }), tag: { bg: PAL.volt, color: PAL.ink }, tipTitle: 'Full system: 14 of 14', tipBody: 'All 14 controlled-lab scenarios classified correctly with physics checks and CAN security together.' },
      { name: 'No physics\nchecks', n: LAB.noPhysics, litMat: mat.satin(PAL.ink, 0.45, 0.2), tag: { bg: PAL.ink, color: '#FFFFFF' }, tipTitle: 'No physics checks: 9 of 14', tipBody: 'Same 14 scenarios without the physics checks. Five are no longer classified correctly.' },
      { name: 'No CAN\nsecurity', n: LAB.noCansec, litMat: mat.satin(PAL.ink, 0.45, 0.2), tag: { bg: PAL.ink, color: '#FFFFFF' }, tipTitle: 'No CAN security: 6 of 14', tipBody: 'Same 14 scenarios without CAN security. Eight are no longer classified correctly.' },
    ];
    const cubeGeo = new RoundedBoxGeometry(CUBE, CUBE, CUBE, 3, 0.09);
    const paleMat = mat.matte(PALE, 0.72);
    const towers = defs.map((d, k) => {
      const x = TX[k];
      const ped = rbox(1.7, TBASE, 1.7, 0.1, mat.card()); ped.position.set(x, TBASE / 2, 0); root.add(ped);
      lab(ped, d.name, 0, -0.02, 0.86, { size: 0.27, weight: 650, color: PAL.ink, lineHeight: 1.08 });
      const palem = new THREE.InstancedMesh(cubeGeo, paleMat, NC); const litm = new THREE.InstancedMesh(cubeGeo, d.litMat, NC);
      [palem, litm].forEach((m) => { m.castShadow = true; m.receiveShadow = true; m.frustumCulled = false; });
      const cy = (i) => TBASE + CUBE / 2 + 0.03 + i * PITCH;
      for (let i = 0; i < NC; i++) { setDot(palem, i, x, cy(i), 0, 1); setDot(litm, i, x, cy(i), 0, 1); }
      palem.computeBoundingSphere(); litm.computeBoundingSphere();
      root.add(palem, litm);
      tip(palem, { title: d.tipTitle, body: d.tipBody }); tip(litm, { title: d.tipTitle, body: d.tipBody });
      tip(ped, { title: d.tipTitle, body: 'Each cube is one scenario. A lit cube is a scenario classified correctly.' });
      const tag = lab(root, `0 of ${NC}`, x + 0.42, cy(0), 0, { size: 0.26, mono: true, weight: 600, color: d.tag.color, align: 'left', bg: d.tag.bg, pad: 0.16, radius: 0.3, billboard: true });
      return { d, x, palem, litm, cy, tag, lastN: -1 };
    });
    const crown = glow(PAL.volt, 2.6, 0); crown.position.set(TX[0], TBASE + NC * PITCH + 0.1, 0); root.add(crown);

    /* ═════════ Pi 5 REPLAY (7.4 ms) ═════════ */
    const piG = new THREE.Group(); piG.position.set(8.5, 0.0, 1.8); piG.rotation.y = -0.08; root.add(piG);
    const piBoard = rbox(2.5, 0.09, 1.65, 0.1, mat.pcb()); piBoard.position.y = 0.045; piG.add(piBoard);
    const soc = rbox(0.62, 0.06, 0.62, 0.04, mat.metal('#B9BCC2', 0.3)); soc.position.set(-0.45, 0.115, 0.05); piG.add(soc);
    const ram = rbox(0.34, 0.05, 0.28, 0.03, mat.satin('#202226', 0.5, 0.2)); ram.position.set(0.28, 0.11, 0.2); piG.add(ram);
    const usb1 = rbox(0.5, 0.32, 0.46, 0.04, mat.metal('#8F939A', 0.35)); usb1.position.set(1.0, 0.2, -0.42); piG.add(usb1);
    const usb2 = rbox(0.5, 0.32, 0.46, 0.04, mat.metal('#8F939A', 0.35)); usb2.position.set(1.0, 0.2, 0.08); piG.add(usb2);
    const eth = rbox(0.5, 0.34, 0.5, 0.04, mat.metal('#A9ADB3', 0.35)); eth.position.set(1.0, 0.21, 0.62); piG.add(eth);
    const pins = []; for (let i = 0; i < 20; i++) pins.push({ x: -1.05 + i * 0.1, y: 0.17, z: -0.72, w: 0.035, h: 0.12, d: 0.035 });
    const hdr = rbox(2.1, 0.08, 0.16, 0.02, mat.satin('#1B1C1F', 0.5, 0.1)); hdr.position.set(-0.2, 0.12, -0.72); piG.add(hdr); piG.add(mergedBoxes(pins, mat.copper()));
    [[-1.1, 0.62], [1.1, -0.72], [-1.1, -0.72], [1.1, 0.72]].forEach(([hx, hz]) => { const h = cyl(0.07, 0.07, 0.012, mat.matte('#F2F2EE', 0.6), 18); h.position.set(hx, 0.093, hz); piG.add(h); });
    flat(piG, 'RASPBERRY PI 5', -1.15, 0.7, { size: 0.12, mono: true, weight: 500, color: PAL.silk, align: 'left', y: 0.1 });
    tip(piG, { title: 'Raspberry Pi 5', body: 'An incident replays in 7.4 ms (p50) on this board. Deterministic and CEL-verified.' });
    own(piG);
    // replay plaque (typographic, standing behind the board)
    const plaque = new THREE.Group(); plaque.position.set(8.5, 1.12, 0.8);
    const plBody = rbox(3.3, 1.5, 0.08, 0.1, mat.glass(0.92)); plaque.add(plBody);
    const plNum = lab(plaque, '0.0', -1.42, 0.38, 0.06, { size: 0.62, weight: 650, color: PAL.ink, align: 'left' });
    lab(plaque, 'ms', 0.2, 0.28, 0.06, { size: 0.3, weight: 560, color: PAL.muted, align: 'left' });
    lab(plaque, 'INCIDENT REPLAY · P50', -1.42, -0.08, 0.06, { size: 0.16, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    lab(plaque, 'Deterministic, CEL-verified', -1.42, -0.36, 0.06, { size: 0.19, mono: true, weight: 600, color: PAL.ink2, align: 'left' });
    lab(plaque, 'PI 5 CONTROLLED LAB', -1.42, -0.6, 0.06, { size: 0.14, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    tip(plBody, { title: 'Incident replay: 7.4 ms', body: 'p50 on the Pi 5. Deterministic and CEL-verified.' });
    root.add(own(plaque));
    // the optional language-model chip
    const chipG = new THREE.Group(); chipG.position.set(11.3, 0.95, 1.8);
    const chip = rbox(0.9, 0.1, 0.9, 0.06, mat.glass(0.5, '#EEF1F6')); chipG.add(chip);
    for (let i = 0; i < 4; i++) { chipG.add(line([V(-0.34 + i * 0.226, -0.05, 0.38), V(-0.34 + i * 0.226, -0.82, 0.38)], PAL.muted, 0.01, 0.8)); }
    lab(chipG, 'LLM', 0, 0.065, 0.0, { size: 0.2, mono: true, weight: 600, color: PAL.ink2 }).rotation.x = -Math.PI / 2;
    const chipLab = lab(chipG, 'language model:\noptional', 0, 0.72, 0, { size: 0.24, mono: true, weight: 600, color: PAL.ink2, billboard: true });
    tip(chipG, { title: 'Language model: optional', body: 'The verdict is deterministic without it. The model only explains the verdict in words.' });
    root.add(own(chipG));

    /* ═════════ AutoHack CAN IDS console (laptop replay) ═════════ */
    const con = new THREE.Group(); con.position.set(9.0, 0, -3.6); root.add(con);
    const foot = rbox(5.2, 0.22, 1.2, 0.08, mat.satin('#E9E8E4', 0.5, 0.1)); foot.position.set(0, 0.11, 0.1); con.add(foot);
    const panelH = 3.8, panelW = 6.0, PY = 0.22 + panelH / 2;
    const panel = rbox(panelW, panelH, 0.3, 0.16, mat.card()); panel.position.set(0, PY, 0); con.add(panel);
    const FZ = 0.16;
    const face = new THREE.Group(); face.position.set(0, PY, FZ); con.add(face);
    tip(panel, { title: 'AutoHack CAN IDS', body: 'A CAN intrusion-detection run replayed on a laptop: 2,711,497 test frames. Not the Pi 5 lab.' });
    const conTxt = [];
    const T = (text, x, y, o) => { const m = lab(face, text, x, y, 0.004, o); conTxt.push(m); return m; };
    T('AutoHack CAN IDS', -2.7, 1.55, { size: 0.3, weight: 650, color: PAL.ink, align: 'left' });
    T('LAPTOP REPLAY', 2.7, 1.55, { size: 0.17, mono: true, weight: 500, color: PAL.muted, align: 'right' });
    const hair = box(5.4, 0.012, 0.004, mat.basic(PAL.line)); hair.position.set(0, 1.28, 0.002); hair.castShadow = false; face.add(hair);
    // dial
    const DR = 0.95, DC = V(-1.85, -0.12, 0);
    const dialG = new THREE.Group(); dialG.position.copy(DC); face.add(dialG);
    const trk = tube(arcPts(DR, 0, 1, 96), 0.075, mat.matte(PALE, 0.6), { segments: 96, radial: 10 }); dialG.add(trk);
    const fillArc = tube(arcPts(DR, 0, AH.f1, 96), 0.082, mat.emissive(PAL.volt, 0.4), { segments: 96, radial: 10 }); dialG.add(fillArc);
    const dTicks = []; for (let i = 0; i <= 10; i++) { const a = dialAng(i / 10); dTicks.push({ x: Math.cos(a) * DR * 0.74, y: Math.sin(a) * DR * 0.74, z: 0.01, w: 0.018, h: i % 5 === 0 ? 0.16 : 0.09, d: 0.006, rz: a - Math.PI / 2 }); }
    dialG.add(mergedBoxes(dTicks, mat.ink()));
    const bead = cyl(0.07, 0.07, 0.03, mat.ink(), 20); bead.rotation.x = Math.PI / 2; dialG.add(bead);
    const f1Lab = lab(dialG, '0.0000', 0, 0.02, 0.01, { size: 0.4, weight: 650, color: PAL.ink }); conTxt.push(f1Lab);
    conTxt.push(lab(dialG, 'F1 SCORE', 0, -0.32, 0.01, { size: 0.16, mono: true, weight: 500, color: PAL.muted }));
    tip(dialG, { title: 'F1 0.9605', body: 'F1 score of the AutoHack CAN IDS over 2,711,497 test frames in the laptop replay.' });
    // counter
    T('TEST FRAMES REPLAYED', -0.2, 0.82, { size: 0.16, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    const cntLab = lab(face, '0', -0.2, 0.46, 0.004, { size: 0.46, mono: true, weight: 600, color: PAL.ink, align: 'left' }); conTxt.push(cntLab);
    tip(cntLab, { title: '2,711,497 test frames', body: 'Every frame of the test split is replayed through the detector.' });
    // beacons
    T('EPISODES CAUGHT', -0.2, 0.04, { size: 0.16, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    const bcLab = T(`0 of ${AH.episodesTotal}`, 2.7, 0.04, { size: 0.16, mono: true, weight: 600, color: PAL.ink, align: 'right' });
    const NB = AH.episodesTotal, BCOL = 13;
    const bc = dots(NB, 0.062, new THREE.MeshBasicMaterial({ color: '#FFFFFF' }), 12); bc.castShadow = false; bc.userData.cs = false;
    const bpos = []; for (let i = 0; i < NB; i++) { const c = i % BCOL, r = Math.floor(i / BCOL); bpos.push([-0.14 + c * 0.2, -0.3 - r * 0.22]); setDot(bc, i, bpos[i][0], bpos[i][1], 0.012, 1); setDotColor(bc, i, '#DAD9D5'); }
    bc.computeBoundingSphere(); face.add(bc);
    tip(bc, { title: '26 of 26 episodes caught', body: 'Each beacon is one episode. All 26 were caught in the replay; detection delay p50 was 190 ms.' });
    // spec rows
    const specs = [['DETECTION DELAY P50', `${AH.delayP50Ms} ms`, -2.7], ['THROUGHPUT', `${fmt(AH.fps, 1)} fps`, -0.55], ['PEAK RSS', `${AH.peakRssMiB} MiB`, 1.55]];
    specs.forEach(([k, v, x]) => { T(k, x, -1.12, { size: 0.14, mono: true, weight: 500, color: PAL.muted, align: 'left' }); T(v, x, -1.42, { size: 0.24, mono: true, weight: 600, color: PAL.ink, align: 'left' }); });
    const hair2 = box(5.4, 0.012, 0.004, mat.basic(PAL.line)); hair2.position.set(0, -0.92, 0.002); hair2.castShadow = false; face.add(hair2);
    own(con);

    /* ═════════ the honest boundary (hairline gap) ═════════ */
    const GX = 10.0, GZ = 1.3;
    const ghost = new THREE.Group(); ghost.position.set(GX, 0, GZ); root.add(ghost);
    const GW = 0.9, GH = TBASE + NC * PITCH;
    const gped = rbox(2.6, TBASE, 1.7, 0.1, mat.matte('#D9D8D4', 0.8)); gped.position.set(0, TBASE / 2, 0); ghost.add(gped);
    [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([sx, sz]) => ghost.add(line([V(sx * GW / 2, TBASE + 0.02, sz * GW / 2), V(sx * GW / 2, GH, sz * GW / 2)], PAL.muted, 0.012, 0.85)));
    for (const y of [GH, TBASE + 0.02]) ghost.add(line([V(-GW / 2, y, -GW / 2), V(GW / 2, y, -GW / 2), V(GW / 2, y, GW / 2), V(-GW / 2, y, GW / 2), V(-GW / 2, y, -GW / 2)], PAL.muted, 0.012, 0.85));
    const gLab = lab(root, `Timing-preserving CAN\nmasquerade recall: ${CY.masqueradeRecallPct}%`, GX, TBASE / 2 - 0.02, GZ + 0.86, { size: 0.2, weight: 650, color: PAL.muted, lineHeight: 1.12 });
    tip(ghost, { title: 'The boundary', body: `Timing-preserving CAN masquerade recall is ${CY.masqueradeRecallPct}%. This tower is deliberately empty.` });
    tip(gLab, { title: 'The boundary', body: `Timing-preserving CAN masquerade recall is ${CY.masqueradeRecallPct}%. We show it, we do not hide it.` });

    /* ═════════ UPDATE ═════════ */
    function update(t, dt, time) {
      root.updateWorldMatrix(true, false);
      opL.copy(ctx.pulse.pos); root.worldToLocal(opL);

      // — severity of the real fault —
      const s = smooth(range(t, 0.02, 0.27));
      // — CAN stream —
      const sPk = 5.5;
      for (let i = 0; i < NPK; i++) {
        const u = frac((i + 0.42) / NPK + t * sPk);
        const k = smooth(range(u, 0, 0.07)) * (1 - smooth(range(u, 0.93, 1)));
        setDot(pk, i, lerp(XA, XB, u), 0.24, ZC, k);
      }
      const us = clamp((t - 0.04) * sPk, 0, 0.985);
      const drop = 1 - easeOutCubic(range(t, 0.012, 0.05));
      spoof.position.set(lerp(XA, XB, us), 0.24 + drop * 1.35, ZC);
      spoof.rotation.y = drop * 0.9;
      setA(spLab, smooth(range(t, 0.035, 0.07)) * (1 - smooth(range(t, 0.2, 0.24))));
      gaugeCan.userData.needle.rotation.z = dialAng(0.3 + 0.012 * Math.sin(time * 2.3) + 0.01 * Math.sin(t * 40));
      // — physical lane —
      gaugeFix.userData.needle.rotation.z = dialAng(0.28 + 0.66 * s + 0.008 * Math.sin(time * 3.1));
      engMat.emissive.set(WARM); engMat.emissiveIntensity = 0.3 * s;
      radMat.emissive.set(WARM); radMat.emissiveIntensity = 0.1 * s;
      shimmer.forEach((g, i) => { g.material.opacity = s * (0.3 + 0.07 * i) * (0.82 + 0.18 * Math.sin(time * 1.6 + i * 1.7)); g.position.y = 1.0 + i * 0.4 + Math.sin(time * 0.9 + i) * 0.05; });
      imp.rotation.y = -(t * 30 + time * 1.2);
      for (let i = 0; i < NFL; i++) {
        const u = frac(i / NFL + t * 2.4 + time * 0.012);
        const p = lc.getPointAt(u);
        const hot = (smooth(range(u, 0, 0.12)) * (1 - 0.55 * smooth(range(u, 0.45, 0.7))) + 0.35 * smooth(range(u, 0.7, 0.8)) * (1 - smooth(range(u, 0.8, 1)))) * s;
        setDot(flow, i, p.x, p.y, p.z, 1); cTmp.copy(cCool).lerp(cWarm, clamp(hot * 1.15)); setDotColor(flow, i, cTmp);
      }
      // — merge —
      const mg = smooth(range(t, 0.17, 0.27));
      for (let i = 0; i < NCD; i++) {
        const u = frac(i / NCD + t * 2.6);
        const pa = conTop.userData.curve.getPointAt(u), pb = conBot.userData.curve.getPointAt(u);
        const k = mg * smooth(range(u, 0, 0.08)) * (1 - smooth(range(u, 0.92, 1)));
        setDot(cdots, i, pa.x, pa.y + 0.03, pa.z, k); setDot(cdots, NCD + i, pb.x, pb.y + 0.03, pb.z, k);
      }
      const near = 1 - smooth(range(Math.abs(opL.x - -2.7), 0.5, 3.2));
      strip.material.emissiveIntensity = 0.12 + 0.7 * near * smooth(range(t, 0.2, 0.3));
      const cr = (c, a, b) => { const k = easeOutBack(range(t, a, b), 1.3); c.position.y = 0.45 + 0.7 - (1 - k) * 1.45; c.visible = k > 0.001; };
      cr(cardA, 0.27, 0.335); cr(cardB, 0.29, 0.355);
      // — towers —
      towers.forEach((tw, k) => {
        let litN = 0;
        for (let i = 0; i < NC; i++) {
          const tp = 0.335 + i * 0.0032 + k * 0.006, tl = 0.4 + i * 0.0108 + k * 0.004;
          const kp = easeOutBack(range(t, tp, tp + 0.028), 1.2), kl = i < tw.d.n ? easeOutBack(range(t, tl, tl + 0.026), 1.5) : 0;
          setDot(tw.palem, i, tw.x, tw.cy(i), 0, kp * 0.96);
          setDot(tw.litm, i, tw.x, tw.cy(i), 0, Math.max(kl, 0));
          if (i < tw.d.n && range(t, tl, tl + 0.026) > 0.35) litN = i + 1;
        }
        setTxt(tw.tag, `${litN} of ${NC}`);
        setA(tw.tag, smooth(range(t, 0.4, 0.43)));
        tw.tag.position.set(tw.x + 0.42, tw.cy(Math.max(0, litN - 1)) + 0.02, 0.0);
      });
      const cw = smooth(range(t, 0.535, 0.57)) * (1 - smooth(range(t, 0.6, 0.7)));
      crown.material.opacity = 0.55 * cw;
      // — replay on the Pi 5, then the optional language model —
      const dimD = 1 - 0.82 * smooth(range(t, 0.8, 0.87));        // everything but the boundary quiets down
      const swap = smooth(range(t, 0.62, 0.69));            // the Pi replay stage dissolves into the console stage
      const rp = smooth(range(t, 0.5, 0.57)) * (1 - swap) * dimD;
      fade(piG, rp); fade(plaque, rp); piG.position.y = (1 - rp) * -0.25;
      setTxt(plNum, fmt(LAB.replayP50Ms * easeOutCubic(range(t, 0.54, 0.62)), 1));
      const cp = smooth(range(t, 0.57, 0.62)) * (1 - swap) * dimD;
      fade(chipG, cp); chipG.position.y = 0.95 + Math.sin(time * 0.9) * 0.04 + (1 - cp) * 0.3;
      // — console —
      const cpa = smooth(range(t, 0.65, 0.71)), ck0 = swap * dimD;
      conTxt.forEach((m) => setA(m, cpa));
      fade(con, ck0);
      const dialK = easeOutCubic(range(t, 0.67, 0.79));
      fillArc.geometry.setDrawRange(0, Math.max(1, Math.floor(dialK * 96)) * 10 * 6);
      const ba = dialAng(AH.f1 * dialK);
      bead.position.set(Math.cos(ba) * DR, Math.sin(ba) * DR, 0.01);
      setTxt(f1Lab, (AH.f1 * dialK).toFixed(4));
      setTxt(cntLab, fmt(Math.round(AH.testFrames * easeOutCubic(range(t, 0.67, 0.8)))));
      let nLit = 0;
      for (let i = 0; i < NB; i++) {
        const tb = 0.7 + i * 0.0068, r01 = range(t, tb, tb + 0.02);
        const on = r01 > 0.3; if (on) nLit = i + 1;
        setDot(bc, i, bpos[i][0], bpos[i][1], 0.012, on ? 1.15 : 1);
        setDotColor(bc, i, on ? PAL.volt : '#DAD9D5');
      }
      setTxt(bcLab, `${nLit} of ${NB}`);
      // — boundary —
      const ga = smooth(range(t, 0.82, 0.9));
      ghost.visible = ga > 0.001; ghost.scale.set(1, 0.05 + 0.95 * ga, 1);
      setA(gLab, ga);
      // — orb reacts at the verdict —
      const pv = 1 - smooth(range(Math.abs(opL.x - -2.7), 0.2, 2.6));
      ctx.pulse.scale = 1 + 0.55 * pv * smooth(range(t, 0.2, 0.3));
    }

    /* ═════════ CAMERA, ORB, TYPE ═════════ */
    return {
      root,
      cam: [
        { t: 0.00, pos: [-13.0, 15.0, 15.0], look: [-5.5, 0.0, 0.8], fov: 32 },
        { t: 0.13, pos: [-9.0, 15.0, 14.5], look: [-5.2, 0.0, 0.8], fov: 32 },
        { t: 0.26, pos: [-6.5, 9.0, 12.5], look: [-3.6, 0.8, 0.5], fov: 32 },
        { t: 0.37, pos: [-2.0, 7.6, 15.5], look: [0.5, 3.0, 0.0], fov: 33 },
        { t: 0.48, pos: [1.8, 7.2, 17.0], look: [1.0, 3.9, 0.0], fov: 33 },
        { t: 0.59, pos: [7.0, 5.8, 12.2], look: [8.8, 1.1, 1.0], fov: 32 },
        { t: 0.72, pos: [10.2, 8.6, 12.4], look: [11.4, 2.0, -3.0], fov: 32 },
        { t: 0.86, pos: [8.5, 6.5, 17.5], look: [10.4, 3.8, 0.0], fov: 34 },
        { t: 1.00, pos: [11.0, 5.5, 13.5], look: [16.0, 1.6, 0.0], fov: 34 },
      ],
      pulse: [
        { t: 0.00, pos: [-11.8, 1.5, 0.2] },
        { t: 0.05, pos: [-10.6, 1.25, -2.3] },
        { t: 0.11, pos: [-9.3, 0.95, -3.0] },
        { t: 0.17, pos: [-8.0, 1.2, -1.8] },
        { t: 0.21, pos: [-7.4, 1.3, 1.2] },
        { t: 0.25, pos: [-6.9, 1.2, 2.6] },
        { t: 0.29, pos: [-5.2, 1.0, 1.0] },
        { t: 0.33, pos: [-2.9, 1.9, 0.3] },
        { t: 0.38, pos: [-0.2, 2.0, 2.2] },
        { t: 0.47, pos: [3.4, 3.2, 2.4] },
        { t: 0.55, pos: [6.9, 3.0, 2.5] },
        { t: 0.60, pos: [8.3, 1.7, 2.7] },
        { t: 0.68, pos: [9.2, 2.2, -1.2] },
        { t: 0.78, pos: [11.0, 2.0, -0.8] },
        { t: 0.90, pos: [11.6, 1.8, 1.8] },
        { t: 1.00, pos: [11.5, 1.5, 0.0] },
      ],
      beats: [
        { from: 0.03, to: 0.22, kicker: '05 · CYBER VERSUS PHYSICAL', title: 'A spoof and a fault\nlook *alike.*', body: 'A spoofed CAN message and a genuine fault look alike to a thermometer.', note: 'Illustrative lanes. Every count and score that follows is exact.', align: 'right', size: 'l' },
        { from: 0.36, to: 0.55, kicker: 'PI 5 CONTROLLED LAB · 14 SCENARIOS', title: 'It tells them *apart.*', stats: [
          { value: LAB.full, unit: `of ${LAB.total}`, label: 'Full system', tone: 'volt' },
          { value: LAB.noPhysics, unit: `of ${LAB.total}`, label: 'No physics checks', tone: 'dim' },
          { value: LAB.noCansec, unit: `of ${LAB.total}`, label: 'No CAN security', tone: 'dim' },
        ], note: 'Pi 5 controlled lab, 14 scenarios. A lit cube is a scenario classified correctly.', align: 'tl', size: 'l' },
        { from: 0.65, to: 0.81, kicker: 'AUTOHACK CAN IDS · LAPTOP REPLAY', title: 'Built on a real\nCAN IDS.', stats: [
          { value: AH.f1, decimals: 4, label: 'F1 score', tone: 'volt' },
          { value: AH.episodesCaught, unit: `of ${AH.episodesTotal}`, label: 'episodes caught' },
        ], align: 'right', size: 'l' },
        { from: 0.86, to: 0.98, kicker: 'THE HONEST BOUNDARY', title: 'Where it *stops.*', body: `Timing-preserving CAN masquerade recall is ${CY.masqueradeRecallPct}%.`, align: 'right', size: 'm' },
      ],
      callouts: [
        { from: 0.1, to: 0.21, at: [-9.2, 0.45, ZC], dx: -30, dy: -100, title: 'Spoofed frame', body: 'Reports a normal coolant reading.', tone: 'ember' },
        { from: 0.12, to: 0.24, at: [-7.0, 1.0, ZW + 0.2], dx: -170, dy: 70, title: 'A real fault is building', body: 'The gauge climbs while the wire reads normal.' },
        { from: 0.27, to: 0.38, at: [-2.7, 1.4, 0.0], dx: -20, dy: -150, title: 'Two findings, one verdict', body: 'Spoofed channel. Real cooling fault.' },
        { from: 0.43, to: 0.55, at: [TX[2], 5.5, 0.0], dx: -40, dy: -90, title: 'One cube, one scenario', body: 'Lit means classified correctly.' },
        { from: 0.53, to: 0.63, at: [8.5, 1.4, 0.8], dx: 60, dy: -110, title: 'Incident replay on the Pi 5', body: 'Deterministic and CEL-verified.' },
        { from: 0.57, to: 0.66, at: [11.3, 0.95, 1.8], dx: 30, dy: 90, title: 'The language model is optional', body: 'It only explains the verdict.' },
        { from: 0.68, to: 0.8, at: [7.2, 4.0, -3.45], dx: 10, dy: -90, title: 'Replayed on a laptop', body: '2,711,497 test frames, 26 episodes.' },
        { from: 0.73, to: 0.81, at: [9.0, 0.8, -3.45], dx: 40, dy: 90, title: 'Delay p50 190 ms', body: '48,226.9 fps. Peak RSS 426.12 MiB.' },
        { from: 0.88, to: 0.97, at: [GX, 5.0, GZ], dx: 90, dy: -40, title: 'Not covered', body: 'An empty tower, shown on purpose.' },
      ],
      update,
    };
  },
};
