// Chapter s3 · Tools and claim check.
// The model never writes a number: it picks a tool and its arguments, SQL computes the figures from the vehicle's log,
// every figure in the answer is traced to a stored row, and a signal the vehicle does not record is refused.
// Left to right: the call and the log, the claim check, the refusal and the air gap, four people.
import * as THREE from 'three';
import { PAL, mat, rbox, box, cyl, label, curve, glow, blobShadow, range, smooth, smoother, easeOutCubic, easeOutBack, clamp, lerp, shade } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { measure, own, alpha, flat, band, checkGlyph, lockGlyph, textLine, Tether, wrap } from './_ground_util.js';

/* ───────────────────────── facts, derived once from FACTS (nothing typed twice) ───────────────────────── */
const D = FACTS.demo;
const CALL = D.q1Call;
const iSyn = D.a1.indexOf(' Synthetic data:');
const ANSWER = D.a1.slice(0, iSyn);                       // 'The daily average estimated range ranged from ... over 6 days.'
const SYN = D.a1.slice(iSyn + 1);                         // 'Synthetic data: figures use logged driving samples only.'
const FIGS = ANSWER.match(/\d+(?:\.\d+)? km|\d+ Oct|\d+ days/g);   // 298.4 km, 12 Oct, 384.4 km, 7 Oct, 6 days
const iFrom = ANSWER.indexOf('from ');
const LINES = [ANSWER.slice(0, iFrom).trim(), ANSWER.slice(iFrom)];
const isoOfDay = (txt) => [CALL.start, CALL.end].find((d) => String(+d.slice(8, 10)) === txt.split(' ')[0]);
// evidence record behind each figure: each km figure is followed by 'on <date>' in the sentence
const EVID = FIGS.map((f, i) => {
  if (f.endsWith(' km')) return { fig: f, a: CALL.signal, b: isoOfDay(FIGS[i + 1]) };
  if (f.includes('Oct')) return { fig: f, a: 'log date', b: isoOfDay(f) };
  return { fig: f, a: 'window', b: CALL.start, c: `to ${CALL.end}` };
});
const KM_LOW = parseFloat(FIGS[0]), KM_HIGH = parseFloat(FIGS[2]);   // 298.4 (12 Oct), 384.4 (7 Oct)
const POS = FACTS.positioning.split(/(?<=\.)\s+/);        // 4 sentences, verbatim
const CONTROL = FACTS.isolation.controls[4];              // 'Advisory only (QM): no actuation authority'
const PERSONAS = FACTS.ux.personas;
const GLANCE = FACTS.ux.glance;

/* ───────────────────────── layout (local metres) ───────────────────────── */
const XT = -10.6;                                          // model + ticket column
const RING = { x: -8.4, y: 1.95 };
const SLAB = { x: -5.6, y: 0.25, w: 4.6, h: 0.5, d: 1.7 };
const BAR_X = [0, 1, 2, 3, 4, 5].map((i) => -7.35 + 0.7 * i);   // 7 Oct ... 12 Oct (6 days)
const BAR_K = 0.0075;                                      // metres per km (only for the two real bars)
const SLAB_TOP = SLAB.y + SLAB.h / 2;
const PLATE = { cx: 1.6, cy: 4.15, h: 2.35 };
const LEDGER = { cx: 1.6, z: 1.35, w: 8.1, h: 1.5, tilt: 0.26 };
const WALL = { x: 6.7, z: -2.2, w: 4.0, h: 2.9 };
const ANS = { x: 6.7, z: -1.0, w: 4.0, h: 1.0 };
const GAP = { z: -1.0, y: 1.2 };
const SUN = { x: 11.8, z: -1.0, w: 2.2, h: 1.5 };
const PX = [8.2, 9.83, 11.2, 12.57];                    // persona card centres

// the orb's path (t, x, y, z). Keys sit exactly where the story needs the orb: ring, sweep, stamp press, split.
const ORB = [
  [0.0, -11.0, 1.5, 0.0], [0.05, -10.4, 1.7, 1.0], [0.10, -9.3, 1.9, 0.8], [0.13, RING.x, RING.y, 0.0], [0.155, -7.9, 2.9, -0.2],
  [0.185, -7.5, 4.25, 0.0], [0.23, -5.6, 4.3, 0.0], [0.275, -3.6, 4.3, 0.0], [0.32, -1.2, 5.4, 0.4], [0.38, 0.6, 6.0, 0.5],
  [0.45, 2.0, 6.1, 0.5], [0.50, 3.4, 5.9, 0.5], [0.535, 4.5, 5.05, 0.5], [0.555, 5.2, 3.9, 1.0], [0.60, 6.3, 4.7, 1.3],
  [0.67, 8.0, 5.2, 1.1], [0.75, 9.4, 4.6, 0.9], [0.85, 10.3, 3.2, 0.7], [0.93, 10.9, 2.3, 0.3], [1.0, 11.0, 1.5, 0.0],
];
const T_SPLIT = 0.555, T_LAND = 0.625;                     // ghost leaves the orb, reaches the wall
const FIG_T0 = [0.405, 0.425, 0.445, 0.465, 0.485], FIG_LEN = 0.05;

const R = (t, a, b) => smooth(range(t, a, b));
// callout cards shrink to their longest unbreakable word, so keep short word groups together with no-break spaces
const soft = (str, n = 27) => { const out = []; let cur = ''; str.split(' ').forEach((w) => { if (cur && (cur + ' ' + w).length > n) { out.push(cur); cur = w; } else cur = cur ? `${cur}\u00a0${w}` : w; }); if (cur) out.push(cur); return out.join(' '); };
const C_PALE = new THREE.Color('#C9CDD3'), C_INK = new THREE.Color(PAL.ink);

export default {
  id: 's3',
  chapter: 'Tools and claim check',
  pages: 3.4,
  build(ctx) {
    const root = new THREE.Group();
    const tip = ctx.tip;
    const lowQ = ctx.quality === 'low';

    /* ═════════════ 1 · THE CALL AND THE LOG ═════════════ */
    const g1 = new THREE.Group(); root.add(g1);

    // the question (small, quiet context)
    const q1 = D.q1.replace(' between', '\nbetween');
    const q1Text = label(q1, { size: 0.2, weight: 500, align: 'left', color: PAL.ink2 });
    const q1W = q1Text.userData.size.w + 0.35, q1H = q1Text.userData.size.h + 0.28;
    const qChip = rbox(q1W, q1H, 0.06, 0.12, mat.card());
    const qTag = label('QUESTION', { size: 0.13, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    const qGroup = new THREE.Group(); qGroup.position.set(XT + 0.35, 4.45, 0);
    q1Text.position.set(-q1W / 2 + 0.17, -0.01, 0.05);
    qTag.position.set(-q1W / 2 + 0.1, q1H / 2 + 0.16, 0.04);
    qGroup.add(qChip, q1Text, qTag); g1.add(qGroup);
    tip(qGroup, { title: 'The question', body: 'One of the two real demo questions, asked in plain English.' });

    // the model: a small ink block the ticket slides out of
    const block = own(rbox(2.3, 0.7, 1.0, 0.12, mat.ink()));
    block.position.set(XT, 0.35, 0);
    const blockTag = label(FACTS.model.name, { size: 0.15, mono: true, weight: 500, color: '#F2F2EE' });
    blockTag.position.set(XT, 0.33, 0.52);
    const slot = flat(1.9, 0.035, '#000000', 0.55); slot.position.set(XT, 0.7, 0.2); slot.rotation.x = -Math.PI / 2;
    const gModel = new THREE.Group(); gModel.add(block, blockTag, slot); g1.add(gModel);
    tip(block, { title: FACTS.model.name, body: FACTS.model.role });

    // the ticket: the model's whole output
    const TW = 3.1, TH = 1.75;
    const ticket = new THREE.Group();
    const tBody = own(rbox(TW, TH, 0.07, 0.1, mat.card()));
    const callRows = Object.entries(CALL).map(([k, v]) => `${k.padEnd(7)}${v}`).join('\n');
    const tText = label(callRows, { size: 0.2, mono: true, weight: 500, align: 'left', lineHeight: 1.3 });
    tText.position.set(-TW / 2 + 0.26, -0.2, 0.05);
    const tHead = label('tool call', { size: 0.14, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    tHead.position.set(-TW / 2 + 0.26, TH / 2 - 0.26, 0.05);
    const tRule = flat(TW - 0.5, 0.012, PAL.line, 1); tRule.position.set(0, TH / 2 - 0.44, 0.045);
    const punch = new THREE.Mesh(new THREE.CircleGeometry(0.055, 18), mat.basic('#E7E5E0')); punch.position.set(TW / 2 - 0.26, TH / 2 - 0.26, 0.042);
    ticket.add(tBody, tText, tHead, tRule, punch);
    ticket.position.set(XT, 1.45, 0); g1.add(ticket);
    tip(ticket, { title: 'The tool call', body: FACTS.layers[0].does });

    // the typed SQL tool: a ring the orb threads through
    const gRing = new THREE.Group(); gRing.position.set(RING.x, RING.y, 0); gRing.rotation.y = 2.19; g1.add(gRing);
    const ringOuter = own(new THREE.Mesh(new THREE.TorusGeometry(1.0, 0.045, 14, 96), mat.ink()));
    const ringInner = own(new THREE.Mesh(new THREE.TorusGeometry(0.86, 0.01, 6, 96), mat.basic(PAL.steel)));
    const ringTicks = new THREE.Group();
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2; const major = i % 6 === 0;
      const tk = new THREE.Mesh(new THREE.BoxGeometry(0.012, major ? 0.12 : 0.06, 0.012), mat.basic(PAL.ink, 1));
      tk.position.set(Math.cos(a) * 1.0, Math.sin(a) * 1.0, 0); tk.rotation.z = a - Math.PI / 2; tk.position.multiplyScalar(0.93);
      ringTicks.add(tk);
    }
    own(ringTicks);
    gRing.add(ringOuter, ringInner, ringTicks);
    const ringName = label(CALL.tool, { size: 0.3, color: PAL.ink }); ringName.position.set(RING.x - 0.5, 0.62, 0.9);
    const ringSub = label('typed SQL tool', { size: 0.15, mono: true, weight: 500, color: PAL.muted }); ringSub.position.set(RING.x - 0.5, 0.36, 0.9);
    const gRingLabel = new THREE.Group(); gRingLabel.add(ringName, ringSub); g1.add(gRingLabel);
    tip(gRing, { title: 'Typed SQL tool', body: FACTS.layers[2].does });

    // the vehicle log: a slab with thin bars, one per day of the 6-day window
    const gLog = new THREE.Group(); g1.add(gLog);
    const slab = own(rbox(SLAB.w, SLAB.h, SLAB.d, 0.06, mat.card()));
    slab.position.set(SLAB.x, SLAB.y, 0); gLog.add(slab);
    const rulerN = lowQ ? 23 : 46;
    const ruler = new THREE.InstancedMesh(new THREE.BoxGeometry(0.01, 0.006, 0.07), new THREE.MeshBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.35 }), rulerN);
    { const m4 = new THREE.Matrix4(); for (let i = 0; i < rulerN; i++) { const s = i % 5 === 0 ? 1.5 : 1; m4.compose(new THREE.Vector3(SLAB.x - SLAB.w / 2 + 0.2 + (i * (SLAB.w - 0.4)) / (rulerN - 1), SLAB_TOP + 0.004, 0.63), new THREE.Quaternion(), new THREE.Vector3(1, 1, s)); ruler.setMatrixAt(i, m4); } ruler.frustumCulled = false; }
    gLog.add(ruler);
    const logTag = label('vehicle log', { size: 0.14, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    logTag.position.set(SLAB.x - SLAB.w / 2 + 0.12, SLAB_TOP + 0.015, 0.0); logTag.rotation.x = -Math.PI / 2; logTag.position.z = 0.8; logTag.position.y = SLAB_TOP + 0.01;
    gLog.add(logTag);
    tip(slab, { title: 'The vehicle log', body: 'Demo vehicle data is synthetic (21-day fleet, seed 42).' });

    const barMat = (c) => own(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: c, roughness: 0.5, metalness: 0.1 })));
    const bars = BAR_X.map((x, i) => {
      const real = i === 0 || i === 5;
      const m = barMat('#C9CDD3'); m.geometry.translate(0, 0.5, 0); m.scale.set(real ? 0.2 : 0.07, 0.1, real ? 0.2 : 0.07); m.position.set(x, SLAB_TOP, 0);
      m.castShadow = true; gLog.add(m);
      const o = { m, x, real, km: i === 0 ? KM_HIGH : i === 5 ? KM_LOW : 0 };
      if (real) {
        const day = i === 0 ? FIGS[3] : FIGS[1];
        o.H = o.km * BAR_K;
        o.val = label(`${o.km} km`, { size: 0.3, color: PAL.ink }); o.val.position.set(x, SLAB_TOP + o.H + 0.4, 0.2); gLog.add(o.val);
        o.day = label(day, { size: 0.17, mono: true, weight: 500, color: PAL.ink2 }); o.day.position.set(x, SLAB.y - 0.02, SLAB.d / 2 + 0.01); gLog.add(o.day);
        tip(m, { title: `${day}: ${o.km} km`, body: 'Computed by the tool from the log. The model did not write this number.' });
      }
      return o;
    });
    const otherTxt = label('Other days not shown', { size: 0.17, mono: true, weight: 500, color: PAL.muted });
    otherTxt.position.set(SLAB.x, SLAB.y - 0.02, SLAB.d / 2 + 0.01); gLog.add(otherTxt);
    { const ghostHit = new THREE.Mesh(new THREE.BoxGeometry(2.3, 0.9, 0.5), new THREE.MeshBasicMaterial({ visible: false })); ghostHit.position.set(SLAB.x, SLAB_TOP + 0.45, 0); gLog.add(ghostHit); tip(ghostHit, { title: 'Other days not shown', body: 'The window covers 6 days. Only the two values in the answer are drawn; none are invented.' }); }

    // the scanner sheet the orb carries across the log
    const scanner = own(new THREE.Mesh(new THREE.BoxGeometry(0.03, 3.75, 1.9), mat.glass(0.26)));
    scanner.position.y = SLAB_TOP + 1.875; scanner.castShadow = false;
    const scanEdge = flat(0.012, 3.75, PAL.ink, 0.55); scanEdge.rotation.y = Math.PI / 2; scanEdge.position.set(0.02, 0, 0.0);
    scanner.add(scanEdge);
    g1.add(scanner);
    tip(scanner, { title: 'The tool computes', body: 'SQL reads the window from the log and returns the figures. The model only chose the tool.' });

    /* ═════════════ 2 · THE CLAIM CHECK ═════════════ */
    const g2 = new THREE.Group(); root.add(g2);
    const EM = 0.28;
    const l1 = textLine(LINES[0], [], { size: EM });
    const l2 = textLine(LINES[1], FIGS, { size: EM });
    const PW = Math.max(l1.width, l2.width) + 1.15;
    const pTop = PLATE.cy + PLATE.h / 2, pBot = PLATE.cy - PLATE.h / 2, pL = PLATE.cx - PW / 2, pR = PLATE.cx + PW / 2;
    const gPlate = new THREE.Group(); g2.add(gPlate);
    const plateMat = mat.glass(0.42, '#F3F6F9').clone();
    const plate = new THREE.Mesh(rbox(PW, PLATE.h, 0.1, 0.14).geometry, plateMat);
    plate.position.set(PLATE.cx, PLATE.cy, 0); gPlate.add(plate);
    const plateEdge = new THREE.LineSegments(new THREE.EdgesGeometry(plate.geometry, 25), new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.2 }));
    plateEdge.position.copy(plate.position); gPlate.add(plateEdge);
    const rail = own(rbox(PW + 0.16, 0.09, 0.3, 0.04, mat.ink())); rail.position.set(PLATE.cx, pBot - 0.045, 0); gPlate.add(rail);
    const postMat = mat.metal('#8A8D92', 0.32);
    [-1, 1].forEach((s) => {
      const post = cyl(0.045, 0.045, pBot - 0.09, postMat, 16); post.position.set(PLATE.cx + s * (PW / 2 - 0.7), (pBot - 0.09) / 2, -0.12); post.castShadow = true; gPlate.add(post);
      const foot = cyl(0.14, 0.16, 0.04, mat.ink(), 24); foot.position.set(PLATE.cx + s * (PW / 2 - 0.7), 0.02, -0.12); gPlate.add(foot);
      [-1, 1].forEach((u) => { const sc = cyl(0.022, 0.022, 0.03, postMat, 12); sc.rotation.x = Math.PI / 2; sc.position.set(PLATE.cx + s * (PW / 2 - 0.18), pTop - 0.18 + (u < 0 ? -(PLATE.h - 0.36) : 0), 0.055); gPlate.add(sc); });
    });
    own(gPlate.children.filter((c) => c !== plate && c !== plateEdge));
    own(plate);
    // the answer sentence, large, as 3D text
    const synHead = label(SYN, { size: 0.19, weight: 500, align: 'left', color: PAL.muted });
    const synW = measure(SYN, 0.19, false, 500);
    synHead.position.set(pL + 0.5 - 0.12 * 0.19, pTop - 0.36, 0.07);
    l1.group.position.set(pL + 0.5 - l1.pad, pTop - 1.0, 0.07);
    l2.group.position.set(pL + 0.5 - l2.pad, pTop - 1.58, 0.07);
    gPlate.add(synHead, l1.group, l2.group);
    tip(plate, { title: 'The answer', body: 'The demo answer. Its figures come from the tool; the plate shows each one tied to a stored row.' });

    // figure highlight bands + anchor nodes
    const figs = FIGS.map((f, i) => {
      const sg = l2.segs.find((s) => s.fig === i);
      return { text: f, seg: sg, band: null, node: null, i };
    });
    figs.forEach((F) => {
      F.band = band(F.seg.w + 0.1 * EM, 0.34 * EM * 1.25, PAL.volt, 0.0); F.band.userData.base = 0.72;
      F.node = new THREE.Mesh(new THREE.SphereGeometry(0.05, 14, 10), new THREE.MeshBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.0 }));
      gPlate.add(F.band, F.node);
    });
    const placeFigs = () => {
      figs.forEach((F) => {
        const cx = pL + 0.5 - l2.pad + F.seg.x + F.seg.w / 2;
        F.cx = cx;
        F.band.position.set(cx, pTop - 1.58 - 0.16 * EM, 0.062);
        F.node.position.set(cx, pTop - 1.58 - 0.5 * EM - 0.06, 0.08);
      });
    };
    placeFigs();

    // the ledger: stored evidence, one column per figure
    const gLedger = new THREE.Group(); gLedger.position.set(LEDGER.cx, 0, LEDGER.z); gLedger.rotation.x = -LEDGER.tilt; g2.add(gLedger);
    const ledBody = own(rbox(LEDGER.w, LEDGER.h, 0.14, 0.08, mat.card())); ledBody.position.set(0, LEDGER.h / 2, 0); gLedger.add(ledBody);
    const colW = LEDGER.w / FIGS.length;
    const ledgerCols = EVID.map((E, i) => {
      const cxl = (i - (FIGS.length - 1) / 2) * colW;
      const grp = new THREE.Group(); grp.position.set(cxl, 0, 0.08); gLedger.add(grp);
      const val = label(E.fig, { size: 0.27, color: PAL.ink, align: 'center' }); val.position.set(0, LEDGER.h - 0.52, 0);
      const l1t = label(E.a, { size: 0.17, mono: true, weight: 500, color: PAL.muted }); l1t.position.set(0, LEDGER.h - 0.86, 0);
      const l2t = label(E.b, { size: 0.17, mono: true, weight: 500, color: PAL.ink2 }); l2t.position.set(0, LEDGER.h - 1.12, 0);
      grp.add(val, l1t, l2t);
      if (E.c) { const l3t = label(E.c, { size: 0.17, mono: true, weight: 500, color: PAL.ink2 }); l3t.position.set(0, LEDGER.h - 1.36, 0); grp.add(l3t); }
      if (i > 0) { const dv = flat(0.01, LEDGER.h - 0.34, PAL.line, 1); dv.position.set(cxl - colW / 2, LEDGER.h / 2 - 0.05, 0.075); gLedger.add(dv); }
      const port = new THREE.Mesh(new THREE.TorusGeometry(0.055, 0.014, 8, 24), mat.basic(PAL.ink, 1)); port.position.set(cxl, LEDGER.h - 0.1, 0.08); own(port); gLedger.add(port);
      const dot = new THREE.Mesh(new THREE.CircleGeometry(0.03, 14), mat.basic(PAL.ink, 1)); dot.position.set(cxl, LEDGER.h - 0.1, 0.081); own(dot); gLedger.add(dot);
      const chk = checkGlyph(PAL.ink, 0.2, 0.034); chk.position.set(cxl + colW / 2 - 0.26, LEDGER.h - 0.3, 0.085); own(chk); gLedger.add(chk);
      const ringPulse = new THREE.Mesh(new THREE.RingGeometry(0.07, 0.085, 32), new THREE.MeshBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0, depthWrite: false })); ringPulse.position.set(cxl, LEDGER.h - 0.1, 0.082); gLedger.add(ringPulse);
      return { grp, val, l1t, l2t, l3t: grp.children[3], chk, port, dot, ringPulse, cxl };
    });
    const ledTag = label('stored evidence', { size: 0.14, mono: true, weight: 500, color: PAL.muted, align: 'left' });
    ledTag.position.set(-LEDGER.w / 2 + 0.02, LEDGER.h + 0.14, 0.08); gLedger.add(ledTag);
    own(gLedger.children.filter((c) => c !== ledBody));
    tip(ledBody, { title: 'Stored evidence', body: 'Each column is the stored row behind one figure in the answer.' });

    // tethers: figure node on the plate to its port on the ledger (world coords, computed after the ledger transform)
    root.updateMatrixWorld(true);
    const tethers = figs.map((F, i) => {
      const port = new THREE.Vector3(ledgerCols[i].cxl, LEDGER.h - 0.1, 0.08); gLedger.localToWorld(port);
      const t = new Tether(F.node.position, port, { radius: 0.014 });
      g2.add(t.mesh);
      return t;
    });
    tethers.forEach((t) => tip(t.mesh, { title: 'A traced figure', body: 'Every figure in the answer is checked against stored evidence before the driver sees it.' }));

    // the evidence drawer: slides out of the ledger's right end
    const DRW = 2.9, DRH = 2.5;
    const gDrawer = new THREE.Group(); g2.add(gDrawer);
    const drBody = own(rbox(DRW, DRH, 0.14, 0.08, mat.card())); drBody.position.set(0, DRH / 2, 0); gDrawer.add(drBody);
    const drTab = label('Evidence drawer', { size: 0.2, color: PAL.ink, align: 'left' }); drTab.position.set(-DRW / 2 + 0.2 - 0.024, DRH - 0.26, 0.08);
    const drRows = [['tool', [CALL.tool]], ['signal', [CALL.signal]], ['window', [CALL.start, `to ${CALL.end}`]], ['source', ['vehicle log', '(synthetic fleet)']]];
    gDrawer.add(drTab);
    let ry = DRH - 0.58;
    drRows.forEach(([k, vs]) => {
      const rule = flat(DRW - 0.4, 0.008, PAL.line, 1); rule.position.set(0, ry + 0.1, 0.075); gDrawer.add(rule);
      const kk = label(k, { size: 0.16, mono: true, weight: 500, color: PAL.muted, align: 'left' }); kk.position.set(-DRW / 2 + 0.2 - 0.02, ry - 0.06, 0.08); gDrawer.add(kk);
      vs.forEach((v, j) => { const vv = label(v, { size: 0.16, mono: true, weight: 500, color: PAL.ink, align: 'left' }); vv.position.set(-DRW / 2 + 1.0 - 0.02, ry - 0.06 - j * 0.2, 0.08); gDrawer.add(vv); });
      ry -= 0.14 + Math.max(1, vs.length) * 0.2 + 0.04;
    });
    const handle = own(rbox(0.5, 0.06, 0.06, 0.03, mat.ink())); handle.position.set(0, 0.14, 0.1); gDrawer.add(handle);
    own(gDrawer.children.filter((c) => c !== drBody && c !== handle));
    gDrawer.position.set(LEDGER.cx + LEDGER.w / 2 + 0.1 + DRW / 2, 0, LEDGER.z - 0.15); gDrawer.rotation.x = -LEDGER.tilt;
    const DRAWER_X1 = gDrawer.position.x;
    tip(drBody, { title: 'Evidence drawer', body: 'Tool, window and source: what produced the figures in the answer.' });

    // the verdict stamp
    const gStamp = new THREE.Group(); g2.add(gStamp);
    const stampMat = new THREE.MeshStandardMaterial({ color: PAL.volt, emissive: PAL.volt, emissiveIntensity: 0.32, roughness: 0.4, transparent: true });
    const stampBody = new THREE.Mesh(rbox(1.95, 0.64, 0.07, 0.32).geometry, stampMat); stampBody.castShadow = true; stampBody.userData._owned = true;
    const stampTxt = label('Grounded', { size: 0.3, color: PAL.ink, weight: 650 }); stampTxt.position.set(0.18, 0, 0.045);
    const stampChk = checkGlyph(PAL.ink, 0.3, 0.05); stampChk.position.set(-0.68, 0, 0.045);
    const stampRing = new THREE.Mesh(new THREE.RingGeometry(0.96, 1.0, 64), new THREE.MeshBasicMaterial({ color: PAL.voltInk, transparent: true, opacity: 0, depthWrite: false })); stampRing.position.z = 0.0; stampRing.scale.set(1, 0.34, 1);
    gStamp.add(stampBody, stampTxt, stampChk, stampRing);
    own(stampChk);
    const STAMP = { x: pR - 1.25, y: pTop - 0.34, z: 0.14 };
    gStamp.position.set(STAMP.x, STAMP.y, STAMP.z); gStamp.rotation.z = -0.045;
    tip(stampBody, { title: 'Grounded', body: `All ${FIGS.length} figures matched stored rows, so the answer is shown.` });

    /* ═════════════ 3 · THE REFUSAL ═════════════ */
    const g3 = new THREE.Group(); root.add(g3);
    // the frosted wall
    const gWall = new THREE.Group(); gWall.position.set(WALL.x, 0, WALL.z); g3.add(gWall);
    const wallMat = mat.glass(0.62, '#F1F4F7').clone();
    const wall = new THREE.Mesh(rbox(WALL.w, WALL.h, 0.2, 0.12).geometry, wallMat); wall.position.y = 0.1 + WALL.h / 2; gWall.add(wall);
    const wallEdge = new THREE.LineSegments(new THREE.EdgesGeometry(wall.geometry, 25), new THREE.LineBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.22 })); wallEdge.position.copy(wall.position); gWall.add(wallEdge);
    const wallBase = own(rbox(WALL.w + 0.2, 0.1, 0.34, 0.04, mat.ink())); wallBase.position.y = 0.05; gWall.add(wallBase);
    const wallLine = flat(WALL.w - 0.5, 0.018, PAL.ember, 0.85); wallLine.position.set(0, 0.62, 0.108); gWall.add(wallLine);
    const wallText = label('This vehicle does not\nrecord that signal', { size: 0.36, color: PAL.ink, lineHeight: 1.12 }); wallText.position.set(0, 1.95, 0.12); gWall.add(wallText);
    const wallTag = label('NO SUCH SIGNAL', { size: 0.14, mono: true, weight: 500, color: PAL.muted, align: 'left' }); wallTag.position.set(-WALL.w / 2 + 0.28, WALL.h - 0.1, 0.12); gWall.add(wallTag);
    own(wall); own(wallBase);
    tip(wall, { title: 'No such signal', body: 'This vehicle does not record that signal, so there is nothing for a tool to compute.' });

    // the second question: a chip that docks above the wall
    const q3Txt = label(wrap(D.q3, 42), { size: 0.17, weight: 500, align: 'left', color: PAL.ink2, lineHeight: 1.25 });
    const q3W = q3Txt.userData.size.w + 0.4, q3H = q3Txt.userData.size.h + 0.3;
    const q3 = new THREE.Group();
    const q3Body = own(rbox(q3W, q3H, 0.06, 0.12, mat.card()));
    q3Txt.position.set(-q3W / 2 + 0.17, -0.01, 0.05);
    const q3Tag = label('QUESTION', { size: 0.13, mono: true, weight: 500, color: PAL.muted, align: 'left' }); q3Tag.position.set(-q3W / 2 + 0.1, q3H / 2 + 0.16, 0.04);
    q3.add(q3Body, q3Txt, q3Tag); g3.add(q3);
    tip(q3, { title: 'A second question', body: 'The other real demo question: it asks the assistant to move a sunshade.' });
    const Q3_DOCK = new THREE.Vector3(WALL.x, WALL.h + 0.95, WALL.z + 0.1);

    // the branch: dotted path from the split point to the wall, and the ghost orb that rides it
    const S0 = new THREE.Vector3(ORB[13][1], ORB[13][2], ORB[13][3]);
    const W0 = new THREE.Vector3(WALL.x - 0.5, 1.75, WALL.z + 0.2);
    const branch = curve([S0.toArray(), [S0.x + 0.15, S0.y - 0.7, S0.z - 0.5], [WALL.x - 0.9, 2.3, -0.5], [WALL.x - 0.6, 2.0, WALL.z + 1.1], W0.toArray()]);
    const nPath = lowQ ? 14 : 28;
    const pathDots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.035, 8, 6), new THREE.MeshBasicMaterial({ color: PAL.ink2 }), nPath);
    pathDots.frustumCulled = false; g3.add(pathDots);
    const pathPts = Array.from({ length: nPath }, (_, i) => branch.getPointAt((i + 0.5) / nPath));
    const ghost = new THREE.Group();
    const ghostCore = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 16), new THREE.MeshStandardMaterial({ color: PAL.volt, emissive: PAL.volt, emissiveIntensity: 0.45, roughness: 0.35, transparent: true, opacity: 0.8 }));
    const ghostHalo = glow(PAL.volt, 1.0, 0.35);
    ghost.add(ghostCore, ghostHalo); g3.add(ghost);
    const hitRing = new THREE.Mesh(new THREE.RingGeometry(0.2, 0.225, 48), new THREE.MeshBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0, depthWrite: false })); hitRing.position.copy(W0).add(new THREE.Vector3(0, 0, 0.12)); g3.add(hitRing);

    // the abstain answer card
    const gAns = new THREE.Group(); gAns.position.set(ANS.x, 0, ANS.z); g3.add(gAns);
    const ansBody = own(rbox(ANS.w, ANS.h, 0.1, 0.1, mat.card())); ansBody.position.y = ANS.h / 2 + 0.04; gAns.add(ansBody);
    const ansTxt = label(D.a3.replace(', so', ',\nso'), { size: 0.19, weight: 520, align: 'left', lineHeight: 1.22 });
    ansTxt.position.set(-ANS.w / 2 + 0.28 - 0.024, ANS.h / 2 - 0.02, 0.07); gAns.add(ansTxt);
    const ansTag = label('ANSWER', { size: 0.13, mono: true, weight: 500, color: PAL.muted, align: 'left' }); ansTag.position.set(-ANS.w / 2 + 0.28 - 0.016, ANS.h - 0.12, 0.07); gAns.add(ansTag);
    // ABSTAIN badge: ember outline pill
    const bw = 1.12, bh = 0.34;
    const badge = new THREE.Group();
    const bOut = rbox(bw, bh, 0.04, 0.17, mat.basic(PAL.ember)); const bIn = rbox(bw - 0.05, bh - 0.05, 0.044, 0.145, mat.basic('#FEFDFC'));
    const bTxt = label('ABSTAIN', { size: 0.17, mono: true, weight: 600, color: PAL.ember }); bTxt.position.z = 0.03;
    badge.add(bOut, bIn, bTxt); own(badge); badge.position.set(ANS.w / 2 - 0.2 - bw / 2, ANS.h + 0.1, 0.075);
    gAns.add(badge);
    // connector stub on the card's right side (open end)
    const stubY = 0.55;
    const stubA = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.4, 12), mat.ink()); stubA.rotation.z = Math.PI / 2; stubA.position.set(ANS.w / 2 + 0.2, stubY, 0.0); gAns.add(stubA);
    const stubAcap = new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.012, 8, 20), mat.ink()); stubAcap.rotation.y = Math.PI / 2; stubAcap.position.set(ANS.w / 2 + 0.4, stubY, 0); gAns.add(stubAcap);
    own(gAns.children.filter((c) => c !== ansBody && c !== badge));
    tip(ansBody, { title: 'Abstain', body: D.a3 });
    tip(badge, { title: 'ABSTAIN', body: 'Counted as a correct outcome when the right answer is to abstain.' });

    // the air gap, the lock and the sunshade
    const gGap = new THREE.Group(); g3.add(gGap);
    const gx0 = ANS.x + ANS.w / 2 + 0.4, gx1 = SUN.x - SUN.w / 2 - 0.4, gxm = (gx0 + gx1) / 2;
    const gSun = new THREE.Group(); gSun.position.set(SUN.x, 0, SUN.z); gGap.add(gSun);
    const sunFrame = own(rbox(SUN.w, SUN.h, 0.12, 0.12, mat.satin('#FEFDFC', 0.5, 0.05))); sunFrame.position.y = 0.55 + SUN.h / 2; gSun.add(sunFrame);
    const sunGlass = new THREE.Mesh(new THREE.PlaneGeometry(SUN.w - 0.3, SUN.h - 0.3), new THREE.MeshBasicMaterial({ color: '#DDE3EA', transparent: true, opacity: 0.7 })); sunGlass.position.set(0, 0.55 + SUN.h / 2, 0.065); gSun.add(sunGlass);
    const nSlat = 7;
    for (let i = 0; i < nSlat; i++) {   // partially closed: slats fill the top half
      const sl = flat(SUN.w - 0.3, 0.07, '#B9C0C9', 1); sl.position.set(0, 0.55 + SUN.h - 0.15 - 0.1 - i * 0.1, 0.07); gSun.add(sl);
    }
    const sunFeet = [-1, 1].map((s) => { const f = cyl(0.04, 0.05, 0.55, mat.metal('#8A8D92', 0.32), 12); f.position.set(s * (SUN.w / 2 - 0.35), 0.275, -0.02); gSun.add(f); return f; });
    const sunTag = label('Sunshade', { size: 0.2, color: PAL.ink }); sunTag.position.set(0, 0.55 + SUN.h + 0.28, 0.06); gSun.add(sunTag);
    const stubB = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.4, 12), mat.ink()); stubB.rotation.z = Math.PI / 2; stubB.position.set(-SUN.w / 2 - 0.2, stubY, 0); gSun.add(stubB);
    const stubBcap = new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.012, 8, 20), mat.ink()); stubBcap.rotation.y = Math.PI / 2; stubBcap.position.set(-SUN.w / 2 - 0.4, stubY, 0); gSun.add(stubBcap);
    own(gSun.children.filter((c) => c !== sunFrame && !sunFeet.includes(c)));
    own(sunFrame); sunFeet.forEach(own);
    tip(sunFrame, { title: 'Sunshade', body: 'The question asked for an action. The assistant only advises; it cannot move this.' });
    // brackets facing each other, lock between them, no wire
    const brk = (x) => { const b = flat(0.02, 0.7, PAL.ink, 0.7); b.position.set(x, stubY + 0.05, GAP.z); return b; };
    const brkL = brk(gx0 + 0.08), brkR = brk(gx1 - 0.08);
    const lock = lockGlyph(1.5); lock.position.set(gxm, 1.35, GAP.z);
    const airTxt = label('AIR GAP', { size: 0.2, mono: true, weight: 600, color: PAL.ink }); airTxt.position.set(gxm, 0.92, GAP.z + 0.02);
    const airSub = label('advisory only (QM)', { size: 0.15, mono: true, weight: 500, color: PAL.muted }); airSub.position.set(gxm, 0.7, GAP.z + 0.02);
    gGap.add(brkL, brkR, lock, airTxt, airSub);
    own(lock); own(brkL); own(brkR);
    tip(lock, { title: CONTROL.split(':')[0], body: 'No actuation authority.' });
    tip(airTxt, { title: 'Air gap', body: 'No wire connects the answer to the sunshade.' });

    /* ═════════════ 4 · FOUR PEOPLE ═════════════ */
    const g4 = new THREE.Group(); root.add(g4);
    const cards = PERSONAS.map((name, i) => {
      const w = i === 0 ? 1.75 : 1.25, h = i === 0 ? 2.35 : 1.55;
      const grp = new THREE.Group(); grp.position.set(PX[i], 0, -0.2);
      const body = own(rbox(w, h, 0.09, 0.14, mat.card())); body.position.y = h / 2 + 0.04; grp.add(body);
      const idx = label(String(i + 1).padStart(2, '0'), { size: 0.13, mono: true, weight: 500, color: PAL.muted, align: 'left' }); idx.position.set(-w / 2 + 0.18 - 0.016, h - 0.1, 0.06);
      const nm = label(i === 0 ? name : name.replace(' ', '\n'), { size: i === 0 ? 0.24 : 0.2, lineHeight: 1.08, color: PAL.ink, weight: 640, align: 'left', letterSpacing: -0.01 });
      nm.position.set(-w / 2 + 0.18 - 0.12 * (i === 0 ? 0.24 : 0.2), i === 0 ? h - 0.46 : 0.42, 0.06);
      grp.add(idx, nm);
      // glyphs
      const gl = new THREE.Group(); const gm = mat.ink();
      if (i === 0) { // steering wheel
        gl.add(new THREE.Mesh(new THREE.TorusGeometry(0.2, 0.03, 10, 40), gm));
        [0, 2.4, 3.88].forEach((a) => { const sp = box(0.36, 0.028, 0.028, gm); sp.rotation.z = a; sp.position.set(0, 0, 0); gl.add(sp); });
        gl.add(new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.04, 14), gm).rotateX(Math.PI / 2));
        gl.position.set(w / 2 - 0.4, h - 0.36, 0.07);
      } else if (i === 1) { // spanner
        const hd = rbox(0.42, 0.07, 0.04, 0.03, gm); hd.rotation.z = Math.PI / 4; gl.add(hd);
        const jaw = new THREE.Mesh(new THREE.TorusGeometry(0.1, 0.035, 8, 24, Math.PI * 1.6), gm); jaw.position.set(0.17, 0.17, 0); jaw.rotation.z = -Math.PI * 0.12; gl.add(jaw);
        gl.position.set(0, h - 0.5, 0.07);
      } else if (i === 2) { // fleet: a small grid of dots
        for (let a = 0; a < 3; a++) for (let b = 0; b < 2; b++) { const d = new THREE.Mesh(new THREE.CircleGeometry(0.05, 16), mat.basic(a === 1 && b === 0 ? PAL.ink : PAL.paint)); d.position.set((a - 1) * 0.16, (b - 0.5) * 0.16, 0); gl.add(d); }
        gl.position.set(0, h - 0.5, 0.07);
      } else { // validation: ring with a check
        gl.add(new THREE.Mesh(new THREE.TorusGeometry(0.19, 0.028, 10, 36), gm));
        const ck = checkGlyph(PAL.ink, 0.3, 0.045); gl.add(ck);
        gl.position.set(0, h - 0.5, 0.07);
      }
      grp.add(gl);
      own(grp.children.filter((c) => c !== body && c !== gl)); own(gl);
      g4.add(grp);
      const bodies = { grp, body, w, h, name };
      return bodies;
    });
    // the driver's glance screen: a short sentence and one card
    const drv = cards[0];
    const scr = new THREE.Group(); scr.position.set(0, 0.2 + 0.62, 0.09); drv.grp.add(scr);
    const scrBody = own(rbox(1.45, 1.1, 0.05, 0.1, mat.satin('#17181B', 0.45, 0.1))); scr.add(scrBody);
    const scrHead = label('GLANCE MODE', { size: 0.1, mono: true, weight: 500, color: '#A9ADB3', align: 'left' }); scrHead.position.set(-0.62, 0.43, 0.03);
    const scrSent = label('Range over 6 days', { size: 0.17, weight: 600, color: '#F7F6F3', align: 'left' }); scrSent.position.set(-0.62 - 0.02, 0.22, 0.03);
    const scrCard = new THREE.Group(); scrCard.position.set(0, -0.2, 0.03);
    const scrCardBody = rbox(1.25, 0.52, 0.03, 0.08, mat.basic('#FEFDFC')); scrCardBody.castShadow = false;
    const scrNum = label(`${KM_LOW} to ${KM_HIGH} km`, { size: 0.15, weight: 650, color: PAL.ink }); scrNum.position.set(0, 0.07, 0.025);
    const scrSyn = label('Synthetic data', { size: 0.1, mono: true, weight: 500, color: PAL.muted }); scrSyn.position.set(0, -0.12, 0.025);
    scrCard.add(scrCardBody, scrNum, scrSyn);
    scr.add(scrHead, scrSent, scrCard);
    own(scr.children.filter((c) => c !== scrBody && c !== scrCard)); own(scrCard);
    // the driver's name sits above the screen, so nudge it: glyph + name at top, screen below
    tip(scr, { title: `${GLANCE.screens} glance screens`, body: GLANCE.note });
    PERSONAS.forEach((p, i) => {
      if (i === 0) tip(cards[i].body, { title: p, body: 'Gets a glance-mode screen: a short sentence and one card.' });
      else tip(cards[i].body, { title: p, body: 'One of the four kinds of people the answer is written for.' });
    });

    /* ═════════════ shadows + ground details ═════════════ */
    const ledgerShadow = blobShadow(1, 0.16); ledgerShadow.scale.set(LEDGER.w * 0.55, 1.1, 1); ledgerShadow.position.set(LEDGER.cx, 0.004, LEDGER.z + 0.1); g2.add(ledgerShadow);
    const plateShadow = blobShadow(1, 0.1); plateShadow.scale.set(PW * 0.5, 0.9, 1); plateShadow.position.set(PLATE.cx, 0.004, 0.4); g2.add(plateShadow);
    const logShadow = blobShadow(1, 0.14); logShadow.scale.set(3.0, 1.1, 1); logShadow.position.set(SLAB.x, 0.004, 0.2); g1.add(logShadow);
    const wallShadow = blobShadow(1, 0.12); wallShadow.scale.set(2.6, 0.8, 1); wallShadow.position.set(WALL.x, 0.004, WALL.z + 0.3); g3.add(wallShadow);

    // fonts can arrive after build: re-measure and re-place the sentence once they are ready
    const relayout = () => {
      l1.relayout(); l2.relayout();
      l1.group.position.x = pL + 0.5 - l1.pad; l2.group.position.x = pL + 0.5 - l2.pad;
      figs.forEach((F) => { F.band.geometry.dispose(); const nb = band(F.seg.w + 0.1 * EM, 0.34 * EM * 1.25, PAL.volt, 0); F.band.geometry = nb.geometry; });
      placeFigs(); tethers.forEach((tt, i) => tt.setEnds(figs[i].node.position, tt.b));
    };
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { try { relayout(); } catch (e) { /* ignore */ } });

    /* ═════════════ the story, scrubbed by t ═════════════ */
    const ghostV = new THREE.Vector3();
    const dotM = new THREE.Matrix4(), dotQ = new THREE.Quaternion(), dotS = new THREE.Vector3(), dotP = new THREE.Vector3();
    const plV = new THREE.Vector3();

    function update(t, dt, time) {
      const pl = plV.copy(ctx.pulse.pos); root.worldToLocal(pl);
      const calm = ctx.reduced ? 0 : 1;

      /* — 1 · call and log — */
      g1.visible = t < 0.52;
      if (g1.visible) {
        alpha(qGroup, R(t, 0.004, 0.04));
        alpha(gModel, R(t, 0.01, 0.05));
        const tk = R(t, 0.035, 0.09);
        ticket.position.y = lerp(0.5, 1.45, easeOutCubic(range(t, 0.035, 0.09)));
        alpha(ticket, tk);
        const lines = R(t, 0.065, 0.11); tText.material.opacity = lines; tHead.material.opacity = lines;
        alpha(gRing, R(t, 0.07, 0.115));
        alpha(gRingLabel, R(t, 0.09, 0.125));
        alpha(gLog, R(t, 0.1, 0.15));
        // the sheet follows the orb while it sweeps the log
        const sweep = t > 0.165 && t < 0.31;
        const sx = clamp(pl.x, SLAB.x - SLAB.w / 2 + 0.1, SLAB.x + SLAB.w / 2 - 0.1);
        const sa = R(t, 0.165, 0.185) * (1 - R(t, 0.285, 0.31));
        scanner.position.x = sx; alpha(scanner, sa); scanner.visible = sweep && sa > 0.004;
        const hl = R(t, 0.27, 0.31);
        bars.forEach((b) => {
          const p = smooth(range(sx, b.x - 0.35, b.x + 0.05)) * (t > 0.165 ? 1 : 0);
          if (b.real) {
            const h = lerp(0.1, b.H, easeOutCubic(p));
            b.m.scale.y = h;
            b.m.material.color.copy(C_PALE).lerp(C_INK, hl);
            b.val.position.y = SLAB_TOP + h + 0.4; b.val.material.opacity = R(p, 0.8, 1);
            b.day.material.opacity = 0.6 + 0.4 * R(p, 0.3, 0.8);
          } else {
            b.m.scale.y = 0.1; b.m.material.color.set('#D6D9DE');
            b.m.material.opacity = 0.55 + 0.25 * p;
          }
        });
        otherTxt.material.opacity = 0.9 * R(t, 0.13, 0.17);
        logTag.material.opacity = R(t, 0.11, 0.15);
      }

      /* — 2 · claim check — */
      if (t > 0.22) {
        const fo = 1 - R(t, 0.6, 0.68);
        g2.visible = fo > 0.004;
        const pa = R(t, 0.235, 0.295) * fo;
        alpha(gPlate, pa);
        plate.material.opacity = 0.42 * pa; plateEdge.material.opacity = 0.2 * pa;
        gPlate.position.y = (1 - easeOutCubic(range(t, 0.235, 0.3))) * -0.5;
        figs.forEach((F, i) => { F.p = range(t, FIG_T0[i], FIG_T0[i] + FIG_LEN); F.v = smooth(range(F.p, 0.45, 0.7)); });
        // the sentence assembles line by line; figures wait, dim, until verified
        synHead.material.opacity = 0.9 * R(t, 0.27, 0.31) * pa;
        l1.segs.forEach((s) => { s.mesh.material.opacity = R(t, 0.285, 0.325) * pa; s.mesh.position.y = (1 - easeOutCubic(range(t, 0.285, 0.33))) * -0.12; });
        l2.segs.forEach((s) => {
          const r = R(t, 0.31, 0.365) * pa; s.mesh.position.y = (1 - easeOutCubic(range(t, 0.31, 0.37))) * -0.12;
          s.mesh.material.opacity = s.fig >= 0 ? r * (0.34 + 0.66 * figs[s.fig].v) : r;
        });
        // the ledger rises after the beat
        const la = R(t, 0.375, 0.425) * fo;
        alpha(gLedger, la);
        figs.forEach((F, i) => {
          const p = F.p;
          F.band.material.opacity = F.band.userData.base * F.v * pa;
          F.node.material.opacity = 0.9 * R(t, 0.32, 0.37) * pa;
          const sc = 1 + 1.1 * Math.sin(Math.PI * clamp((p - 0.5) / 0.25)); F.node.scale.setScalar(sc);
          tethers[i].set(p * (t > 0.38 ? 1 : 0)); tethers[i].mesh.material.opacity = 0.9 * fo;
          const C = ledgerCols[i];
          const lit = F.v;
          C.val.material.opacity = (0.28 + 0.72 * lit) * la; C.l1t.material.opacity = (0.28 + 0.72 * lit) * la; C.l2t.material.opacity = (0.28 + 0.72 * lit) * la;
          if (C.l3t && C.l3t !== C.dot) C.l3t.material.opacity = (0.28 + 0.72 * lit) * la;
          const pop = easeOutBack(range(p, 0.62, 0.86), 3.2);
          C.chk.scale.setScalar(Math.max(0.0001, pop)); C.chk.visible = p > 0.62;
          const pulse = range(p, 0.6, 0.92);
          C.ringPulse.material.opacity = 0.6 * (1 - pulse) * (pulse > 0 && pulse < 1 ? 1 : 0); C.ringPulse.scale.setScalar(1 + pulse * 2.6);
          C.port.material.opacity = la; C.dot.material.opacity = la;
        });
        // drawer slides out, then tucks away before the refusal
        alpha(gDrawer, R(t, 0.45, 0.48) * (1 - R(t, 0.575, 0.6)));
        gDrawer.position.x = lerp(LEDGER.cx + LEDGER.w / 2 - 1.2, DRAWER_X1, easeOutCubic(R(t, 0.45, 0.51)));
        // the stamp
        const sp = range(t, 0.528, 0.565);
        const sOn = sp > 0 ? 1 : 0;
        const sEase = easeOutBack(clamp(sp * 1.35), 2.2);
        gStamp.visible = sOn > 0 && fo > 0.004 && R(t, 0.235, 0.295) > 0.9;
        const drop = 1 - easeOutCubic(clamp(sp * 1.6));
        gStamp.position.set(STAMP.x, STAMP.y + drop * 0.5, STAMP.z + drop * 0.7);
        gStamp.scale.setScalar(lerp(1.7, 1, clamp(sEase, 0, 1.2)) * (sp > 0 ? 1 : 0.001));
        stampMat.opacity = smooth(range(sp, 0, 0.25)) * fo;
        stampTxt.material.opacity = smooth(range(sp, 0.1, 0.4)) * fo;
        stampChk.traverse((o) => { if (o.material) o.material.opacity = smooth(range(sp, 0.1, 0.4)) * fo; });
        const rw = range(sp, 0.35, 1);
        stampRing.material.opacity = 0.55 * (1 - rw) * (rw > 0 ? 1 : 0) * fo; stampRing.scale.set(1 + rw * 1.8, (1 + rw * 1.8) * 0.34, 1);
        plateShadow.material.opacity = 0.9 * pa; ledgerShadow.material.opacity = la;
      } else g2.visible = false;

      /* — 3 · refusal — */
      g3.visible = t > 0.5;
      if (g3.visible) {
        const wa = R(t, 0.5, 0.56) * (1 - R(t, 0.855, 0.89));
        alpha(gWall, wa);
        wall.material.opacity = 0.62 * wa; wallEdge.material.opacity = 0.22 * wa;
        wallText.material.opacity = R(t, T_LAND - 0.005, T_LAND + 0.035) * wa;
        wallTag.material.opacity = R(t, T_LAND, T_LAND + 0.03) * wa;
        wallLine.material.opacity = 0.85 * R(t, T_LAND + 0.01, T_LAND + 0.05) * wa;
        wallShadow.material.opacity = wa;
        // the branch
        const u = smooth(range(t, T_SPLIT, T_LAND));
        const showBranch = t > T_SPLIT - 0.003 && t < 0.86;
        for (let i = 0; i < nPath; i++) {
          const f = (i + 0.5) / nPath; const s = u > f ? 1 : 0;
          const fade = 1 - R(t, 0.7, 0.8);
          dotS.setScalar(Math.max(0.0001, s * (showBranch ? fade : 0)));
          dotM.compose(pathPts[i], dotQ.identity(), dotS); pathDots.setMatrixAt(i, dotM);
        }
        pathDots.instanceMatrix.needsUpdate = true;
        const gp = branch.getPointAt(clamp(u, 0, 1)); ghost.position.copy(gp);
        ghost.visible = t > T_SPLIT && t < T_LAND + 0.012;
        const gscale = 1 - R(t, T_LAND - 0.006, T_LAND + 0.012);
        ghost.scale.setScalar(Math.max(0.001, gscale));
        ghostHalo.material.opacity = 0.35 * (0.8 + 0.2 * Math.sin(time * 5 * calm));
        // the question chip glides along, growing, and docks above the wall
        const cu = smooth(range(t, T_SPLIT, T_LAND + 0.02));
        const cp = branch.getPointAt(clamp(cu * 0.97, 0, 1)); cp.y += 0.55;
        q3.position.copy(cp).lerp(Q3_DOCK, smooth(range(cu, 0.45, 1)));
        q3.scale.setScalar(lerp(0.32, 1, smooth(range(cu, 0, 0.9))));
        alpha(q3, R(t, T_SPLIT - 0.002, T_SPLIT + 0.025) * (1 - R(t, 0.7, 0.74)));
        // the wall catches it
        const hr = range(t, T_LAND - 0.002, T_LAND + 0.05);
        hitRing.material.opacity = 0.5 * (1 - hr) * (hr > 0 ? 1 : 0); hitRing.scale.setScalar(1 + hr * 5);
        // the answer and its badge
        alpha(gAns, R(t, T_LAND + 0.01, T_LAND + 0.05) * (1 - R(t, 0.855, 0.89)));
        gAns.position.y = (1 - easeOutCubic(range(t, T_LAND + 0.01, T_LAND + 0.06))) * -0.3;
        const bg = easeOutBack(range(t, T_LAND + 0.05, T_LAND + 0.08), 2.4);
        badge.scale.setScalar(Math.max(0.0001, bg));
        // the air gap and the sunshade
        const ga = R(t, 0.69, 0.75) * (1 - R(t, 0.855, 0.89));
        alpha(gGap, ga);
        sunGlass.material.opacity = 0.7 * ga;
        gSun.position.y = (1 - easeOutCubic(range(t, 0.69, 0.75))) * -0.3;
        lock.rotation.y = Math.sin(time * 0.8 * calm) * 0.18;
        lock.position.y = 1.35 + Math.sin(time * 1.1 * calm) * 0.025;
        // slats drift down a hair: the shade is partly closed
        const gapRise = R(t, 0.72, 0.78);
        airTxt.material.opacity = gapRise * ga; airSub.material.opacity = gapRise * ga;
        brkL.material.opacity = 0.7 * gapRise * ga; brkR.material.opacity = 0.7 * gapRise * ga;
      }
      // the main orb: shown a little larger while it verifies and stamps
      if (t > 0.38 && t < 0.56) ctx.pulse.scale = 1 + 0.35 * R(t, 0.38, 0.42) * (1 - R(t, 0.53, 0.56));

      /* — 4 · four people — */
      g4.visible = t > 0.86;
      if (g4.visible) {
        cards.forEach((c, i) => {
          const a = R(t, 0.875 + i * 0.014, 0.93 + i * 0.014);
          alpha(c.grp, a);
          c.grp.position.y = (1 - easeOutCubic(range(t, 0.875 + i * 0.014, 0.95 + i * 0.014))) * -0.4;
        });
        const sa2 = R(t, 0.93, 0.97);
        scrHead.material.opacity = sa2; scrSent.material.opacity = sa2; scrNum.material.opacity = sa2; scrSyn.material.opacity = sa2;
      }
    }

    // pre-place figure verification state before first update
    figs.forEach((F) => { F.v = 0; F.p = 0; });

    /* ═════════════ cameras, beats, callouts ═════════════ */
    const cam = [
      { t: 0.00, pos: [-6.8, 3.6, 11.6], look: [-8.0, 2.2, 0], fov: 34 },
      { t: 0.12, pos: [-5.6, 3.9, 11.0], look: [-7.6, 2.4, 0], fov: 34 },
      { t: 0.24, pos: [-3.6, 4.6, 10.3], look: [-5.4, 2.4, 0], fov: 34 },
      { t: 0.34, pos: [1.2, 4.6, 12.6], look: [1.6, 3.0, 0], fov: 34 },
      { t: 0.46, pos: [3.0, 4.4, 12.8], look: [3.2, 3.0, 0.4], fov: 34 },
      { t: 0.545, pos: [3.4, 4.4, 12.8], look: [3.6, 3.0, 0.4], fov: 34 },
      { t: 0.58, pos: [6.0, 4.4, 12.2], look: [6.8, 2.2, -0.6], fov: 34 },
      { t: 0.66, pos: [9.4, 4.1, 11.6], look: [9.3, 1.9, -1.6], fov: 34 },
      { t: 0.78, pos: [8.9, 3.9, 11.2], look: [8.9, 0.1, -1.2], fov: 34 },
      { t: 0.90, pos: [13.0, 3.8, 12.8], look: [13.0, 1.5, -0.2], fov: 34 },
      { t: 0.965, pos: [13.2, 3.8, 12.8], look: [13.2, 1.5, -0.2], fov: 34 },
      { t: 1.00, pos: [13.8, 3.7, 12.6], look: [16.0, 1.7, 0], fov: 34 },
    ];

    const pulse = ORB.map(([t, x, y, z]) => ({ t, pos: [x, y, z] }));
    const beats = [
      { from: 0.02, to: 0.16, kicker: 'Tools · the call', title: 'The model picks.\nSQL *computes.*', body: 'It never writes a number. It only chooses a tool and its arguments.', align: 'right', size: 'l' },
      { from: 0.25, to: 0.39, kicker: 'Claim check', title: 'Every number\nis *checked.*', body: 'Each figure in the answer is traced to a stored row before it is shown.', align: 'bottom', size: 'm' },
      { from: 0.585, to: 0.70, kicker: 'Abstain', title: 'No data?\nIt *says so.*', body: 'A question outside the recorded signals is refused, not guessed.', align: 'right', size: 'l' },
      { from: 0.715, to: 0.855, kicker: 'Boundary', title: 'Advisory only.', body: POS.slice(0, 2).join(' '), note: POS.slice(2).join(' '), align: 'bottom', size: 'm' },
      { from: 0.875, to: 0.995, kicker: 'Four people', title: 'One answer.\nFour *people.*', note: 'Engineering check, not a compliance claim.', align: 'right', size: 'l' },
    ];
    const C = (o) => ({ ...o, title: soft(o.title, 22), body: soft(o.body) });
    const callouts = [
      C({ from: 0.045, to: 0.15, at: [XT + 1.55, 2.3, 0.05], dx: -20, dy: -95, title: FACTS.model.name, body: 'Picks a tool and its arguments. Never writes a number.' }),
      C({ from: 0.13, to: 0.19, at: [RING.x, RING.y - 0.9, 0.4], dx: 60, dy: 60, title: 'Typed SQL tool', body: "Every figure is computed from the vehicle's own log." }),
      C({ from: 0.2, to: 0.3, at: [SLAB.x, SLAB_TOP + 0.1, 0.4], dx: 130, dy: 40, title: 'Other days not shown', body: 'The window covers 6 days. Only two values are drawn.' }),
      C({ from: 0.305, to: 0.385, at: [pL + 0.5 + synW - 0.1, pTop - 0.36, 0.08], dx: 50, dy: -6, title: 'Synthetic data', body: 'Demo vehicle data is synthetic (21-day fleet, seed 42).' }),
      C({ from: 0.49, to: 0.575, at: [DRAWER_X1 + 0.9, 2.3, LEDGER.z - 0.3], dx: -10, dy: -70, title: 'Evidence drawer', body: 'Tool, window and source for every figure.' }),
      C({ from: 0.545, to: 0.605, at: [STAMP.x, STAMP.y, STAMP.z], dx: 70, dy: 60, title: 'Grounded', body: `All ${FIGS.length} figures matched stored rows.` }),
      C({ from: 0.63, to: 0.7, at: [WALL.x + 1.4, 2.5, WALL.z + 0.2], dx: 40, dy: -70, tone: 'ember', title: 'Abstain', body: 'The signal is not recorded, so nothing is guessed.' }),
      C({ from: 0.74, to: 0.84, at: [gxm, 1.7, GAP.z], dx: -30, dy: -100, title: CONTROL.split(':')[0], body: 'No actuation authority. No wire to the sunshade.' }),
      C({ from: 0.94, to: 0.995, at: [PX[0] + 0.2, 2.4, -0.1], dx: 20, dy: -60, title: `${GLANCE.screens} glance screens`, body: 'Within NHTSA 2 s single / 12 s cumulative glance budgets.' }),
    ];


    own([g1, g2, g3, g4]);
    return { root, cam, pulse, beats, callouts, update };
  },
};
