// s6 · Real data and limits.
// Movement 1: four frosted data orbs, one number each, from FACTS.realdata.
// Movement 2: the camera turns to a quiet matte-grey monolith wall: one tile per entry of FACTS.limits,
// lit softly one at a time as the query passes. No volt here except one sliding tile-edge highlight.
import * as THREE from 'three';
import { PAL, mat, rbox, box, sphere, label, ring, range, smooth, easeOutCubic, lerp, clamp } from '../core/kit.js';
import { FACTS } from '../facts.js';

const RD = FACTS.realdata, MG = RD.mirgu, SI = RD.someip, TM = RD.tum, RC = RD.rca;
const LIMITS = FACTS.limits, NL = LIMITS.length;
const fmt = (n, d = 0) => n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const lab = (parent, text, x, y, z, o = {}) => { const m = label(text, o); m.position.set(x, y, z); parent.add(m); return m; };
/** change a label's text; the canvas can change size so the GPU texture is released and re-created */
const setTxt = (m, s) => { if (m.userData.last !== s) { m.userData.last = s; m.userData.setText(s); m.material.map.dispose(); } };
/** per-label opacity factor (multiplied by the group's k in fade()) */
const setA = (m, a) => { m.userData.fa = a; };
function own(obj) { obj.traverse((n) => { if (n.material) { n.material = n.material.clone(); n.material.transparent = true; n.material.userData.bo = n.material.opacity; } }); return obj; }
function fade(obj, k) {
  obj.visible = k > 0.004;
  if (!obj.visible) return;
  const sh = k > 0.7, change = obj.userData.sh !== sh; obj.userData.sh = sh;
  obj.traverse((n) => {
    if (n.material) { n.material.opacity = n.material.userData.bo * k * (n.userData.fa ?? 1); if (n.userData.fa !== undefined) n.visible = n.userData.fa > 0.01; }
    if (change && n.isMesh && n.userData.cs !== false) n.castShadow = sh;
  });
}
const wrap = (s, n) => { const out = []; let cur = ''; s.split(' ').forEach((w) => { if ((cur + ' ' + w).trim().length > n && cur) { out.push(cur); cur = w; } else cur = (cur + ' ' + w).trim(); }); if (cur) out.push(cur); return out.join('\n'); };

export default {
  id: 's6',
  chapter: 'Real data and limits',
  pages: 3,
  build(ctx) {
    const root = new THREE.Group();
    const tip = ctx.tip;
    const opL = new THREE.Vector3();

    /* ═════════ MOVEMENT 1: four data orbs ═════════ */
    const R = 1.1;
    const orbDefs = [
      { x: -11.4, y: 2.7, z: -1.0, cap: 'CAN-MIRGU', val: MG.evalFrames, dec: 0, suf: '', size: 0.4, s1: 'eval frames', s2: `${fmt(MG.benignFrames)} benign`,
        tipT: 'CAN-MIRGU: 13,782,543 evaluation frames', tipB: 'Real moving-vehicle captures. 10,110,000 of the frames are benign. Recall 1.0 on DoS, fuzzing, replay and steering. Masquerade recall 0.0, disclosed.' },
      { x: -8.2, y: 3.5, z: 0.7, cap: 'SOME/IP', val: SI.headers, dec: 0, suf: '', size: 0.5, s1: 'headers decoded', s2: `${SI.agreementPct}% header-field\nagreement`,
        tipT: 'SOME/IP: 83,331 headers', tipB: 'Decoded from real captures. 100% header-field agreement.' },
      { x: -5.0, y: 2.7, z: -1.0, cap: 'TUM BMW i3', val: TM.physicsMae, dec: 3, suf: '', size: 0.52, s1: `MAE, ${TM.unit}`, s2: `vs ${TM.tempOnlyMae} temp-only\n${TM.heldOut} held-out trips`,
        tipT: 'TUM BMW i3: 69 trips', tipB: `Held-out MAE ${TM.physicsMae} against ${TM.tempOnlyMae} ${TM.unit} on ${TM.heldOut} trips. ${TM.caveat}` },
      { x: -1.8, y: 3.5, z: 0.7, cap: 'PLANTED-FAULT RCA', val: RC.top1Pct, dec: 1, suf: '%', size: 0.52, s1: `top-1 · ${RC.episodes} episodes`, s2: 'synthetic, labelled\nas synthetic',
        tipT: 'Planted-fault RCA: 400 episodes', tipB: 'Top-1 97.5%. A synthetic planted-fault suite, labelled as synthetic.' },
    ];
    const orbs = orbDefs.map((d, k) => {
      const g = new THREE.Group(); g.position.set(d.x, d.y, d.z);
      const shell = sphere(R, mat.glass(0.34, '#FFFFFF'), 56); g.add(shell);
      const inner = sphere(R * 0.8, mat.glass(0.16, '#F4F6FA'), 40); inner.userData.cs = false; inner.castShadow = false; g.add(inner);
      const vr = ring(R * 1.12, 0.014, mat.basic(PAL.volt), 120); g.add(vr);   // the single focus: the orb the query is visiting
      lab(g, d.cap, 0, 0.74, 0, { size: 0.2, mono: true, weight: 600, color: PAL.muted, billboard: true });
      const num = lab(g, fmt(0, d.dec) + d.suf, 0, 0.16, 0, { size: d.size, weight: 650, color: PAL.ink, billboard: true });
      lab(g, d.s1, 0, -0.34, 0, { size: 0.17, mono: true, weight: 500, color: PAL.ink2, billboard: true });
      lab(g, d.s2, 0, -0.74, 0, { size: 0.15, mono: true, weight: 500, color: PAL.muted, billboard: true, lineHeight: 1.2 });
      tip(shell, { title: d.tipT, body: d.tipB });
      root.add(own(g));
      return { d, g, num, vr, shell };
    });
    // CAN-MIRGU recall beads: four solid (recall 1.0) and one hollow (masquerade 0.0, disclosed)
    const beadG = new THREE.Group(); beadG.position.set(orbs[0].d.x, orbs[0].d.y - 1.75, orbs[0].d.z + 0.3);
    const beads = [['DoS', MG.recallDoS], ['Fuzzing', MG.recallFuzz], ['Replay', MG.recallReplay], ['Steering', MG.recallSteering], ['Masquerade', MG.recallMasquerade]];
    beads.forEach(([name, rec], i) => {
      const a = 0;
      const b = rec > 0 ? sphere(0.1, mat.ink(), 20) : ring(0.1, 0.022, mat.ink(), 24);
      b.position.set((i - 2) * 0.36 + a, 0, 0);
      tip(b, { title: `${name}: recall ${rec.toFixed(1)}`, body: rec > 0 ? 'Recall 1.0 on this attack class in the CAN-MIRGU evaluation.' : 'Disclosed: masquerade recall is 0.0. It is also listed on the limits wall.' });
      beadG.add(b);
    });
    root.add(own(beadG));

    /* ═════════ MOVEMENT 2: the wall ═════════ */
    const P = 1.95, X0 = -2.0, TW = 1.8, TH = 3.5, TY = 2.55, WZ = -5.5;
    const wallCX = X0 + P * (NL - 1) / 2, wallW = P * NL + 1.1;
    const wallG = new THREE.Group(); root.add(wallG);
    const wall = rbox(wallW, 5.9, 0.5, 0.12, mat.matte('#CFCFCB', 0.92)); wall.position.set(wallCX, 2.95, WZ - 0.25); wallG.add(wall);
    tip(wall, { title: 'What we do not claim', body: `${NL} limits, one tile each. Showing them is part of the evidence.` });
    const head = lab(wallG, 'What we don’t claim.', X0 - TW / 2, 4.95, WZ + 0.01, { size: 0.6, weight: 650, color: '#4A4C50', align: 'left' });
    tip(head, { title: 'What we don’t claim', body: 'The limits are listed in the open, next to the evidence.' });
    const dim = new THREE.Color('#BDBDB9'), lit = new THREE.Color('#DCDCD8');
    const tiles = LIMITS.map((text, k) => {
      const x = X0 + P * k;
      const body = rbox(TW, TH, 0.14, 0.07, mat.matte('#BDBDB9', 0.9)); body.position.set(x, TY, WZ + 0.05); wallG.add(body);
      const idx = lab(wallG, String(k + 1).padStart(2, '0'), x - TW / 2 + 0.16, TY + TH / 2 - 0.3, WZ + 0.13, { size: 0.2, mono: true, weight: 600, color: '#6A6C70', align: 'left' });
      const hr = box(TW - 0.32, 0.012, 0.004, mat.basic('#8E9094')); hr.position.set(x, TY + TH / 2 - 0.55, WZ + 0.125); hr.castShadow = false; hr.userData.cs = false; wallG.add(hr);
      const txt = lab(wallG, wrap(text, 17), x - TW / 2 + 0.16, TY + TH / 2 - 0.85, WZ + 0.13, { size: 0.145, mono: true, weight: 500, color: PAL.ink, align: 'left', lineHeight: 1.3 });
      // anchor the text block to its top: the label is centred on its own origin, so shift by half its height
      txt.position.y -= txt.userData.size.h / 2;
      tip(body, { title: `Limit ${k + 1} of ${NL}`, body: text });
      return { x, body, idx, txt, hr, text };
    });
    // the single volt tile-edge highlight: one hairline under the active tile, sliding from tile to tile
    const hl = new THREE.Group();
    const hb = box(TW, 0.035, 0.03, mat.basic(PAL.volt)); hb.castShadow = false; hb.userData.cs = false; hl.add(hb);
    hl.position.set(X0, TY - TH / 2, WZ + 0.14); wallG.add(hl);
    // positioning plaque
    const plq = new THREE.Group(); plq.position.set(wallCX, 0.58, WZ + 2.7);
    const pb = rbox(8.4, 1.15, 0.14, 0.08, mat.card()); plq.add(pb);
    lab(plq, 'POSITIONING', -3.95, 0.38, 0.09, { size: 0.15, mono: true, weight: 600, color: PAL.muted, align: 'left' });
    lab(plq, wrap(FACTS.positioning, 62), -3.95, -0.1, 0.09, { size: 0.2, mono: true, weight: 500, color: PAL.ink, align: 'left', lineHeight: 1.3 });
    tip(pb, { title: 'Positioning', body: FACTS.positioning });
    wallG.add(plq);
    own(wallG);

    /* ═════════ UPDATE ═════════ */
    const tTile = (k) => 0.6 + 0.04 * k * (7 / Math.max(1, NL - 1));
    function update(t, dt, time) {
      root.updateWorldMatrix(true, false);
      opL.copy(ctx.pulse.pos); root.worldToLocal(opL);
      // movement 1
      const kO = 1 - smooth(range(t, 0.44, 0.54));
      let near = 0;
      orbs.forEach((o, k) => {
        const ta = 0.05 + 0.1 * k;
        const c = easeOutCubic(range(t, ta, ta + 0.11));
        setTxt(o.num, fmt(o.d.val * c, o.d.dec) + o.d.suf);
        const d = Math.hypot(opL.x - o.d.x, opL.y - o.d.y, opL.z - o.d.z);
        const n = 1 - smooth(range(d, 1.6, 4.2));
        near = Math.max(near, n);
        setA(o.vr, n);
        o.g.position.y = o.d.y + Math.sin(time * 0.7 + k * 1.7) * 0.09;
        o.g.scale.setScalar(1 + 0.05 * n);
        fade(o.g, kO);
      });
      beadG.position.y = orbs[0].g.position.y - 1.75;
      fade(beadG, kO);
      // movement 2
      setA(head, smooth(range(t, 0.57, 0.63)));
      fade(wallG, smooth(range(t, 0.44, 0.55)));
      const prog = clamp((t - 0.6) / (tTile(NL - 1) - 0.6) * (NL - 1), 0, NL - 1);
      const hk = Math.floor(Math.min(prog, NL - 1.0001)), hf = prog - hk;
      hl.position.x = lerp(tiles[hk].x, tiles[Math.min(NL - 1, hk + 1)].x, smooth(hf));
      tiles.forEach((tl, k) => {
        const l = smooth(range(t, tTile(k) - 0.03, tTile(k) + 0.02));
        tl.body.material.color.lerpColors(dim, lit, l);
        setA(tl.txt, 0.16 + 0.84 * l); setA(tl.idx, 0.45 + 0.55 * l); setA(tl.hr, 0.5 + 0.5 * l);
      });
      const hv = smooth(range(t, 0.57, 0.62)) * (1 - smooth(range(t, 0.9, 0.95)));
      setA(hb, hv);
      ctx.pulse.scale = 1 + 0.35 * near;
    }

    /* ═════════ CAMERA, ORB, TYPE ═════════ */
    const wx = (k) => X0 + P * k;
    return {
      root,
      cam: [
        { t: 0.00, pos: [-15.4, 4.8, 12.5], look: [-13.1, 2.6, 0.0], fov: 34 },
        { t: 0.17, pos: [-15.0, 4.7, 12.5], look: [-12.7, 2.7, 0.0], fov: 34 },
        { t: 0.27, pos: [-12.5, 4.6, 12.5], look: [-10.8, 2.8, 0.0], fov: 34 },
        { t: 0.35, pos: [-7.8, 5.2, 15.0], look: [-7.4, 2.8, 0.0], fov: 34 },
        { t: 0.43, pos: [-3.6, 5.0, 14.5], look: [-4.2, 2.8, -1.0], fov: 34 },
        { t: 0.52, pos: [wallCX, 5.0, 14.5], look: [wallCX, 2.6, WZ], fov: 34 },
        { t: 0.64, pos: [1.0, 3.4, 4.6], look: [1.6, 2.4, WZ], fov: 34 },
        { t: 0.80, pos: [8.6, 3.4, 4.6], look: [8.8, 2.4, WZ], fov: 34 },
        { t: 0.91, pos: [8.0, 5.0, 12.0], look: [5.0, 2.0, -5.0], fov: 34 },
        { t: 1.00, pos: [10.0, 4.0, 10.0], look: [15.0, 1.8, -2.0], fov: 34 },
      ],
      pulse: [
        { t: 0.00, pos: [-11.5, 1.5, 0.2] },
        { t: 0.07, pos: [-10.9, 2.2, 1.4] },
        { t: 0.17, pos: [-8.2, 2.4, 2.4] },
        { t: 0.27, pos: [-5.0, 2.0, 1.4] },
        { t: 0.37, pos: [-1.8, 2.6, 2.4] },
        { t: 0.50, pos: [-2.0, 2.3, -1.8] },
        ...Array.from({ length: NL }, (_, k) => ({ t: tTile(k), pos: [wx(k), 1.9 + 0.15 * Math.sin(k * 1.3), WZ + 1.2] })),
        { t: 1.00, pos: [11.2, 1.5, 0.0] },
      ],
      beats: [
        { from: 0.04, to: 0.26, kicker: '06 · REAL DATA', title: 'Real data.\nReal *captures.*', body: 'Tested on real public vehicle data, not toy logs. The planted-fault suite is synthetic, and labelled that way.', note: 'Four evaluations. Every count and score is exact.', align: 'left', size: 'l' },
        { from: 0.47, to: 0.585, kicker: '06 · THE LIMITS', title: 'What we\n*don’t* claim.', align: 'center', size: 'l' },
        { from: 0.9, to: 0.99, body: 'Every limit above is also on the final slide of the submission deck.', align: 'bottom', size: 'm' },
      ],
      callouts: [
        { from: 0.1, to: 0.24, at: [-11.4, 3.9, -1.0], dx: 20, dy: -70, title: '10,110,000 frames are benign', body: 'Of 13,782,543 evaluation frames.' },
        { from: 0.14, to: 0.26, at: [-9.7, 2.7, -1.0], dx: 30, dy: 120, title: 'Recall 1.0 on four attacks', body: 'DoS, fuzzing, replay, steering. Masquerade recall 0.0, disclosed.' },
        { from: 0.2, to: 0.32, at: [-8.2, 4.7, 0.7], dx: 20, dy: -50, title: 'Real captures', body: '100% header-field agreement.' },
        { from: 0.28, to: 0.4, at: [-5.0, 3.9, -1.0], dx: 20, dy: -80, title: 'Directional only', body: TM.caveat },
        { from: 0.36, to: 0.47, at: [-1.8, 4.7, 0.7], dx: -20, dy: -60, title: 'Synthetic, labelled', body: 'Planted faults: 400 episodes, top-1 97.5%.' },
        { from: 0.66, to: 0.78, at: [wx(2), 4.2, WZ + 0.2], dx: 30, dy: 70, title: 'One tile, one limit', body: 'Lit softly as the query passes.' },
      ],
      update,
    };
  },
};
