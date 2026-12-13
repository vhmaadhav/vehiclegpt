// The memory tank for chapter 04: a tall glass cylinder that IS the enforced cap (FACTS.pi5.capMiB), a liquid
// level at the measured cgroup peak, a thin ghost marker at the process VmHWM, and a lid band that reads "swap 0".
// The tank is 3.5x taller than the liquid needs: the empty headroom is the point.
import * as THREE from 'three';
import { PAL, mat, rbox, label, range, smooth, smoother, easeOutCubic, lerp } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { boxesMerged, dashedRing, Fader } from './_edge_util.js';

const std = (color, rough = 0.5, metal = 0) => new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: metal });
const basic = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity });

export const TANK_POS = [1.7, 0, -0.7];
export const R = 1.4;                 // outer glass radius
export const INNER = 6.4;             // height that represents 0 .. capMiB
export const Y0 = 0.36;               // liquid floor
export const BAND = 0.36;             // lid band height
const CAP = FACTS.pi5.capMiB;
export const yAt = (mib) => Y0 + (INNER * mib) / CAP;
export const CAP_Y = yAt(CAP);
export const SURFACE_Y = yAt(FACTS.pi5.cgroupPeakMiB);
export const GHOST_Y = yAt(FACTS.pi5.vmHwmMiB);

// The count-up of the beat overlay (ui.js) runs on this window; the liquid uses the same one so label and level agree.
export const BEAT2 = { from: 0.36, to: 0.57 };
export function fillProgress(t) {
  const fin = Math.min(0.07, (BEAT2.to - BEAT2.from) * 0.35);
  return easeOutCubic(range(t, BEAT2.from + fin * 0.6, BEAT2.from + (BEAT2.to - BEAT2.from) * 0.5));
}
export const RIPPLE_AT = [0.5, 0.55];   // t where the query enters and leaves the surface (the pulse path is keyed to these)

export function makeTank(ctx) {
  const P = FACTS.pi5;
  const low = ctx.quality === 'low';
  const g = new THREE.Group();
  g.position.set(...TANK_POS);
  const body = new THREE.Group(); g.add(body);     // stretches up from the plinth when revealed
  const marks = new THREE.Group(); g.add(marks);   // billboard text; appears once the tank stands

  /* plinth */
  const plinth = rbox(3.7, 0.3, 3.7, 0.15, std(PAL.ink, 0.5, 0.2)); plinth.position.y = 0.15; g.add(plinth);
  const plinthRing = new THREE.Mesh(new THREE.TorusGeometry(R + 0.1, 0.022, 10, 96), std('#B8BCC3', 0.35, 1));
  plinthRing.rotation.x = Math.PI / 2; plinthRing.position.y = 0.31; g.add(plinthRing);
  const plinthLabel = label('memory cap', { size: 0.15, mono: true, weight: 600, color: '#C9CBCF', align: 'center' });
  plinthLabel.position.set(0, 0.15, 1.853); g.add(plinthLabel);

  /* glass: back wall + front wall + a thick glass floor; explicit render order so the liquid sorts between them */
  const glassH = INNER + BAND + (Y0 - 0.3);
  const gGeo = new THREE.CylinderGeometry(R, R, glassH, 96, 1, true);
  const glassFront = new THREE.Mesh(gGeo, mat.glass(0.15).clone());
  glassFront.position.y = 0.3 + glassH / 2; glassFront.renderOrder = 3;
  const glassBackMat = mat.glass(0.1).clone(); glassBackMat.side = THREE.BackSide;
  const glassBack = new THREE.Mesh(gGeo, glassBackMat);
  glassBack.position.copy(glassFront.position); glassBack.renderOrder = 1;
  const floor = new THREE.Mesh(new THREE.CylinderGeometry(R, R, 0.06, 96), mat.glass(0.3).clone());
  floor.position.y = 0.33; floor.renderOrder = 1;
  body.add(glassBack, floor, glassFront);

  /* liquid + surface + meniscus */
  const LR = R - 0.07;
  const liquidMat = new THREE.MeshStandardMaterial({ color: '#93AECB', transparent: true, opacity: 0.82, roughness: 0.14, metalness: 0, emissive: '#6C8BAD', emissiveIntensity: 0.16, depthWrite: false });
  const liquid = new THREE.Mesh(new THREE.CylinderGeometry(LR, LR, 1, 80), liquidMat);
  liquid.renderOrder = 2; liquid.castShadow = true;
  const sheenGeo = new THREE.CircleGeometry(LR, 80); sheenGeo.rotateX(-Math.PI / 2);
  const sheen = new THREE.Mesh(sheenGeo, new THREE.MeshBasicMaterial({ color: '#EEF3F8', transparent: true, opacity: 0.5, depthWrite: false }));
  sheen.renderOrder = 2;
  const meniscus = new THREE.Mesh(new THREE.TorusGeometry(LR, 0.017, 8, 96), basic('#FFFFFF', 0.95));
  meniscus.rotation.x = Math.PI / 2; meniscus.renderOrder = 2;
  body.add(liquid, sheen, meniscus);

  /* lid band: an open ring (the query drops through it) that reads "swap 0" */
  const bandMat = std(PAL.ink, 0.45, 0.25); bandMat.side = THREE.DoubleSide;
  const band = new THREE.Mesh(new THREE.CylinderGeometry(R + 0.07, R + 0.07, BAND, 96, 1, true), bandMat);
  band.position.y = CAP_Y + BAND / 2; band.castShadow = true;
  const edgeMat = std('#B8BCC3', 0.32, 1);
  const e1 = new THREE.Mesh(new THREE.TorusGeometry(R + 0.07, 0.026, 10, 96), edgeMat); e1.rotation.x = Math.PI / 2; e1.position.y = CAP_Y;
  const e2 = new THREE.Mesh(new THREE.TorusGeometry(R + 0.07, 0.026, 10, 96), edgeMat); e2.rotation.x = Math.PI / 2; e2.position.y = CAP_Y + BAND;
  body.add(band, e1, e2);
  const swapLabel = label(`swap ${P.swapMiB}`, { size: 0.2, mono: true, weight: 650, color: PAL.card });
  swapLabel.position.set(0, CAP_Y + BAND / 2, R + 0.07 + 0.012); marks.add(swapLabel);

  /* scale rail on the left: ticks every 128 MiB, majors every 512 MiB */
  const railX = -(R + 0.38);
  const ticks = [[0.022, INNER, 0.022, railX, Y0 + INNER / 2, 0]];
  for (let k = 0; k <= 16; k++) { const len = k % 4 === 0 ? 0.3 : 0.14; ticks.push([len, 0.02, 0.02, railX - len / 2, Y0 + (INNER * k) / 16, 0]); }
  body.add(boxesMerged(ticks, basic(PAL.ink, 0.85)));
  const num = (text, y) => { const m = label(text, { size: 0.27, mono: true, weight: 500, color: PAL.muted, align: 'right' }); m.position.set(railX - 0.42, y, 0); marks.add(m); return m; };
  num('0', Y0); num('1024', yAt(1024)); num(String(CAP), CAP_Y);

  /* headroom bracket: the empty part of the tank, from the liquid up to the cap */
  const headMat = basic(PAL.ink, 1);
  const headBar = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), headMat); headBar.scale.set(0.034, 1, 0.034); body.add(headBar);
  const headCapTop = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.03, 0.03), headMat); headCapTop.position.set(railX - 0.15, CAP_Y, 0); body.add(headCapTop);
  const headCapBot = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.03, 0.03), headMat); body.add(headCapBot);
  const headLabel = label('headroom', { size: 0.3, mono: false, weight: 650, color: PAL.ink, align: 'right' });
  headLabel.position.set(railX - 0.5, (SURFACE_Y + CAP_Y) / 2 + 0.2, 0); marks.add(headLabel);

  /* right-hand label column: level readout, VmHWM ghost, enforced cap */
  const X0 = R + 0.62;
  const leaderMat = basic(PAL.ink, 0.8);
  const fillLeader = new THREE.Mesh(new THREE.BoxGeometry(1, 0.016, 0.016), leaderMat); fillLeader.scale.x = X0 - 0.12 - (R + 0.04); fillLeader.position.x = (R + 0.04 + X0 - 0.12) / 2; body.add(fillLeader);
  const fillNum = label('0.00 MiB', { size: 0.4, mono: true, weight: 650, color: PAL.ink, align: 'left', billboard: true });
  const fillCap = label('llama-server cgroup peak', { size: 0.25, mono: false, weight: 600, color: PAL.muted, align: 'left', billboard: true });
  marks.add(fillNum, fillCap);

  const ghostMat = new THREE.MeshBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0 });
  const ghostRing = dashedRing(R + 0.05, low ? 36 : 64, 0.13, 0.022, ghostMat); ghostRing.position.y = GHOST_Y; body.add(ghostRing);
  const ghostLeaderMat = new THREE.MeshBasicMaterial({ color: PAL.muted, transparent: true, opacity: 0 });
  const ghostLeader = new THREE.Mesh(new THREE.BoxGeometry(1, 0.012, 0.012), ghostLeaderMat);
  ghostLeader.scale.x = X0 - 0.12 - (R + 0.1); ghostLeader.position.set((R + 0.1 + X0 - 0.12) / 2, GHOST_Y, 0); body.add(ghostLeader);
  const ghostNum = label(`${P.vmHwmMiB.toFixed(2)} MiB`, { size: 0.36, mono: true, weight: 600, color: PAL.ink2, align: 'left', billboard: true });
  const ghostCap = label('process VmHWM', { size: 0.27, mono: false, weight: 600, color: PAL.muted, align: 'left', billboard: true });
  ghostNum.position.set(X0, GHOST_Y + 0.3, 0); ghostCap.position.set(X0, GHOST_Y + 0.72, 0);
  marks.add(ghostNum, ghostCap);

  const capCap = label('enforced cap', { size: 0.27, mono: false, weight: 600, color: PAL.muted, align: 'left', billboard: true });
  const capNum = label(`${CAP} MiB`, { size: 0.4, mono: true, weight: 650, color: PAL.ink, align: 'left', billboard: true });
  capCap.position.set(X0, CAP_Y + 0.62, 0); capNum.position.set(X0, CAP_Y + 0.2, 0); marks.add(capCap, capNum);
  const capLeader = new THREE.Mesh(new THREE.BoxGeometry(1, 0.016, 0.016), leaderMat); capLeader.scale.x = X0 - 0.12 - (R + 0.1); capLeader.position.set((R + 0.1 + X0 - 0.12) / 2, CAP_Y, 0); body.add(capLeader);

  /* ripples where the query enters and leaves the surface */
  const rGeo = new THREE.RingGeometry(0.97, 1, 80); rGeo.rotateX(-Math.PI / 2);
  const ripples = [];
  RIPPLE_AT.forEach((tc, i) => { for (let j = 0; j < 2; j++) { const m = new THREE.Mesh(rGeo, new THREE.MeshBasicMaterial({ color: '#FFFFFF', transparent: true, opacity: 0, depthWrite: false })); m.renderOrder = 4; m.position.y = SURFACE_Y + 0.006; body.add(m); ripples.push({ m, tc: tc + j * 0.012, i }); } });

  /* hover tips */
  ctx.tip(glassFront, { title: 'The enforced cap', body: `${CAP} MiB. The tank is the cap; the liquid is what the run used.` });
  ctx.tip(liquid, { title: 'llama-server cgroup peak', body: `${P.cgroupPeakMiB.toFixed(2)} MiB measured. Most of the tank stays empty.` });
  ctx.tip(band, { title: `swap ${P.swapMiB}`, body: 'No swap in the measured run.' });
  ctx.tip(ghostRing, { title: 'process VmHWM', body: `${P.vmHwmMiB.toFixed(2)} MiB, the process peak. Still inside the cap.` });
  ctx.tip(ghostCap, { title: 'process VmHWM', body: `${P.vmHwmMiB.toFixed(2)} MiB, the process peak. Still inside the cap.` });
  ctx.tip(fillNum, { title: 'llama-server cgroup peak', body: `${P.cgroupPeakMiB.toFixed(2)} MiB measured on the Pi 5.` });
  ctx.tip(headBar, { title: 'Headroom', body: 'The part of the cap that was never used.' });

  /* the tank dissolves once the query has left it, so the ruler has the stage to itself */
  const fBody = new Fader(), fMarks = new Fader();
  fBody.reg(body); fBody.reg(plinth); fBody.reg(plinthRing); fBody.reg(plinthLabel); fMarks.reg(marks);

  /* per frame */
  let lastTxt = '';
  const _fill = { top: 0, inside: 0 };
  function update(t, o) {
    const rev = smoother(range(t, 0.2, 0.33));
    const fb = 1 - 0.88 * smooth(range(t, 0.585, 0.66)), fm = 1 - smooth(range(t, 0.57, 0.62));
    g.visible = rev > 0.002;
    body.scale.y = Math.max(rev, 0.001);
    marks.visible = rev > 0.985 && fm > 0.003;
    if (!g.visible) return _fill;
    fBody.set(fb); fMarks.set(fm);
    liquid.castShadow = fb > 0.5;

    const f = fillProgress(t);
    const h = f * (SURFACE_Y - Y0);
    liquid.visible = h > 0.004;
    liquid.scale.y = Math.max(h, 0.001); liquid.position.y = Y0 + h / 2;
    const top = Y0 + h;
    sheen.position.y = top + 0.004; meniscus.position.y = top + 0.002;
    sheen.visible = meniscus.visible = h > 0.004;

    // readout follows the surface and counts exactly like the overlay
    const txt = `${(f * P.cgroupPeakMiB).toFixed(2)} MiB`;
    if (txt !== lastTxt) { fillNum.userData.setText(txt); lastTxt = txt; }
    fillNum.position.set(X0, top + 0.3, 0); fillCap.position.set(X0, top + 0.72, 0);
    fillLeader.position.y = top;
    fillNum.visible = fillCap.visible = fillLeader.visible = h > 0.05;

    // headroom bracket shrinks as the liquid rises
    const bl = CAP_Y - top;
    headBar.scale.y = Math.max(bl, 0.001); headBar.position.set(railX, top + bl / 2, 0);
    headCapBot.position.set(railX - 0.15, top, 0);
    const done = smooth(range(t, 0.455, 0.49));
    headLabel.material.opacity = done * fm; headLabel.position.y = (top + CAP_Y) / 2 + 0.2;
    headBar.visible = headCapBot.visible = h > 0.05;

    // VmHWM ghost fades in once the level has settled; the cap labels stay
    ghostMat.opacity = 0.55 * done * fb; ghostLeaderMat.opacity = 0.5 * done * fb;
    ghostNum.material.opacity = done * fm; ghostCap.material.opacity = done * fm;
    ghostRing.visible = ghostLeader.visible = done > 0.001;

    // ripples
    ripples.forEach(({ m, tc }) => {
      const u = range(t, tc, tc + 0.05);
      m.visible = u > 0 && u < 1;
      m.scale.setScalar(LR * lerp(0.15, 0.98, easeOutCubic(u)));
      m.material.opacity = 0.9 * (1 - u) * (1 - u) * fb;
    });

    // is the query submerged?
    const dx = o.x - TANK_POS[0], dz = o.z - TANK_POS[2];
    _fill.inside = (Math.hypot(dx, dz) < LR && o.y < SURFACE_Y + 0.05 && o.y > Y0) ? 1 : 0;
    _fill.top = top;
    return _fill;
  }

  const A = (x, y, z) => [TANK_POS[0] + x, TANK_POS[1] + y, TANK_POS[2] + z];
  return {
    group: g, update,
    anchors: {
      fill: A(R + 0.04, SURFACE_Y, 0), ghost: A(R + 0.05, GHOST_Y, 0), band: A(0, CAP_Y + BAND / 2, R + 0.07),
      head: A(0, 5.4, 0), top: A(0, CAP_Y + BAND, 0),
    },
  };
}
