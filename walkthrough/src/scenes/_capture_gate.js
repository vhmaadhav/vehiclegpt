// The isolation wall for chapter s1: a frosted pane that splits vgpt_cap from vgpt_ai, one narrow ONE-WAY slot,
// and the awe moment. All motion is a pure function of t (scroll), so scrubbing back and forth is exact:
//   FACTS.isolation.gateway.framesForwarded dots cross the slot forward,
//   FACTS.isolation.gateway.reverseAttempts ember dots try to come back and bounce off. None get through.
import * as THREE from 'three';
import { PAL, mat, rbox, label, dots, range, smooth, lerp, easeOutCubic, shade } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { X_W, Y_G } from './_capture_const.js';

export const AWE0 = 0.705, AWE1 = 0.925;       // chapter-progress window of the awe moment

const G = FACTS.isolation.gateway;
const NF = G.framesForwarded, NR = G.reverseAttempts, NA = G.assertions;
const nsName = (s) => s.split(' (')[0];
const nsDesc = (s) => (s.match(/\((.*)\)/) || [, ''])[1];

// geometry of the slot
const SLOT_HZ = 0.28, SLOT_HY = 0.2;           // half opening (z, y)
const HOUSE_X0 = X_W - 0.62, HOUSE_X1 = X_W + 0.66;
const X_FLAP = HOUSE_X1 - 0.06;                 // the flap hangs on the AI side of the slot
const TAP_X = 7.85, READER_X = 10.88;
const WALL_FACE_X = X_W + 0.11;                 // AI-side face of the pane


export function createGate(ctx, root) {
  const g = new THREE.Group();
  root.add(g);

  /* ───── the frosted pane, with the slot cut out ───── */
  const glass = mat.glass(0.36, '#FFFFFF');
  const wall = new THREE.Group(); g.add(wall);
  const HZ = 3.4, WH = 3.8, T = 0.22;
  const piece = (h, y, zc, zw) => { const m = rbox(T, h, zw, 0.02, glass); m.position.set(X_W, y, zc); shade(m, false, false); wall.add(m); return m; };
  piece(Y_G - SLOT_HY, (Y_G - SLOT_HY) / 2, 0, HZ * 2);                              // below the slot
  piece(WH - (Y_G + SLOT_HY), (WH + Y_G + SLOT_HY) / 2, 0, HZ * 2);                  // above the slot
  const sw = HZ - SLOT_HZ;
  piece(SLOT_HY * 2, Y_G, SLOT_HZ + sw / 2, sw); piece(SLOT_HY * 2, Y_G, -(SLOT_HZ + sw / 2), sw);
  // ink rails: base, cap and end posts give the pane a frame
  const ink = mat.satin(PAL.ink, 0.5, 0.2);
  const frame = mat.satin('#C9CCD2', 0.45, 0.3);
  const rail = (w, h, d, x, y, z) => { const m = rbox(w, h, d, 0.035, frame); m.position.set(x, y, z); wall.add(m); };
  rail(0.4, 0.1, HZ * 2 + 0.3, X_W, 0.05, 0); rail(0.34, 0.08, HZ * 2 + 0.3, X_W, WH + 0.04, 0);
  rail(0.3, WH + 0.1, 0.1, X_W, WH / 2 + 0.05, HZ + 0.08); rail(0.3, WH + 0.1, 0.1, X_W, WH / 2 + 0.05, -HZ - 0.08);
  ctx.tip(wall, { title: 'Isolation wall', body: 'Two network namespaces, vgpt_cap and vgpt_ai. Only the one-way slot connects them.' });

  /* ───── the one-way slot: a housing, chevrons, and a flap that only opens forward ───── */
  const hw = HOUSE_X1 - HOUSE_X0, hx = (HOUSE_X0 + HOUSE_X1) / 2, bar = 0.16;
  const housePivot = new THREE.Group(); housePivot.position.set(X_W, Y_G, 0); g.add(housePivot);
  const house = new THREE.Group(); house.position.set(-X_W, -Y_G, 0); housePivot.add(house);
  const bars = [
    [hw, bar, SLOT_HZ * 2 + bar * 2, hx, Y_G + SLOT_HY + bar / 2, 0], [hw, bar, SLOT_HZ * 2 + bar * 2, hx, Y_G - SLOT_HY - bar / 2, 0],
    [hw, SLOT_HY * 2, bar, hx, Y_G, SLOT_HZ + bar / 2], [hw, SLOT_HY * 2, bar, hx, Y_G, -SLOT_HZ - bar / 2],
  ];
  bars.forEach(([w, h, d, x, y, z]) => { const m = rbox(w, h, d, 0.04, ink); m.position.set(x, y, z); house.add(m); });
  const chev = new THREE.Shape(); [[0, 0.09], [0.07, 0], [0, -0.09], [-0.035, -0.09], [0.035, 0], [-0.035, 0.09]].forEach(([x, y], i) => (i ? chev.lineTo(x, y) : chev.moveTo(x, y))); chev.closePath();
  const chevGeo = new THREE.ExtrudeGeometry(chev, { depth: 0.012, bevelEnabled: false });
  [-0.3, 0, 0.3].forEach((dx, i) => { const m = new THREE.Mesh(chevGeo, mat.matte(PAL.silk, 0.6)); m.position.set(X_W + dx + 0.04, Y_G, SLOT_HZ + bar + 0.001); house.add(m); void i; });
  ctx.tip(house, { title: 'One-way slot', body: `The only path between the namespaces. In the ${G.topology}, it forwarded ${NF} frames and ${G.reverseLeaked} of ${NR} reverse attempts got through.` });
  const flapGroup = new THREE.Group(); flapGroup.position.set(X_FLAP, Y_G + SLOT_HY + 0.01, 0); house.add(flapGroup);
  const flap = rbox(0.03, SLOT_HY * 2 + 0.02, SLOT_HZ * 2 - 0.02, 0.012, mat.satin(PAL.alloy, 0.4, 0.5)); flap.position.y = -(SLOT_HY + 0.01); flapGroup.add(flap);

  /* ───── the two namespaces: labels ───── */
  const [capNs, aiNs] = FACTS.isolation.namespaces;
  const fades = [];
  const mkNs = (ns, x, align) => {
    const grp = new THREE.Group(); grp.position.set(x, WH + 0.5, 0); g.add(grp);
    const a = label(nsName(ns), { size: 0.27, mono: true, billboard: true, align, color: PAL.ink }); a.position.set(0, 0.12, 0); grp.add(a);
    const b = label(nsDesc(ns), { size: 0.14, mono: true, billboard: true, align, color: PAL.muted, weight: 500 }); b.position.set(0, -0.14, 0); grp.add(b);
    fades.push(a, b);
  };
  mkNs(capNs, X_W - 0.45, 'right'); mkNs(aiNs, X_W + 0.45, 'left');

  /* ───── AI side: the reader, and a port that does not exist ───── */
  const readerPivot = new THREE.Group(); readerPivot.position.set(11.4, 0, 0); g.add(readerPivot);
  const reader = new THREE.Group(); readerPivot.add(reader);
  const rb = rbox(1.06, 1.0, 1.3, 0.14, mat.card()); rb.position.y = Y_G; reader.add(rb);
  const stem = rbox(0.34, Y_G - 0.5 + 0.02, 0.34, 0.08, mat.satin(PAL.paint, 0.5, 0.3)); stem.position.y = (Y_G - 0.5) / 2; reader.add(stem);
  const rface = rbox(0.05, 0.4, 0.62, 0.02, ink); rface.position.set(-0.53, Y_G, 0); reader.add(rface);
  const strip = rbox(0.7, 0.05, 0.9, 0.02, ink); strip.position.set(0.0, Y_G + 0.5, 0); reader.add(strip);
  ctx.tip(reader, { title: 'AI side reader', body: `Receives the forwarded frames. In vgpt_ai, ${FACTS.isolation.aiSideCanBind}.` });

  const deadPivot = new THREE.Group(); deadPivot.position.set(10.5, 0, 2.2); g.add(deadPivot);
  const dead = new THREE.Group(); deadPivot.add(dead);
  const db = rbox(1.0, 0.7, 0.6, 0.1, mat.card()); db.position.y = 0.35; dead.add(db);
  const dsock = rbox(0.54, 0.26, 0.05, 0.03, ink); dsock.position.set(0, 0.36, 0.3); dead.add(dsock);
  for (let k = 0; k < 5; k++) { const p = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.07, 0.01), mat.matte('#8A8C91', 0.5)); p.position.set(-0.16 + k * 0.08, 0.36, 0.33); dead.add(p); }
  const slash = rbox(0.78, 0.03, 0.02, 0.008, mat.emissive(PAL.ember, 0.4)); slash.position.set(0, 0.36, 0.34); slash.rotation.z = -0.55; dead.add(slash);
  ctx.tip(dead, { title: 'No bus on this side', body: `${FACTS.isolation.aiSideCanBind}. The AI side cannot open a CAN socket.` });

  /* ───── the awe moment: exactly NF forward, exactly NR blocked ───── */
  const fwd = [];
  for (let k = 0; k < NF; k++) {
    const x = k / (NF - 1);
    const L = lerp(0.715, 0.868, x + 0.012 * Math.sin(k * 2.31)), dur = 0.052;
    fwd.push({ L, dur, cross: L + dur * ((X_W - TAP_X) / (READER_X - TAP_X)), z0: (((k * 7) % 11) / 10 - 0.5) * 2.4, y0: (((k * 5) % 7) / 6 - 0.5) * 0.9 });
  }
  const fMat = new THREE.MeshStandardMaterial({ color: '#FFFFFF', roughness: 0.35, metalness: 0.15 });
  const F = dots(NF, 1, fMat, 12); F.castShadow = true; g.add(F);
  const fCol = new THREE.Color(PAL.ink); for (let k = 0; k < NF; k++) F.setColorAt(k, fCol); F.instanceColor.needsUpdate = true;

  const rev = [];
  const HIT = 0.52;
  for (let j = 0; j < NR; j++) {
    const x = j / (NR - 1);
    const A = lerp(0.722, 0.878, x + 0.02 * Math.sin(j * 1.9)), dur = 0.045;
    const slot = j % 3 === 1;
    const zs = ((j * 5) % 9) / 8 - 0.5, ys = ((j * 3) % 7) / 6 - 0.5;
    const H = slot ? [X_FLAP + 0.05, Y_G + ys * 0.18, zs * 0.3] : [WALL_FACE_X + 0.055, 0.7 + (((j * 4) % 10) / 9) * 2.9, (zs >= 0 ? 1 : -1) * (0.7 + Math.abs(zs) * 4.2)];
    const S = [READER_X - 0.1, Y_G + ys * 0.3, zs * 0.4];
    const B = [H[0] + 0.85 + 0.2 * Math.abs(zs), H[1] + (ys > 0 ? 0.25 : -0.25), H[2] * 1.25 + zs * 0.3];
    rev.push({ A, dur, hit: A + dur * HIT, S, H, B, slot });
  }
  const eMat = new THREE.MeshStandardMaterial({ color: '#FFFFFF', emissive: PAL.ember, emissiveIntensity: 0.35, roughness: 0.4 });
  const E = dots(NR, 1, eMat, 12); E.castShadow = false; g.add(E);
  const eCol = new THREE.Color(PAL.ember); for (let j = 0; j < NR; j++) E.setColorAt(j, eCol); E.instanceColor.needsUpdate = true;
  const ringGeo = new THREE.RingGeometry(0.07, 0.1, 40); ringGeo.rotateY(Math.PI / 2);
  const rippleMat = new THREE.MeshBasicMaterial({ color: '#FFFFFF', side: THREE.DoubleSide, depthWrite: false, toneMapped: false });
  const R = new THREE.InstancedMesh(ringGeo, rippleMat, NR); R.frustumCulled = false; R.renderOrder = 4; g.add(R);
  const rCol = new THREE.Color(PAL.ember); for (let j = 0; j < NR; j++) R.setColorAt(j, rCol);

  /* ───── live counter ───── */
  const pad = (n) => String(n).padStart(2, ' ');
  const text = (nf, na, as) => `${pad(nf)} forwarded · 0 of ${pad(na)} reverse attempts got through\n${pad(as)}/${NA} assertions passed`;
  const counter = label(text(0, 0, 0), { size: 0.15, mono: true, billboard: true, color: PAL.ink, weight: 600, bg: 'rgba(254,253,252,0.94)', pad: 0.2, radius: 0.28 });
  counter.position.set(X_W + 0.2, WH + 1.35, 0); g.add(counter);
  ctx.tip(counter, { title: 'Live counter', body: `${G.assertions} assertions, all ${G.passed} passed, on the ${G.topology}.` });

  const M = new THREE.Matrix4(), Pv = new THREE.Vector3(), Sv = new THREE.Vector3(), Qd = new THREE.Quaternion();
  const put = (mesh, i, x, y, z, sx, sy, sz) => { Pv.set(x, y, z); Sv.set(sx, sy, sz); M.compose(Pv, Qd, Sv); mesh.setMatrixAt(i, M); };
  const col = new THREE.Color();
  let last = '';

  return {
    group: g,
    state: { nf: 0, na: 0, as: 0 },
    update(t) {
      let nf = 0, na = 0, open = 0;
      const rev0 = easeOutCubic(range(t, 0.56, 0.68));
      const sc = 0.001 + 0.999 * rev0;
      housePivot.scale.setScalar(sc); readerPivot.scale.setScalar(sc); deadPivot.scale.setScalar(sc);
      const lab = smooth(range(t, 0.6, 0.68));
      fades.forEach((m) => { m.material.opacity = lab; m.visible = lab > 0.01; });
      const rF = 0.062;
      for (let k = 0; k < NF; k++) {
        const f = fwd[k]; const u = (t - f.L) / f.dur;
        if (t >= f.cross) nf++;
        if (u <= 0 || u >= 1) { put(F, k, 0, -5, 0, 0, 0, 0); continue; }
        const x = lerp(TAP_X, READER_X, u);
        const c = 1 - smooth(range(u, 0, 0.15));
        const z = f.z0 * c, y = Y_G + f.y0 * c + Math.sin(u * 9 + k) * 0.01 * c;
        const s = rF * smooth(range(u, 0, 0.05)) * (1 - smooth(range(u, 0.92, 1)));
        put(F, k, x, y, z, s, s, s);
        open = Math.max(open, 1 - smooth(range(Math.abs(x - X_FLAP), 0.05, 0.6)));
      }
      for (let j = 0; j < NR; j++) {
        const r = rev[j]; const u = (t - r.A) / r.dur;
        if (t >= r.hit) na++;
        if (u <= 0 || u >= 1) { put(E, j, 0, -5, 0, 0, 0, 0); put(R, j, 0, -5, 0, 0, 0, 0); continue; }
        let x, y, z, s = 0.055;
        if (u < HIT) {
          const v = u / HIT, e = v * v;
          x = lerp(r.S[0], r.H[0], e); y = lerp(r.S[1], r.H[1], e) + Math.sin(Math.PI * v) * 0.18; z = lerp(r.S[2], r.H[2], e);
          s *= smooth(range(v, 0, 0.15));
        } else {
          const v = (u - HIT) / (1 - HIT), e = 1 - (1 - v) * (1 - v);
          x = lerp(r.H[0], r.B[0], e); y = lerp(r.H[1], r.B[1], e); z = lerp(r.H[2], r.B[2], e);
          s *= 1 - smooth(range(v, 0.45, 1));
        }
        put(E, j, x, y, z, s, s, s);
        // ripple where it struck
        if (u >= HIT) {
          const v = (u - HIT) / (1 - HIT);
          const rs = 0.5 + 2.4 * easeOutCubic(v);
          put(R, j, r.H[0] - 0.03, r.H[1], r.H[2], rs, rs, rs);
          col.set(PAL.ember).lerp(new THREE.Color('#F4F3F0'), smooth(range(v, 0.15, 0.95))); R.setColorAt(j, col);
        } else put(R, j, 0, -5, 0, 0, 0, 0);
      }
      F.instanceMatrix.needsUpdate = true; E.instanceMatrix.needsUpdate = true; R.instanceMatrix.needsUpdate = true; if (R.instanceColor) R.instanceColor.needsUpdate = true;
      flapGroup.rotation.z = open * 1.0;

      const as = t >= 0.915 ? NA : Math.min(NA, Math.floor(NA * range(t, 0.708, 0.915)));
      const txt = text(nf, na, as);
      if (txt !== last) { counter.userData.setText(txt); last = txt; }
      counter.material.opacity = smooth(range(t, 0.69, 0.72)) * (1 - smooth(range(t, 0.965, 0.995)));
      this.state.nf = nf; this.state.na = na; this.state.as = as;
    },
  };
}
