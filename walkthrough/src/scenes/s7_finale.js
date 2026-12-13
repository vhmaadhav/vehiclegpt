// s7 Finale: the answer arrives from the left carrying its 3D text, a four-layer miniature assembles above the car,
// the orb docks into the dash display, and the camera pulls back to a wide shot. Numbers: FACTS only.
import * as THREE from 'three';
import { PAL, rbox, label, setOpacity, lerp, range, smooth, smoother, easeOutCubic } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { buildEV, buildPiBoard } from './_ev.js';

const wrap = (s, n) => { const out = []; let line = ''; s.split(' ').forEach((w) => { if ((line + ' ' + w).trim().length > n) { out.push(line); line = w; } else line = (line + ' ' + w).trim(); }); if (line) out.push(line); return out.join('\n'); };

export default {
  id: 's7', chapter: 'Finale', pages: 2.6,
  build(ctx) {
    const F = FACTS, P = F.pi5, S = F.shipped;
    const root = new THREE.Group();

    /* ───── the car, right of centre ───── */
    const CX = 1.0;
    const ev = buildEV({ quality: ctx.quality });
    ev.root.position.set(CX, 0, 0);
    root.add(ev.root);
    const dashFace = ev.anchors.dashFace.clone().add(ev.root.position);
    const dashPt = ev.anchors.dash.clone().add(ev.root.position);
    const m = F.demo.a1.match(/([\d.]+) km on \d+ \w+ to ([\d.]+) km/);
    const rangeText = m ? `${m[1]}–${m[2]} km` : 'Synthetic data';

    /* ───── the four-layer miniature over a Pi board ───── */
    const SX = CX + 0.9, PI_Y = 2.5, BASE = 3.05, PITCH = 0.55;
    const stack = new THREE.Group(); stack.position.set(SX, 0, 0); root.add(stack);
    const pi = buildPiBoard({ scale: 1.6 }); pi.root.position.set(0, PI_Y, 0); stack.add(pi.root);
    const trackM = new THREE.MeshStandardMaterial({ color: '#DAD9D5', roughness: 0.7 });
    const inkM = new THREE.MeshStandardMaterial({ color: PAL.ink, roughness: 0.5, metalness: 0.2 });
    const voltM = new THREE.MeshStandardMaterial({ color: PAL.volt, emissive: PAL.volt, emissiveIntensity: 0.5, roughness: 0.4 });
    const slabs = F.layers.map((l, i) => {
      const g = new THREE.Group();
      const mt = new THREE.MeshPhysicalMaterial({ color: '#FFFFFF', transparent: true, opacity: 0.62, roughness: 0.22, clearcoat: 1, clearcoatRoughness: 0.08, depthWrite: false, envMapIntensity: 1.1 });
      const slab = rbox(2.3, 0.14, 1.5, 0.05, mt); slab.castShadow = false; g.add(slab);
      // exact-answer bar: its length is the layer's exactPct out of 100 (a bar, not a count)
      const track = rbox(2.0, 0.012, 0.05, 0.006, trackM); track.position.set(0, 0.076, 0.55); track.castShadow = false; g.add(track);
      const w = 2.0 * (l.exactPct / 100);
      const fill = rbox(w, 0.016, 0.05, 0.006, i === 3 ? voltM : inkM); fill.position.set(-1.0 + w / 2, 0.078, 0.55); fill.castShadow = false; g.add(fill);
      const tag = label(l.id, { size: 0.3, mono: true, weight: 600, color: i === 3 ? PAL.voltInk : PAL.ink, billboard: true });
      tag.position.set(1.5, 0, 0.7); g.add(tag);
      stack.add(g);
      ctx.tip(slab, { title: `${l.id} · ${l.name}`, body: `${l.does} Exact ${l.exactPct}%, ${l.silentWrong} confident wrong answers, on ${F.cohort.n} blind questions.` });
      return { g, mt, tag, i };
    });
    /* ───── the answer, carried by the orb ───── */
    const [s1, s2] = F.demo.a1.split(/(?<=\.)\s+/);
    const cardBg = 'rgba(254,253,252,0.94)';
    const ansA = label(wrap(s1, 22), { size: 0.24, mono: true, weight: 500, align: 'left', bg: cardBg, pad: 0.14, color: PAL.ink, billboard: true });
    const ansB = label(wrap(s2 || 'Synthetic data.', 22), { size: 0.24, mono: true, weight: 500, align: 'left', bg: cardBg, pad: 0.14, color: PAL.muted, billboard: true });
    const ansG = new THREE.Group(); root.add(ansG);
    const wA = ansA.userData.size.w, hA = ansA.userData.size.h, hB = ansB.userData.size.h;
    // lower-left of the orb, so it never covers the layer callouts or the stack
    ansA.position.set(-wA - 0.35, 0.15 - hA / 2, 0); ansB.position.set(-ansB.userData.size.w - 0.35, 0.15 - hA - 0.12 - hB / 2, 0);
    ansG.add(ansA, ansB);

    ctx.tip(ansA, { title: 'Demo answer 1', body: `Verbatim from ${F.demo.src}. ${F.demo.note}` });
    ctx.tip(ev.parts.body, { title: 'Illustrative vehicle', body: `${F.positioning.split(' Engineering')[0]} The answer is advice, never an action.` });
    ctx.tip(ev.parts.display, { title: 'Dash display', body: 'Where the answer lands. Demo data is synthetic.' });
    ctx.tip(pi.board, { title: P.board, body: `Measured: p95 ${P.pooled.p95Ms} ms over ${P.pooled.n} questions, peak ${P.cgroupPeakMiB} MiB of ${P.capMiB}.` });

    /* ───── orb path: arrives from the left, hovers, then flies in through the rear glass to the dash ───── */
    const pulse = [
      { t: 0, pos: [-11, 1.5, 0.2] }, { t: 0.14, pos: [-6.5, 1.9, 0.5] }, { t: 0.28, pos: [-1.2, 2.6, 0.6] },
      { t: 0.5, pos: [-0.9, 2.65, 0.6] }, { t: 0.72, pos: [-0.6, 2.55, 0.5] }, { t: 0.85, pos: [-0.4, 1.85, 0.2] },
      { t: 0.92, pos: [0.25, 1.25, 0.05] }, { t: 0.96, pos: [1.0, 1.12, 0] }, { t: 1, pos: dashFace.toArray() },
    ];

    const cam = [
      { t: 0, pos: [-4.5, 2.2, 10.5], look: [-1.2, 1.9, 0], fov: 36 },
      { t: 0.2, pos: [-3.2, 2.9, 11.5], look: [0.2, 2.2, 0], fov: 36 },
      { t: 0.3, pos: [-0.3, 3.4, 14.2], look: [1.9, 2.6, 0], fov: 36 },
      { t: 0.5, pos: [0.4, 4.2, 15.0], look: [2.6, 2.9, 0], fov: 36 },
      { t: 0.7, pos: [0.2, 5.6, 16.0], look: [3.0, 2.8, 0], fov: 36 },
      { t: 0.86, pos: [-4.0, 7.0, 18.0], look: [-3.0, 3.5, 0], fov: 37 },
      { t: 1, pos: [-6.6, 7.6, 17.8], look: [-4.2, 3.9, 0], fov: 38 },
    ];

    const beats = [
      { from: 0.04, to: 0.26, size: 'xl', align: 'center', title: 'Grounded.\nCheckable.\n*Entirely on the vehicle.*' },
      {
        from: 0.3, to: 0.5, size: 'm', align: 'right', kicker: `Blind cohort · ${F.cohort.n} questions`,
        stats: [
          { value: S.exactPct, decimals: 2, unit: '%', label: `exact on ${F.cohort.n} blind questions` },
          { value: S.silentWrong, from: S.rawSilentWrong, label: `confident wrong answers, down from ${S.rawSilentWrong}`, tone: 'volt' },
        ],
      },
      {
        from: 0.52, to: 0.72, size: 'm', align: 'right', kicker: 'Measured on a Raspberry Pi 5',
        stats: [
          { value: P.cgroupPeakMiB, decimals: 2, unit: 'MiB', label: `peak of ${P.capMiB}` },
          { value: P.pooled.p95Ms / 1000, decimals: 2, unit: 's', label: 'p95 latency on a Pi 5' },
          { value: 'none', label: 'network' },
        ],
      },
      {
        from: 0.76, to: 0.97, size: 'l', align: 'center', kicker: F.team.event, title: F.team.name,
        body: `${F.team.institute} · ${F.team.members.join(', ')}`, note: 'Measured on a Raspberry Pi 5. Limits disclosed in the previous chapter.',
      },
    ];

    const topY = BASE + 3 * PITCH;
    const callouts = [
      { from: 0.56, to: 0.74, at: [SX - 1.15, topY, 0.75], dx: -90, dy: -70, title: `${F.layers[3].id} · ${F.layers[3].name}`, body: 'Routine questions take a deterministic fast path.' },
      { from: 0.56, to: 0.74, at: [SX - 1.15, BASE, 0.75], dx: -100, dy: -5, title: `${F.layers[0].id} · ${F.layers[0].name}`, body: 'Output must parse as a valid tool call.' },
      { from: 0.56, to: 0.74, at: [SX - 0.6, PI_Y, 0.5], dx: -100, dy: 75, title: P.board, body: `${P.cores}.` },
      { from: 0.92, to: 0.995, at: dashPt.toArray(), dx: -30, dy: 90, title: 'Answer on the dash', body: 'Synthetic data, per the demo run.' },
    ];

    const tmp = new THREE.Vector3();
    return {
      root, cam, pulse, beats, callouts,
      update(t, dt, time) {
        // car: solid paint; the glass clears as the answer arrives so the dock reads
        ev.setShell(1, lerp(1, 0.25, smooth(range(t, 0.8, 0.94))));
        ev.setDash(0.4 + 0.6 * smooth(range(t, 0.93, 1)), t > 0.975 ? rangeText : 'range_km');

        // stack: exploded to stacked
        const ex = 1 - smoother(range(t, 0.18, 0.62)), fade = smooth(range(t, 0.02, 0.18));
        slabs.forEach((s) => {
          s.g.position.y = BASE + s.i * (PITCH + 0.75 * ex) + 0.35 * ex;
          s.g.rotation.y = (s.i - 1.5) * 0.22 * ex;
          s.mt.opacity = 0.62 * fade; s.g.visible = fade > 0.005; s.tag.material.opacity = fade;
        });
        stack.rotation.y = Math.sin(time * 0.25) * 0.04;

        // the answer follows the orb: unfurls on arrival, collapses into it on docking
        root.updateWorldMatrix(true, false);
        ansG.position.copy(root.worldToLocal(tmp.copy(ctx.pulse.pos)));
        const unf = smooth(range(t, 0.26, 0.34)), col = smooth(range(t, 0.8, 0.92)), vis = unf * (1 - col);
        ansG.visible = vis > 0.01;
        ansG.scale.setScalar(Math.max(0.001, lerp(0.15, 1, easeOutCubic(unf)) * lerp(1, 0.15, col)));
        ansA.material.opacity = vis; ansB.material.opacity = vis;

        ctx.pulse.visible = t < 0.996;                                   // hidden once docked (set every frame: the engine does not reset it)
        ctx.pulse.scale = lerp(1, 0.6, smooth(range(t, 0.9, 1)));
      },
    };
  },
};
void setOpacity;
