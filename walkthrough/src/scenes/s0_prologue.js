// s0 Prologue: a cold open on a pearl-white EV. The shell dissolves to show the small compute board in the floor-pan,
// then the driver's question lifts out of the seat and types itself into the air. Numbers: FACTS only.
import * as THREE from 'three';
import { label, lerp, range, smooth, smoother } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { buildEV } from './_ev.js';

export default {
  id: 's0', chapter: 'Prologue', pages: 2.8,
  build(ctx) {
    const F = FACTS, P = F.pi5, q = F.demo.q1;
    const root = new THREE.Group();
    const ev = buildEV({ quality: ctx.quality });
    root.add(ev.root);
    ev.setDash(0.5);

    // the question, typed in 3D mono text along the orb's exit path
    const A = new THREE.Vector3(0.6, 2.96, 0.2);   // text sits just above the orb's route line
    const qLabel = label(q, { size: 0.235, mono: true, weight: 500, align: 'left', billboard: true });
    const W = qLabel.userData.size.w;           // full width, measured once with the whole sentence
    qLabel.userData.setText('');
    qLabel.position.copy(A);
    root.add(qLabel);
    const T0 = 0.85, T1 = 0.965;                // typing window (t)

    // hover tips
    ctx.tip(ev.parts.body, { title: 'Illustrative vehicle', body: `${F.demo.note} The body shape is drawn, not measured.` });
    ctx.tip(ev.parts.puck, { title: P.board, body: `${P.cores} at ${P.cpuMhz} MHz. Throttle flag ${P.throttled} in the measured session.` });
    ctx.tip(ev.parts.display, { title: 'Dash display', body: `Answers appear here. ${F.positioning.split(' Engineering')[0]}` });
    ctx.tip(ev.parts.seat, { title: "Driver's seat", body: 'Where the question starts: plain English, spoken or typed.' });
    ctx.tip(ev.parts.pack, { title: 'Floor-pan', body: 'Illustrative pack and floor. The walkthrough draws no battery figures.' });
    ctx.tip(qLabel, { title: 'Demo question 1', body: `Verbatim from ${F.demo.src}. The vehicle data behind it is synthetic.` });

    const seat = ev.anchors.seatDriver;
    const px = (u) => A.x + 0.28 + (W - 0.3) * u;   // the orb rides just ahead of the last typed character
    const pulse = [
      { t: 0, pos: seat.toArray() }, { t: 0.74, pos: seat.toArray() },
      { t: 0.8, pos: [-0.38, 1.0, 0.38] }, { t: 0.835, pos: [-0.3, 1.95, 0.3] },
      ...[0, 0.25, 0.5, 0.75, 1].map((u) => ({ t: lerp(T0, T1, u), pos: [px(u), A.y - 0.36, A.z] })),
      { t: 1, pos: [11.2, 1.6, 0] },
    ];

    const cam = [
      { t: 0, pos: [-5.4, 0.62, 9.2], look: [-3.1, 0.72, 0], fov: 38 },
      { t: 0.14, pos: [-4.2, 0.72, 7.6], look: [-2.0, 0.75, 0], fov: 36 },
      { t: 0.29, pos: [-2.2, 0.9, 5.9], look: [0.9, 0.8, 0], fov: 36 },
      { t: 0.4, pos: [0.2, 0.95, 5.0], look: [1.6, 0.8, 0], fov: 36 },
      { t: 0.5, pos: [2.2, 1.2, 4.4], look: [2.6, 0.75, 0], fov: 36 },
      { t: 0.6, pos: [1.7, 2.8, 1.0], look: [0.2, 0.5, 0.1], fov: 36 },
      { t: 0.7, pos: [0.45, 1.6, -0.35], look: [0.3, 0.4, 0.15], fov: 40 },
      { t: 0.77, pos: [0.3, 1.5, 0.7], look: [-0.2, 0.7, 0.3], fov: 40 },
      { t: 0.82, pos: [0.2, 1.55, 1.4], look: [-0.3, 1.0, 0.35], fov: 38 },
      { t: 0.87, pos: [0.9, 2.3, 3.2], look: [0.7, 2.4, 0.2], fov: 36 },
      { t: 0.93, pos: [4.8, 3.0, 10.8], look: [4.8, 2.4, 0], fov: 36 },
      { t: 1, pos: [8.8, 3.0, 9.6], look: [11.4, 1.8, 0], fov: 36 },
    ];

    const beats = [
      { from: -0.2, to: 0.27, size: 'xl', align: 'left', kicker: 'Tata Elxsi TELIPORT S4 · Case Study 5', title: 'VehicleGPT', body: 'A vehicle assistant that never leaves the vehicle.' },
      { from: 0.3, to: 0.53, size: 'l', align: 'right', title: 'Ask your car\nwhat it *recorded.*', body: "Drivers and technicians ask in plain English. The answer comes from the vehicle's own log." },
      {
        from: 0.56, to: 0.78, size: 'm', align: 'left', kicker: 'Inside the floor-pan', title: 'One small board.\n*No network.*',
        stats: [
          { value: 'none', label: 'network' },
          { value: P.capMiB, unit: 'MiB', label: 'memory cap' },
          { value: P.cgroupPeakMiB, decimals: 2, unit: 'MiB', label: 'peak memory in use', tone: 'volt' },
        ],
      },
    ];

    const callouts = [
      { from: 0.64, to: 0.78, at: [0.16, 0.43, 0.04], dx: 70, dy: -120, title: P.board, body: `${P.cores}, ${P.cpuMhz} MHz.` },
      { from: 0.65, to: 0.78, at: [0.29, 0.39, -0.06], dx: 70, dy: 0, title: 'Memory cap', body: `${P.capMiB} MiB for the run.` },
      { from: 0.66, to: 0.78, at: [0.04, 0.41, -0.05], dx: 70, dy: 110, title: 'Offline', body: `Network: ${P.network}.` },
      { from: 0.79, to: 0.88, at: [-0.38, 0.88, 0.38], dx: 90, dy: -70, title: "Driver's question", body: 'The query starts here.' },
    ];

    return {
      root, cam, pulse, beats, callouts,
      update(t, dt, time) {
        ev.setShell(1 - smoother(range(t, 0.55, 0.69)));          // the awe moment: the shell dissolves
        ev.setDash(0.5 + 0.1 * Math.sin(time * 1.6));
        const u = range(t, T0, T1), n = Math.round(q.length * u);
        qLabel.visible = n > 0;
        const txt = q.slice(0, n) + (u > 0 && u < 1 ? '|' : '');
        if (txt !== qLabel.userData.last) { qLabel.userData.last = txt; qLabel.userData.setText(txt); qLabel.material.map.dispose(); }   // the canvas size changes: re-allocate the GPU texture
        ctx.pulse.visible = t >= 0.62;                               // visibility is not reset by the engine: set it every frame
        ctx.pulse.scale = lerp(0.01, 1, smooth(range(t, 0.66, 0.74)));
      },
    };
  },
};
