// Chapter s2 · Four layers. The evidence for why the answers can be trusted.
// 616 instanced dots (one per blind question) flow as a river through four gates. Each dot carries a state
// (exact / safe miss / silent-wrong) and the 3D counters above each gate are summed from the dot arrays, so they
// can only ever show FACTS.layers. Positions are illustrative; counts are exact.
import * as THREE from 'three';
import { PAL, mat, rbox, label, dots, range, smooth, smoother, easeOutCubic, shade, setOpacity, lerp } from '../core/kit.js';
import { FACTS } from '../facts.js';
import { GX, TK, ST, SHEET, designCohort, evalDots, makeEvalBuffers, orbAt } from './_layers_model.js';
import { padN, buildGate, buildTicket, buildGauge, buildChecks, buildLane, buildSheet, HOOP } from './_layers_parts.js';

const DOTS_NOTE = 'Each dot is one of the 616 blind questions. Counts are exact; positions are illustrative.';
const fade = (g, o) => { setOpacity(g, o); g.visible = o > 0.004; };

export default {
  id: 's2',
  chapter: 'Four layers',
  pages: 4,
  build(ctx) {
    const F = FACTS, lo = ctx.quality === 'low';
    const root = new THREE.Group();
    const model = designCohort();
    const N = model.N;
    const buf = makeEvalBuffers(N);

    /* ───────── ground: a quiet track under the river, with a dashed centre line ───────── */
    const track = rbox(26.4, 0.008, 1.7, 0.04, mat.matte('#FBFAF8', 0.95)); track.position.set(0, 0.004, 0); shade(track, false, true); root.add(track);
    const dashN = 60, dash = new THREE.InstancedMesh(new THREE.BoxGeometry(0.2, 0.006, 0.014), mat.basic(PAL.ink, 0.28), dashN);
    const dm = new THREE.Matrix4();
    for (let j = 0; j < dashN; j++) { dm.makeTranslation(-12.6 + j * (25.2 / (dashN - 1)), 0.012, 0); dash.setMatrixAt(j, dm); }
    dash.castShadow = false; root.add(dash);

    /* ───────── the four gates ───────── */
    const gates = F.layers.map((info, k) => { const g = buildGate(k, info); root.add(g.group); return g; });

    /* ───────── demo cards, lane, sheet ───────── */
    const call = F.demo.q1Call;
    const ticket = buildTicket(call), gauge = buildGauge(), checks = buildChecks(call);
    root.add(ticket, gauge, checks);
    const lane = buildLane(); root.add(lane.group);
    const sheet = buildSheet(); root.add(sheet.group);
    // legend under the sheet
    const legend = new THREE.Group(); root.add(legend);
    const legendDots = [];
    {
      const items = [['exact', PAL.ink], ['safe miss', '#8B8E94'], ['silent-wrong', PAL.ember]];
      const labs = items.map(([t]) => label(t, { size: 0.145, mono: true, color: PAL.muted, align: 'left', weight: 500 }));
      const widths = labs.map((l) => l.userData.size.w + 0.2 + 0.2), total = widths.reduce((a, b) => a + b, 0);
      let x = SHEET.cx - total / 2 + 0.1;
      items.forEach(([, c], j) => {
        const d = new THREE.Mesh(new THREE.SphereGeometry(0.05, 14, 10), new THREE.MeshStandardMaterial({ color: c, roughness: 0.4, transparent: true })); d.position.set(x, 0, 0); shade(d, false, false);
        labs[j].position.set(x + 0.12, 0, 0); legend.add(d, labs[j]); legendDots.push(d); x += widths[j];
      });
      legend.position.set(0, SHEET.cy - sheet.h / 2 - 0.55, SHEET.z - 0.02);
    }

    /* ───────── the cohort ───────── */
    const dotMat = new THREE.MeshStandardMaterial({ color: '#FFFFFF', roughness: 0.36, metalness: 0.06 });
    const dotMesh = dots(N, 0.045, dotMat, lo ? 7 : 10);
    dotMesh.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 2, 0), 18); // positions move every frame: pin the picking sphere
    root.add(dotMesh);
    const PALC = {
      [ST.U]: new THREE.Color('#B4C0CE'), [ST.X]: new THREE.Color(PAL.ink), [ST.G]: new THREE.Color('#8B8E94'), [ST.E]: new THREE.Color(PAL.ember),
    };
    const EMBER = new THREE.Color(PAL.ember), PAPER = new THREE.Color(PAL.paper);

    // a soft ember aura behind every dot that starts out confidently wrong
    const emberIds = []; for (let i = 0; i < N; i++) if (model.pre[i] === ST.E) emberIds.push(i);
    const aura = new THREE.InstancedMesh(new THREE.SphereGeometry(0.16, lo ? 8 : 12, 8), new THREE.MeshBasicMaterial({ color: PAL.ember, transparent: true, opacity: 0.16, depthWrite: false, toneMapped: false, fog: false }), emberIds.length);
    aura.frustumCulled = false; aura.renderOrder = 4; root.add(aura);
    // a ring that bursts around each wrong dot the moment a gate stops it
    const burstIds = []; for (let i = 0; i < N; i++) if (model.pre[i] === ST.E && model.st[3][i] !== ST.E) burstIds.push(i);
    const ringGeo = new THREE.RingGeometry(0.9, 1.0, lo ? 20 : 32); ringGeo.rotateY(Math.PI / 2);
    const rings = new THREE.InstancedMesh(ringGeo, new THREE.MeshBasicMaterial({ color: '#FFFFFF', transparent: true, opacity: 0.95, depthWrite: false, side: THREE.DoubleSide, toneMapped: false, fog: false }), burstIds.length);
    rings.frustumCulled = false; rings.renderOrder = 4; root.add(rings);
    for (let j = 0; j < burstIds.length; j++) rings.setColorAt(j, EMBER);

    /* ───────── hover tips (aim: informative, FACTS only) ───────── */
    F.layers.forEach((info, k) => {
      ctx.tip(gates[k].hoop, { title: `${info.id} · ${info.name}`, body: info.does });
      ctx.tip(gates[k].panel, { title: `After ${info.id}`, body: `${info.exact} exact and ${info.silentWrong} silent-wrong out of ${F.cohort.n}. Exact is a correct answer or a correct CLARIFY/ABSTAIN. Silent-wrong is a confident wrong answer.` });
    });
    ctx.tip(dotMesh, { title: 'One blind question', body: `Each dot is one of the ${F.cohort.n} blind questions. Counts are exact; positions are illustrative.` });
    ctx.tip(ticket, { title: 'A call, not prose', body: 'The model output must parse as a valid tool call: a tool, a signal, a start and an end.' });
    ctx.tip(gauge, { title: 'Held back, not guessed', body: 'Calls below the threshold are held back. The risk level is calibrated on a separate dev set, not on the blind cohort.' });
    ctx.tip(checks, { title: 'Typed preconditions', body: 'The signal must exist and the dates must be in range. SQL runs only after every check passes.' });
    ctx.tip(lane.group, { title: 'Fast lane', body: `${F.shipped.routerBypasses} questions took the router's deterministic fast path; ${F.shipped.routerWrongAccepts} were wrong accepts. Calibrated on a ${F.shipped.routerDevN}-question dev set.` });
    ctx.tip(sheet.plate, { title: 'The 616, sorted', body: `Ink: exact. Grey: safe miss (not exact, not confidently wrong). Ember: silent-wrong, ${F.shipped.silentWrong} of ${F.cohort.n}. Counts are exact; positions are illustrative.` });
    ctx.tip(sheet.summary, { title: `${F.shipped.exactPct}% exact`, body: `95% interval ${F.shipped.ci95[0]} to ${F.shipped.ci95[1]}. Claim-safe is the share of questions that did not end as a confident wrong answer.` });

    /* ───────── timeline ───────── */
    const cam = [
      { t: 0.00, pos: [-18.5, 3.9, 10.5], look: [-13.0, 2.9, 0], fov: 34 },
      { t: 0.10, pos: [-17.5, 4.0, 10.8], look: [-12.4, 3.0, 0], fov: 34 },
      { t: 0.17, pos: [-16.4, 4.1, 11.2], look: [-11.4, 3.0, 0], fov: 34 },
      { t: 0.24, pos: [-14.6, 4.1, 11.8], look: [-4.0, 3.1, 0], fov: 35 },
      { t: 0.31, pos: [-12.0, 4.2, 12.4], look: [-2.4, 3.2, 0], fov: 36 },
      { t: 0.39, pos: [-9.0, 4.2, 12.6], look: [1.6, 3.2, 0], fov: 36 },
      { t: 0.50, pos: [-6.8, 4.1, 12.0], look: [1.0, 3.0, 0], fov: 35 },
      { t: 0.60, pos: [-2.0, 4.0, 12.2], look: [4.4, 2.9, 0], fov: 35 },
      { t: 0.70, pos: [2.4, 3.8, 11.8], look: [11.6, 2.7, 0], fov: 35 },
      { t: 0.78, pos: [3.4, 4.0, 12.0], look: [11.8, 3.0, 0], fov: 35 },
      { t: 0.89, pos: [-4.5, 6.8, 21.0], look: [1.5, 2.6, -0.2], fov: 40 },
      { t: 1.00, pos: [1.0, 5.2, 14.8], look: [8.2, 2.9, -0.3], fov: 36 },
    ];
    const pulse = []; { const o = [0, 0, 0]; for (let i = 0; i <= 100; i++) { const t = i / 100; orbAt(t, o); pulse.push({ t, pos: [o[0], o[1], o[2]] }); } }

    const beats = [
      { from: 0.03, to: 0.185, kicker: '02 · 616 BLIND QUESTIONS', title: 'A small model\nis sometimes *wrong.*',
        body: `${F.cohort.n} blind questions, never used for tuning. ${F.shipped.rawSilentWrong} confident wrong answers from the raw model.`,
        stats: [{ value: F.shipped.rawSilentWrong, from: 0, tone: 'ember', label: 'confident wrong answers, raw model' }], note: DOTS_NOTE, align: 'left', size: 'l' },
      { from: 0.225, to: 0.43, kicker: '02 · FOUR LAYERS', title: 'Four layers.\nEach one can\nonly *narrow.*',
        body: 'A grammar-constrained call, a conformal gate, typed tools and a calibrated router sit between the model and the driver.', note: DOTS_NOTE, align: 'right', size: 'l' },
      { from: 0.47, to: 0.64, kicker: '02 · LAYER 2 · TYPED TOOLS', title: 'Typed checks\nstop them before\nany *SQL.*',
        body: `Every slot is checked before any SQL runs. Confident wrong answers fall from ${F.layers[1].silentWrong} to ${F.layers[2].silentWrong}.`,
        stats: [{ value: F.layers[2].silentWrong, from: F.layers[1].silentWrong, tone: 'ember', label: `confident wrong answers after layer 2, from ${F.layers[1].silentWrong}` }], align: 'left', size: 'l' },
      { from: 0.66, to: 0.80, kicker: '02 · LAYER 3 · CALIBRATED ROUTER', title: 'Routine\nquestions take\nthe *fast lane.*',
        body: `A deterministic fast path for routine questions, calibrated on a ${F.shipped.routerDevN}-question dev set and never on the blind cohort.`,
        stats: [{ value: F.shipped.routerBypasses, from: 0, label: `router bypasses on the ${F.cohort.n}` }, { value: F.shipped.routerWrongAccepts, from: 0, tone: 'volt', label: 'wrong accepts' }], align: 'right', size: 'l' },
      { from: 0.85, to: 0.995, kicker: '02 · MEASURED ON A RASPBERRY PI 5', title: 'Fewer confident\nwrong *answers.*',
        stats: [{ value: F.shipped.silentWrong, from: F.shipped.rawSilentWrong, tone: 'volt', label: `confident wrong answers, down from ${F.shipped.rawSilentWrong}` },
          { value: F.shipped.exactPct, from: 0, decimals: 2, unit: '%', label: `exact on the ${F.cohort.n} blind questions` }],
        note: `McNemar test, exact answers, L2 vs L0: chi-square ${F.shipped.mcnemarChi2.toFixed(2)}. Scored automatically against gold answers; no human evaluation yet.`, align: 'bl', size: 'm' },
    ];

    const callouts = [
      { from: 0.045, to: 0.17, at: [-10.5, 2.9, 0.5], dx: 60, dy: -100, tone: 'ember', title: 'Silent-wrong', body: 'Ember dots are confident wrong answers.' },
      { from: 0.1, to: 0.18, at: [-10.2, 1.4, 0.9], dx: 70, dy: 80, title: 'One dot, one question', body: 'Each dot is a blind question.' },
      { from: 0.205, to: 0.3, at: [GX[0], 1.2, 1.25], dx: -60, dy: 90, title: 'Must parse', body: 'Output must parse as a valid tool call.' },
      { from: 0.335, to: 0.39, at: [GX[1], 1.2, 1.25], dx: -60, dy: 90, title: 'A risk level, not a guess', body: 'Calibrated on a separate dev set.' },
      { from: 0.375, to: 0.44, at: [GX[1] - 0.5, 2.0, 2.2], dx: 110, dy: 110, title: 'Held to the side', body: 'Low-confidence calls step aside.' },
      { from: 0.47, to: 0.56, at: [GX[2], 1.2, 1.25], dx: -60, dy: 100, title: 'Typed tools', body: 'Every slot is checked before any SQL runs.' },
      { from: 0.52, to: 0.63, at: [GX[2], 2.0, 0], dx: 100, dy: 120, tone: 'ember', title: 'Wrong calls stop here', body: `Confident wrong answers: ${F.layers[1].silentWrong} to ${F.layers[2].silentWrong}.` },
      { from: 0.6, to: 0.7, at: [GX[3] - 0.15, 0.4, 0], dx: -110, dy: -110, title: 'Live demo fast path', body: `${F.pi5.liveDemoFastPathMs} ms on the Pi 5.` },
      { from: 0.7, to: 0.8, at: [GX[3], 1.2, 1.25], dx: -90, dy: 100, title: 'Calibrated on dev', body: `${F.shipped.routerDevN} questions. Never the blind cohort.` },
      { from: 0.88, to: 0.99, at: [SHEET.cx + 1.4, SHEET.cy - 1.2, SHEET.z], dx: -40, dy: 120, tone: 'ember', title: 'Not zero', body: `${F.shipped.silentWrong} confident wrong answers remain.` },
    ];

    /* ───────── per-frame ───────── */
    const orbP = [0, 0, 0], tmp = new THREE.Vector3(), mtx = new THREE.Matrix4(), qI = new THREE.Quaternion(), sc3 = new THREE.Vector3(), p3 = new THREE.Vector3();
    const cCol = new THREE.Color(), memBase = new THREE.Color('#DCE3EC');
    const anchor = (g, ax, ay, az, p, t, tail = 0.25) => {
      orbAt(t, orbP);
      const e = easeOutCubic(range(p, 0, tail));
      g.position.set(lerp(orbP[0], ax, e), lerp(orbP[1] + 0.3, ay, e), lerp(orbP[2], az, e));
    };

    return {
      root, cam, pulse, beats, callouts,
      update(t, dt, time) {
        evalDots(model, t, time, buf);

        // dots
        const mArr = dotMesh.instanceMatrix.array, cArr = dotMesh.instanceColor.array;
        for (let i = 0; i < N; i++) {
          const s = buf.scale[i], o = i * 16;
          mArr[o] = s; mArr[o + 5] = s; mArr[o + 10] = s; mArr[o + 12] = buf.pos[i * 3]; mArr[o + 13] = buf.pos[i * 3 + 1]; mArr[o + 14] = buf.pos[i * 3 + 2]; mArr[o + 15] = 1;
          const c = PALC[buf.col[i]], f = Math.min(1, buf.flash[i] * 0.9);
          cArr[i * 3] = c.r + (1 - c.r) * f; cArr[i * 3 + 1] = c.g + (1 - c.g) * f; cArr[i * 3 + 2] = c.b + (1 - c.b) * f;
        }
        dotMesh.instanceMatrix.needsUpdate = true; dotMesh.instanceColor.needsUpdate = true;

        // ember auras
        for (let j = 0; j < emberIds.length; j++) {
          const i = emberIds[j];
          const sc = buf.col[i] === ST.E ? 1 + 0.06 * Math.sin(time * 2 + j) : buf.flash[i] * 0.6;
          p3.set(buf.pos[i * 3], buf.pos[i * 3 + 1], buf.pos[i * 3 + 2]); sc3.setScalar(Math.max(0.0001, sc));
          mtx.compose(p3, qI, sc3); aura.setMatrixAt(j, mtx);
        }
        aura.instanceMatrix.needsUpdate = true;
        // burst rings
        for (let j = 0; j < burstIds.length; j++) {
          const i = burstIds[j], age = buf.age[i], u = age / 0.075;
          const on = buf.from[i] === ST.E && buf.col[i] !== ST.E && age >= 0 && u <= 1;
          const r = on ? 0.13 + 0.6 * easeOutCubic(u) : 0.0001;
          p3.set(buf.pos[i * 3], buf.pos[i * 3 + 1], buf.pos[i * 3 + 2]); sc3.setScalar(r);
          mtx.compose(p3, qI, sc3); rings.setMatrixAt(j, mtx);
          cCol.copy(EMBER).lerp(PAPER, Math.pow(smooth(u), 0.8)); rings.setColorAt(j, cCol);
        }
        rings.instanceMatrix.needsUpdate = true; rings.instanceColor.needsUpdate = true;

        // orb: where is it, for gate reactions
        orbAt(t, orbP);
        const near = (k) => Math.exp(-(((orbP[0] - GX[k]) / 1.1) ** 2));
        let pop = 0; TK.forEach((c, k) => { const ct = k === 3 ? c - 0.03 : c; pop = Math.max(pop, Math.exp(-(((t - ct) / 0.014) ** 2))); });
        ctx.pulse.scale = 1 + 0.45 * pop;

        // gates: counters summed from the arrays; the gate nearest the query is drawn strongest
        const late = smooth(range(t, 0.84, 0.92));
        gates.forEach((g, k) => {
          const c = buf.counts[k], any = buf.passed[k] > 0;
          g.numE.userData.setText(padN(any ? c.exact : '–', 3)); g.numS.userData.setText(padN(any ? c.silentWrong : '–', 3));
          // the L1 readout steps aside while the left-hand beat text covers it (beat 3), and returns for the final tally
          const aside = k < 2 ? 1 - smooth(range(t, 0.44, 0.47)) * (1 - smooth(range(t, 0.7, 0.84))) : 1;
          fade(g.panel, smooth(range(t, TK[k] - 0.1, TK[k] - 0.03)) * aside);
          const fireN = 1 - Math.exp(-buf.fire[k] / 5), emberShare = buf.fire[k] > 0 ? buf.emberFire[k] / buf.fire[k] : 0;
          const act = Math.min(1, 0.3 + 0.7 * Math.max(Math.exp(-(((orbP[0] - GX[k]) / 3.2) ** 2)), late));
          g.inkMat.opacity = act; g.lineMat.opacity = 0.3 + 0.7 * act; g.hoopMat.opacity = 0.34 + 0.3 * act;
          g.memMat.opacity = 0.04 + 0.16 * near(k) + 0.42 * fireN;
          cCol.copy(memBase).lerp(EMBER, emberShare * 0.75 * fireN); g.memMat.color.copy(cCol);
        });

        // demo cards ride out of the orb, then hover beside their gate
        const pT = range(t, TK[0] - 0.015, TK[0] + 0.095), pG = range(t, TK[1] - 0.015, TK[1] + 0.095), pC = range(t, TK[2] - 0.035, TK[2] + 0.085);
        anchor(ticket, GX[0] + 2.3, 3.7, 0.5, pT, t); ticket.userData.update(pT);
        anchor(gauge, GX[1] + 2.3, 3.7, 0.5, pG, t); gauge.userData.update(pG);
        anchor(checks, GX[2] + 2.4, 3.75, 0.5, pC, t); checks.userData.update(pC);

        // fast lane: the deck fades in as the cohort approaches, its counter once the first dots reach it
        const laneO = smooth(range(t, 0.52, 0.6));
        fade(lane.group, laneO * (1 - smooth(range(t, 0.9, 0.97))));
        fade(lane.panel, smooth(range(t, 0.6, 0.66)) * (1 - smooth(range(t, 0.78, 0.84))));
        lane.n1.userData.setText(padN(buf.fastPassed, 2)); lane.n2.userData.setText(padN(buf.fastWrong, 2));

        // final sheet + hovering summary
        const sh = smooth(range(t, 0.74, 0.84)), su = smooth(range(t, 0.82, 0.9));
        fade(sheet.plate, sh);
        fade(sheet.caption, sh); fade(legend, sh); fade(sheet.summary, su);
        const cnt = easeOutCubic(range(t, 0.84, 0.93));
        sheet.s1.userData.setText(`${(F.shipped.exactPct * cnt).toFixed(2)}%`.padStart(6, ' ')); sheet.s2.userData.setText(`${(F.shipped.claimSafePct * cnt).toFixed(2)}%`.padStart(6, ' '));
        void tmp; void smoother; void shade;
      },
    };
  },
};
