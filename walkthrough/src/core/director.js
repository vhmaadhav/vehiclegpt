// The director turns scroll into a single continuous film: one camera spline through every chapter,
// one persistent "query" orb that travels with you through the whole machine, scene activation,
// overlays, hover tips and chapter navigation.
//
// SCENE CONTRACT (see ../../SPEC.md). A scene module exports `default { id, chapter, pages, build(ctx) }` where
// build(ctx) returns { root, cam, pulse?, beats?, callouts?, update?(t, dt, time) } in SCENE-LOCAL coordinates.
import * as THREE from 'three';
import { clamp, range, smooth, damp, lerp, PAL, billboards, mat, glow } from './kit.js';

const TR = 0.9; // length of the flight between two chapters, in pages (1 page = one viewport of scroll)

/** C1-continuous spline over non-uniform keys (cubic Hermite, finite-difference tangents). `rest` keys get zero velocity. */
class Track {
  constructor(keys, dim) {
    this.k = keys.slice().sort((a, b) => a.g - b.g); this.dim = dim;
    const k = this.k, n = k.length;
    this.m = k.map((key, j) => {
      if (key.rest || j === 0 || j === n - 1) return new Array(dim).fill(0);
      const dg = (k[j + 1].g - k[j - 1].g) || 1e-6;
      return key.v.map((_, d) => (k[j + 1].v[d] - k[j - 1].v[d]) / dg);
    });
  }
  at(g, out) {
    const k = this.k, n = k.length, dim = this.dim;
    if (g <= k[0].g) { for (let d = 0; d < dim; d++) out[d] = k[0].v[d]; return out; }
    if (g >= k[n - 1].g) { for (let d = 0; d < dim; d++) out[d] = k[n - 1].v[d]; return out; }
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (k[mid].g <= g) lo = mid; else hi = mid; }
    const h = (k[hi].g - k[lo].g) || 1e-6, s = (g - k[lo].g) / h, s2 = s * s, s3 = s2 * s;
    const h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2, h11 = s3 - s2;
    for (let d = 0; d < dim; d++) out[d] = h00 * k[lo].v[d] + h10 * h * this.m[lo][d] + h01 * k[hi].v[d] + h11 * h * this.m[hi][d];
    return out;
  }
}

const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mid3 = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

export function createDirector({ world, ui, scenes, facts, quality, reduced, params }) {
  const { scene: three, camera } = world;
  const tipTargets = [];
  const pulseState = { pos: new THREE.Vector3(), scale: 1, visible: true };
  const ctx = {
    THREE, facts, quality, reduced, pulse: pulseState,
    /** register a hover tooltip: ctx.tip(mesh, { title, body }). Returns the object. */
    tip: (obj, info) => { obj.userData.tip = info; tipTargets.push(obj); return obj; },
  };

  /* ───── persistent query orb ───── */
  const orb = new THREE.Group();
  const core = new THREE.Mesh(new THREE.SphereGeometry(0.15, 32, 20), new THREE.MeshStandardMaterial({ color: PAL.volt, emissive: PAL.volt, emissiveIntensity: 0.7, roughness: 0.3 }));
  core.castShadow = true;
  const halo = glow(PAL.volt, 1.5, 0.5);
  const orbRing = new THREE.Mesh(new THREE.TorusGeometry(0.26, 0.008, 8, 64), mat.basic(PAL.ink, 0.85));
  orb.add(core, halo, orbRing);
  const N_TRAIL = 56;
  const trail = new THREE.InstancedMesh(new THREE.SphereGeometry(0.06, 10, 8), new THREE.MeshBasicMaterial({ color: '#FFFFFF', toneMapped: false, fog: false }), N_TRAIL);
  trail.frustumCulled = false;
  three.add(orb, trail);
  const _m4 = new THREE.Matrix4(), _q = new THREE.Quaternion(), _sc = new THREE.Vector3(), _pp = new THREE.Vector3(), _col = new THREE.Color();
  const cVolt = new THREE.Color(PAL.voltInk), cPaper = new THREE.Color(PAL.paper);

  /* ───── build scenes + timeline ───── */
  const entries = [];
  let cursor = 0;
  const camKeys = [], pulseKeys = [];
  scenes.forEach((mod, i) => {
    const anchor = mod.anchor || [i * 70, 0, Math.sin(i * 1.15) * 28];
    const pages = mod.pages || 3;
    let out;
    try { out = mod.build(ctx) || {}; } catch (e) { console.error(`[scene ${mod.id}] build failed`, e); out = {}; }
    const root = out.root || new THREE.Group();
    root.position.set(...anchor);
    root.visible = false;
    three.add(root);
    let ck = (out.cam || []).filter(Boolean).slice().sort((a, b) => a.t - b.t);
    if (ck.length < 2) ck = [{ t: 0, pos: [0, 5, 16], look: [0, 1.5, 0], fov: 36 }, { t: 1, pos: [3, 5, 14], look: [0, 1.5, 0], fov: 36 }];
    if (ck[0].t > 0) ck.unshift({ ...ck[0], t: 0 });
    if (ck[ck.length - 1].t < 1) ck.push({ ...ck[ck.length - 1], t: 1 });
    const start = cursor, end = start + pages;
    ck.forEach((k, j) => camKeys.push({ g: start + k.t * pages, v: [...add3(anchor, k.pos), ...add3(anchor, k.look), k.fov || 36], rest: j === 0 || j === ck.length - 1, scene: i }));
    (out.pulse || []).forEach((k) => pulseKeys.push({ g: start + k.t * pages, v: add3(anchor, k.pos), rest: false }));
    const entry = { mod, i, anchor, pages, start, end, root, out, ck, failed: false, shown: false };
    entries.push(entry);
    ui.addScene(i, { beats: out.beats || [], callouts: out.callouts || [], root });
    cursor = end + TR;
  });
  const total = cursor - TR; // scroll length in pages

  // flights between chapters: a crane up and across, with a wider lens mid-flight for a sense of speed
  for (let i = 0; i < entries.length - 1; i++) {
    const a = entries[i], b = entries[i + 1];
    const ae = camKeys.filter((k) => k.scene === i).pop(), bs = camKeys.find((k) => k.scene === i + 1);
    const dx = bs.v[0] - ae.v[0], dz = bs.v[2] - ae.v[2], L = Math.hypot(dx, dz) || 1;
    const side = (i % 2 ? 1 : -1) * Math.min(7, L * 0.09);
    const pos = mid3(ae.v.slice(0, 3), bs.v.slice(0, 3));
    pos[0] += (-dz / L) * side; pos[2] += (dx / L) * side; pos[1] += 4.5 + L * 0.04;
    const la = ae.v.slice(3, 6), lb = bs.v.slice(3, 6); const look = [la[0] + (lb[0] - la[0]) * 0.72, la[1] + (lb[1] - la[1]) * 0.72 + 1.2, la[2] + (lb[2] - la[2]) * 0.72]; // look ahead: the next chapter rises into view mid-flight
    camKeys.push({ g: a.end + TR / 2, v: [...pos, ...look, Math.max(ae.v[6], bs.v[6]) + 9], rest: false, scene: -1 });
  }
  const camTrack = new Track(camKeys, 7);
  const pulseTrack = pulseKeys.length >= 2 ? new Track(pulseKeys, 3) : null;


  // the journey line: a faint thread tracing the query's whole route, so the space between chapters is never empty
  if (pulseTrack) {
    const keys = pulseTrack.k, g0 = keys[0].g, g1 = keys[keys.length - 1].g, M = Math.max(40, Math.ceil((g1 - g0) * 14));
    const pts = [], tmp = [0, 0, 0];
    for (let i = 0; i <= M; i++) { pulseTrack.at(g0 + ((g1 - g0) * i) / M, tmp); pts.push(new THREE.Vector3(tmp[0], tmp[1], tmp[2])); }
    const routeCurve = new THREE.CatmullRomCurve3(pts);
    const route = new THREE.Mesh(new THREE.TubeGeometry(routeCurve, pts.length * 2, 0.016, 6, false), new THREE.MeshBasicMaterial({ color: PAL.ink, transparent: true, opacity: 0.14, depthWrite: false }));
    route.renderOrder = 2; three.add(route);
  }
  const xs = entries.map((e) => e.anchor[0]), zs = entries.map((e) => e.anchor[2]);
  world.addDust(Math.min(...xs) - 40, Math.max(...xs) + 40, Math.min(...zs) - 45, Math.max(...zs) + 45);

  /* ───── scroll state ───── */
  const scroller = document.getElementById('scroller');
  scroller.style.height = `${(total + 1) * 100}vh`;
  const state = { g: 0, target: 0, time: 0, mx: 0, my: 0, tmx: 0, tmy: 0 };
  const c7 = new Array(7).fill(0), p3 = new Array(3).fill(0);
  const look = new THREE.Vector3(), right = new THREE.Vector3(), up = new THREE.Vector3(), fwd = new THREE.Vector3();
  const chapters = entries.map((e) => e.mod.chapter || e.mod.id);
  ui.buildNav(chapters, (i) => goTo(i));

  const nearestScene = (g) => {
    let best = 0, bd = 1e9;
    entries.forEach((e, i) => { const c = (e.start + e.end) / 2, d = g < e.start ? e.start - g : g > e.end ? g - e.end : 0; const dd = d + Math.abs(g - c) * 0.001; if (dd < bd) { bd = dd; best = i; } });
    return best;
  };

  /* ───── navigation ───── */
  let tween = null;
  function goTo(i, dur = 1.9) {
    const e = entries[clamp(i, 0, entries.length - 1)];
    const to = (e.start + Math.min(0.06, e.pages * 0.02)) * window.innerHeight;
    const from = window.scrollY, t0 = performance.now();
    tween = (now) => {
      const u = clamp((now - t0) / (dur * 1000)); const s = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      window.scrollTo(0, from + (to - from) * s);
      if (u >= 1) tween = null;
    };
  }
  window.addEventListener('wheel', () => { tween = null; }, { passive: true });
  window.addEventListener('touchstart', () => { tween = null; }, { passive: true });
  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const cur = nearestScene(state.g);
    if (['ArrowDown', 'PageDown', ' '].includes(e.key)) { e.preventDefault(); goTo(cur + 1); }
    else if (['ArrowUp', 'PageUp'].includes(e.key)) { e.preventDefault(); goTo(cur - 1); }
    else if (e.key === 'Home') { e.preventDefault(); goTo(0); }
    else if (e.key === 'End') { e.preventDefault(); goTo(entries.length - 1); }
  });
  window.addEventListener('pointermove', (e) => { state.tmx = (e.clientX / window.innerWidth) * 2 - 1; state.tmy = (e.clientY / window.innerHeight) * 2 - 1; state.px = e.clientX; state.py = e.clientY; state.moved = true; }, { passive: true });

  /* ───── hover tips ───── */
  const raycaster = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const visibleDeep = (o) => { for (let n = o; n; n = n.parent) if (!n.visible) return false; return true; };
  let tipOn = null;
  function updateTips() {
    if (!state.moved || !tipTargets.length) return;
    state.moved = false;
    ndc.set(state.tmx, -state.tmy);
    raycaster.setFromCamera(ndc, camera);
    const hits = raycaster.intersectObjects(tipTargets.filter(visibleDeep), true);
    let info = null;
    if (hits.length) { for (let n = hits[0].object; n; n = n.parent) if (n.userData.tip) { info = n.userData.tip; break; } }
    if (info) { ui.showTip(info, state.px, state.py); document.body.style.cursor = 'help'; tipOn = info; }
    else if (tipOn) { ui.hideTip(); document.body.style.cursor = ''; tipOn = null; }
  }

  /* ───── frame ───── */
  const qP = new THREE.Quaternion();
  let last = performance.now(), fps = 60, hud = null;
  if (params.hud) { hud = document.createElement('div'); hud.style.cssText = 'position:fixed;right:10px;bottom:10px;z-index:99;font:11px JetBrains Mono,monospace;background:#fff;border:1px solid #ddd;padding:6px 8px;border-radius:8px'; document.body.appendChild(hud); }

  let manual = null; // offline recording: {g, dt} drives the frame instead of wall-clock + scroll
  function frame(now) {
    if (!manual) requestAnimationFrame(frame);
    const dt = manual ? manual.dt : Math.min(0.05, (now - last) / 1000); last = now; state.time += dt;
    fps = lerp(fps, 1 / Math.max(dt, 1e-3), 0.05);
    if (tween && !manual) tween(now);
    state.target = manual ? manual.g : clamp(window.scrollY / window.innerHeight, 0, total);
    state.g = manual ? manual.g : reduced ? state.target : damp(state.g, state.target, 5.2, dt);
    if (Math.abs(state.g - state.target) < 1e-4) state.g = state.target;
    const g = state.g;

    // camera
    camTrack.at(g, c7);
    camera.position.set(c7[0], c7[1], c7[2]);
    look.set(c7[3], c7[4], c7[5]);
    camera.fov = c7[6] * (camera.userData.aspectBoost || 1); camera.updateProjectionMatrix();
    state.mx = damp(state.mx, state.tmx, 3, dt); state.my = damp(state.my, state.tmy, 3, dt);
    const drift = reduced ? 0 : 1;
    camera.lookAt(look);
    camera.updateMatrixWorld();
    right.setFromMatrixColumn(camera.matrixWorld, 0); up.setFromMatrixColumn(camera.matrixWorld, 1);
    camera.position.addScaledVector(right, state.mx * 0.55 * drift + Math.sin(state.time * 0.37) * 0.05 * drift).addScaledVector(up, -state.my * 0.32 * drift + Math.cos(state.time * 0.29) * 0.04 * drift);
    look.addScaledVector(right, state.mx * 0.18 * drift).addScaledVector(up, -state.my * 0.1 * drift);
    camera.lookAt(look);
    world.setFocus(look);

    // orb
    pulseState.scale = 1;
    if (pulseTrack) {
      pulseTrack.at(g, p3); pulseState.pos.set(p3[0], p3[1], p3[2]);
      orb.position.copy(pulseState.pos);
      orbRing.quaternion.copy(camera.quaternion);
      const bob = reduced ? 0 : Math.sin(state.time * 2.2) * 0.02;
      orb.position.y += bob;
    }
    // scene updates
    const cur = nearestScene(g);
    entries.forEach((e) => {
      const show = Math.abs(e.i - cur) <= 1;
      if (show !== e.shown) { e.root.visible = show; e.shown = show; if (!show) ui.hideScene(e.i); }
      if (!show) return;
      const t = clamp((g - e.start) / e.pages);
      if (e.out.update && !e.failed) { try { e.out.update(t, dt, state.time, { g, raw: (g - e.start) / e.pages }); } catch (err) { e.failed = true; console.error(`[scene ${e.mod.id}] update failed`, err); } }
      ui.update(e.i, t, camera, window.innerWidth, window.innerHeight);
    });
    // orb visuals after scenes (they may scale it)
    if (pulseTrack) {
      orb.visible = pulseState.visible;
      orb.scale.setScalar(pulseState.scale);
      for (let k = 0; k < N_TRAIL; k++) {
        const u = k / (N_TRAIL - 1);
        pulseTrack.at(g - k * 0.009 * (0.5 + u), p3);
        const s = (1 - u) * (1 - u) * 0.9 + 0.05;
        _pp.set(p3[0], p3[1], p3[2]); _sc.setScalar(s * pulseState.scale);
        _m4.compose(_pp, _q.identity(), _sc); trail.setMatrixAt(k, _m4);
        _col.copy(cVolt).lerp(cPaper, Math.pow(u, 0.7)); trail.setColorAt(k, _col);
      }
      trail.visible = pulseState.visible; trail.instanceMatrix.needsUpdate = true; if (trail.instanceColor) trail.instanceColor.needsUpdate = true;
    }
    // billboards
    billboards.forEach((m) => { if (m.parent) { m.parent.getWorldQuaternion(qP); qP.invert(); m.quaternion.copy(qP).multiply(camera.quaternion); } });
    updateTips();
    ui.setActiveChapter(cur, entries[cur].mod.chapter);
    ui.setCue(g < 0.35);
    world.render();
    if (hud) hud.textContent = `fps ${fps.toFixed(0)}  g ${g.toFixed(2)} / ${total.toFixed(2)}  scene ${entries[cur].mod.id}`;
  }

  window.__wt = {
    entries, total, state, goTo,
    /** jump instantly to page position g (for testing / screenshots) */
    jump(gv) { window.scrollTo(0, gv * window.innerHeight); state.g = gv; state.target = gv; },
    sceneStart: (i) => entries[i].start,
    /** deterministic offline render of one video frame at page position g, advancing time by dt seconds (tools/record.mjs) */
    renderAt(gv, dtv) { manual = { g: gv, dt: dtv }; frame(performance.now()); },
  };
  if (params.g !== undefined) window.__wt.jump(params.g);
  else if (params.scene !== undefined && entries[params.scene]) window.__wt.jump(entries[params.scene].start + 0.2);
  requestAnimationFrame(frame);
  return { entries, total, goTo };
}
