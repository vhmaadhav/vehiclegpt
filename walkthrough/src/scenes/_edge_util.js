// Private helpers for chapter 04 (Raspberry Pi 5). Nobody else imports this file.
import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { label } from '../core/kit.js';

/** Many flat hairlines (PCB traces, silkscreen, ruler ticks) merged into ONE mesh / one draw call. */
export class Strips {
  constructor(thick = 0.004) { this.geos = []; this.thick = thick; }
  /** one straight strip from (x1,z1) to (x2,z2) in the XZ plane, width w */
  seg(x1, z1, x2, z2, w = 0.02) {
    const dx = x2 - x1, dz = z2 - z1, len = Math.hypot(dx, dz) + w; // +w closes the joints
    const g = new THREE.BoxGeometry(len, this.thick, w);
    const m = new THREE.Matrix4().makeRotationY(-Math.atan2(dz, dx));
    m.setPosition((x1 + x2) / 2, 0, (z1 + z2) / 2);
    g.applyMatrix4(m);
    this.geos.push(g);
  }
  poly(pts, w) { for (let i = 0; i < pts.length - 1; i++) this.seg(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], w); }
  /** hollow rectangle outline */
  rect(cx, cz, w, d, lw = 0.014) {
    const x0 = cx - w / 2, x1 = cx + w / 2, z0 = cz - d / 2, z1 = cz + d / 2;
    this.poly([[x0, z0], [x1, z0], [x1, z1], [x0, z1], [x0, z0]], lw);
  }
  /** n parallel copies of a polyline, mitred so corners stay clean */
  bus(pts, n, gap, w) {
    const N = pts.length;
    const nrm = [];
    for (let i = 0; i < N - 1; i++) {
      const dx = pts[i + 1][0] - pts[i][0], dz = pts[i + 1][1] - pts[i][1], L = Math.hypot(dx, dz) || 1;
      nrm.push([-dz / L, dx / L]);
    }
    const off = (i) => {
      if (i === 0) return nrm[0];
      if (i === N - 1) return nrm[N - 2];
      const a = nrm[i - 1], b = nrm[i], k = 1 + a[0] * b[0] + a[1] * b[1];
      return [(a[0] + b[0]) / k, (a[1] + b[1]) / k];
    };
    for (let j = 0; j < n; j++) {
      const d = (j - (n - 1) / 2) * gap;
      this.poly(pts.map((p, i) => { const o = off(i); return [p[0] + o[0] * d, p[1] + o[1] * d]; }), w);
    }
  }
  mesh(material, y = 0) {
    const g = mergeGeometries(this.geos, false);
    g.translate(0, y, 0);
    const m = new THREE.Mesh(g, material);
    m.castShadow = false; m.receiveShadow = false;
    return m;
  }
}

/** list of [w,h,d,x,y,z] boxes merged into one mesh (ports' openings, contacts, ribs...) */
export function boxesMerged(list, material, { cast = false } = {}) {
  const geos = list.map(([w, h, d, x, y, z]) => { const g = new THREE.BoxGeometry(w, h, d); g.translate(x, y, z); return g; });
  const m = new THREE.Mesh(mergeGeometries(geos, false), material);
  m.castShadow = cast; m.receiveShadow = false;
  return m;
}

/** a label laid flat on a surface (silkscreen, etched text). Text reads left to right seen from +z. */
export function flat(text, { size = 0.12, color = '#EDEEE8', mono = true, weight = 600, align = 'center', opacity = 0.9, letterSpacing = 0 } = {}) {
  const m = label(text, { size, color, mono, weight, align, opacity, letterSpacing });
  m.rotation.x = -Math.PI / 2;
  m.renderOrder = 4;
  return m;
}

/** fades every material below the registered objects (only register objects that OWN their materials) */
export class Fader {
  constructor() { this.items = new Map(); }
  reg(obj) {
    obj.traverse((n) => {
      if (!n.material) return;
      (Array.isArray(n.material) ? n.material : [n.material]).forEach((m) => {
        if (!this.items.has(m)) { this.items.set(m, m.opacity); m.transparent = true; }
      });
    });
    return obj;
  }
  set(f) { this.items.forEach((base, m) => { m.opacity = base * f; }); }
}

/** cheap deterministic dashed ring (instanced thin boxes) lying in the XZ plane */
export function dashedRing(radius, count, dash = 0.12, thick = 0.02, material) {
  const geo = new THREE.BoxGeometry(dash, thick, thick);
  const im = new THREE.InstancedMesh(geo, material, count);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3(1, 1, 1);
  for (let i = 0; i < count; i++) {
    const a = (i / count) * Math.PI * 2;
    p.set(Math.cos(a) * radius, 0, Math.sin(a) * radius);
    q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), -a + Math.PI / 2);
    m4.compose(p, q, s);
    im.setMatrixAt(i, m4);
  }
  im.castShadow = false; im.frustumCulled = false;
  return im;
}

export const pad2 = (v) => v.toFixed(2);
