// Placeholder used until a real scene replaces it. Safe to delete once all scenes exist.
import * as THREE from 'three';
import { rbox, label, mat } from '../core/kit.js';
export function stub(id, chapter, pages = 3) {
  return {
    id, chapter, pages,
    build() {
      const root = new THREE.Group();
      const slab = rbox(8, 0.5, 5, 0.2, mat.card()); slab.position.y = 0.25; root.add(slab);
      const t = label(`${id.toUpperCase()} placeholder`, { size: 0.6, billboard: true }); t.position.set(0, 2.2, 0); root.add(t);
      return {
        root,
        cam: [{ t: 0, pos: [-9, 5, 12], look: [0, 1, 0], fov: 36 }, { t: 1, pos: [9, 5, 12], look: [0, 1, 0], fov: 36 }],
        pulse: [{ t: 0, pos: [-6, 1.5, 0] }, { t: 1, pos: [6, 1.5, 0] }],
        beats: [{ from: 0.12, to: 0.88, kicker: chapter, title: 'Placeholder\n*scene*', body: 'This chapter is being built.', align: 'left', size: 'l' }],
      };
    },
  };
}
