// Renderer, lights, environment and the infinite paper-white stage.
// Background, fog and the ground are all the same paper colour, so the floor has no visible horizon:
// only soft shadows and objects exist. Shadows are cast onto an invisible ShadowMaterial plane.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { PAL, rng } from './kit.js';

export function createWorld(canvas, { quality = 'high' } = {}) {
  const hi = quality === 'high';
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, hi ? 2 : 1.25));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping; // keeps whites white and colours honest
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const scene = new THREE.Scene();
  const bg = new THREE.Color(PAL.paper);
  scene.background = bg;
  scene.fog = new THREE.Fog(bg, 60, 175);

  // image-based light: gives metal, glass and rounded edges their studio reflections
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.95;

  scene.add(new THREE.HemisphereLight('#FFFFFF', '#E8E4DA', 0.55));
  const key = new THREE.DirectionalLight('#FFFFFF', 2.3);
  key.castShadow = true;
  key.shadow.mapSize.set(hi ? 4096 : 2048, hi ? 4096 : 2048);
  const S = 26;
  Object.assign(key.shadow.camera, { left: -S, right: S, top: S, bottom: -S, near: 1, far: 140 });
  key.shadow.bias = -0.0004; key.shadow.normalBias = 0.025; key.shadow.radius = 5;
  scene.add(key, key.target);
  const rim = new THREE.DirectionalLight('#F4F6FF', 0.55); rim.position.set(22, 12, -26); scene.add(rim);

  // invisible ground that only shows shadows
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(700, 700), new THREE.ShadowMaterial({ color: '#3B3328', opacity: 0.2 }));
  ground.rotation.x = -Math.PI / 2; ground.position.y = 0; ground.receiveShadow = true;
  scene.add(ground);


  // world-anchored dot grid: the floor you can feel moving under the camera (product's "paper grid")
  const dotCanvas = document.createElement('canvas'); dotCanvas.width = dotCanvas.height = 64;
  { const g = dotCanvas.getContext('2d'); g.fillStyle = 'rgba(23,24,27,0.34)'; g.beginPath(); g.arc(32, 32, 2.4, 0, Math.PI * 2); g.fill(); }
  const dotTex = new THREE.CanvasTexture(dotCanvas);
  dotTex.wrapS = dotTex.wrapT = THREE.RepeatWrapping; dotTex.colorSpace = THREE.SRGBColorSpace; dotTex.anisotropy = 8;
  const GRID = 3, GSIZE = 360;
  dotTex.repeat.set(GSIZE / GRID, GSIZE / GRID);
  const grid = new THREE.Mesh(new THREE.PlaneGeometry(GSIZE, GSIZE), new THREE.MeshBasicMaterial({ map: dotTex, transparent: true, depthWrite: false, opacity: 0.6 }));
  grid.rotation.x = -Math.PI / 2; grid.position.y = 0.002;
  scene.add(grid);

  /** soft floating specks scattered along the whole route: cheap parallax so camera flights feel fast */
  function addDust(minX, maxX, minZ, maxZ) {
    const N = 1500, r = rng(7), pos = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) { pos[i * 3] = minX + r() * (maxX - minX); pos[i * 3 + 1] = 0.4 + Math.pow(r(), 1.4) * 14; pos[i * 3 + 2] = minZ + r() * (maxZ - minZ); }
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const c = document.createElement('canvas'); c.width = c.height = 32;
    { const g = c.getContext('2d'); const gr = g.createRadialGradient(16, 16, 0, 16, 16, 16); gr.addColorStop(0, 'rgba(23,24,27,0.9)'); gr.addColorStop(1, 'rgba(23,24,27,0)'); g.fillStyle = gr; g.fillRect(0, 0, 32, 32); }
    const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
    const pts = new THREE.Points(geo, new THREE.PointsMaterial({ map: tex, size: 0.16, sizeAttenuation: true, transparent: true, opacity: 0.4, depthWrite: false }));
    scene.add(pts); return pts;
  }

  const camera = new THREE.PerspectiveCamera(36, window.innerWidth / window.innerHeight, 0.1, 500);

  const focus = new THREE.Vector3();
  /** the shadow-casting light follows what the camera is looking at (snapped to avoid shimmer) */
  function setFocus(p) {
    const snap = 0.5;
    focus.set(Math.round(p.x / snap) * snap, 0, Math.round(p.z / snap) * snap);
    key.target.position.copy(focus);
    key.position.set(focus.x - 15, 30, focus.z + 13);
    ground.position.x = focus.x; ground.position.z = focus.z;
    grid.position.x = Math.round(p.x / GRID) * GRID; grid.position.z = Math.round(p.z / GRID) * GRID;
  }
  setFocus(new THREE.Vector3());

  function resize() {
    const w = window.innerWidth, h = window.innerHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, hi ? 2 : 1.25));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // keep the framing comfortable on portrait phones: widen the vertical FOV
    camera.userData.aspectBoost = w / h < 0.9 ? 1 + (0.9 - w / h) * 0.9 : 1;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  return { renderer, scene, camera, key, setFocus, resize, addDust, render: () => renderer.render(scene, camera) };
}
