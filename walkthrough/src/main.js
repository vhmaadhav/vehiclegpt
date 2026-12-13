import { createWorld } from './core/world.js';
import { createUI } from './core/ui.js';
import { createDirector } from './core/director.js';
import { markFontsReady } from './core/kit.js';
import { FACTS } from './facts.js';
import SCENES from './scenes/index.js';

const q = new URLSearchParams(location.search);
const params = {
  hud: q.has('hud'),
  shot: q.has('shot'),
  g: q.has('g') ? parseFloat(q.get('g')) : undefined,
  scene: q.has('scene') ? parseInt(q.get('scene'), 10) : undefined,
  only: q.get('only') || undefined,
};

function hasWebGL() {
  try { const c = document.createElement('canvas'); return !!(c.getContext('webgl2') || c.getContext('webgl')); } catch { return false; }
}

async function boot() {
  if (params.shot) document.documentElement.classList.add('shot');
  if (!hasWebGL()) { document.getElementById('nogl').hidden = false; document.getElementById('loader').classList.add('done'); return; }
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const quality = q.get('q') === 'low' || (navigator.hardwareConcurrency || 8) <= 2 ? 'low' : 'high';
  const fontLoads = Promise.all([
    document.fonts.load('650 48px "Inter Tight"'), document.fonts.load('400 20px "Inter Tight"'), document.fonts.load('500 14px "JetBrains Mono"'),
  ]).catch(() => {});
  await Promise.race([fontLoads, new Promise((r) => setTimeout(r, 2500))]);
  markFontsReady();

  const world = createWorld(document.getElementById('gl'), { quality });
  const ui = createUI();
  const list = params.only ? SCENES.filter((s) => s.id === params.only) : SCENES;
  createDirector({ world, ui, scenes: list, facts: FACTS, quality, reduced, params });
  requestAnimationFrame(() => requestAnimationFrame(() => { document.getElementById('loader').classList.add('done'); window.__wtReady = true; }));
}
boot().catch((e) => { console.error(e); document.getElementById('loader').classList.add('done'); });
