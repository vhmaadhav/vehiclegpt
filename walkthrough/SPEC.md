# VehicleGPT 3D walkthrough: scene author spec

A scroll-driven film in a light "paper" world. One camera flies through eight chapters; one glowing
**query orb** (the driver's question) travels through every chapter. Each chapter is one file in
`src/scenes/`, owned by exactly one author. Do not edit any other file (core, facts, other scenes).

The goal is awe through craft and truth: Apple-level restraint, real detail, buttery camera, and
**every number traceable**. The project's strength is measured evidence, not adjectives.

## 1. Honesty rules (hard)

- Numbers, names and claims come ONLY from `src/facts.js` (import `FACTS`, or use `ctx.facts`).
  Do not invent a number, a percentage, a latency, a count or a dataset. If you need a number that is not
  in FACTS, do not show it. Format freely (77.76 → `77.76%`), do not round to a different value.
- No superlatives or comparisons to other products: never "best", "fastest", "world-first", "beats", "state of the art",
  "revolutionary", "GPT-class". Short, plain, declarative copy. Let the measured number carry the weight.
- Illustrative geometry is fine (a dot field, a car, a board) but any on-screen COUNT must equal the fact it depicts.
  If positions are illustrative, say so in a small `note` ("Each dot is one of the 616 blind questions. Counts are exact; positions are illustrative.").
- The demo vehicle data is synthetic; where the demo answer is shown, keep "Synthetic data" visible.
- Show limits honestly when relevant (FACTS.limits). No emojis. No stock-photo clichés (no glowing brains, no matrix rain).

## 2. Design language

Light theme, product tokens (`PAL` in `core/kit.js`): paper `#F7F6F3` world, white card surfaces, ink `#17181B`,
muted greys, steel `#7C93AE` for secondary categories, alloy/paint for metal.
- **Volt `#DDF84D`** is the single accent: ONE focus per view (the query, the verified thing, the headline number). Never decorate with it.
- **Ember `#D74840`** only for a wrong, blocked or attacked thing.
- Everything else is white, grey and ink. Generous negative space. Soft real shadows (they come free: `castShadow`).
- Materials: use `kit.mat.*` (matte white, satin ink, brushed alloy, frosted glass). Prefer rounded boxes (`rbox`) with real radii.
  Glass = `mat.glass(opacity)` (cheap, no transmission). Clone a shared material before animating its colour/opacity.
- Type in 3D: `kit.label(text, {size, mono, color, billboard})`. Titles/labels sentence case, data in mono. Min readable size: label `size >= 0.022 * cameraDistance`.
- Motion: everything is scrubbed by `t` (scroll progress 0..1), not by wall-clock. Use `kit.smooth/smoother/easeOutCubic/range`.
  Ambient idle loops (a slow glow pulse, a spinning fan) may use the `time` argument, subtly.
- Detail is the point: add the small real things: ports, screws, silkscreen, hairlines, tiny mono labels, cable routing, rounded corners.
  But keep one clear hero per moment. Beauty = hierarchy.

## 3. Coordinates and flow

- Each scene is authored in LOCAL coordinates around origin `(0,0,0)`, ground at `y = 0`, units ~ metres. Footprint within `x ∈ [-13,13]`, `z ∈ [-9,9]`, height ≤ 12.
- The story flows **left to right (+X)**. The query orb ENTERS at about `(-11, 1.5, 0)` and EXITS at about `(+11, 1.5, 0)`. First pulse key at `t=0` near the entry, last at `t=1` near the exit.
  The director flies the camera and orb between chapters; you only author the inside of yours.
- Camera: first key looks toward the scene's entry, last key looks toward its exit (so the flight to the next chapter feels directional).
  Keep the camera MOVING (a slow dolly/orbit/crane) between keys every ~0.2 to 0.3 of `t`. Never static, never inside geometry.
  Typical: height 3 to 9, distance 8 to 18, fov 30 to 42. Interior keys flow (no stops); first and last keys ease to rest.
- The orb path (`pulse`) should thread through the scene's story: let it touch things, pass through gates, slow near the hero moments.

## 4. Scene module contract

```js
// src/scenes/sN_name.js
import * as THREE from 'three';
import { PAL, mat, rbox, label, tube, glow, dots, setDot, setDotColor, range, smooth, smoother, easeOutCubic, rng, shade, group, at } from '../core/kit.js';
import { FACTS } from '../facts.js';

export default {
  id: 'sN',                 // fixed, given in your brief
  chapter: 'Short name',    // fixed, given in your brief (chapter navigation label)
  pages: 3.4,               // scroll length in viewport heights, given in your brief
  build(ctx) {              // ctx: { facts, quality ('high'|'low'), reduced, pulse, tip(obj,{title,body}), THREE }
    const root = new THREE.Group();   // everything of yours goes in here (never add to the world scene directly)
    // ... build meshes, add to root ...
    return {
      root,
      cam:   [ { t: 0, pos: [x,y,z], look: [x,y,z], fov: 36 }, ... ],   // >= 3 keys, local coords, t ascending, first t=0 last t=1
      pulse: [ { t: 0, pos: [-11,1.5,0] }, ... { t: 1, pos: [11,1.5,0] } ],  // the query orb path, local coords
      beats: [ { from, to, kicker, title, body, stats, note, align, size } ],   // big type overlays (section 5)
      callouts: [ { from, to, at: [x,y,z], dx, dy, title, body, tone } ],     // labels pinned to 3D points (section 5)
      update(t, dt, time) { /* drive all animation from t (0..1) */ },
    };
  },
};
```

`ctx.pulse` (the orb): `ctx.pulse.pos` is its world position this frame (convert with `root.worldToLocal(ctx.pulse.pos.clone())`),
`ctx.pulse.scale = 2` (set in `update`) enlarges it for the frame, `ctx.pulse.visible = false` hides it for the frame. It resets each frame.
Use it to make things react to the query: a gate that opens as the orb nears, a slab that lights up when it passes.

`ctx.tip(mesh, {title, body})` adds a hover tooltip (desktop). Use it on the interesting 3D parts, with one honest sentence of detail each. Aim for 6 to 12 tips per scene.

Performance budget per scene: <= ~120k triangles, <= ~150 draw calls (use `dots()` instancing for many similar things, `mergeGeometries` is available via
`three/examples/jsm/utils/BufferGeometryUtils.js`), textures only via `kit.label`/`kit.glow`. No `MeshPhysicalMaterial.transmission`. No external assets,
no network, no fonts other than the two in the CSS. If `ctx.quality === 'low'`, halve instance counts. Deterministic layouts only (`kit.rng(seed)`).

## 5. Overlays (typography) the engine renders for you

`beats` (scrubbed by scroll; `from`/`to` are `t` values in 0..1):
```js
{ from: 0.06, to: 0.30,
  kicker: '01 · THE VEHICLE SPEAKS',              // small mono line above (optional)
  title: 'Seven sources.\nOne *searchable* history.', // \n = new line; *word* = volt highlighter (use at most one per beat)
  body: 'One or two plain sentences.',            // optional
  stats: [ { value: 582.64, from: 0, decimals: 2, unit: 'MiB', label: 'llama-server cgroup peak', tone: 'volt' } ],  // count-up numbers (optional). value may be a string. tone: 'volt'|'ember'|'dim'|''
  note: 'small mono footnote',                    // optional, e.g. "Illustrative positions, exact counts."
  align: 'left',                                  // 'left'|'right'|'center'|'bottom'|'tl'|'tr'|'bl'|'br'
  size: 'l' }                                     // 'xl' hero, 'l' default, 'm' compact
```
Rules: at most ONE beat visible at a time (leave a 0.02 gap); beats last 0.14 to 0.3 of `t`; alternate `align` left/right so type never covers the hero object;
keep titles <= ~7 words per line, <= 3 lines. Title copy is the story: short, confident, human.

`callouts`: glass cards with a leader line, anchored to a local 3D point `at`. `dx,dy` = pixel offset of the card from the point (negative dx = card on the left).
Show 1 to 3 at a time. Use them for the fine detail (the small real facts), titles <= 4 words, body <= 12 words.

## 6. Your QA loop (you can SEE your work)

```bash
cd <worktree>/walkthrough
node build.mjs --check                         # syntax/bundle check only (fast, parallel-safe)
node build.mjs --out mine-sN                   # builds dist/mine-sN/ (your own folder; never write dist/ root)
node tools/shot.mjs --name mine-sN --only sN --g 0.1,0.8,1.5,2.4,3.2 --out /tmp/wt-shots/sN
```
The dist server runs on http://127.0.0.1:5199 (already started; do not start another). `--only sN` loads just your scene, with the scene starting at `g = 0`
and ending at `g = pages`. `--g` takes page positions. The tool prints PNG paths and any console errors: open the PNGs with your image viewer tool and LOOK at them
(framing, overlap, legibility, empty space, clutter, whether the hero reads). Iterate at least twice. Check beats do not collide with the 3D hero and
that every callout lands on its object. Also test a narrow window once: `--w 420 --h 860`.
A broken scene is isolated by the engine (it will not crash the film), but a blank or cluttered chapter is a failure: fix it.

## 7. Deliverable

Only your own scene file(s) in `src/scenes/` (plus private helper modules named `_something.js` that nobody else imports).
Keep the exports and the fixed `id`, `chapter`, `pages`. Finish with a short report: what you built, the signature "awe moment", every FACTS key you used,
anything you chose not to show because FACTS lacked support, and anything you could not verify visually.
