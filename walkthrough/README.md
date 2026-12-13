# VehicleGPT 3D walkthrough

A scroll-driven 3D film of the VehicleGPT system, in a light paper-white world. One camera flies through
eight chapters and one glowing "query orb" (the driver's question) travels through every one of them.
Offline: no network, no CDN. The output is one self-contained HTML file (JS, CSS and fonts inlined).

```bash
cd walkthrough
npm i three@0.187.0 rolldown@1.2.1     # or symlink an existing node_modules
node build.mjs                          # writes dist/vehiclegpt-walkthrough.html (open by double-click)
node build.mjs --check                  # bundle check only
```

Controls: scroll, or arrow keys / Space / PageDown to jump chapters; hover the 3D parts for details;
`?hud=1` shows fps. Debug: `?scene=3`, `?g=12.4` (page position), `?only=s2`, `?q=low`.

## Every number is traceable
All figures come from `src/facts.js`, each tied to a committed result file. Scenes may not show any other number.
No superlatives or comparisons to other products. Limits are shown on purpose (chapter 6).
Illustrative geometry (dot positions, packet streams) is labelled where it appears; counts are exact.

## Layout
- `src/core/` engine: `director.js` (camera spline, query orb, scroll), `world.js` (renderer, light, stage), `kit.js` (design system), `ui.js` (type and callouts)
- `src/scenes/s0..s7` one chapter per file; `SPEC.md` is the authoring contract
- `tools/shot.mjs` headless screenshots at exact scroll positions (needs Google Chrome)
- `tools/record.mjs` renders the film to numbered JPEG frames, one deterministic frame at a time (no wall-clock, no scroll),
  paced for reading (`--spp` seconds per page, `--fl` seconds per flight). Encode with ffmpeg, e.g.
  `ffmpeg -framerate 30 -i frames/f%05d.jpg -c:v libx264 -crf 22 -pix_fmt yuv420p out.mp4`. `--probe` prints the timeline.
  It drives `window.__wt.renderAt(g, dt)` in `director.js`. Needs Google Chrome and ffmpeg; serve `dist/` on :5199 first.
