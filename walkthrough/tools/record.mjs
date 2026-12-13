// Renders the walkthrough to numbered JPEG frames, one deterministic frame at a time (no wall-clock, no scroll).
//   node tools/record.mjs --dir /path/frames [--fps 30 --w 1280 --h 720 --dsf 1.5 --spp 4.6 --fl 2.8]
//        [--from 0 --to 20]   seconds range to render (resume-safe: existing frames are skipped)
//        [--probe]            print the timeline and exit
// Then: ffmpeg -framerate 30 -i frames/f%05d.jpg -c:v libx264 -crf 17 -pix_fmt yuv420p out.mp4
// Prereq: `node build.mjs` and the dist server on :5199 (or pass --base).
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > -1 ? process.argv[i + 1] : d; };
const flag = (k) => process.argv.includes(`--${k}`);
const dirOut = arg('dir', path.join(os.tmpdir(), 'wt-frames'));
const FPS = +arg('fps', 30), W = +arg('w', 1280), H = +arg('h', 720), DSF = +arg('dsf', 1.5);
const SPP = +arg('spp', 4.6);      // seconds per page inside a chapter (reading time)
const FL = +arg('fl', 2.8);        // seconds per flight between chapters
const HOLD0 = +arg('hold0', 2.2), HOLD1 = +arg('hold1', 4.5);
const base = arg('base', 'http://127.0.0.1:5199');
const url = `${base}/${arg('name', '')}${arg('name', '') ? '/' : ''}vehiclegpt-walkthrough.html?shot=1`;
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = 9300 + Math.floor(Math.random() * 600);
const prof = fs.mkdtempSync(path.join(os.tmpdir(), 'wt-chrome-'));
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`, '--no-first-run', '--no-default-browser-check', '--hide-scrollbars', '--use-angle=metal', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', `--window-size=${W},${H + 120}`, 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const done = async (code) => { try { chrome.kill('SIGKILL'); } catch {} await sleep(150); fs.rmSync(prof, { recursive: true, force: true }); process.exit(code); };
const smooth = (u) => u * u * u * (u * (u * 6 - 15) + 10); // smootherstep

try {
  let targets;
  for (let i = 0; i < 80; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (targets.length) break; } catch {} await sleep(150); }
  const page = targets.find((t) => t.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0; const pending = new Map(); const logs = [];
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } else if (d.method === 'Runtime.exceptionThrown') logs.push('EXCEPTION ' + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text)); else if (d.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(d.params.type)) logs.push(`${d.params.type}: ` + d.params.args.map((a) => a.value ?? a.description).join(' ')); };
  const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async (expression, awaitPromise = false) => (await send('Runtime.evaluate', { expression, awaitPromise, returnByValue: true })).result?.result?.value;
  await send('Runtime.enable'); await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: DSF, mobile: false });
  await send('Page.navigate', { url });
  let ready = false;
  for (let i = 0; i < 200 && !ready; i++) { await sleep(250); ready = (await ev('window.__wtReady === true')) === true; }
  if (!ready) { console.error('page never became ready:\n' + logs.join('\n')); await done(2); }

  // timeline: chapter segments move slowly (reading time), flights ease in/out, then a light box smoothing
  const segs = await ev('JSON.stringify({total:__wt.total,e:__wt.entries.map(e=>[e.start,e.end])})').then(JSON.parse);
  const knots = [{ t: 0, g: 0 }, { t: HOLD0, g: 0 }];
  let t = HOLD0;
  segs.e.forEach(([s, e], i) => {
    t += (e - s) * SPP; knots.push({ t, g: e });
    if (i < segs.e.length - 1) { t += FL; knots.push({ t, g: segs.e[i + 1][0], flight: true }); }
  });
  knots.push({ t: t + HOLD1, g: segs.e.at(-1)[1] });
  const dur = knots.at(-1).t;
  const raw = (tt) => {
    for (let k = 1; k < knots.length; k++) if (tt <= knots[k].t) {
      const a = knots[k - 1], b = knots[k], u = (tt - a.t) / Math.max(1e-6, b.t - a.t);
      return a.g + (b.g - a.g) * (b.flight ? smooth(u) : u);
    }
    return knots.at(-1).g;
  };
  const SM = 0.9; // box smoothing window (s) so chapter→flight velocity changes are not abrupt
  const gAt = (tt) => { let acc = 0; const n = 12; for (let i = 0; i < n; i++) acc += raw(Math.min(dur, Math.max(0, tt + (i / (n - 1) - 0.5) * SM))); return acc / n; };
  const nFrames = Math.round(dur * FPS);
  console.log(`timeline: ${dur.toFixed(1)} s, ${nFrames} frames @ ${FPS} fps, ${W}x${H}@${DSF}x, scenes ${segs.e.length}, pages ${segs.total.toFixed(2)}`);
  if (flag('probe')) { await done(0); }

  fs.mkdirSync(dirOut, { recursive: true });
  const from = Math.round(+arg('from', 0) * FPS), to = Math.min(nFrames, Math.round(+arg('to', dur) * FPS));
  const t0 = Date.now(); let n = 0;
  for (let f = from; f < to; f++) {
    const file = path.join(dirOut, `f${String(f).padStart(5, '0')}.jpg`);
    // time must advance even for skipped frames so animations stay deterministic; renderAt is cheap, screenshot is the cost
    const g = gAt(f / FPS);
    const skip = fs.existsSync(file) && fs.statSync(file).size > 1000;
    await ev(`(async()=>{__wt.renderAt(${g},${1 / FPS});${skip ? '' : 'await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));'}})()`, true);
    if (skip) continue;
    const shot = await send('Page.captureScreenshot', { format: 'jpeg', quality: 93 });
    fs.writeFileSync(file, Buffer.from(shot.result.data, 'base64')); n++;
    if (n % 100 === 0) { const el = (Date.now() - t0) / 1000; console.log(`frame ${f + 1}/${to}  ${(n / el).toFixed(1)} f/s  ETA ${(((to - f) / (n / el)) / 60).toFixed(1)} min`); }
  }
  console.log(`done ${n} new frames in ${((Date.now() - t0) / 1000).toFixed(0)} s → ${dirOut}`);
  if (logs.length) console.log('--- console (errors/warnings) ---\n' + [...new Set(logs)].slice(0, 12).join('\n'));
  await done(0);
} catch (e) { console.error('record failed:', e.message); await done(1); }
