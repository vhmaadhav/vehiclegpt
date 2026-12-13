// Headless screenshots of the walkthrough at exact scroll positions, so every author can SEE their scene.
//   node tools/shot.mjs --name mine --only s2 --g 0.2,1.5,3.0 --out /tmp/mine [--w 1440 --h 900] [--q low]
// Prereq: `node build.mjs --out mine` and the dist server on :5199 (or pass --base http://host:port).
//   --only <id>   load just that scene (g is then 0..pages+0, scene starts at g=0)
//   --g a,b,c     page positions to capture (without --only, the whole film's timeline is used)
// Writes <out>-<g>.png per position and prints the files. Needs Google Chrome in /Applications.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > -1 ? process.argv[i + 1] : d; };
const name = arg('name', ''); const only = arg('only', ''); const gs = String(arg('g', '0')).split(',').map(Number);
const W = +arg('w', 1440), H = +arg('h', 900), out = arg('out', path.join(os.tmpdir(), 'wt-shot'));
const base = arg('base', 'http://127.0.0.1:5199');
const url = `${base}/${name ? name + '/' : ''}vehiclegpt-walkthrough.html?shot=1${only ? `&only=${only}` : ''}${arg('q') ? `&q=${arg('q')}` : ''}`;
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = 9300 + Math.floor(Math.random() * 600);
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wt-chrome-'));
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${dir}`, '--no-first-run', '--no-default-browser-check', '--hide-scrollbars', '--use-angle=metal', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', `--window-size=${W},${H + 120}`, 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const done = async (code) => { try { chrome.kill('SIGKILL'); } catch {} await sleep(150); fs.rmSync(dir, { recursive: true, force: true }); process.exit(code); };

try {
  let targets;
  for (let i = 0; i < 80; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (targets.length) break; } catch {} await sleep(150); }
  const page = targets.find((t) => t.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0; const pending = new Map(); const logs = [];
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } else if (d.method === 'Runtime.exceptionThrown') logs.push('EXCEPTION ' + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text)); else if (d.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(d.params.type)) logs.push(`${d.params.type}: ` + d.params.args.map((a) => a.value ?? a.description).join(' ')); };
  const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  await send('Runtime.enable'); await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url });
  let ready = false;
  for (let i = 0; i < 160 && !ready; i++) { await sleep(250); const r = await send('Runtime.evaluate', { expression: 'window.__wtReady === true', returnByValue: true }); ready = r.result?.result?.value === true; }
  if (!ready) { console.error('page never became ready (WebGL or script error). logs:\n' + logs.join('\n')); await done(2); }
  const files = [];
  for (const g of gs) {
    await send('Runtime.evaluate', { expression: `__wt.jump(${g})`, returnByValue: true });
    await send('Runtime.evaluate', { expression: 'new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(()=>setTimeout(r,350)))))', awaitPromise: true });
    const shot = await send('Page.captureScreenshot', { format: 'png' });
    const f = `${out}-g${String(g).replace('.', '_')}.png`;
    fs.writeFileSync(f, Buffer.from(shot.result.data, 'base64')); files.push(f);
  }
  console.log(files.join('\n'));
  if (logs.length) console.log('--- console (errors/warnings) ---\n' + [...new Set(logs)].slice(0, 12).join('\n'));
  await done(0);
} catch (e) { console.error('shot failed:', e.message); await done(1); }
