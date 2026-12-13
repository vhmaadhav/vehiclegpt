// Bundles src/main.js into one classic script (no ES modules, so it runs from file://) and writes
//   dist/vehiclegpt-walkthrough.html   single self-contained file: JS, CSS and fonts inlined. Open by double-click.
//   dist/walkthrough.js                the bare bundle
// `node build.mjs --check` bundles to a temp dir and only reports errors and size (safe to run in parallel).
import { rolldown } from 'rolldown';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const check = process.argv.includes('--check');
const outArg = process.argv.includes('--out') ? process.argv[process.argv.indexOf('--out') + 1] : '';
const outDir = check ? fs.mkdtempSync(path.join(os.tmpdir(), 'wt-check-')) : path.join(here, 'dist', outArg);
fs.mkdirSync(outDir, { recursive: true });
const jsFile = path.join(outDir, 'walkthrough.js');

const bundle = await rolldown({ input: path.join(here, 'src/main.js'), treeshake: true });
await bundle.write({ format: 'iife', file: jsFile, minify: !process.argv.includes('--dev') });
const js = fs.readFileSync(jsFile, 'utf8');
if (check) {
  console.log(`OK bundle ${(js.length / 1024).toFixed(0)} KB`);
  fs.rmSync(outDir, { recursive: true, force: true });
  process.exit(0);
}

// Fonts: the product already ships these (OFL). Embed latin subsets so the page is one file.
const fontDir = path.resolve(here, '../showcase/public/fonts');
const b64 = (f) => fs.readFileSync(path.join(fontDir, f)).toString('base64');
const fontCss = `
@font-face{font-family:'Inter Tight';font-style:normal;font-weight:300 700;font-display:block;src:url(data:font/woff2;base64,${b64('InterTight-latin.woff2')}) format('woff2');}
@font-face{font-family:'JetBrains Mono';font-style:normal;font-weight:400 500;font-display:block;src:url(data:font/woff2;base64,${b64('JetBrainsMono-latin.woff2')}) format('woff2');}
`;
const css = fs.readFileSync(path.join(here, 'src/style.css'), 'utf8');
const tpl = fs.readFileSync(path.join(here, 'index.html'), 'utf8');
const safeJs = js.replace(/<\/script/gi, '<\\/script');
// function replacers: a string replacement would interpret `$'`, `$&` etc. inside the bundle
const html = tpl.replace('<!--STYLE-->', () => `<style>${fontCss}${css}</style>`).replace('<!--SCRIPT-->', () => `<script>${safeJs}</script>`);
fs.writeFileSync(path.join(outDir, 'vehiclegpt-walkthrough.html'), html);
console.log(`built dist/${outArg ? outArg + '/' : ''}vehiclegpt-walkthrough.html  ${(html.length / 1024 / 1024).toFixed(2)} MB  (js ${(js.length / 1024).toFixed(0)} KB)`);
