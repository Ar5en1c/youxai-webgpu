// SPDX-License-Identifier: Apache-2.0
// In-page decode A/B of the fused LoRA epilogue (Apple M1, Chrome, fast-sg32-f16 tier): one engine built from a BEFORE source tree (for example a
// `git archive` of the commit before the change, unpacked) and one from this repo are loaded in ONE page with the same synthetic r8 / r32 adapters. Every round decodes
// NTOK greedy tokens per mode (null, r8, r32) on both engines, the side order flipped each round, so background GPU or CPU load lands on both sides alike.
// It also checks that the two engines give the same 16 greedy tokens per mode.
//   node scripts/bench-lora-fused-ab-chrome.mjs <model.gguf> <before-repo-dir> [out.json]
// Env: ROUNDS (default 4), NTOK (default 128), PLAYWRIGHT_PATH, CHROME_PATH.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const [MODEL, BEFORE, OUT] = process.argv.slice(2);
if (!MODEL || !fs.existsSync(MODEL) || !BEFORE || !fs.existsSync(path.join(BEFORE, 'src/decoder/index.ts'))) { console.error('usage: node scripts/bench-lora-fused-ab-chrome.mjs <model.gguf> <before-repo-dir> [out.json]'); process.exit(2); }
const ROUNDS = Number(process.env.ROUNDS ?? 4), NTOK = Number(process.env.NTOK ?? 128), SIDES = ['before', 'after'];

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lora-ab-'));
for (const s of SIDES) await build({ entryPoints: [path.join(s === 'before' ? BEFORE : REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, s + '.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as before from '/before.mjs'; import * as after from '/after.mjs'; window.__d = { before, after }; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  const f = u === '/model.gguf' ? MODEL : u === '/before.mjs' || u === '/after.mjs' ? path.join(tmp, u.slice(1)) : null;
  if (!f) { res.writeHead(404); res.end(); return; }
  const st = fs.statSync(f), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? ''), ct = f.endsWith('.mjs') ? 'application/javascript' : 'application/octet-stream';
  if (m) {
    const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 });
    fs.createReadStream(f, { start: a, end: b }).pipe(res);
  } else { res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size }); fs.createReadStream(f).pipe(res); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
const errs = [];
page.on('console', (m) => { if (m.type() === 'error' && !/favicon|404 \(Not Found\)/.test(m.text())) errs.push(m.text()); });
page.on('pageerror', (e) => errs.push(String(e)));
await page.goto(`http://127.0.0.1:${server.address().port}/`);
await page.waitForFunction(() => window.__ready === true);
const loadavg0 = os.loadavg();
const r = await page.evaluate(async ({ SIDES, ROUNDS, NTOK }) => {
  const E = {};
  for (const s of SIDES) {
    const dec = window.__d[s], eng = await dec.loadGguf('/model.gguf', { maxContext: 2048 }), cfg = eng.deviceInfo().config;
    await eng.loadLoraAdapter('r8', dec.createSyntheticLoraAdapter(cfg, { r: 8, alpha: 16, seed: 801, bStd: 0.02 }));
    await eng.loadLoraAdapter('r32', dec.createSyntheticLoraAdapter(cfg, { r: 32, alpha: 64, seed: 3201, bStd: 0.02 }));
    E[s] = eng;
  }
  const gen = async (eng, n) => {
    const ids = eng.tok.encodeRawPrompt('Once upon a time, in a small village by the sea,'), out = [];
    let tf = 0;
    for await (const c of eng.generateIds(ids, { maxNewTokens: n })) { if (!out.length) tf = performance.now(); out.push(c.token); }
    return { toks: (out.length - 1) * 1000 / (performance.now() - tf), out };
  };
  const modes = [null, 'r8', 'r32'], raw = {}, ids = {};
  for (const s of SIDES) for (const m of modes) { E[s].setActiveLora(m); E[s].reset(); ids[`${s}.${m}`] = (await gen(E[s], 16)).out.join(','); raw[`${s}.${m}`] = []; }
  for (let i = 0; i < ROUNDS; i++) for (const m of modes) for (const s of (i % 2 ? [...SIDES].reverse() : SIDES)) { E[s].setActiveLora(m); E[s].reset(); raw[`${s}.${m}`].push((await gen(E[s], NTOK)).toks); }
  return { raw, sameIds16: Object.fromEntries(modes.map((m) => [m, ids[`before.${m}`] === ids[`after.${m}`]])), devErr: SIDES.map((s) => E[s].deviceErrors()) };
}, { SIDES, ROUNDS, NTOK });
const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };
const summary = {};
for (const s of SIDES) {
  const n = med(r.raw[`${s}.null`]), a = med(r.raw[`${s}.r8`]), b = med(r.raw[`${s}.r32`]);
  summary[s] = { null: n, r8: a, r32: b, ovR8: (1 - a / n) * 100, ovR32: (1 - b / n) * 100 };
}
const out = { when: new Date().toISOString(), loadavg: loadavg0, loadavgEnd: os.loadavg(), model: path.basename(MODEL), before: path.resolve(BEFORE), rounds: ROUNDS, ntok: NTOK, raw: r.raw, summary, sameIds16: r.sameIds16, devErr: r.devErr, pageErrors: errs };
console.log(JSON.stringify({ summary, sameIds16: r.sameIds16, pageErrors: errs.length, loadavg: loadavg0 }, null, 1));
if (OUT) fs.writeFileSync(OUT, JSON.stringify(out, null, 1) + '\n');
await browser.close();
server.close();
