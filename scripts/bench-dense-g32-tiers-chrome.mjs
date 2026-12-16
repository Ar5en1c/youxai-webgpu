// SPDX-License-Identifier: Apache-2.0
// Live Chrome check of the DENSE purrview-g32 path (Qwen3 / Llama / Phi / SmolLM exports) on all 3 tiers, optionally against a baseline build:
//   node scripts/bench-dense-g32-tiers-chrome.mjs <model-dir> [baselineDecoderIndex.ts] [out.json]
// Runs greedy chat prompts with prefillChunk 512 (GEMM prefill, the per-chunk submit split on portable tiers) on fast-sg32-f16,
// portable-wg-f16 and portable-wg-f32, reports ids, tok/s, errors, cross-tier parity, and (with a baseline) fast-tier id equality with the old build.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { build } from 'esbuild';
import { chromium } from '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';

const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const [MODEL, BASE, OUT = path.join(REPO, 'research/receipts/universal_dense_g32_m1_receipt.json')] = process.argv.slice(2);
if (!MODEL) { console.error('usage: node scripts/bench-dense-g32-tiers-chrome.mjs <model-dir> [baselineIndex.ts] [out.json]'); process.exit(2); }
const PROMPTS = [
  'Explain in two sentences why the sky is blue.',
  'Write a Python function that returns the n-th Fibonacci number, with a one-line docstring.',
  'List three practical differences between TCP and UDP.',
];
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dense-bench-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'new.mjs'), logLevel: 'warning' });
if (BASE) await build({ entryPoints: [BASE], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'base.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as n from '/new.mjs'; window.__new = n; ${BASE ? "import * as b from '/base.mjs'; window.__base = b;" : ''} window.__ready = true;</script></body></html>`;
function serve(req, res, file, ct) {
  const st = fs.statSync(file), range = req.headers.range;
  const h = { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Access-Control-Allow-Origin': '*' };
  if (range) { const m = /^bytes=(\d+)-(\d*)$/.exec(range); const s = Number(m[1]), e = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 }); fs.createReadStream(file, { start: s, end: e }).pipe(res); }
  else { res.writeHead(200, { ...h, 'Content-Length': st.size }); fs.createReadStream(file).pipe(res); }
}
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/new.mjs' || u === '/base.mjs') return serve(req, res, path.join(tmp, u.slice(1)), 'application/javascript');
  if (u === '/model/vocab_keep.json' && !fs.existsSync(path.join(MODEL, 'vocab_keep.json'))) { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end('null'); return; } // optional file: answer 200 null so the console stays clean
  const m = /^\/model\/([\w.\-]+)$/.exec(u);
  if (m && fs.existsSync(path.join(MODEL, m[1]))) return serve(req, res, path.join(MODEL, m[1]), m[1].endsWith('.json') ? 'application/json' : 'application/octet-stream');
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [], pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
await page.goto(base, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__ready === true);
const TIERS = [
  { name: 'fast-sg32-f16', opts: { prefillChunk: 512, maxContext: 2048 } },
  { name: 'portable-wg-f16', opts: { reduce: 'workgroup', prefillChunk: 512, maxContext: 2048 } },
  { name: 'portable-wg-f32', opts: { reduce: 'workgroup', precision: 'f32', prefillChunk: 512, maxContext: 2048 } },
];
const run = (which, tier) => page.evaluate(async ({ url, tier, prompts, which }) => {
  const { Qwen3Engine } = which === 'base' ? window.__base : window.__new;
  const t0 = performance.now();
  const eng = await Qwen3Engine.load(url, tier.opts);
  const loadMs = performance.now() - t0;
  const runs = [];
  const longText = 'The quick brown fox jumps over the lazy dog. '.repeat(30);
  const all = [...prompts, longText + 'Summarize the sentence above in five words.'];
  for (const [i, p] of all.entries()) {
    eng.reset();
    const msgs = [{ role: 'user', content: p }];
    const s0 = performance.now(); let tFirst = 0; const ids = [];
    for await (const ch of eng.generate(msgs, { maxNewTokens: 40 })) { if (!ids.length) tFirst = performance.now(); ids.push(ch.token); }
    const tEnd = performance.now();
    runs.push({ i, promptTokens: eng.tok.encodeChat(msgs).length, tokens: ids.length, ids, text: eng.tok.decode(ids), ttftMs: tFirst - s0, decodeToks: ids.length > 1 ? ((ids.length - 1) * 1000) / (tEnd - tFirst) : 0 });
  }
  const out = { loadMs, info: { ...eng.adapterInfo }, errs: eng.deviceErrors ? eng.deviceErrors() : null, runs };
  eng.dispose();
  return out;
}, { url: `${base}/model`, tier, prompts: PROMPTS, which });
const results = {};
for (const tier of TIERS) {
  const e0 = consoleErrors.length, p0 = pageErrors.length;
  const r = await run('new', tier);
  r.consoleErrors = consoleErrors.slice(e0); r.pageErrors = pageErrors.slice(p0);
  results[tier.name] = r;
  console.log(`[new ${tier.name}] tier=${r.info.tier} load=${r.loadMs.toFixed(0)}ms dawn=${r.errs?.errors.length} console=${r.consoleErrors.length} page=${r.pageErrors.length}`);
  r.runs.forEach((x) => console.log(`   #${x.i} ${x.promptTokens} prompt tok -> ${x.tokens} tok, ttft ${x.ttftMs.toFixed(0)} ms, ${x.decodeToks.toFixed(1)} tok/s :: ${JSON.stringify(x.text.slice(0, 80))}`));
}
let baseline = null;
if (BASE) {
  baseline = await run('base', TIERS[0]);
  console.log(`[baseline fast-sg32-f16] load=${baseline.loadMs.toFixed(0)}ms`);
  baseline.runs.forEach((x) => console.log(`   #${x.i} ${x.tokens} tok, ttft ${x.ttftMs.toFixed(0)} ms, ${x.decodeToks.toFixed(1)} tok/s`));
}
const first = (a, b) => { const n = Math.min(a.length, b.length); for (let k = 0; k < n; k++) if (a[k] !== b[k]) return k; return a.length === b.length ? -1 : n; };
const names = TIERS.map((t) => t.name);
const parity = results[names[0]].runs.map((_, i) => ({ prompt: i,
  fastVsWgF16: first(results[names[0]].runs[i].ids, results[names[1]].runs[i].ids), fastVsWgF32: first(results[names[0]].runs[i].ids, results[names[2]].runs[i].ids),
  newFastVsBaselineFast: baseline ? first(results[names[0]].runs[i].ids, baseline.runs[i].ids) : null }));
console.log('parity (first differing token, -1 identical):', JSON.stringify(parity));
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify({ when: new Date().toISOString(), model: path.basename(MODEL), tiers: results, baseline, parity }, null, 2));
console.log('receipt ->', OUT);
await browser.close(); server.close();
