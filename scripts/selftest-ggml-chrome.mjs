// SPDX-License-Identifier: Apache-2.0
// Live Chrome WebGPU known-answer test of the GGML kernels (GEMV, prefill GEMM, mixed gate | up, embedding) on the 3 tiers, no model needed.
//   node scripts/selftest-ggml-chrome.mjs [out.json]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
// PLAYWRIGHT_PATH (a playwright package dir or its index.mjs) and CHROME_PATH override the Mac defaults, so the same script runs on Windows.
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const OUT = process.argv[2] ?? null;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ggml-selftest-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/decoder.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); res.end(fs.readFileSync(path.join(tmp, 'decoder.mjs'))); return; }
  res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [];
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => consoleErrors.push(String(e)));
await page.goto(base, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__ready === true);
const TIERS = [
  { name: 'fast-sg32-f16', xf16: true, reduce: 'subgroup', feats: ['shader-f16', 'subgroups'] },
  { name: 'portable-wg-f16', xf16: true, reduce: 'workgroup', feats: ['shader-f16'] },
  { name: 'portable-wg-f32', xf16: false, reduce: 'workgroup', feats: [] },
];
const out = [];
let bad = 0;
for (const tier of TIERS) {
  const r = await page.evaluate(async (tier) => {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const dev = await adapter.requestDevice({ requiredFeatures: tier.feats.filter((f) => adapter.features.has(f)) });
    const valErrors = []; dev.addEventListener('uncapturederror', (e) => valErrors.push(String(e.error?.message ?? e)));
    dev.pushErrorScope('validation');
    const rows = await window.__dec.verifyGgmlKernels(dev, { xf16: tier.xf16, reduce: tier.reduce });
    const scope = await dev.popErrorScope();
    dev.destroy();
    return { rows, valErrors, scope: scope ? scope.message : null };
  }, tier);
  const fails = r.rows.filter((x) => !x.ok);
  bad += fails.length + r.valErrors.length + (r.scope ? 1 : 0);
  console.log(`[${tier.name}] ${r.rows.length - fails.length}/${r.rows.length} ok, validation errors ${r.valErrors.length}${r.scope ? ' + scope ' + r.scope : ''}`);
  for (const f of fails) console.log('   FAIL', JSON.stringify(f));
  const worst = (k) => Math.max(...r.rows.filter((x) => x.kernel === k).map((x) => x.maxRel));
  console.log(`   worst rel err: gemv ${worst('gemv').toExponential(2)}, gemm ${worst('gemm').toExponential(2)}, embed ${worst('embed').toExponential(2)}`);
  out.push({ tier: tier.name, ...r });
}
console.log('console/page errors:', consoleErrors.length, consoleErrors.slice(0, 3));
if (OUT) fs.writeFileSync(OUT, JSON.stringify({ when: new Date().toISOString(), tiers: out, consoleErrors }, null, 2));
await browser.close(); server.close();
process.exit(bad || consoleErrors.length ? 1 : 0);
