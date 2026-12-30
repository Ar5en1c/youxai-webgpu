// SPDX-License-Identifier: Apache-2.0
// Full 3-tier WebGPU kernel self-test runner (Chrome on macOS/Windows, or native Desktop Safari on macOS).
// Runs runSubgroupSelfTest (when subgroups available), runTierSelfTest, verifyGgmlKernels (including ggmlBlkWgsl
// and multi-width ggmlKMcWgsl + col0 > 0), verifyLoraKernels, and runFastGgmlSelfTest on every tier the browser supports.
//
// Usage:
//   node scripts/verify-selftest-tiers.mjs \
//     --entry ./dist/pkg/decoder/index.js \
//     --pkg-ver 0.5.1-rc.2 --pkg-sha <sha256> \
//     --browser chrome|safari \
//     --out /path/to/receipt.json
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execFileSync, spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const ENTRY = path.resolve(arg('entry', 'dist/pkg/decoder/index.js'));
const BROWSER = arg('browser', 'chrome');
const PKG_VER = arg('pkg-ver', null);
const PKG_SHA = arg('pkg-sha', null);
const COMMIT = arg('commit', null);
const ENTRY_SHA = crypto.createHash('sha256').update(fs.readFileSync(ENTRY)).digest('hex');
const OUT = path.resolve(arg('out', 'selftest_tiers.json'));
const CHROME = arg('chrome', process.platform === 'win32'
  ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
  : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-selftest-'));
const entryFile = path.join(tmp, 'entry.mjs');
fs.writeFileSync(entryFile, `
import * as dec from ${JSON.stringify(ENTRY)};

async function runAllTiers() {
  const gpu = navigator.gpu;
  if (!gpu) throw new Error('navigator.gpu is unavailable');
  const probe = await gpu.requestAdapter();
  if (!probe) throw new Error('no WebGPU adapter');
  const info = probe.info || {};
  const adapter = {
    vendor: String(info.vendor || ''),
    architecture: String(info.architecture || ''),
    device: String(info.device || ''),
    description: String(info.description || ''),
    subgroupMinSize: info.subgroupMinSize ?? null,
    subgroupMaxSize: info.subgroupMaxSize ?? null,
    features: Array.from(probe.features || []).sort(),
    maxComputeWorkgroupStorageSize: probe.limits?.maxComputeWorkgroupStorageSize ?? null,
  };
  const hasSg = probe.features.has('subgroups');
  const hasF16 = probe.features.has('shader-f16');
  const plan = [];
  if (hasSg && hasF16 && dec.isSubgroupSizeSupported(info.subgroupMinSize, info.subgroupMaxSize)) {
    plan.push({ tier: 'fast-sg32-f16', xf16: true, reduce: 'subgroup', features: ['subgroups', 'shader-f16'] });
  }
  if (hasF16) plan.push({ tier: 'portable-wg-f16', xf16: true, reduce: 'workgroup', features: ['shader-f16'] });
  plan.push({ tier: 'portable-wg-f32', xf16: false, reduce: 'workgroup', features: [] });

  const tiers = [];
  for (const p of plan) {
    const t0 = performance.now();
    const a = await gpu.requestAdapter();
    if (!a) throw new Error('requestAdapter returned null for ' + p.tier);
    const device = await a.requestDevice({ requiredFeatures: p.features });
    const gpuErrors = [];
    device.addEventListener?.('uncapturederror', (e) => gpuErrors.push(String(e?.error?.message ?? e)));
    let lost = null;
    device.lost.then((li) => { lost = li?.message || li?.reason || 'lost'; }).catch(() => {});

    const sgOk = p.reduce === 'subgroup' ? await dec.runSubgroupSelfTest(device) : null;
    const tierOk = await dec.runTierSelfTest(device, { hasF16: p.xf16, reduce: p.reduce });
    const ggmlRows = await dec.verifyGgmlKernels(device, { xf16: p.xf16, reduce: p.reduce });
    const loraRows = await dec.verifyLoraKernels(device, { f16: p.xf16, reduce: p.reduce });

    // Also run the load-time fast-kernel probe directly (Q4_0, K-quants C = 1..6 + grouped col0 > 0, and ggmlBlkWgsl including f32-output swiglu and mixed Q4_K+Q6_K)
    const fastCases = p.reduce === 'subgroup' && p.xf16 ? [
      { type: dec.GGML.Q4_0, mode: 'store', C: 1, K: 512 },
      { type: dec.GGML.Q4_0, mode: 'add', C: 1, K: 512 },
      { type: dec.GGML.Q4_0, mode: 'swiglu', C: 1, K: 512 },
      { type: dec.GGML.Q2_0, mode: 'store', C: 1, K: 1024, q2SplitK: true },
      { type: dec.GGML.Q2_0, mode: 'add', C: 1, K: 1024, q2SplitK: true },
      { type: dec.GGML.Q2_0, mode: 'store', C: 1, K: 512, q2FastC1: true },
      { type: dec.GGML.Q2_0, mode: 'add', C: 1, K: 512, q2FastC1: true },
      { type: dec.GGML.PQ2_0, mode: 'add', C: 1, K: 1024, q2SplitK: true },
      { type: dec.GGML.F32, mode: 'store', C: 1, K: 512, fastF32: true },
      { type: dec.GGML.F32, mode: 'add', C: 1, K: 512, fastF32: true },
      ...([dec.GGML.Q4_K, dec.GGML.Q5_K, dec.GGML.Q6_K].flatMap((type) => [
        ...[1, 2, 3, 4, 5, 6].flatMap((C) => ['store', 'add', 'swiglu'].map((mode) => ({ type, mode, C, K: 512 }))),
        ...['store', 'add', 'swiglu'].map((mode) => ({ type, mode, C: 7, K: 512, grouped: true })),
      ])),
    ] : [];
    const blkCases = p.xf16 ? [
      { type: dec.GGML.Q4_K, mode: 'store', K: 512 },
      { type: dec.GGML.Q6_K, mode: 'add', K: 512 },
      { type: dec.GGML.Q4_K, type2: dec.GGML.Q6_K, mode: 'swiglu', K: 512, out16: true },
      { type: dec.GGML.Q4_K, type2: dec.GGML.Q6_K, mode: 'swiglu', K: 512, out16: false },
      { type: dec.GGML.Q2_0, type2: dec.GGML.PQ2_0, mode: 'swiglu', K: 512, out16: true },
      { type: dec.GGML.Q2_0, type2: dec.GGML.PQ2_0, mode: 'swiglu', K: 512, out16: false },
    ] : [];
    const fastProbe = await dec.runFastGgmlSelfTest(device, fastCases, {
      blkCases,
      checkWhtSg: p.reduce === 'subgroup' && p.xf16,
      checkNormSg: p.reduce === 'subgroup' && p.xf16,
    });

    const ggmlPassed = ggmlRows.filter((r) => r.ok).length;
    const ggmlFailed = ggmlRows.filter((r) => !r.ok);
    const ggmlMaxRel = ggmlRows.reduce((m, r) => (r.bitDiff === undefined && Number.isFinite(r.maxRel) ? Math.max(m, r.maxRel) : m), 0);
    const blkRows = ggmlRows.filter((r) => String(r.kernel || '').startsWith('blk-'));
    const kmcRows = ggmlRows.filter((r) => r.kernel === 'gemv' && ['Q4_K', 'Q5_K', 'Q6_K'].includes(r.type) && r.C >= 2);
    const loraPassed = loraRows.filter((r) => r.ok).length;
    const loraFailed = loraRows.filter((r) => !r.ok);
    const loraMaxRel = loraRows.reduce((m, r) => (Number.isFinite(r.maxRel) ? Math.max(m, r.maxRel) : m), 0);
    device.destroy();

    const ok = (sgOk === null || sgOk === true)
      && tierOk === true
      && ggmlFailed.length === 0
      && loraFailed.length === 0
      && fastProbe.q4Ok && (fastProbe.q2Ok ?? true) && (fastProbe.f32Ok ?? true) && fastProbe.kOk && fastProbe.blkOk && (fastProbe.whtSgOk ?? true) && (fastProbe.normSgOk ?? true)
      && gpuErrors.length === 0 && !lost;
    tiers.push({
      tier: p.tier,
      ok,
      ms: +(performance.now() - t0).toFixed(1),
      subgroupSelfTest: sgOk,
      tierSelfTest: tierOk,
      ggml: { passed: ggmlPassed, total: ggmlRows.length, blkCount: blkRows.length, kmcMultiColCount: kmcRows.length, maxRel: +ggmlMaxRel.toExponential(4), failures: ggmlFailed.slice(0, 10) },
      lora: { passed: loraPassed, total: loraRows.length, maxRel: +loraMaxRel.toExponential(4), failures: loraFailed.slice(0, 10) },
      fastLoadProbe: fastProbe,
      gpuErrors,
      lost,
    });
  }
  return {
    userAgent: navigator.userAgent,
    adapter,
    tiers,
    allPass: tiers.length > 0 && tiers.every((t) => t.ok),
  };
}

window.runAllTiers = runAllTiers;
window.__ready = true;
if (new URLSearchParams(location.search).get('autorun') === '1') {
  runAllTiers()
    .then((res) => fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ok: true, res }) }))
    .catch((err) => fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ok: false, error: String(err && err.stack || err) }) }));
}
`);

await build({
  entryPoints: [entryFile],
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  outfile: path.join(tmp, 'bundle.mjs'),
  logLevel: 'error',
});

let safariResolver = null;
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/report' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"ok":true}');
      if (safariResolver) { const fn = safariResolver; safariResolver = null; fn(JSON.parse(body)); }
    });
    return;
  }
  if (u === '/bundle.mjs') {
    res.writeHead(200, { 'Content-Type': 'application/javascript' });
    return fs.createReadStream(path.join(tmp, 'bundle.mjs')).pipe(res);
  }
  res.writeHead(200, { 'Content-Type': 'text/html' });
  res.end('<!doctype html><body><pre id="s">running...</pre><script type="module" src="/bundle.mjs"></script></body>');
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

let rawRes;
const pageErrors = [], consoleErrors = [];
try {
  if (BROWSER === 'safari') {
    const p = new Promise((resolve, reject) => {
      const timer = setTimeout(() => { safariResolver = null; reject(new Error('Safari self-test timed out after 300s')); }, 300000);
      safariResolver = (data) => { clearTimeout(timer); resolve(data); };
    });
    spawn('open', ['-a', 'Safari', `${BASE_URL}/?autorun=1`], { stdio: 'ignore' });
    const msg = await p;
    try { execFileSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL starts with "${BASE_URL}")`], { stdio: 'ignore' }); } catch {}
    if (!msg.ok) throw new Error(msg.error || 'Safari self-test failed');
    rawRes = msg.res;
  } else {
    const pwEntry = process.env.PLAYWRIGHT_PATH
      ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
      : 'playwright';
    const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);
    const browser = await chromium.launch({
      executablePath: CHROME,
      headless: false,
      args: ['--enable-unsafe-webgpu', '--no-first-run'],
    });
    try {
      const ctx = await browser.newContext();
      const page = await ctx.newPage();
      page.on('pageerror', (e) => pageErrors.push(String(e)));
      page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
      await page.goto(BASE_URL);
      await page.waitForFunction(() => window.__ready === true);
      rawRes = await page.evaluate(() => window.runAllTiers());
    } finally {
      await browser.close();
    }
  }
} finally {
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
}

const out = {
  script: 'scripts/verify-selftest-tiers.mjs',
  browser: BROWSER,
  platform: process.platform,
  packageVersion: PKG_VER,
  packageSha256: PKG_SHA,
  entrySha256: ENTRY_SHA,
  commit: COMMIT,
  pageErrors,
  consoleErrors,
  ...rawRes,
  allPass: rawRes.allPass && pageErrors.length === 0 && consoleErrors.length === 0,
  testedAt: new Date().toISOString(),
};
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
for (const t of out.tiers) {
  console.log(
    `${t.tier.padEnd(16)} ok=${t.ok} | sg=${t.subgroupSelfTest} tier=${t.tierSelfTest} | ` +
    `GGML ${t.ggml.passed}/${t.ggml.total} (blk=${t.ggml.blkCount}, kmcMC=${t.ggml.kmcMultiColCount}, maxRel=${t.ggml.maxRel}) | ` +
    `LoRA ${t.lora.passed}/${t.lora.total} | fastProbe(q4=${t.fastLoadProbe.q4Ok},k=${t.fastLoadProbe.kOk},blk=${t.fastLoadProbe.blkOk},n=${t.fastLoadProbe.checked}) | ${t.ms}ms`
  );
}
console.log(`allPass=${out.allPass} pageErr=${pageErrors.length} consoleErr=${consoleErrors.length}`);
if (!out.allPass) process.exit(1);
