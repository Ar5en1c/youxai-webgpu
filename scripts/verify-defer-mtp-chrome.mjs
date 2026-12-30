// SPDX-License-Identifier: Apache-2.0
// Live WebGPU Chrome verification of deferred MTP prompt fill early-stop recovery on Qwen3.5-4B-Q4_K_M:
//   1. Stop at token 0 (break): verifies MTP prefix reuse stays active on turn 2 and matches plain tokens
//   2. maxNewTokens: 1: verifies zero speculative batch overshoot and MTP reuse on next turn
//   3. saveCurrentPrefix() after token-0 stop + reset() + restore: verifies MTP snapshot reuse
//   4. Stop at token 1 (break inside gB > 0): verifies overshoot drain keeps cached/pos aligned
//
// Usage:
//   node scripts/verify-defer-mtp-chrome.mjs \
//     --model /path/to/Qwen3.5-4B-Q4_K_M.gguf \
//     --entry ./dist/pkg/decoder/index.js \
//     --out /path/to/receipt.json
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const MODEL = path.resolve(arg('model', 'Qwen3.5-4B-Q4_K_M.gguf'));
const ENTRY = path.resolve(arg('entry', 'dist/pkg/decoder/index.js'));
const OUT = path.resolve(arg('out', 'defer_mtp_live.json'));
const CHROME = arg('chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
const ENTRY_SHA = crypto.createHash('sha256').update(fs.readFileSync(ENTRY)).digest('hex');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-defer-mtp-'));
const entryFile = path.join(tmp, 'entry.mjs');
fs.writeFileSync(entryFile, `
import * as dec from ${JSON.stringify(ENTRY)};
window.runCheck = async (modelUrl) => {
  const eng = await dec.loadGguf(modelUrl, { maxContext: 1024, prefixCache: { maxTokens: 1024, minPrefixTokens: 4 } });
  const basePrompt = 'Explain how a hash table resolves collisions in two sentences.';
  const extPrompt = basePrompt + ' Mention open addressing and chaining.';
  const baseIds = eng.tok.encodeRawPrompt(basePrompt);
  const extIds = eng.tok.encodeRawPrompt(extPrompt);

  // Reference plain tokens on extPrompt (cold)
  eng.reset(); eng.clearPrefixCache();
  const refExt = [];
  for await (const c of eng.generateIds(extIds, { maxNewTokens: 24 })) refExt.push(c.token);
  const refBase = [];
  eng.reset(); eng.clearPrefixCache();
  for await (const c of eng.generateIds(baseIds, { maxNewTokens: 4 })) refBase.push(c.token);

  // Case 1: Stop at token 0 via break (savePrefix: false so deferMtp = true!)
  eng.reset(); eng.clearPrefixCache();
  const t0Break = [];
  for await (const c of eng.generateIds(baseIds, { drafter: 'mtp', maxNewTokens: 24, savePrefix: false })) {
    t0Break.push(c.token);
    break;
  }
  const snap = eng.saveCurrentPrefix({ tag: 'after-t0-break' });
  // Turn 2 reusing live prefix right after token-0 break: must stay on MTP (fallback === null) and match refExt!
  const turn2AfterBreak = [];
  for await (const c of eng.generateIds(extIds, { drafter: 'mtp', maxNewTokens: 24, savePrefix: false })) {
    turn2AfterBreak.push(c.token);
  }
  const turn2Info = eng.lastMtpInfo;
  const turn2Stats = eng.lastEagleStats;

  // Case 2: Reset live state, restore from saved snapshot made after token-0 break -> must stay on MTP and match refExt!
  eng.reset();
  const fromSnap = [];
  for await (const c of eng.generateIds(extIds, { drafter: 'mtp', maxNewTokens: 24, savePrefix: false })) {
    fromSnap.push(c.token);
  }
  const snapInfo = eng.lastMtpInfo;

  // Case 3: maxNewTokens: 1 (savePrefix: false -> deferMtp = true) -> 0 eagle passes, turn 2 reuses live MTP prefix
  eng.reset(); eng.clearPrefixCache();
  const max1 = [];
  for await (const c of eng.generateIds(baseIds, { drafter: 'mtp', maxNewTokens: 1, savePrefix: false })) {
    max1.push(c.token);
  }
  const max1Stats = eng.lastEagleStats;
  const turn2AfterMax1 = [];
  for await (const c of eng.generateIds(extIds, { drafter: 'mtp', maxNewTokens: 24, savePrefix: false })) {
    turn2AfterMax1.push(c.token);
  }
  const max1Turn2Info = eng.lastMtpInfo;

  // Case 4: Stop at token 1 via break inside gB > 0
  eng.reset(); eng.clearPrefixCache();
  const t1Break = [];
  for await (const c of eng.generateIds(baseIds, { drafter: 'mtp', maxNewTokens: 24, savePrefix: false })) {
    t1Break.push(c.token);
    if (t1Break.length === 2) break;
  }
  const snapAfterT1 = eng.saveCurrentPrefix({ tag: 'after-t1-break' });

  const errs = eng.deviceErrors();
  const adapter = eng.adapterInfo;
  eng.dispose();

  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  return {
    adapter,
    gpuErrors: errs.errors.length,
    lost: errs.lostReason || null,
    checks: {
      t0BreakTokenExact: t0Break.length === 1 && t0Break[0] === refBase[0],
      snapSavedAfterT0Break: !!(snap && snap.saved),
      turn2AfterT0BreakMtpReuse: turn2Info?.fallback === null && turn2Info?.reusedTokens === baseIds.length && turn2Info?.boundaryRow === true,
      turn2AfterT0BreakExact: eq(turn2AfterBreak, refExt),
      turn2AfterT0BreakDrafted: (turn2Stats?.eaglePasses ?? 0) > 0,
      fromSnapMtpReuse: snapInfo?.fallback === null && snapInfo?.reusedTokens === baseIds.length && snapInfo?.boundaryRow === true,
      fromSnapExact: eq(fromSnap, refExt),
      max1ExactAndZeroSpecBatches: max1.length === 1 && max1[0] === refBase[0] && (max1Stats?.batches ?? 0) === 0,
      turn2AfterMax1MtpReuse: max1Turn2Info?.fallback === null && max1Turn2Info?.reusedTokens === baseIds.length && eq(turn2AfterMax1, refExt),
      t1BreakExactAndLiveSnap: eq(t1Break, refBase.slice(0, 2)) && !!(snapAfterT1 && snapAfterT1.saved),
    },
    turn2Info,
    snapInfo,
    max1Turn2Info,
  };
};
window.__ready = true;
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

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/bundle.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); return fs.createReadStream(path.join(tmp, 'bundle.mjs')).pipe(res); }
  if (u === '/model.gguf') {
    const size = fs.statSync(MODEL).size;
    const h = { 'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes' };
    const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
    if (g) {
      const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
      res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
      return fs.createReadStream(MODEL, { start: a, end: b }).pipe(res);
    }
    res.writeHead(200, { ...h, 'Content-Length': size });
    return fs.createReadStream(MODEL).pipe(res);
  }
  res.writeHead(200, { 'Content-Type': 'text/html' });
  res.end('<!doctype html><body><script type="module" src="/bundle.mjs"></script></body>');
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);
const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--no-first-run'] });
const pageErrors = [], consoleErrors = [];
let res;
try {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  page.on('pageerror', (e) => pageErrors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  await page.goto(BASE_URL);
  await page.waitForFunction(() => window.__ready === true);
  res = await page.evaluate((u) => window.runCheck(u), `${BASE_URL}/model.gguf`);
} finally {
  await browser.close();
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
}

const allPass = Object.values(res.checks).every(Boolean) && res.gpuErrors === 0 && !res.lost && pageErrors.length === 0 && consoleErrors.length === 0;
const out = { script: 'scripts/verify-defer-mtp-chrome.mjs', model: path.basename(MODEL), entrySha256: ENTRY_SHA, ...res, pageErrors, consoleErrors, allPass, testedAt: new Date().toISOString() };
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
console.log(JSON.stringify({ checks: res.checks, gpuErrors: res.gpuErrors, allPass }, null, 2));
if (!allPass) process.exit(1);
