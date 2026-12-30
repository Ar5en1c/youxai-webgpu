// SPDX-License-Identifier: Apache-2.0
// Runs the exact README.md example against real huggingface.co in real Apple M1 Chrome:
//   1. Unpacks the exact shipped tarball (youxai-webgpu-0.5.3.tgz) and bundles its dist/pkg/index.js.
//   2. Process 1: runs the exact README loadGguf(..., { maxContext: 2048, cache: 'opfs' }) +
//      engine.generate([{ role: 'user', content: 'Say hello.' }], { maxNewTokens: 64 }) against
//      https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf
//      using unmodified global fetch (default cache: 'no-store'), counting real CDN requests and
//      encoded wire bytes via Chrome DevTools Protocol (CDP Network domain).
//   3. Fully closes Chrome Process 1, waits 1.5 s, launches fresh Chrome Process 2 on the same
//      userDataDir, runs the exact README snippet again, and verifies 0 network requests, 0 bytes,
//      cacheStatus === 'hit', and exact token/text parity with Process 1.
//   4. Deletes the saved OPFS copy and removes the temp Chrome profile directory so no model stays on disk.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execFileSync, execSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const require = createRequire(import.meta.url);
const { chromium } = require(arg('playwright', 'playwright'));

const TGZ = path.resolve(arg('tgz', 'youxai-webgpu-0.5.3.tgz'));
const OUT = path.resolve(arg('out', 'v053_m1_hf_readme_example.json'));
const HF_URL = 'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf';

const shaFile = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running; stop it before running M1 GPU checks');
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-hf-readme-'));
const pkgDir = path.join(tmp, 'pkg');
fs.mkdirSync(pkgDir, { recursive: true });
execFileSync('tar', ['-xzf', TGZ, '-C', pkgDir]);

const entryRoot = path.join(pkgDir, 'package/dist/pkg/index.js');
const entryDec = path.join(pkgDir, 'package/dist/pkg/decoder/index.js');

const stub = path.join(tmp, 'entry.stub.mjs');
fs.writeFileSync(stub, `
import { loadGguf, listCachedModels, deleteCachedModel } from ${JSON.stringify(entryRoot)};
window.__runReadmeExample = async () => {
  const t0 = performance.now();
  const engine = await loadGguf(
    ${JSON.stringify(HF_URL)},
    { maxContext: 2048, cache: 'opfs' },
  );
  const loadMs = +(performance.now() - t0).toFixed(1);
  const info = { ...engine.adapterInfo };
  const tGen0 = performance.now();
  let ttftMs = 0;
  const tokens = [];
  let text = '';
  for await (const chunk of engine.generate([{ role: 'user', content: 'Say hello.' }], { maxNewTokens: 64 })) {
    if (tokens.length === 0) ttftMs = +(performance.now() - tGen0).toFixed(1);
    tokens.push(chunk.token);
    text = chunk.text;
  }
  const genMs = +(performance.now() - tGen0).toFixed(1);
  const devErrs = engine.deviceErrors();
  engine.dispose();
  const cached = await listCachedModels();
  return { loadMs, ttftMs, genMs, adapterInfo: info, tokens, text, lostReason: devErrs.lostReason, gpuErrors: devErrs.errors, cached };
};
window.__cleanupOpfs = async () => {
  const list = await listCachedModels();
  let deleted = 0;
  for (const m of list) {
    if (await deleteCachedModel(m.id)) deleted++;
  }
  return { deleted, remaining: (await listCachedModels()).length };
};
`);

await build({
  entryPoints: [stub],
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  outfile: path.join(tmp, 'bundle.mjs'),
  logLevel: 'error',
});

const server = http.createServer((req, res) => {
  const u = new URL(req.url, 'http://127.0.0.1').pathname;
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (u === '/page') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end('<!doctype html><body><script type="module" src="/bundle.mjs"></script></body>');
  }
  if (u === '/bundle.mjs') {
    res.writeHead(200, { 'Content-Type': 'application/javascript' });
    return fs.createReadStream(path.join(tmp, 'bundle.mjs')).pipe(res);
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-hf-chrome-'));
const consoleErrors = [];
const pageErrors = [];

async function runVisit(label, cleanupAfter = false) {
  const ctx = await chromium.launchPersistentContext(userData, {
    headless: true,
    channel: 'chrome',
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--disable-gpu-sandbox'],
  });
  try {
    const page = await ctx.newPage();
    page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(`${label}: ${m.text()}`); });
    page.on('pageerror', (e) => { pageErrors.push(`${label}: ${e.message}`); });

    const cdp = await ctx.newCDPSession(page);
    await cdp.send('Network.enable');
    const reqs = new Map();
    cdp.on('Network.requestWillBeSent', (ev) => {
      if (!/^https?:\/\//.test(ev.request.url) || ev.request.url.startsWith(BASE)) return;
      const cur = reqs.get(ev.requestId) || {
        method: ev.request.method,
        url: ev.request.url,
        range: ev.request.headers?.Range || ev.request.headers?.range || null,
        statuses: [],
        fromDiskCache: false,
        dataBytes: 0,
        encodedDataLength: 0,
        finished: false,
        abortedAfterBody: false,
        failed: false,
      };
      if (ev.redirectResponse) cur.statuses.push(ev.redirectResponse.status);
      reqs.set(ev.requestId, cur);
    });
    cdp.on('Network.responseReceived', (ev) => {
      const cur = reqs.get(ev.requestId);
      if (!cur) return;
      cur.statuses.push(ev.response.status);
      cur.fromDiskCache = Boolean(ev.response.fromDiskCache);
      cur.etag = ev.response.headers?.etag || ev.response.headers?.ETag || null;
      cur.contentRange = ev.response.headers?.['content-range'] || ev.response.headers?.['Content-Range'] || null;
      cur.contentLength = ev.response.headers?.['content-length'] || ev.response.headers?.['Content-Length'] || null;
    });
    cdp.on('Network.dataReceived', (ev) => {
      const cur = reqs.get(ev.requestId);
      if (!cur) return;
      cur.dataBytes += ev.dataLength || 0;
      cur.encodedDataLength += ev.encodedDataLength || 0;
    });
    cdp.on('Network.loadingFinished', (ev) => {
      const cur = reqs.get(ev.requestId);
      if (!cur) return;
      cur.finished = true;
      if ((ev.encodedDataLength || 0) > cur.encodedDataLength) cur.encodedDataLength = ev.encodedDataLength;
    });
    cdp.on('Network.loadingFailed', (ev) => {
      const cur = reqs.get(ev.requestId);
      if (!cur) return;
      // BYOB reader.cancel() after reading the exact requested byte range reports ERR_ABORTED in CDP.
      if (ev.errorText === 'net::ERR_ABORTED' && cur.contentLength && cur.dataBytes >= Number(cur.contentLength)) {
        cur.abortedAfterBody = true;
      } else {
        cur.failed = true;
        cur.errorText = ev.errorText;
      }
    });

    await page.goto(`${BASE}/page`, { waitUntil: 'load' });
    await page.waitForFunction(() => typeof window.__runReadmeExample === 'function');
    const run = await page.evaluate(() => window.__runReadmeExample());
    const cleanup = cleanupAfter ? await page.evaluate(() => window.__cleanupOpfs()) : null;
    await page.close();

    const list = [...reqs.values()];
    const headCount = list.filter((r) => r.method === 'HEAD').length;
    const getCount = list.filter((r) => r.method === 'GET').length;
    const diskCacheHits = list.filter((r) => r.fromDiskCache).length;
    const failedReqs = list.filter((r) => r.failed).length;
    const totalWireBytes = list.reduce((s, r) => s + Math.max(r.dataBytes, r.encodedDataLength), 0);
    const ranges = list.filter((r) => r.range).map((r) => r.range);
    const duplicateRanges = ranges.length - new Set(ranges).size;
    return {
      ...run,
      cleanup,
      network: {
        totalRequests: list.length,
        headRequests: headCount,
        getRequests: getCount,
        diskCacheHits,
        failedRequests: failedReqs,
        duplicateRanges,
        totalWireBytes,
        sampleEtag: list.find((r) => r.etag)?.etag ?? null,
      },
    };
  } finally {
    await ctx.close();
  }
}

try {
  console.log('Visit 1: live download from huggingface.co + OPFS save...');
  const visit1 = await runVisit('visit1', false);
  console.log(`  Visit 1: loadMs=${visit1.loadMs} ttftMs=${visit1.ttftMs} status=${visit1.adapterInfo.modelCache} reqs=${visit1.network.totalRequests} (HEAD=${visit1.network.headRequests} GET=${visit1.network.getRequests} dup=${visit1.network.duplicateRanges} diskCache=${visit1.network.diskCacheHits}) wireBytes=${visit1.network.totalWireBytes} tokens=${visit1.tokens.length}`);

  await sleep(1500);
  console.log('Visit 2: fresh Chrome process after full restart (OPFS hit)...');
  const visit2 = await runVisit('visit2', true);
  console.log(`  Visit 2: loadMs=${visit2.loadMs} ttftMs=${visit2.ttftMs} status=${visit2.adapterInfo.modelCache} reqs=${visit2.network.totalRequests} wireBytes=${visit2.network.totalWireBytes} tokens=${visit2.tokens.length} cleanup=${JSON.stringify(visit2.cleanup)}`);

  const parity = JSON.stringify(visit1.tokens) === JSON.stringify(visit2.tokens) && visit1.text === visit2.text;
  const pass = parity
    && visit1.tokens.length > 0
    && visit1.adapterInfo.modelCache === 'miss-cached'
    && visit1.network.failedRequests === 0
    && visit1.network.duplicateRanges === 0
    && visit1.network.diskCacheHits === 0
    && visit2.adapterInfo.modelCache === 'hit'
    && visit2.network.totalRequests === 0
    && visit2.network.totalWireBytes === 0
    && !visit1.lostReason && visit1.gpuErrors.length === 0
    && !visit2.lostReason && visit2.gpuErrors.length === 0
    && visit2.cleanup?.remaining === 0
    && pageErrors.length === 0;

  const receipt = {
    testedAt: new Date().toISOString(),
    machine: 'Apple M1 (macOS)',
    sourceUrl: HF_URL,
    tgzSha256: shaFile(TGZ),
    rootIndexSha256: shaFile(entryRoot),
    decoderIndexSha256: shaFile(entryDec),
    visit1,
    visit2,
    parity,
    consoleErrors,
    pageErrors,
    allPass: pass,
  };
  fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');
  console.log(`HF_README_EXAMPLE_PASS=${pass} parity=${parity} -> ${OUT}`);
  console.log(`TEXT:\n${visit1.text}`);
  process.exitCode = pass ? 0 : 1;
} finally {
  server.closeAllConnections?.();
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
  fs.rmSync(userData, { recursive: true, force: true });
}
