// SPDX-License-Identifier: Apache-2.0
// Real macOS Desktop Safari benchmark for opt-in OPFS GGUF model cache (`cache: 'opfs'`) on Apple M1.
// Tests SmolLM2-360M Q4_0 and Qwen3.5-4B Q4_K_M: first visit (throttled tee) vs second visit from OPFS
// (comparing `getFile` pooled BYOB vs `worker` SyncAccessHandle, 0 network bytes, exact token parity vs Chrome).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execFileSync, execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const ENTRY = path.resolve(arg('entry', 'dist/pkg/decoder/index.js'));
const MODELS_SMALL = path.resolve(arg('models-small', 'models'));
const MODELS_BIG = path.resolve(arg('models-big', 'models_big'));
const CHROME_REF = arg('chrome-ref', '');
const OUT = path.resolve(arg('out', 'opfs_cache_m1_safari.json'));
const ENTRY_SHA = crypto.createHash('sha256').update(fs.readFileSync(ENTRY)).digest('hex');

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running; stop it before benchmarking');
}

const SMOL_FILE = 'SmolLM2-360M-Instruct-Q4_0.gguf';
const Q4B_FILE = 'Qwen3.5-4B-Q4_K_M.gguf';
const PROMPT = 'Implement a TypeScript function mergeIntervals(intervals: [number, number][]) that merges overlapping integer intervals:\n\n```ts\n';

const netStats = { requests: 0, bytes: 0, headRequests: 0 };
const resetNet = () => { netStats.requests = 0; netStats.bytes = 0; netStats.headRequests = 0; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-opfs-safari-'));
const entry = path.join(tmp, 'safari.entry.mjs');
fs.writeFileSync(entry, `
import * as dec from ${JSON.stringify(ENTRY)};
const log = (s) => { const el = document.getElementById('s'); if (el) el.textContent += s + '\\n'; };

async function runCase(url, cache, tokens) {
  await fetch('/reset-net', { method: 'POST' });
  const t0 = performance.now();
  const eng = await dec.loadGguf(url, { maxContext: 2048, cache });
  const loadMs = performance.now() - t0;
  const ids = eng.tok.encodeRawPrompt(${JSON.stringify(PROMPT)});
  const s0 = performance.now();
  let firstMs = 0;
  const out = [];
  for await (const ch of eng.generateIds(ids, { maxNewTokens: tokens })) {
    if (!firstMs) firstMs = performance.now() - s0;
    out.push(ch.token);
  }
  const e = eng.deviceErrors();
  const info = { tier: eng.adapterInfo?.tier, modelCache: eng.adapterInfo?.modelCache, fastLoadProbeMs: eng.adapterInfo?.fastLoadProbeMs };
  const text = eng.tok.decode(out);
  eng.dispose();
  const net = await (await fetch('/net-stats')).json();
  return { loadMs: +loadMs.toFixed(1), coldFirstTokMs: +firstMs.toFixed(1), totalMs: +(loadMs + firstMs).toFixed(1), tokens: out, text, gpuErrors: e.errors.length, info, net };
}

async function clearAll() {
  const list = await dec.listCachedModels();
  for (const item of list) await dec.deleteCachedModel(item.id);
}

async function main() {
  const est = navigator.storage?.estimate ? await navigator.storage.estimate().catch(() => null) : null;
  const out = { ua: navigator.userAgent, storageEstimate: est, smollm2: {}, qwen35_4b: {} };
  try {
    await clearAll();
    log('1) SmolLM2-360M throttled first visit (tee)...');
    out.smollm2.firstVisitTee = await runCase('/slow50/small/${SMOL_FILE}', { mode: 'opfs', revision: 'saf1' }, 32);
    log('   tee load=' + out.smollm2.firstVisitTee.loadMs + 'ms bytes=' + out.smollm2.firstVisitTee.net.bytes);

    for (const readMode of ['getFile', 'worker']) {
      out.smollm2[readMode] = [];
      for (let i = 0; i < 2; i++) {
        const r = await runCase('/slow50/small/${SMOL_FILE}', { mode: 'opfs', revision: 'saf1', readMode }, 32);
        out.smollm2[readMode].push(r);
        log('   smol ' + readMode + ' r' + (i + 1) + ' load=' + r.loadMs + 'ms 1st=' + r.coldFirstTokMs + 'ms net=' + r.net.bytes);
      }
    }

    await clearAll();
    log('2) Qwen3.5-4B throttled 300M first visit (tee)...');
    try {
      out.qwen35_4b.firstVisitTee = await runCase('/slow300/big/${Q4B_FILE}', { mode: 'opfs', revision: 'saf4b' }, 24);
      log('   4B tee load=' + out.qwen35_4b.firstVisitTee.loadMs + 'ms bytes=' + out.qwen35_4b.firstVisitTee.net.bytes);
      for (const readMode of ['getFile', 'worker']) {
        out.qwen35_4b[readMode] = [];
        for (let i = 0; i < 2; i++) {
          const r = await runCase('/slow300/big/${Q4B_FILE}', { mode: 'opfs', revision: 'saf4b', readMode }, 24);
          out.qwen35_4b[readMode].push(r);
          log('   4B ' + readMode + ' r' + (i + 1) + ' load=' + r.loadMs + 'ms 1st=' + r.coldFirstTokMs + 'ms net=' + r.net.bytes);
        }
      }
    } catch (e4b) {
      out.qwen35_4b.error = (e4b?.code ? '[' + e4b.code + '] ' : '') + (e4b?.name ? e4b.name + ': ' : '') + (e4b?.message || String(e4b));
      log('   4B error: ' + out.qwen35_4b.error);
    }

    await clearAll();
    await fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ok: true, out }) });
  } catch (err) {
    await clearAll().catch(() => {});
    const msg = (err?.name ? err.name + ': ' : '') + (err?.message || String(err)) + ' | ' + (err?.stack || '');
    await fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ok: false, error: msg, out }) });
  }
}
main();
`);
await build({ entryPoints: [entry], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'bundle.mjs'), logLevel: 'error' });

async function streamThrottled(req, res, filePath, start, end, mbps, rttMs) {
  if (rttMs > 0) await sleep(rttMs);
  if (req.destroyed || res.destroyed) return;
  const bytesPerMs = (mbps * 1_000_000) / 8 / 1000;
  const chunk = 65536;
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.allocUnsafe(chunk);
  let pos = start;
  const t0 = performance.now();
  let sent = 0;
  try {
    while (pos <= end && !req.destroyed && !res.destroyed) {
      const want = Math.min(chunk, end - pos + 1);
      const n = fs.readSync(fd, buf, 0, want, pos);
      if (n <= 0) break;
      const ok = res.write(n === buf.length ? buf : buf.subarray(0, n));
      pos += n;
      sent += n;
      netStats.bytes += n;
      if (!ok) await new Promise((r) => res.once('drain', r));
      const wantElapsed = sent / bytesPerMs;
      const elapsed = performance.now() - t0;
      if (wantElapsed > elapsed + 1) await sleep(wantElapsed - elapsed);
    }
    if (!res.destroyed) res.end();
  } finally {
    fs.closeSync(fd);
  }
}

let resolver = null;
const server = http.createServer(async (req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (u === '/reset-net' && req.method === 'POST') { resetNet(); res.writeHead(200); return res.end('ok'); }
  if (u === '/net-stats') { res.writeHead(200, { 'Content-Type': 'application/json' }); return res.end(JSON.stringify(netStats)); }
  if (u === '/report' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => { res.writeHead(200); res.end('ok'); if (resolver) { const fn = resolver; resolver = null; fn(JSON.parse(body)); } });
    return;
  }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end('<!doctype html><body><pre id="s"></pre><script type="module" src="/bundle.mjs"></script></body>'); }
  if (u === '/bundle.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); return fs.createReadStream(path.join(tmp, 'bundle.mjs')).pipe(res); }

  const m = /^\/(fast|slow50|slow300)\/(small|big)\/([\w.-]+)$/.exec(u);
  if (!m) { res.writeHead(404); return res.end(); }
  const [, speed, bucket, name] = m;
  const filePath = path.join(bucket === 'small' ? MODELS_SMALL : MODELS_BIG, name);
  if (!fs.existsSync(filePath)) { res.writeHead(404); return res.end(); }
  const stat = fs.statSync(filePath);
  const etag = `"${stat.size}-${Math.floor(stat.mtimeMs)}"`;
  const headers = { 'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes', ETag: etag };
  if (req.method === 'HEAD') { netStats.headRequests++; res.writeHead(200, { ...headers, 'Content-Length': stat.size }); return res.end(); }
  netStats.requests++;
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (!g) { res.writeHead(200, { ...headers, 'Content-Length': stat.size }); return fs.createReadStream(filePath).pipe(res); }
  const start = +g[1], end = g[2] ? Math.min(+g[2], stat.size - 1) : stat.size - 1;
  res.writeHead(206, { ...headers, 'Content-Range': `bytes ${start}-${end}/${stat.size}`, 'Content-Length': end - start + 1 });
  if (speed === 'fast') { netStats.bytes += end - start + 1; fs.createReadStream(filePath, { start, end }).pipe(res); }
  else if (speed === 'slow50') await streamThrottled(req, res, filePath, start, end, 50, 40);
  else await streamThrottled(req, res, filePath, start, end, 300, 20);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const URL_STR = `http://127.0.0.1:${server.address().port}/`;

const resultPromise = new Promise((resolve) => { resolver = resolve; });
execFileSync('osascript', ['-e', `tell application "Safari" to open location "${URL_STR}"`]);
const res = await Promise.race([
  resultPromise,
  new Promise((_, rej) => setTimeout(() => rej(new Error('Safari benchmark timed out after 300s')), 300_000)),
]);
try {
  execFileSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL starts with "${URL_STR}")`]);
} catch {}

// Optional parity check vs Chrome receipt
let parity = {};
if (CHROME_REF && fs.existsSync(CHROME_REF)) {
  const cref = JSON.parse(fs.readFileSync(CHROME_REF, 'utf8'));
  const smolRef = JSON.stringify(cref.smollm2?.firstVisitNone?.tokens || cref.smollm2?.secondVisitGetFile?.runs?.[0]?.tokens || []);
  const q4bRef = JSON.stringify(cref.qwen35_4b?.localCacheNone?.tokens || []);
  if (res.out?.smollm2?.getFile?.[0]?.tokens && smolRef.length > 2) {
    parity.smollm2ExactVsChrome = JSON.stringify(res.out.smollm2.getFile[0].tokens) === smolRef;
  }
  if (res.out?.qwen35_4b?.getFile?.[0]?.tokens && q4bRef.length > 2) {
    parity.qwen35_4bExactVsChrome = JSON.stringify(res.out.qwen35_4b.getFile[0].tokens) === q4bRef;
  }
}

server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
fs.writeFileSync(OUT, JSON.stringify({ script: 'scripts/bench-opfs-cache-safari.mjs', entrySha256: ENTRY_SHA, testedAt: new Date().toISOString(), ...res, parity }, null, 2) + '\n');
console.log('SAFARI DONE ok=' + res.ok, JSON.stringify({
  smolTee: res.out?.smollm2?.firstVisitTee?.loadMs,
  smolGetFile: res.out?.smollm2?.getFile?.map((x) => x.loadMs),
  smolWorker: res.out?.smollm2?.worker?.map((x) => x.loadMs),
  q4bTee: res.out?.qwen35_4b?.firstVisitTee?.loadMs,
  q4bGetFile: res.out?.qwen35_4b?.getFile?.map((x) => x.loadMs),
  q4bWorker: res.out?.qwen35_4b?.worker?.map((x) => x.loadMs),
  q4bErr: res.out?.qwen35_4b?.error || null,
}));
process.exit(res.ok ? 0 : 1);
