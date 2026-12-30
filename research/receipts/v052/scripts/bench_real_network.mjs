import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const REPO = process.cwd();
const { build } = await import(pathToFileURL(path.join(REPO, 'node_modules/esbuild/lib/main.js')).href);
const { chromium } = await import(pathToFileURL('<local-path>/index.mjs').href);

const MODEL_FILE = '<local-path>/SmolLM2-360M-Instruct-Q4_0.gguf';
const HF_URL = 'https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f/SmolLM2-360M-Instruct-Q4_0.gguf';
const PROMPTS = JSON.parse(fs.readFileSync('<local-path>/prompts.json', 'utf8')).prompts;
const OUT = '<local-path>/loadfast_m1_real_network.json';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running');
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'real-net-'));
const entry = path.join(tmp, 'entry.mjs');
fs.writeFileSync(entry, `
import * as dec from ${JSON.stringify(path.join(REPO, 'dist/pkg/decoder/index.js'))};
window.runLoad = async ({ url, prompt, opts }) => {
  let fetchCount = 0;
  const statuses = {};
  const wrappedFetch = async (input, init) => {
    fetchCount++;
    const r = await fetch(input, init);
    statuses[r.status] = (statuses[r.status] || 0) + 1;
    return r;
  };
  const t0 = performance.now();
  const eng = await dec.loadGguf(url, { maxContext: 2048, fetch: wrappedFetch, ...opts });
  const loadMs = performance.now() - t0;
  // Immediate cold first token + 32 tokens
  const ids = eng.tok.encodeRawPrompt(prompt);
  const s0 = performance.now();
  let a = 0, b = 0;
  const out = [];
  for await (const ch of eng.generateIds(ids, { maxNewTokens: 32 })) {
    b = performance.now();
    if (!a) a = b;
    out.push(ch.token);
  }
  const coldTtftMs = a - s0;
  const coldTps = out.length > 1 ? (out.length - 1) * 1000 / (b - a) : 0;
  // Warm run
  eng.reset();
  const s1 = performance.now();
  let wa = 0, wb = 0;
  const wout = [];
  for await (const ch of eng.generateIds(ids, { maxNewTokens: 64 })) {
    wb = performance.now();
    if (!wa) wa = wb;
    wout.push(ch.token);
  }
  const warmTtftMs = wa - s1;
  const warmTps = wout.length > 1 ? (wout.length - 1) * 1000 / (wb - wa) : 0;
  const text = eng.tok.decode(wout);
  const errs = eng.deviceErrors();
  eng.dispose();
  return {
    loadMs: +loadMs.toFixed(1),
    coldTtftMs: +coldTtftMs.toFixed(1),
    totalToFirstTokMs: +(loadMs + coldTtftMs).toFixed(1),
    coldTps: +coldTps.toFixed(1),
    warmTtftMs: +warmTtftMs.toFixed(1),
    warmTps: +warmTps.toFixed(1),
    fetchCount,
    statuses,
    ids: wout,
    text,
    gpuErrors: errs.errors.length,
  };
};
window.testNoRange = async (url) => {
  const t0 = performance.now();
  try {
    await dec.loadGguf(url, { maxContext: 2048 });
    return { ok: false, error: 'unexpected success', elapsedMs: +(performance.now() - t0).toFixed(1) };
  } catch (e) {
    return { ok: true, error: String(e?.message ?? e), elapsedMs: +(performance.now() - t0).toFixed(1) };
  }
};
window.__ready = true;
`);
await build({ entryPoints: [entry], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'app.mjs'), logLevel: 'error' });

// Shared bandwidth limiter (token bucket across all concurrent connections so 3x 32 MiB windows share the link fairly!)
let limitBytesPerSec = 0;
let latencyMs = 0;
let noRangeBytesSent = 0;
let tokens = 0;
let lastRefill = performance.now();

async function consumeTokens(n) {
  if (limitBytesPerSec <= 0) return;
  while (true) {
    const now = performance.now();
    const dt = (now - lastRefill) / 1000;
    lastRefill = now;
    tokens = Math.min(16384, tokens + dt * limitBytesPerSec); // 16 KiB burst cap so idle RTT waits cannot bank bandwidth
    if (tokens >= n) { tokens -= n; return; }
    const waitMs = Math.max(1, ((n - tokens) / limitBytesPerSec) * 1000);
    await new Promise((r) => setTimeout(r, waitMs));
  }
}

const modelBuf = fs.readFileSync(MODEL_FILE);
const server = http.createServer(async (req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/page') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end('<!doctype html><body><script type="module" src="/app.mjs"></script></body>');
  }
  if (u === '/app.mjs') {
    res.writeHead(200, { 'Content-Type': 'application/javascript' });
    return fs.createReadStream(path.join(tmp, 'app.mjs')).pipe(res);
  }
  if (u === '/norange.gguf') {
    // Deliberately ignore Range header and stream 200 OK in 64 KiB chunks so we can measure early cancel
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': modelBuf.length });
    let off = 0;
    const step = () => {
      if (res.destroyed || res.writableEnded || off >= modelBuf.length) { try { res.end(); } catch {} return; }
      const end = Math.min(modelBuf.length, off + 65536);
      noRangeBytesSent += (end - off);
      const ok = res.write(modelBuf.subarray(off, end));
      off = end;
      if (ok) setTimeout(step, 5);
      else res.once('drain', () => setTimeout(step, 5));
    };
    step();
    return;
  }
  if (u === '/model.gguf') {
    if (latencyMs > 0) await new Promise((r) => setTimeout(r, latencyMs));
    if (res.destroyed) return;
    const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
    if (!g) { res.writeHead(200, { 'Content-Length': modelBuf.length }); return res.end(modelBuf); }
    const a = +g[1], b = g[2] ? Math.min(+g[2], modelBuf.length - 1) : modelBuf.length - 1;
    res.writeHead(206, {
      'Content-Type': 'application/octet-stream',
      'Accept-Ranges': 'bytes',
      'Content-Range': `bytes ${a}-${b}/${modelBuf.length}`,
      'Content-Length': b - a + 1,
    });
    const chunkSz = 16384;
    let closed = false;
    res.once('close', () => { closed = true; });
    for (let p = a; p <= b; p += chunkSz) {
      if (closed || res.destroyed) return;
      const end = Math.min(b + 1, p + chunkSz);
      await consumeTokens(end - p);
      if (closed || res.destroyed) return;
      if (!res.write(modelBuf.subarray(p, end))) {
        await new Promise((r) => {
          const onDone = () => { res.off('drain', onDone); res.off('close', onDone); r(); };
          res.once('drain', onDone);
          res.once('close', onDone);
        });
      }
    }
    if (!res.destroyed) res.end();
    return;
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({
  executablePath: CHROME,
  headless: false,
  args: ['--enable-unsafe-webgpu', '--no-first-run'],
});

async function inFreshPage(fn, arg) {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  await page.goto(`${BASE_URL}/page`);
  await page.waitForFunction(() => window.__ready === true);
  const r = await page.evaluate(fn, arg);
  await ctx.close();
  return r;
}

const report = { model: 'SmolLM2-360M-Instruct-Q4_0', modelBytes: modelBuf.length, testedAt: new Date().toISOString(), throttled: [], noRange: null, huggingFace: null };

// 1. Throttled tests: 300 Mbit/s + 20 ms RTT, and 50 Mbit/s + 40 ms RTT, coalesce ON vs OFF
const profiles = [
  { name: '300Mbps_20ms', mbps: 300, rttMs: 20 },
  { name: '50Mbps_40ms', mbps: 50, rttMs: 40 },
];
let refIds = null;
for (const prof of profiles) {
  limitBytesPerSec = (prof.mbps * 1_000_000) / 8;
  latencyMs = prof.rttMs;
  tokens = 0; lastRefill = performance.now();
  const on = await inFreshPage((a) => window.runLoad(a), { url: `${BASE_URL}/model.gguf`, prompt: PROMPTS.short, opts: { coalesce: true } });
  tokens = 0; lastRefill = performance.now();
  const off = await inFreshPage((a) => window.runLoad(a), { url: `${BASE_URL}/model.gguf`, prompt: PROMPTS.short, opts: { coalesce: false } });
  if (!refIds) refIds = on.ids;
  const exact = JSON.stringify(on.ids) === JSON.stringify(off.ids) && JSON.stringify(on.ids) === JSON.stringify(refIds);
  const row = {
    profile: prof.name,
    mbps: prof.mbps,
    rttMs: prof.rttMs,
    coalesceOn: { loadMs: on.loadMs, coldTtftMs: on.coldTtftMs, totalToFirstTokMs: on.totalToFirstTokMs, warmTtftMs: on.warmTtftMs, warmTps: on.warmTps, fetchCount: on.fetchCount, gpuErrors: on.gpuErrors },
    coalesceOff: { loadMs: off.loadMs, coldTtftMs: off.coldTtftMs, totalToFirstTokMs: off.totalToFirstTokMs, warmTtftMs: off.warmTtftMs, warmTps: off.warmTps, fetchCount: off.fetchCount, gpuErrors: off.gpuErrors },
    loadSpeedup: +(off.loadMs / on.loadMs).toFixed(2),
    coldTtftDeltaMs: +(on.coldTtftMs - off.coldTtftMs).toFixed(1),
    totalToFirstTokSavedMs: +(off.totalToFirstTokMs - on.totalToFirstTokMs).toFixed(1),
    exact,
  };
  report.throttled.push(row);
  console.log(`${prof.name}: ON load=${on.loadMs}ms coldTTFT=${on.coldTtftMs}ms (fetches=${on.fetchCount}) | OFF load=${off.loadMs}ms coldTTFT=${off.coldTtftMs}ms (fetches=${off.fetchCount}) | speedup=${row.loadSpeedup}x exact=${exact}`);
}

// 2. Non-Range 200 OK server test
limitBytesPerSec = 0; latencyMs = 0; noRangeBytesSent = 0;
const nr = await inFreshPage((u) => window.testNoRange(u), `${BASE_URL}/norange.gguf`);
await new Promise((r) => setTimeout(r, 200)); // let server observe socket close
report.noRange = { ...nr, serverBytesSent: noRangeBytesSent, totalFileBytes: modelBuf.length };
console.log(`noRange 200 OK: ok=${nr.ok} elapsed=${nr.elapsedMs}ms bytesSent=${noRangeBytesSent}/${modelBuf.length} err="${nr.error}"`);

// 3. Real Hugging Face load (default coalesce: true)
const hf = await inFreshPage((a) => window.runLoad(a), { url: HF_URL, prompt: PROMPTS.short, opts: {} });
const hfExact = JSON.stringify(hf.ids) === JSON.stringify(refIds);
report.huggingFace = {
  url: HF_URL,
  loadMs: hf.loadMs,
  coldTtftMs: hf.coldTtftMs,
  totalToFirstTokMs: hf.totalToFirstTokMs,
  warmTtftMs: hf.warmTtftMs,
  warmTps: hf.warmTps,
  effectiveMbps: +((modelBuf.length * 8) / (hf.loadMs * 1000)).toFixed(1),
  fetchCount: hf.fetchCount,
  statuses: hf.statuses,
  exactVsLocal: hfExact,
  gpuErrors: hf.gpuErrors,
};
console.log(`Real HF load: load=${hf.loadMs}ms (${report.huggingFace.effectiveMbps} Mbps) coldTTFT=${hf.coldTtftMs}ms warmTPS=${hf.warmTps} fetches=${hf.fetchCount} exact=${hfExact} err=${hf.gpuErrors}`);

await browser.close();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
fs.writeFileSync(OUT, JSON.stringify(report, null, 2));
console.log('Saved ->', OUT);
