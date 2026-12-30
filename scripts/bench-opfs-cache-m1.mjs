// SPDX-License-Identifier: Apache-2.0
// Real Apple M1 Chrome benchmark for opt-in OPFS GGUF model cache (`cache: 'opfs'`) and pooled Blob/File reads.
// Measures:
//   1. OPFS readMode head-to-head: `getFile` (pooled BYOB blobSource.readInto) vs `worker` (SyncAccessHandle.readInto)
//      on SmolLM2-360M Q4_0 and Qwen3.5-4B Q4_K_M (3 warm rounds each, plus peak renderer RSS on Qwen3.5-4B).
//   2. First visit over a throttled HTTP line (`cache: 'none'` vs `cache: 'opfs'` tee) vs second visit from OPFS (0 network bytes).
//   3. Interrupted download + resume (aborts mid-download, verifies only missing bytes fetched on resume).
//   4. Two concurrent tabs loading the same uncached URL (`Tab 1` miss-cached, `Tab 2` hit with 0 duplicate network bytes).
//   5. Same-session comparison against WebLLM's saved browser copy (SmolLM2-360M and Qwen3-4B if available).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const ENTRY = path.resolve(arg('entry', 'dist/pkg/decoder/index.js'));
const MODELS_SMALL = path.resolve(arg('models-small', 'models'));
const MODELS_BIG = path.resolve(arg('models-big', 'models_big'));
const OUT = path.resolve(arg('out', 'opfs_cache_m1_chrome.json'));
const WEBLLM_PKG = arg('webllm-pkg', '');
const WEBLLM_PROFILE = arg('webllm-profile', '');
const CHROME = arg('chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
const ENTRY_SHA = crypto.createHash('sha256').update(fs.readFileSync(ENTRY)).digest('hex');

const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running; stop it before benchmarking');
}

const SMOL_FILE = 'SmolLM2-360M-Instruct-Q4_0.gguf';
const Q4B_FILE = 'Qwen3.5-4B-Q4_K_M.gguf';
const PROMPT = 'Implement a TypeScript function mergeIntervals(intervals: [number, number][]) that merges overlapping integer intervals:\n\n```ts\n';

// Throttled + unthrottled HTTP Range server with per-request byte accounting.
const netStats = { requests: 0, bytes: 0, headRequests: 0 };
const resetNet = () => { netStats.requests = 0; netStats.bytes = 0; netStats.headRequests = 0; };

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-opfs-m1-'));
const appEntry = path.join(tmp, 'app.entry.mjs');
fs.writeFileSync(appEntry, `
import * as dec from ${JSON.stringify(ENTRY)};

window.clearCache = async () => {
  const list = await dec.listCachedModels();
  for (const item of list) await dec.deleteCachedModel(item.id);
  return list.length;
};

window.listCache = async () => await dec.listCachedModels();
window.requestPersist = async () => await dec.requestPersistentStorage();

window.loadAndGen = async ({ url, cache, tokens = 32, prompt = ${JSON.stringify(PROMPT)} }) => {
  const t0 = performance.now();
  const eng = await dec.loadGguf(url, { maxContext: 2048, cache });
  const loadMs = performance.now() - t0;
  const ids = eng.tok.encodeRawPrompt(prompt);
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
  return { loadMs: +loadMs.toFixed(1), coldFirstTokMs: +firstMs.toFixed(1), tokens: out, text, gpuErrors: e.errors.length, info };
};

window.abortHalfway = async ({ url, revision, abortAfterBytes }) => {
  const ac = new AbortController();
  let aborted = false;
  let lastLoaded = 0;
  try {
    const eng = await dec.loadGguf(url, {
      maxContext: 2048,
      cache: { mode: 'opfs', revision },
      signal: ac.signal,
      onProgress: (p) => {
        if (typeof p.loaded === 'number') {
          lastLoaded = p.loaded;
          if (!aborted && p.loaded >= abortAfterBytes) {
            aborted = true;
            ac.abort(new Error('intentional-mid-abort'));
          }
        }
      },
    });
    eng.dispose();
    return { aborted: false, lastLoaded };
  } catch (err) {
    return { aborted: true, lastLoaded, err: String(err?.message || err) };
  }
};

window.__ready = true;
`);
await build({ entryPoints: [appEntry], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'app.mjs'), logLevel: 'error' });

let hasWebllm = false;
if (WEBLLM_PKG && fs.existsSync(WEBLLM_PKG)) {
  const wEntry = path.join(tmp, 'webllm.entry.mjs');
  fs.writeFileSync(wEntry, `
import * as webllm from ${JSON.stringify(WEBLLM_PKG)};
window.loadWebllm = async (modelId) => {
  const t0 = performance.now();
  const eng = await webllm.CreateMLCEngine(modelId, {}, { context_window_size: 2048 });
  const loadMs = performance.now() - t0;
  const s0 = performance.now();
  const chunks = await eng.chat.completions.create({
    messages: [{ role: 'user', content: ${JSON.stringify(PROMPT)} }],
    max_tokens: 8,
    temperature: 0,
    stream: true,
  });
  let firstMs = 0;
  for await (const c of chunks) {
    if (!firstMs && c.choices?.[0]?.delta?.content) firstMs = performance.now() - s0;
  }
  await eng.unload();
  return { loadMs: +loadMs.toFixed(1), coldFirstTokMs: +firstMs.toFixed(1) };
};
window.__webllmReady = true;
`);
  await build({ entryPoints: [wEntry], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'webllm.mjs'), logLevel: 'error' });
  hasWebllm = true;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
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

const server = http.createServer(async (req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (u === '/app') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end('<!doctype html><body><script type="module" src="/app.mjs"></script></body>'); }
  if (u === '/webllm') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end('<!doctype html><body><script type="module" src="/webllm.mjs"></script></body>'); }
  if (u === '/app.mjs' || u === '/webllm.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); return fs.createReadStream(path.join(tmp, u.slice(1))).pipe(res); }

  const m = /^\/(fast|slow50|slow300)\/(small|big)\/([\w.-]+)$/.exec(u);
  if (!m) { res.writeHead(404); return res.end(); }
  const [, speed, bucket, name] = m;
  const filePath = path.join(bucket === 'small' ? MODELS_SMALL : MODELS_BIG, name);
  if (!fs.existsSync(filePath)) { res.writeHead(404); return res.end(); }
  const stat = fs.statSync(filePath);
  const etag = `"${stat.size}-${Math.floor(stat.mtimeMs)}"`;
  const headers = { 'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes', ETag: etag };

  if (req.method === 'HEAD') {
    netStats.headRequests++;
    res.writeHead(200, { ...headers, 'Content-Length': stat.size });
    return res.end();
  }

  netStats.requests++;
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (!g) {
    res.writeHead(200, { ...headers, 'Content-Length': stat.size });
    return fs.createReadStream(filePath).pipe(res);
  }
  const start = +g[1];
  const end = g[2] ? Math.min(+g[2], stat.size - 1) : stat.size - 1;
  if (start >= stat.size) { res.writeHead(416); return res.end(); }
  res.writeHead(206, { ...headers, 'Content-Range': `bytes ${start}-${end}/${stat.size}`, 'Content-Length': end - start + 1 });
  if (speed === 'fast') {
    netStats.bytes += end - start + 1;
    fs.createReadStream(filePath, { start, end }).pipe(res);
  } else if (speed === 'slow50') {
    await streamThrottled(req, res, filePath, start, end, 50, 40);
  } else {
    await streamThrottled(req, res, filePath, start, end, 300, 20);
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

function sampleRendererRssMiB(profileTag) {
  const out = execSync('ps -axo pid=,ppid=,rss=,command=', { encoding: 'utf8' });
  let rootPid = 0;
  const children = new Map();
  const rows = [];
  for (const line of out.split('\n')) {
    const m = /^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/.exec(line);
    if (!m) continue;
    const pid = +m[1], ppid = +m[2], rss = +m[3], cmd = m[4];
    rows.push({ pid, ppid, rss, cmd });
    if (!children.has(ppid)) children.set(ppid, []);
    children.get(ppid).push(pid);
    if (!rootPid && cmd.includes(profileTag) && !cmd.includes('--type=')) rootPid = pid;
  }
  if (!rootPid) return 0;
  const tree = new Set([rootPid]);
  const q = [rootPid];
  while (q.length) {
    const p = q.shift();
    for (const c of children.get(p) || []) if (!tree.has(c)) { tree.add(c); q.push(c); }
  }
  let maxRenderer = 0;
  for (const r of rows) {
    if (!tree.has(r.pid)) continue;
    if (r.cmd.includes('--type=renderer')) maxRenderer = Math.max(maxRenderer, r.rss / 1024);
  }
  return +maxRenderer.toFixed(1);
}

const profileDir = path.join(tmp, 'chrome-profile');
const ctx = await chromium.launchPersistentContext(profileDir, {
  executablePath: CHROME,
  headless: false,
  args: ['--enable-unsafe-webgpu', '--no-first-run'],
});

const profileTag = path.basename(tmp);
let pageErrors = 0;
async function newAppPage() {
  const page = await ctx.newPage();
  page.on('pageerror', () => pageErrors++);
  await page.goto(`${BASE}/app`);
  await page.waitForFunction(() => window.__ready === true);
  return page;
}

const med = (a) => { const s = [...a].sort((x, y) => x - y), k = s.length >> 1; return +(s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2).toFixed(1); };
const report = {
  script: 'scripts/bench-opfs-cache-m1.mjs',
  entrySha256: ENTRY_SHA,
  testedAt: new Date().toISOString(),
  smollm2: {},
  qwen35_4b: {},
  resume: {},
  twoTabs: {},
  webllm: {},
};

// Clear any leftover OPFS
{
  const p = await newAppPage();
  await p.evaluate(() => window.clearCache());
  await p.close();
}

// 1. SmolLM2-360M: throttled 50 Mbit/s + 40 ms first visit (cache: 'none' vs cache: 'opfs' tee) + 3 warm OPFS hits (getFile vs worker)
console.log('=== 1. SmolLM2-360M throttled first visit + OPFS second visit (getFile vs worker) ===');
{
  const pNone = await newAppPage();
  resetNet();
  const rNone = await pNone.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/slow50/small/${SMOL_FILE}`, cache: 'none' });
  const netNone = { ...netStats };
  await pNone.close();
  console.log(`smol throttled cache=none: load=${rNone.loadMs}ms 1st=${rNone.coldFirstTokMs}ms bytes=${netNone.bytes}`);

  const pTee = await newAppPage();
  resetNet();
  const rTee = await pTee.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/slow50/small/${SMOL_FILE}`, cache: { mode: 'opfs', revision: 'bench1' } });
  const netTee = { ...netStats };
  await pTee.close();
  console.log(`smol throttled cache=opfs(tee): load=${rTee.loadMs}ms 1st=${rTee.coldFirstTokMs}ms status=${rTee.info.modelCache} bytes=${netTee.bytes}`);

  const refStr = JSON.stringify(rNone.tokens);
  const hits = { getFile: [], worker: [] };
  for (const readMode of ['getFile', 'worker']) {
    for (let i = 0; i < 3; i++) {
      const p = await newAppPage();
      resetNet();
      const r = await p.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/slow50/small/${SMOL_FILE}`, cache: { mode: 'opfs', revision: 'bench1', readMode } });
      const n = { ...netStats };
      await p.close();
      hits[readMode].push({ loadMs: r.loadMs, coldFirstTokMs: r.coldFirstTokMs, totalMs: +(r.loadMs + r.coldFirstTokMs).toFixed(1), netBytes: n.bytes, netReqs: n.requests + n.headRequests, modelCache: r.info.modelCache, exact: JSON.stringify(r.tokens) === refStr, gpuErrors: r.gpuErrors });
      console.log(`smol OPFS(${readMode}) r${i + 1}: load=${r.loadMs}ms 1st=${r.coldFirstTokMs}ms netBytes=${n.bytes} exact=${JSON.stringify(r.tokens) === refStr}`);
    }
  }
  report.smollm2 = {
    firstVisitNone: { loadMs: rNone.loadMs, coldFirstTokMs: rNone.coldFirstTokMs, netBytes: netNone.bytes, gpuErrors: rNone.gpuErrors },
    firstVisitOpfsTee: { loadMs: rTee.loadMs, coldFirstTokMs: rTee.coldFirstTokMs, netBytes: netTee.bytes, modelCache: rTee.info.modelCache, exact: JSON.stringify(rTee.tokens) === refStr, gpuErrors: rTee.gpuErrors },
    secondVisitGetFile: { medLoadMs: med(hits.getFile.map((x) => x.loadMs)), medTotalMs: med(hits.getFile.map((x) => x.totalMs)), runs: hits.getFile },
    secondVisitWorker: { medLoadMs: med(hits.worker.map((x) => x.loadMs)), medTotalMs: med(hits.worker.map((x) => x.totalMs)), runs: hits.worker },
  };
}

// 2. Live Resume after broken download + Live Two-Tab concurrency on SmolLM2-360M
console.log('=== 2. SmolLM2-360M live abort+resume and two-tab concurrency ===');
{
  const pAbort = await newAppPage();
  resetNet();
  const ab = await pAbort.evaluate((a) => window.abortHalfway(a), { url: `${BASE}/fast/small/${SMOL_FILE}`, revision: 'resume-test', abortAfterBytes: 100 << 20 });
  const abNet = { ...netStats };
  const listMid = await pAbort.evaluate(() => window.listCache());
  await pAbort.close();
  const midEntry = listMid.find((x) => x.revision === 'resume-test') || null;
  console.log(`resume abort: aborted=${ab.aborted} midBytesStored=${midEntry?.bytesStored} complete=${midEntry?.complete} abNetBytes=${abNet.bytes}`);

  const pRes = await newAppPage();
  resetNet();
  const rRes = await pRes.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/fast/small/${SMOL_FILE}`, cache: { mode: 'opfs', revision: 'resume-test' } });
  const resNet = { ...netStats };
  await pRes.close();
  console.log(`resume finish: status=${rRes.info.modelCache} load=${rRes.loadMs}ms fetchedBytes=${resNet.bytes} (file=${fs.statSync(path.join(MODELS_SMALL, SMOL_FILE)).size})`);
  report.resume = { abort: ab, midEntry, resumed: { loadMs: rRes.loadMs, modelCache: rRes.info.modelCache, fetchedBytes: resNet.bytes, fileBytes: fs.statSync(path.join(MODELS_SMALL, SMOL_FILE)).size, gpuErrors: rRes.gpuErrors } };

  // Two tabs loading the same uncached URL simultaneously
  const p1 = await newAppPage();
  const p2 = await newAppPage();
  resetNet();
  const t1p = p1.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/slow300/small/${SMOL_FILE}`, cache: { mode: 'opfs', revision: 'twotabs' } });
  await sleep(150);
  const t2p = p2.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/slow300/small/${SMOL_FILE}`, cache: { mode: 'opfs', revision: 'twotabs' } });
  const [r1, r2] = await Promise.all([t1p, t2p]);
  const twoNet = { ...netStats };
  await p1.close();
  await p2.close();
  console.log(`twoTabs: tab1=${r1.info.modelCache} (${r1.loadMs}ms) tab2=${r2.info.modelCache} (${r2.loadMs}ms) totalNetBytes=${twoNet.bytes}`);
  report.twoTabs = {
    tab1: { loadMs: r1.loadMs, modelCache: r1.info.modelCache, gpuErrors: r1.gpuErrors },
    tab2: { loadMs: r2.loadMs, modelCache: r2.info.modelCache, exactVsTab1: JSON.stringify(r1.tokens) === JSON.stringify(r2.tokens), gpuErrors: r2.gpuErrors },
    totalNetBytes: twoNet.bytes,
    fileBytes: fs.statSync(path.join(MODELS_SMALL, SMOL_FILE)).size,
  };
}

// 3. Qwen3.5-4B: throttled 300 Mbit/s + 20 ms first visit (tee) + 3 warm OPFS hits (getFile vs worker) + peak renderer RSS
console.log('=== 3. Qwen3.5-4B throttled first visit + OPFS second visit (getFile vs worker) + peak RSS ===');
{
  const pClear = await newAppPage();
  await pClear.evaluate(() => window.clearCache());
  await pClear.close();

  const pNone = await newAppPage();
  resetNet();
  const rNone = await pNone.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/fast/big/${Q4B_FILE}`, cache: 'none', tokens: 24 });
  await pNone.close();
  console.log(`qwen35-4b local cache=none: load=${rNone.loadMs}ms 1st=${rNone.coldFirstTokMs}ms`);

  const pTee = await newAppPage();
  resetNet();
  const rTee = await pTee.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/slow300/big/${Q4B_FILE}`, cache: { mode: 'opfs', revision: 'q4b-bench' }, tokens: 24 });
  const netTee = { ...netStats };
  await pTee.close();
  console.log(`qwen35-4b throttled(300M+20ms) cache=opfs(tee): load=${rTee.loadMs}ms 1st=${rTee.coldFirstTokMs}ms status=${rTee.info.modelCache} bytes=${netTee.bytes}`);

  const refStr = JSON.stringify(rNone.tokens);
  const hits = { getFile: [], worker: [] };
  for (const readMode of ['getFile', 'worker']) {
    for (let i = 0; i < 3; i++) {
      const p = await newAppPage();
      resetNet();
      let peakRss = 0;
      const poll = setInterval(() => { try { peakRss = Math.max(peakRss, sampleRendererRssMiB(profileTag)); } catch {} }, 60);
      const r = await p.evaluate((a) => window.loadAndGen(a), { url: `${BASE}/slow300/big/${Q4B_FILE}`, cache: { mode: 'opfs', revision: 'q4b-bench', readMode }, tokens: 24 });
      if (poll) clearInterval(poll);
      const n = { ...netStats };
      await p.close();
      hits[readMode].push({ loadMs: r.loadMs, coldFirstTokMs: r.coldFirstTokMs, totalMs: +(r.loadMs + r.coldFirstTokMs).toFixed(1), peakRendererMiB: peakRss, netBytes: n.bytes, netReqs: n.requests + n.headRequests, modelCache: r.info.modelCache, exact: JSON.stringify(r.tokens) === refStr, gpuErrors: r.gpuErrors });
      console.log(`qwen35-4b OPFS(${readMode}) r${i + 1}: load=${r.loadMs}ms 1st=${r.coldFirstTokMs}ms peakRSS=${peakRss}MiB netBytes=${n.bytes} exact=${JSON.stringify(r.tokens) === refStr}`);
    }
  }
  report.qwen35_4b = {
    localCacheNone: { loadMs: rNone.loadMs, coldFirstTokMs: rNone.coldFirstTokMs, gpuErrors: rNone.gpuErrors },
    firstVisitThrottled300Tee: { loadMs: rTee.loadMs, coldFirstTokMs: rTee.coldFirstTokMs, netBytes: netTee.bytes, modelCache: rTee.info.modelCache, exact: JSON.stringify(rTee.tokens) === refStr, gpuErrors: rTee.gpuErrors },
    secondVisitGetFile: { medLoadMs: med(hits.getFile.map((x) => x.loadMs)), medTotalMs: med(hits.getFile.map((x) => x.totalMs)), medPeakRssMiB: med(hits.getFile.map((x) => x.peakRendererMiB)), runs: hits.getFile },
    secondVisitWorker: { medLoadMs: med(hits.worker.map((x) => x.loadMs)), medTotalMs: med(hits.worker.map((x) => x.totalMs)), medPeakRssMiB: med(hits.worker.map((x) => x.peakRendererMiB)), runs: hits.worker },
  };

  // Clean up OPFS cache at the end
  const pClean = await newAppPage();
  const listBeforeDel = await pClean.evaluate(() => window.listCache());
  const delCount = await pClean.evaluate(() => window.clearCache());
  const listAfterDel = await pClean.evaluate(() => window.listCache());
  await pClean.close();
  report.management = { countBeforeDelete: listBeforeDel.length, deleted: delCount, countAfterDelete: listAfterDel.length };
}

await ctx.close();

// 4. Optional same-session WebLLM saved-copy check (SmolLM2-360M)
if (hasWebllm) {
  console.log('=== 4. WebLLM saved-copy warm load (SmolLM2-360M) ===');
  const wProfile = WEBLLM_PROFILE || path.join(tmp, 'webllm-profile');
  const wCtx = await chromium.launchPersistentContext(wProfile, {
    executablePath: CHROME,
    headless: false,
    args: ['--enable-unsafe-webgpu', '--no-first-run'],
  });
  const runW = async (modelId) => {
    const p = await wCtx.newPage();
    await p.goto(`${BASE}/webllm`);
    await p.waitForFunction(() => window.__webllmReady === true);
    const r = await p.evaluate((m) => window.loadWebllm(m), modelId);
    await p.close();
    return r;
  };
  for (const [key, modelId] of [['smollm2', 'SmolLM2-360M-Instruct-q4f16_1-MLC'], ['qwen35_4b', 'Qwen3.5-4B-q4f16_1-MLC']]) {
    try {
      const r0 = await runW(modelId);
      const warm = [];
      for (let i = 0; i < 3; i++) {
        const r = await runW(modelId);
        warm.push({ ...r, totalMs: +(r.loadMs + r.coldFirstTokMs).toFixed(1) });
        console.log(`webllm ${key} warm r${i + 1}: load=${r.loadMs}ms 1st=${r.coldFirstTokMs}ms total=${(r.loadMs + r.coldFirstTokMs).toFixed(1)}ms`);
      }
      report.webllm[key] = { modelId, round0: r0, medLoadMs: med(warm.map((x) => x.loadMs)), medTotalMs: med(warm.map((x) => x.totalMs)), runs: warm };
    } catch (err) {
      report.webllm[key] = { modelId, error: String(err?.message || err) };
      console.log(`webllm ${key} error:`, String(err?.message || err));
    }
  }
  await wCtx.close();
}

report.pageErrors = pageErrors;
server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
fs.writeFileSync(OUT, JSON.stringify(report, null, 2) + '\n');
console.log('WROTE', OUT);
process.exit(0);
