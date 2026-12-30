// SPDX-License-Identifier: Apache-2.0
// Measures Chrome renderer peak RSS and load time for Qwen3.5-4B and SmolLM2-360M:
//   - cache: 'none' vs first-visit cache: 'opfs' (tee) in alternating rounds (fresh page per load)
//   - warm second-visit cache: 'opfs' hit (0 network bytes)
//   - 300 Mbit/s + 20 ms RTT throttled paired check (none vs first-visit opfs tee)
//   - 32-token greedy text and token-ID parity across all arms
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const require = createRequire(import.meta.url);
const pwSpec = arg('playwright', 'playwright');
const { chromium } = require(pwSpec);
const ENTRY = path.resolve(arg('entry', 'dist/pkg/decoder/index.js'));
const MODELS_SMALL = path.resolve(arg('models-small', 'models'));
const MODELS_BIG = path.resolve(arg('models-big', 'models_big'));
const OUT = path.resolve(arg('out', 'opfs_tee_peakmem.json'));
const ROUNDS = Number(arg('rounds', '2'));
const ONLY_4B_FAST = process.argv.includes('--only-4b-fast');

const SMOL_FILE = 'SmolLM2-360M-Instruct-Q4_0.gguf';
const Q4B_FILE = 'Qwen3.5-4B-Q4_K_M.gguf';
const PROMPT = 'Write a concise TypeScript function mergeIntervals(intervals: [number, number][]): [number, number][] that merges overlapping intervals.\n```ts\n';

const sha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const med = (xs) => { const s = [...xs].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : +((s[m - 1] + s[m]) / 2).toFixed(1); };

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running; stop it before measuring');
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-tee-mem-'));
const entryStub = path.join(tmp, 'entry.mjs');
fs.writeFileSync(entryStub, `
import * as dec from ${JSON.stringify(ENTRY)};
window.__dec = dec;
window.__runLoad = async ({ url, cache, prompt, maxNewTokens = 32, clearBefore = false }) => {
  if (clearBefore) {
    const existing = await dec.listCachedModels();
    for (const m of existing) await dec.deleteCachedModel(m.id);
  }
  const t0 = performance.now();
  const eng = await dec.loadGguf(url, { maxContext: 2048, cache });
  const loadMs = +(performance.now() - t0).toFixed(1);
  const ids = eng.tok.encodeRawPrompt(prompt);
  const outIds = [];
  let firstTokMs = 0;
  const gt0 = performance.now();
  for await (const tid of eng.generateIds(ids, { maxNewTokens })) {
    if (outIds.length === 0) firstTokMs = +(performance.now() - gt0).toFixed(1);
    outIds.push(tid);
  }
  const text = eng.tok.decode(outIds);
  const info = { tier: eng.adapterInfo?.tier, modelCache: eng.adapterInfo?.modelCache };
  eng.dispose();
  return { loadMs, coldFirstTokMs: firstTokMs, nt: outIds.length, tokens: outIds, text, info };
};
window.__clearCache = async () => {
  const existing = await dec.listCachedModels();
  for (const m of existing) await dec.deleteCachedModel(m.id);
  return existing.length;
};
`);
await build({ entryPoints: [entryStub], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'bundle.mjs'), logLevel: 'error' });

let netBytes = 0;
let netReqs = 0;

function streamRange(res, filePath, start, end, bytesPerSec, rttMs) {
  if (!bytesPerSec) {
    const rs = fs.createReadStream(filePath, { start, end });
    const stop = () => { if (!rs.destroyed) rs.destroy(); };
    res.on('close', stop);
    res.on('error', stop);
    rs.on('error', () => { if (!res.writableEnded) res.end(); });
    rs.on('data', (c) => { if (!res.destroyed && !res.writableEnded) netBytes += c.length; });
    rs.pipe(res);
    return;
  }
  const chunkBytes = 256 * 1024;
  const tStart = Date.now();
  let sent = 0;
  let streamEnded = false;
  let pendingWrite = false;
  let timer = null;
  const rs = fs.createReadStream(filePath, { start, end, highWaterMark: chunkBytes });
  const stop = () => {
    if (timer) { clearTimeout(timer); timer = null; }
    pendingWrite = false;
    if (!rs.destroyed) rs.destroy();
  };
  res.on('close', stop);
  res.on('error', stop);
  const finishIfDone = () => {
    if (streamEnded && !pendingWrite && !res.writableEnded) res.end();
  };
  const sendLoop = () => {
    if (res.destroyed || res.writableEnded) { stop(); return; }
    rs.on('data', (chunk) => {
      if (res.destroyed || res.writableEnded) { stop(); return; }
      rs.pause();
      pendingWrite = true;
      sent += chunk.length;
      const elapsed = Date.now() - tStart;
      const target = (sent / bytesPerSec) * 1000;
      const wait = Math.max(0, target - elapsed);
      const writeNext = () => {
        timer = null;
        if (res.writableEnded || res.destroyed) { stop(); return; }
        netBytes += chunk.length;
        const ok = res.write(chunk);
        const doneChunk = () => {
          pendingWrite = false;
          if (streamEnded) finishIfDone();
          else if (!res.destroyed) rs.resume();
        };
        if (!ok) res.once('drain', doneChunk);
        else doneChunk();
      };
      if (wait > 1) timer = setTimeout(writeNext, wait);
      else writeNext();
    });
    rs.on('end', () => { streamEnded = true; finishIfDone(); });
    rs.on('error', () => { pendingWrite = false; if (!res.writableEnded) res.end(); });
  };
  if (rttMs > 0) timer = setTimeout(sendLoop, rttMs);
  else sendLoop();
}

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, 'http://127.0.0.1').pathname);
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (u === '/page') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end('<!doctype html><body><script type="module" src="/bundle.mjs"></script></body>'); }
  if (u === '/bundle.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); return fs.createReadStream(path.join(tmp, 'bundle.mjs')).pipe(res); }
  const m = /^\/(fast|t300)\/(small|big)\/([\w.-]+)$/.exec(u);
  if (m) {
    const [, speed, dir, name] = m;
    const f = path.join(dir === 'small' ? MODELS_SMALL : MODELS_BIG, name);
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    const st = fs.statSync(f);
    const hdr = { 'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes', ETag: `"${st.size}-${Math.floor(st.mtimeMs)}"` };
    if (req.method === 'HEAD') { res.writeHead(200, { ...hdr, 'Content-Length': st.size }); return res.end(); }
    netReqs++;
    const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
    const bps = speed === 't300' ? (300_000_000 / 8) : 0;
    const rtt = speed === 't300' ? 20 : 0;
    if (!g) { res.writeHead(200, { ...hdr, 'Content-Length': st.size }); return streamRange(res, f, 0, st.size - 1, bps, rtt); }
    const s = +g[1], e = g[2] ? Math.min(+g[2], st.size - 1) : st.size - 1;
    res.writeHead(206, { ...hdr, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 });
    return streamRange(res, f, s, e, bps, rtt);
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-tee-chrome-'));
const ctx = await chromium.launchPersistentContext(userData, {
  headless: true,
  channel: 'chrome',
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPUExperimentalFeatures', '--use-angle=metal'],
});

function sampleRendererRssMiB(userDir) {
  try {
    const out = execSync(`ps -eo pid,rss,command | grep -- "${userDir}" | grep -- "--type=renderer" | grep -v grep || true`, { encoding: 'utf8' });
    let maxKb = 0;
    for (const line of out.trim().split('\n')) {
      const m = /^\s*\d+\s+(\d+)\s+/.exec(line);
      if (m) maxKb = Math.max(maxKb, Number(m[1]));
    }
    return +(maxKb / 1024).toFixed(1);
  } catch {
    return 0;
  }
}

async function measureOne({ url, cache, clearBefore = false }) {
  const page = await ctx.newPage();
  const errs = [];
  page.on('pageerror', (e) => errs.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await page.goto(`${BASE}/page`, { waitUntil: 'load' });
  await page.waitForFunction(() => typeof window.__runLoad === 'function');
  netBytes = 0; netReqs = 0;
  let peakMiB = 0;
  const poller = setInterval(() => {
    const cur = sampleRendererRssMiB(userData);
    if (cur > peakMiB) peakMiB = cur;
  }, 80);
  try {
    const res = await page.evaluate((a) => window.__runLoad(a), { url, cache, prompt: PROMPT, maxNewTokens: 32, clearBefore });
    clearInterval(poller);
    const tail = sampleRendererRssMiB(userData);
    if (tail > peakMiB) peakMiB = tail;
    return { ...res, peakRendererMiB: peakMiB, netBytes, netReqs, errors: errs };
  } finally {
    clearInterval(poller);
    await page.close();
  }
}

const receipt = {
  script: 'scripts/bench-opfs-tee-peakmem.mjs',
  entrySha256: sha(ENTRY),
  testedAt: new Date().toISOString(),
  rounds: ROUNDS,
  q4bUnthrottled: { none: [], tee: [], hit: [] },
  q4bThrottled300: {},
  smolUnthrottled: {},
};

// 1. Qwen3.5-4B unthrottled paired AB / BA rounds (fresh page per load)
let refTokens = null;
for (let r = 0; r < ROUNDS; r++) {
  const order = r % 2 === 0 ? ['none', 'tee'] : ['tee', 'none'];
  for (const arm of order) {
    const res = await measureOne({
      url: `${BASE}/fast/big/${Q4B_FILE}`,
      cache: arm === 'tee' ? { mode: 'opfs', revision: `r${r}` } : 'none',
      clearBefore: arm === 'tee',
    });
    if (!refTokens) refTokens = res.tokens;
    res.exact = JSON.stringify(res.tokens) === JSON.stringify(refTokens);
    receipt.q4bUnthrottled[arm].push(res);
    console.log(`q4b fast r${r + 1} ${arm}: loadMs=${res.loadMs} firstTok=${res.coldFirstTokMs} peakMiB=${res.peakRendererMiB} netReqs=${res.netReqs} netMiB=${(res.netBytes / 1048576).toFixed(1)} cache=${res.info.modelCache} exact=${res.exact} errs=${res.errors.length}`);
    if (arm === 'tee') {
      const hit = await measureOne({ url: `${BASE}/fast/big/${Q4B_FILE}`, cache: { mode: 'opfs', revision: `r${r}` } });
      hit.exact = JSON.stringify(hit.tokens) === JSON.stringify(refTokens);
      receipt.q4bUnthrottled.hit.push(hit);
      console.log(`q4b fast r${r + 1} hit: loadMs=${hit.loadMs} firstTok=${hit.coldFirstTokMs} peakMiB=${hit.peakRendererMiB} netBytes=${hit.netBytes} exact=${hit.exact}`);
    }
  }
}

// 2. Qwen3.5-4B throttled 300 Mbit/s + 20 ms RTT paired check
if (!ONLY_4B_FAST) {
  const noneT = await measureOne({ url: `${BASE}/t300/big/${Q4B_FILE}`, cache: 'none', clearBefore: true });
  noneT.exact = JSON.stringify(noneT.tokens) === JSON.stringify(refTokens);
  const teeT = await measureOne({ url: `${BASE}/t300/big/${Q4B_FILE}`, cache: { mode: 'opfs', revision: 't300' }, clearBefore: true });
  teeT.exact = JSON.stringify(teeT.tokens) === JSON.stringify(refTokens);
  const hitT = await measureOne({ url: `${BASE}/t300/big/${Q4B_FILE}`, cache: { mode: 'opfs', revision: 't300' } });
  hitT.exact = JSON.stringify(hitT.tokens) === JSON.stringify(refTokens);
  receipt.q4bThrottled300 = { none: noneT, tee: teeT, hit: hitT };
  console.log(`q4b t300 none: loadMs=${noneT.loadMs} peakMiB=${noneT.peakRendererMiB} netReqs=${noneT.netReqs} exact=${noneT.exact}`);
  console.log(`q4b t300 tee:  loadMs=${teeT.loadMs} peakMiB=${teeT.peakRendererMiB} netReqs=${teeT.netReqs} exact=${teeT.exact}`);
  console.log(`q4b t300 hit:  loadMs=${hitT.loadMs} peakMiB=${hitT.peakRendererMiB} netBytes=${hitT.netBytes} exact=${hitT.exact}`);
}

// 3. SmolLM2-360M quick unthrottled check (none vs tee vs hit)
if (!ONLY_4B_FAST) {
  const smNone = await measureOne({ url: `${BASE}/fast/small/${SMOL_FILE}`, cache: 'none', clearBefore: true });
  const smTee = await measureOne({ url: `${BASE}/fast/small/${SMOL_FILE}`, cache: { mode: 'opfs', revision: 'sm' }, clearBefore: true });
  smTee.exact = JSON.stringify(smTee.tokens) === JSON.stringify(smNone.tokens);
  const smHit = await measureOne({ url: `${BASE}/fast/small/${SMOL_FILE}`, cache: { mode: 'opfs', revision: 'sm' } });
  smHit.exact = JSON.stringify(smHit.tokens) === JSON.stringify(smNone.tokens);
  receipt.smolUnthrottled = { none: smNone, tee: smTee, hit: smHit };
  console.log(`smol fast none=${smNone.loadMs}ms (${smNone.peakRendererMiB}M) tee=${smTee.loadMs}ms (${smTee.peakRendererMiB}M) hit=${smHit.loadMs}ms (${smHit.peakRendererMiB}M) net=${smHit.netBytes} exact=${smTee.exact && smHit.exact}`);
}

// Clear OPFS before exiting
{
  const p = await ctx.newPage();
  await p.goto(`${BASE}/page`, { waitUntil: 'load' });
  await p.evaluate(() => window.__clearCache());
  await p.close();
}

const checkedExact = [
  ...receipt.q4bUnthrottled.none,
  ...receipt.q4bUnthrottled.tee,
  ...receipt.q4bUnthrottled.hit,
];
if (!ONLY_4B_FAST) {
  checkedExact.push(
    receipt.q4bThrottled300.none,
    receipt.q4bThrottled300.tee,
    receipt.q4bThrottled300.hit,
    receipt.smolUnthrottled.tee,
    receipt.smolUnthrottled.hit,
  );
}
receipt.summary = {
  q4bFastMedLoadNoneMs: med(receipt.q4bUnthrottled.none.map((x) => x.loadMs)),
  q4bFastMedLoadTeeMs: med(receipt.q4bUnthrottled.tee.map((x) => x.loadMs)),
  q4bFastMedLoadHitMs: med(receipt.q4bUnthrottled.hit.map((x) => x.loadMs)),
  q4bFastMedPeakNoneMiB: med(receipt.q4bUnthrottled.none.map((x) => x.peakRendererMiB)),
  q4bFastMedPeakTeeMiB: med(receipt.q4bUnthrottled.tee.map((x) => x.peakRendererMiB)),
  q4bFastPeakDeltaMiB: +(med(receipt.q4bUnthrottled.tee.map((x) => x.peakRendererMiB)) - med(receipt.q4bUnthrottled.none.map((x) => x.peakRendererMiB))).toFixed(1),
  q4bFastNetReqsNone: receipt.q4bUnthrottled.none.map((x) => x.netReqs),
  q4bFastNetReqsTee: receipt.q4bUnthrottled.tee.map((x) => x.netReqs),
  q4bT300PeakDeltaMiB: ONLY_4B_FAST ? null : +(receipt.q4bThrottled300.tee.peakRendererMiB - receipt.q4bThrottled300.none.peakRendererMiB).toFixed(1),
  q4bT300LoadDeltaMs: ONLY_4B_FAST ? null : +(receipt.q4bThrottled300.tee.loadMs - receipt.q4bThrottled300.none.loadMs).toFixed(1),
  allExact: checkedExact.every((x) => x.exact === true),
};

console.log('\nSUMMARY:', JSON.stringify(receipt.summary, null, 2));
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');

await ctx.close();
server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
fs.rmSync(userData, { recursive: true, force: true });
console.log('WROTE', OUT);
process.exit(0);
