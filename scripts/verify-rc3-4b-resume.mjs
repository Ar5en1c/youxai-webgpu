// SPDX-License-Identifier: Apache-2.0
// Real Apple M1 Chrome GPU end-to-end verification for 0.5.3-rc.3 on Qwen3.5-4B-Q4_K_M:
//   1. 0.5.2 final reference run (32 greedy tokens)
//   2. rc.3 cache: 'opfs' partial download aborted around 1.2 GiB -> verify listCachedModels() partial state
//   3. rc.3 cache: 'opfs' resume to completion -> verify partial-resumed, missing-only HTTP bytes, and 32/32 exact vs 0.5.2
//   4. rc.3 cache: 'opfs' second-visit hit -> verify 0 network bytes, loadMs, firstTokMs, peakRendererMiB, and 32/32 exact vs 0.5.2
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
const { chromium } = require(arg('playwright', 'playwright'));
const ENTRY_052 = path.resolve(arg('entry-052'));
const ENTRY_RC3 = path.resolve(arg('entry-rc3', 'dist/pkg/decoder/index.js'));
const MODEL_FILE = path.resolve(arg('model'));
const OUT = path.resolve(arg('out', 'rc3_4b_resume_m1.json'));
const PROMPT = 'Write a concise TypeScript function mergeIntervals(intervals: [number, number][]): [number, number][] that merges overlapping intervals.\n```ts\n';

const sha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running; stop it before measuring');
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-rc3-4b-'));

async function buildBundle(name, entryPath) {
  const stub = path.join(tmp, `${name}.entry.mjs`);
  fs.writeFileSync(stub, `
import * as dec from ${JSON.stringify(entryPath)};
window.__dec = dec;
window.__run = async ({ url, cache, abortAtBytes = 0, prompt, maxNewTokens = 32 }) => {
  const ac = new AbortController();
  let abortedAt = 0;
  const opts = { maxContext: 2048, signal: ac.signal };
  if (cache !== undefined) opts.cache = cache;
  if (abortAtBytes > 0) {
    opts.onProgress = (pr) => {
      if (!abortedAt && typeof pr.loaded === 'number' && pr.loaded >= abortAtBytes) {
        abortedAt = pr.loaded;
        ac.abort(new Error('intentional-mid-4b-abort'));
      }
    };
  }
  const t0 = performance.now();
  try {
    const eng = await dec.loadGguf(url, opts);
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
    return { aborted: false, loadMs, coldFirstTokMs: firstTokMs, nt: outIds.length, tokens: outIds, text, info };
  } catch (err) {
    return { aborted: true, abortedAt, error: String(err?.message || err) };
  }
};
window.__list = () => dec.listCachedModels();
window.__clear = async () => {
  const list = await dec.listCachedModels();
  for (const m of list) await dec.deleteCachedModel(m.id);
  return list.length;
};
`);
  await build({ entryPoints: [stub], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, `${name}.mjs`), logLevel: 'error' });
}

await buildBundle('v052', ENTRY_052);
await buildBundle('rc3', ENTRY_RC3);

const modelStat = fs.statSync(MODEL_FILE);
let netBytes = 0;
let netReqs = 0;

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, 'http://127.0.0.1').pathname);
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  let m = /^\/page\/(\w+)$/.exec(u);
  if (m) { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(`<!doctype html><body><script type="module" src="/b/${m[1]}.mjs"></script></body>`); }
  if ((m = /^\/b\/([\w.]+)$/.exec(u))) { res.writeHead(200, { 'Content-Type': 'application/javascript' }); return fs.createReadStream(path.join(tmp, m[1])).pipe(res); }
  if (u === '/model.gguf') {
    const hdr = { 'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes', ETag: `"${modelStat.size}-${Math.floor(modelStat.mtimeMs)}"` };
    if (req.method === 'HEAD') { res.writeHead(200, { ...hdr, 'Content-Length': modelStat.size }); return res.end(); }
    netReqs++;
    const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
    const s = g ? +g[1] : 0;
    const e = g && g[2] ? Math.min(+g[2], modelStat.size - 1) : modelStat.size - 1;
    res.writeHead(206, { ...hdr, 'Content-Range': `bytes ${s}-${e}/${modelStat.size}`, 'Content-Length': e - s + 1 });
    const rs = fs.createReadStream(MODEL_FILE, { start: s, end: e });
    const stop = () => { if (!rs.destroyed) rs.destroy(); };
    res.on('close', stop);
    res.on('error', stop);
    rs.on('error', () => { if (!res.writableEnded) res.end(); });
    rs.on('data', (c) => { if (!res.destroyed && !res.writableEnded) netBytes += c.length; });
    return rs.pipe(res);
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-rc3-4b-chrome-'));
const ctx = await chromium.launchPersistentContext(userData, {
  headless: true,
  channel: 'chrome',
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPUExperimentalFeatures', '--use-angle=metal'],
});

function sampleRendererRssMiB(dir) {
  try {
    const out = execSync(`ps -eo pid,rss,command | grep -- "${dir}" | grep -- "--type=renderer" | grep -v grep || true`, { encoding: 'utf8' });
    let maxKb = 0;
    for (const line of out.trim().split('\n')) {
      const m = /^\s*\d+\s+(\d+)\s+/.exec(line);
      if (m) maxKb = Math.max(maxKb, Number(m[1]));
    }
    return +(maxKb / 1024).toFixed(1);
  } catch { return 0; }
}

async function runStep(bundle, opts) {
  const page = await ctx.newPage();
  const errs = [];
  page.on('pageerror', (e) => errs.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await page.goto(`${BASE}/page/${bundle}`, { waitUntil: 'load' });
  await page.waitForFunction(() => typeof window.__run === 'function');
  netBytes = 0; netReqs = 0;
  let peakMiB = 0;
  const poller = setInterval(() => {
    const cur = sampleRendererRssMiB(userData);
    if (cur > peakMiB) peakMiB = cur;
  }, 80);
  try {
    const res = await page.evaluate((a) => window.__run(a), { url: `${BASE}/model.gguf`, prompt: PROMPT, maxNewTokens: 32, ...opts });
    clearInterval(poller);
    const tail = sampleRendererRssMiB(userData);
    if (tail > peakMiB) peakMiB = tail;
    const cachedList = bundle === 'rc3' ? await page.evaluate(() => window.__list()) : null;
    return { ...res, peakRendererMiB: peakMiB, netBytes, netReqs, errors: errs, cachedList };
  } finally {
    clearInterval(poller);
    await page.close();
  }
}

const receipt = {
  script: 'scripts/verify-rc3-4b-resume.mjs',
  entry052Sha256: sha(ENTRY_052),
  entryRc3Sha256: sha(ENTRY_RC3),
  modelName: path.basename(MODEL_FILE),
  fileBytes: modelStat.size,
  testedAt: new Date().toISOString(),
};

// 1. 0.5.2 reference
receipt.ref052 = await runStep('v052', {});
console.log(`0.5.2 ref: loadMs=${receipt.ref052.loadMs} firstTok=${receipt.ref052.coldFirstTokMs} peakMiB=${receipt.ref052.peakRendererMiB} nt=${receipt.ref052.nt} errs=${receipt.ref052.errors.length}`);

// 2. rc.3 partial save + abort at ~1.2 GiB
receipt.rc3Abort = await runStep('rc3', { cache: 'opfs', abortAtBytes: 1200 << 20 });
const partialBytes = receipt.rc3Abort.cachedList?.[0]?.bytesStored ?? 0;
console.log(`rc.3 abort: aborted=${receipt.rc3Abort.aborted} storedMiB=${(partialBytes / 1048576).toFixed(1)} complete=${receipt.rc3Abort.cachedList?.[0]?.complete} errs=${receipt.rc3Abort.errors.length}`);

// 3. rc.3 resume to completion
receipt.rc3Resume = await runStep('rc3', { cache: 'opfs' });
receipt.rc3Resume.exactVs052 = JSON.stringify(receipt.rc3Resume.tokens) === JSON.stringify(receipt.ref052.tokens);
const missingBytes = modelStat.size - partialBytes;
console.log(`rc.3 resume: status=${receipt.rc3Resume.info?.modelCache} loadMs=${receipt.rc3Resume.loadMs} firstTok=${receipt.rc3Resume.coldFirstTokMs} peakMiB=${receipt.rc3Resume.peakRendererMiB} fetchedMiB=${(receipt.rc3Resume.netBytes / 1048576).toFixed(1)} missingMiB=${(missingBytes / 1048576).toFixed(1)} reqs=${receipt.rc3Resume.netReqs} exact=${receipt.rc3Resume.exactVs052} errs=${receipt.rc3Resume.errors.length}`);

// 4. rc.3 second-visit OPFS hit
receipt.rc3Hit = await runStep('rc3', { cache: 'opfs' });
receipt.rc3Hit.exactVs052 = JSON.stringify(receipt.rc3Hit.tokens) === JSON.stringify(receipt.ref052.tokens);
console.log(`rc.3 hit: status=${receipt.rc3Hit.info?.modelCache} loadMs=${receipt.rc3Hit.loadMs} firstTok=${receipt.rc3Hit.coldFirstTokMs} peakMiB=${receipt.rc3Hit.peakRendererMiB} netBytes=${receipt.rc3Hit.netBytes} netReqs=${receipt.rc3Hit.netReqs} exact=${receipt.rc3Hit.exactVs052} errs=${receipt.rc3Hit.errors.length}`);

// Clean OPFS
{
  const p = await ctx.newPage();
  await p.goto(`${BASE}/page/rc3`, { waitUntil: 'load' });
  await p.evaluate(() => window.__clear());
  await p.close();
}

receipt.summary = {
  partialBytesStored: partialBytes,
  missingBytes,
  resumeFetchedBytes: receipt.rc3Resume.netBytes,
  resumeExtraBytes: receipt.rc3Resume.netBytes - missingBytes,
  resumeStatus: receipt.rc3Resume.info?.modelCache,
  hitStatus: receipt.rc3Hit.info?.modelCache,
  hitNetBytes: receipt.rc3Hit.netBytes,
  hitLoadMs: receipt.rc3Hit.loadMs,
  hitFirstTokMs: receipt.rc3Hit.coldFirstTokMs,
  hitPeakMiB: receipt.rc3Hit.peakRendererMiB,
  exactResumeVs052: receipt.rc3Resume.exactVs052,
  exactHitVs052: receipt.rc3Hit.exactVs052,
  totalErrors: receipt.ref052.errors.length + receipt.rc3Abort.errors.length + receipt.rc3Resume.errors.length + receipt.rc3Hit.errors.length,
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
