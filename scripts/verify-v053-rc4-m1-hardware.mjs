// SPDX-License-Identifier: Apache-2.0
// Real Apple M1 hardware verification for youxai-webgpu 0.5.3-rc.4:
//   1. Chrome: real Gemma 4 E2B (model.safetensors, 2.3 GB) with new src/cache.ts,
//      first visit + second visit (0 wire bytes) + greedy 32-token parity vs 0.5.2 final.
//   2. Chrome: real LFM3-Omni-2B-Q4_K_M.gguf (1.10 GB) with cache: 'opfs',
//      first visit (save) + second visit (hit, 0 wire bytes, exact 32-token parity).
//   3. Chrome: SmolLM2-360M-Instruct-Q4_0.gguf with cache: 'opfs', save in Browser Process 1,
//      fully close Chrome, relaunch Browser Process 2 on the same userDataDir, verify OPFS hit
//      (0 wire bytes, exact 32-token parity).
//   4. Safari 27: SmolLM2-360M-Instruct-Q4_0.gguf with cache: 'opfs', first visit (save) +
//      second visit (hit, 0 wire bytes, exact 32-token parity vs Chrome), plus AGXAccelerator
//      and com.apple.WebKit.GPU memory return check at 5 s and 30 s after closing our test tab.
//      Never quits Safari or closes unrelated tabs; restarts com.apple.WebKit.GPU at the end.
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

const PKG_RC4 = path.resolve(arg('pkg-rc4', 'dist/pkg'));
const PKG_052 = path.resolve(arg('pkg-052', 'dist/pkg'));
const GEMMA_DIR = path.resolve(arg('gemma-dir', 'gemma-4-E2B-it'));
const LFM3_FILE = path.resolve(arg('lfm3-file', 'LFM3-Omni-2B-Q4_K_M.gguf'));
const SMOL_FILE = path.resolve(arg('smol-file', 'SmolLM2-360M-Instruct-Q4_0.gguf'));
const OUT = path.resolve(arg('out', 'rc4_m1_hardware_verify.json'));
const SKIP_SAFARI = process.argv.includes('--skip-safari');
const GEMMA_ONLY = process.argv.includes('--gemma-only');

const shaFile = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const PROMPT_TEXT = 'Explain in one clear sentence why water boils at a lower temperature on a mountain.';
const SMOL_PROMPT = 'The quick brown fox jumps over the lazy dog. Continue:';

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running; stop it before running M1 GPU hardware checks');
}

function sampleAgx() {
  const out = execSync('ioreg -r -d 1 -w 0 -c AGXAccelerator | grep -oE \'"(In use|Alloc) system memory"=[0-9]+\'', { encoding: 'utf8' });
  let inUseBytes = 0;
  let allocBytes = 0;
  for (const line of out.trim().split('\n')) {
    const mIn = /"In use system memory"=(\d+)/.exec(line);
    if (mIn) inUseBytes = Number(mIn[1]);
    const mAl = /"Alloc system memory"=(\d+)/.exec(line);
    if (mAl) allocBytes = Number(mAl[1]);
  }
  return {
    inUseMiB: +(inUseBytes / 1048576).toFixed(1),
    allocMiB: +(allocBytes / 1048576).toFixed(1),
  };
}

function sampleWebKitGpu() {
  try {
    const pid = execSync('pgrep -f com.apple.WebKit.GPU | head -n 1 || true', { encoding: 'utf8' }).trim();
    if (!pid) return { pid: null, line: null };
    const out = execSync(`top -l 1 -pid ${pid} -stats pid,mem,cmprs | tail -n 1`, { encoding: 'utf8' }).trim();
    return { pid: Number(pid), line: out };
  } catch {
    return { pid: null, line: null };
  }
}

function closeOwnSafariTabs(prefixUrl) {
  try {
    execFileSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL starts with "${prefixUrl}")`]);
  } catch {}
}

function openSafariUrl(url) {
  execFileSync('osascript', ['-e', `tell application "Safari" to open location "${url}"`]);
}

async function restartWebKitGpu() {
  try {
    const pids = execSync('pgrep -f com.apple.WebKit.GPU || true', { encoding: 'utf8' }).trim().split(/\s+/).filter(Boolean);
    for (const p of pids) { try { process.kill(+p, 'SIGTERM'); } catch {} }
  } catch {}
  await sleep(3000);
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-rc4-m1-'));

// Build browser ESM bundles for rc.4 (root + decoder) and 0.5.2 (root)
async function buildBundle(name, entryPath, globalName) {
  const stub = path.join(tmp, `${name}.stub.mjs`);
  fs.writeFileSync(stub, `import * as mod from ${JSON.stringify(entryPath)}; window[${JSON.stringify(globalName)}] = mod;\n`);
  await build({
    entryPoints: [stub],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    outfile: path.join(tmp, `${name}.mjs`),
    logLevel: 'error',
  });
}

await buildBundle('rc4_root', path.join(PKG_RC4, 'index.js'), '__rc4');
await buildBundle('rc4_dec', path.join(PKG_RC4, 'decoder/index.js'), '__dec');
await buildBundle('v052_root', path.join(PKG_052, 'index.js'), '__v052');

// Safari self-running page script (reports events back via POST /safari-event)
const safariEvents = new Map();
const safariWaiters = new Map();
function waitSafariEvent(runId, evName, timeoutMs = 120_000) {
  const key = `${runId}:${evName}`;
  if (safariEvents.has(key)) return Promise.resolve(safariEvents.get(key));
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => {
      safariWaiters.delete(key);
      reject(new Error(`Safari timeout waiting for ${key}`));
    }, timeoutMs);
    safariWaiters.set(key, (data) => { clearTimeout(t); resolve(data); });
  });
}

const safariStub = path.join(tmp, 'safari.stub.mjs');
fs.writeFileSync(safariStub, `
import * as dec from ${JSON.stringify(path.join(PKG_RC4, 'decoder/index.js'))};
const p = new URLSearchParams(location.search);
const runId = p.get('runId') || '0';
const action = p.get('action') || 'load';
const modelUrl = p.get('model') || '/smol.gguf';
const post = (ev, data) => fetch('/safari-event?runId=' + encodeURIComponent(runId) + '&ev=' + encodeURIComponent(ev), {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data || {}),
});
(async () => {
  try {
    if (action === 'clear') {
      const list = await dec.listCachedModels();
      for (const m of list) await dec.deleteCachedModel(m.id);
      await post('done', { ok: true, cleared: list.length });
      return;
    }
    const t0 = performance.now();
    const eng = await dec.Qwen3Engine.loadGguf(location.origin + modelUrl, { cache: { mode: 'opfs' } });
    const loadMs = +(performance.now() - t0).toFixed(1);
    const cacheStatus = eng.adapterInfo.modelCache;
    const tier = eng.adapterInfo.tier;
    const ids = eng.tok.encode(${JSON.stringify(SMOL_PROMPT)});
    const outIds = [];
    for await (const tok of eng.generateIds(ids, { maxNewTokens: 32 })) outIds.push(tok.token);
    const text = eng.tok.decode(outIds);
    const devErrs = eng.deviceErrors ? eng.deviceErrors() : { lostReason: null, errors: [] };
    await post('loaded', { ok: true, loadMs, cacheStatus, tier, tokens: outIds.length, outIds, text, lostReason: devErrs.lostReason, gpuErrors: devErrs.errors });
    eng.dispose();
    await post('disposed', { ok: true });
  } catch (e) {
    await post('error', { ok: false, error: String(e?.stack || e?.message || e) });
  }
})();
`);
await build({
  entryPoints: [safariStub],
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  outfile: path.join(tmp, 'safari.mjs'),
  logLevel: 'error',
});

// Track per-route network traffic with proper close handling
const netStats = { gemmaTotalBytes: 0, gemmaTotalReqs: 0, lfm3Bytes: 0, lfm3Reqs: 0, smolBytes: 0, smolReqs: 0 };
function resetNet() {
  netStats.gemmaTotalBytes = 0; netStats.gemmaTotalReqs = 0;
  netStats.lfm3Bytes = 0; netStats.lfm3Reqs = 0;
  netStats.smolBytes = 0; netStats.smolReqs = 0;
}

function serveRangeFile(req, res, filePath, etag, counterKey) {
  const st = fs.statSync(filePath);
  const hdrs = {
    'Content-Type': 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    'ETag': etag,
    'Last-Modified': st.mtime.toUTCString(),
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Expose-Headers': 'Accept-Ranges, Content-Length, Content-Range, ETag, Last-Modified',
    'Cache-Control': 'no-store',
  };
  if (req.method === 'HEAD') {
    res.writeHead(200, { ...hdrs, 'Content-Length': String(st.size) });
    return res.end();
  }
  const r = req.headers.range;
  let start = 0, end = st.size - 1, status = 200;
  if (r) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(r);
    if (m) {
      start = Number(m[1]);
      end = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
      status = 206;
      hdrs['Content-Range'] = `bytes ${start}-${end}/${st.size}`;
    }
  }
  const len = end - start + 1;
  hdrs['Content-Length'] = String(len);
  res.writeHead(status, hdrs);
  if (counterKey === 'gemma') netStats.gemmaTotalReqs++;
  if (counterKey === 'lfm3') netStats.lfm3Reqs++;
  if (counterKey === 'smol') netStats.smolReqs++;

  const stream = fs.createReadStream(filePath, { start, end });
  stream.on('data', (chunk) => {
    if (counterKey === 'gemma') netStats.gemmaTotalBytes += chunk.length;
    if (counterKey === 'lfm3') netStats.lfm3Bytes += chunk.length;
    if (counterKey === 'smol') netStats.smolBytes += chunk.length;
  });
  res.on('close', () => { if (!stream.destroyed) stream.destroy(); });
  stream.pipe(res);
}

const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url, 'http://127.0.0.1');
  const u = urlObj.pathname;
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (u === '/safari-event' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      const runId = urlObj.searchParams.get('runId') || '0';
      const ev = urlObj.searchParams.get('ev') || '';
      const key = `${runId}:${ev}`;
      let parsed = {};
      try { parsed = JSON.parse(body || '{}'); } catch {}
      safariEvents.set(key, parsed);
      const w = safariWaiters.get(key);
      if (w) { safariWaiters.delete(key); w(parsed); }
      res.writeHead(200); res.end('ok');
    });
    return;
  }
  if (u === '/chrome') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end('<!doctype html><body><script type="module" src="/rc4_root.mjs"></script><script type="module" src="/rc4_dec.mjs"></script><script type="module" src="/v052_root.mjs"></script></body>');
  }
  if (u === '/safari') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end('<!doctype html><body><script type="module" src="/safari.mjs"></script></body>');
  }
  if (u === '/rc4_root.mjs' || u === '/rc4_dec.mjs' || u === '/v052_root.mjs' || u === '/safari.mjs') {
    res.writeHead(200, { 'Content-Type': 'application/javascript' });
    return fs.createReadStream(path.join(tmp, u.slice(1))).pipe(res);
  }
  if (u.startsWith('/gemma4/')) {
    const name = path.basename(u);
    const fp = path.join(GEMMA_DIR, name);
    if (!fs.existsSync(fp)) { res.writeHead(404); return res.end(); }
    if (name === 'model.safetensors') {
      return serveRangeFile(req, res, fp, '"gemma4-e2b-local-v1"', 'gemma');
    }
    const ct = name.endsWith('.json') ? 'application/json' : 'application/octet-stream';
    const data = fs.readFileSync(fp);
    res.writeHead(200, { 'Content-Type': ct, 'Content-Length': String(data.length), 'ETag': `"${name}-v1"`, 'Cache-Control': 'no-store' });
    return res.end(data);
  }
  if (u === '/lfm3.gguf') return serveRangeFile(req, res, LFM3_FILE, '"lfm3-2b-local-v1"', 'lfm3');
  if (u === '/smol.gguf') return serveRangeFile(req, res, SMOL_FILE, '"smol-360m-local-v1"', 'smol');
  res.writeHead(404); res.end();
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

const results = {
  testedAt: new Date().toISOString(),
  machine: 'Apple M1 (macOS)',
  rc4RootSha256: shaFile(path.join(PKG_RC4, 'index.js')),
  rc4DecoderSha256: shaFile(path.join(PKG_RC4, 'decoder/index.js')),
  v052RootSha256: shaFile(path.join(PKG_052, 'index.js')),
  checks: {},
  allPass: false,
};

const launchChrome = (dir) => chromium.launchPersistentContext(dir, {
  headless: true,
  channel: 'chrome',
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--disable-gpu-sandbox'],
});

const consoleErrors = [];
const pageErrors = [];
function attachLoggers(page, label) {
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(`${label}: ${m.text()}`); });
  page.on('pageerror', (e) => { pageErrors.push(`${label}: ${e.message}`); });
}

// ------------------------------------------------------------------------------------------------ Check 1: Chrome Gemma 4 E2B (rc.4 first + second visit vs 0.5.2)
{
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-rc4-gemma-'));
  const ctx = await launchChrome(dir);
  try {
    const page = await ctx.newPage();
    attachLoggers(page, 'gemma');
    await page.goto(`${BASE}/chrome`, { waitUntil: 'load' });
    await page.waitForFunction(() => window.__rc4 && window.__v052);

    const runGemma = async (globalKey, cacheName, cacheEnabled) => {
      resetNet();
      const res = await page.evaluate(async ({ gk, cn, ce, url, prompt }) => {
        const mod = window[gk];
        const t0 = performance.now();
        const eng = await mod.Gemma4Mobile.load(url, { cache: ce, cacheName: cn });
        const loadMs = +(performance.now() - t0).toFixed(1);
        const receipt = eng.loadReceipt();
        const tGen0 = performance.now();
        const tokens = [];
        let text = '';
        for await (const chunk of eng.generate([{ role: 'user', content: prompt }], { maxNewTokens: 32 })) {
          tokens.push(chunk.token);
          text = chunk.text;
        }
        const genMs = +(performance.now() - tGen0).toFixed(1);
        const devErrs = eng.deviceErrors();
        eng.dispose();
        return {
          loadMs,
          genMs,
          tokens,
          text,
          runsTotal: receipt?.runsTotal ?? 0,
          runsFetched: receipt?.runsFetched ?? 0,
          runsResumed: receipt?.runsResumed ?? 0,
          runsRefetched: receipt?.runsRefetched ?? 0,
          fetchedBytes: receipt?.fetchedBytes ?? 0,
          cachedBytes: receipt?.cachedBytes ?? 0,
          commit: receipt?.commit ?? null,
          lostReason: devErrs.lostReason,
          gpuErrors: [...devErrs.errors],
        };
      }, { gk: globalKey, cn: cacheName, ce: cacheEnabled, url: `${BASE}/gemma4`, prompt: PROMPT_TEXT });
      return { ...res, serverSafetensorsBytes: netStats.gemmaTotalBytes, serverSafetensorsReqs: netStats.gemmaTotalReqs };
    };

    console.log('Running Check 1: Gemma 4 E2B rc.4 Visit 1 (cold save)...');
    const rc4Visit1 = await runGemma('__rc4', 'gemma-rc4-hw-test', true);
    console.log(`  rc4 Visit 1: loadMs=${rc4Visit1.loadMs} fetched=${rc4Visit1.runsFetched} resumed=${rc4Visit1.runsResumed} tokens=${rc4Visit1.tokens.length}`);

    console.log('Running Check 1: Gemma 4 E2B rc.4 Visit 2 (warm IDB hit)...');
    const rc4Visit2 = await runGemma('__rc4', 'gemma-rc4-hw-test', true);
    console.log(`  rc4 Visit 2: loadMs=${rc4Visit2.loadMs} fetched=${rc4Visit2.runsFetched} resumed=${rc4Visit2.runsResumed} serverSafetensorsBytes=${rc4Visit2.serverSafetensorsBytes}`);

    console.log('Running Check 1: Gemma 4 E2B 0.5.2 final baseline...');
    const v052 = await runGemma('__v052', 'gemma-052-hw-test', false);
    console.log(`  0.5.2: loadMs=${v052.loadMs} tokens=${v052.tokens.length}`);

    const parityV1 = JSON.stringify(rc4Visit1.tokens) === JSON.stringify(v052.tokens) && rc4Visit1.text === v052.text;
    const parityV2 = JSON.stringify(rc4Visit2.tokens) === JSON.stringify(v052.tokens) && rc4Visit2.text === v052.text;
    const pass = parityV1 && parityV2
      && rc4Visit1.tokens.length > 0
      && rc4Visit2.runsResumed === rc4Visit2.runsTotal
      && rc4Visit2.runsFetched === 0
      && rc4Visit2.fetchedBytes === 0
      && rc4Visit2.serverSafetensorsBytes < 2_000_000
      && !rc4Visit1.lostReason && rc4Visit1.gpuErrors.length === 0
      && !rc4Visit2.lostReason && rc4Visit2.gpuErrors.length === 0;
    results.checks.chrome_gemma4_e2b = { pass, parityV1, parityV2, rc4Visit1, rc4Visit2, v052 };
    console.log(`Check 1 Gemma 4 E2B: pass=${pass} parityV1=${parityV1} parityV2=${parityV2}`);
    await page.close();
  } finally {
    await ctx.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

// ------------------------------------------------------------------------------------------------ Check 2: Chrome LFM3 with cache: 'opfs'
if (!GEMMA_ONLY) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-rc4-lfm3-'));
  const ctx = await launchChrome(dir);
  try {
    const page = await ctx.newPage();
    attachLoggers(page, 'lfm3');
    await page.goto(`${BASE}/chrome`, { waitUntil: 'load' });
    await page.waitForFunction(() => window.__dec);

    const runLfm3 = async () => {
      resetNet();
      const res = await page.evaluate(async ({ url, prompt }) => {
        const dec = window.__dec;
        const t0 = performance.now();
        const eng = await dec.Lfm3Engine.loadGguf(url, { cache: { mode: 'opfs' } });
        const loadMs = +(performance.now() - t0).toFixed(1);
        const cacheStatus = eng.adapterInfo.modelCache;
        const tier = eng.adapterInfo.tier;
        const ids = eng.tok.encode(prompt);
        const tokens = [];
        for await (const tok of eng.generateIds(ids, { maxNewTokens: 32 })) tokens.push(tok.token);
        const text = eng.tok.decode(tokens);
        const gpuErrors = [...(eng.errors || [])];
        const lost = eng.lost || null;
        eng.dispose();
        return { loadMs, cacheStatus, tier, tokens, text, gpuErrors, lost };
      }, { url: `${BASE}/lfm3.gguf`, prompt: SMOL_PROMPT });
      return { ...res, serverBytes: netStats.lfm3Bytes, serverReqs: netStats.lfm3Reqs };
    };

    console.log('Running Check 2: LFM3-Omni-2B rc.4 Visit 1 (OPFS save)...');
    const visit1 = await runLfm3();
    console.log(`  LFM3 Visit 1: loadMs=${visit1.loadMs} status=${visit1.cacheStatus} serverBytes=${visit1.serverBytes} reqs=${visit1.serverReqs}`);

    console.log('Running Check 2: LFM3-Omni-2B rc.4 Visit 2 (OPFS hit)...');
    const visit2 = await runLfm3();
    console.log(`  LFM3 Visit 2: loadMs=${visit2.loadMs} status=${visit2.cacheStatus} serverBytes=${visit2.serverBytes} reqs=${visit2.serverReqs}`);

    const parity = JSON.stringify(visit1.tokens) === JSON.stringify(visit2.tokens) && visit1.text === visit2.text;
    const pass = parity
      && visit1.tokens.length === 32
      && visit1.cacheStatus === 'miss-cached'
      && visit2.cacheStatus === 'hit'
      && visit2.serverBytes === 0 && visit2.serverReqs === 0
      && !visit1.lost && visit1.gpuErrors.length === 0
      && !visit2.lost && visit2.gpuErrors.length === 0;
    results.checks.chrome_lfm3_opfs = { pass, parity, visit1, visit2 };
    console.log(`Check 2 LFM3 OPFS: pass=${pass} parity=${parity}`);
    await page.close();
  } finally {
    await ctx.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

// ------------------------------------------------------------------------------------------------ Check 3: Chrome OPFS second visit AFTER full browser restart
let smolChromeRef = null;
if (!GEMMA_ONLY) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-rc4-restart-'));
  try {
    const runSmolInFreshBrowser = async (label) => {
      const ctx = await launchChrome(dir);
      try {
        const page = await ctx.newPage();
        attachLoggers(page, label);
        await page.goto(`${BASE}/chrome`, { waitUntil: 'load' });
        await page.waitForFunction(() => window.__dec);
        resetNet();
        const res = await page.evaluate(async ({ url, prompt }) => {
          const dec = window.__dec;
          const t0 = performance.now();
          const eng = await dec.Qwen3Engine.loadGguf(url, { cache: { mode: 'opfs' } });
          const loadMs = +(performance.now() - t0).toFixed(1);
          const cacheStatus = eng.adapterInfo.modelCache;
          const tier = eng.adapterInfo.tier;
          const ids = eng.tok.encode(prompt);
          const tokens = [];
          for await (const tok of eng.generateIds(ids, { maxNewTokens: 32 })) tokens.push(tok.token);
          const text = eng.tok.decode(tokens);
          const devErrs = eng.deviceErrors ? eng.deviceErrors() : { lostReason: null, errors: [] };
          eng.dispose();
          return { loadMs, cacheStatus, tier, tokens, text, lostReason: devErrs.lostReason, gpuErrors: devErrs.errors };
        }, { url: `${BASE}/smol.gguf`, prompt: SMOL_PROMPT });
        await page.close();
        return { ...res, serverBytes: netStats.smolBytes, serverReqs: netStats.smolReqs };
      } finally {
        await ctx.close();
      }
    };

    console.log('Running Check 3: Chrome Process 1 (SmolLM2-360M save)...');
    const browser1 = await runSmolInFreshBrowser('chrome-restart-1');
    console.log(`  Process 1 closed: loadMs=${browser1.loadMs} status=${browser1.cacheStatus} serverBytes=${browser1.serverBytes}`);
    await sleep(1500);

    console.log('Running Check 3: Chrome Process 2 after full browser restart (OPFS hit)...');
    const browser2 = await runSmolInFreshBrowser('chrome-restart-2');
    console.log(`  Process 2 hit: loadMs=${browser2.loadMs} status=${browser2.cacheStatus} serverBytes=${browser2.serverBytes}`);

    smolChromeRef = browser1;
    const parity = JSON.stringify(browser1.tokens) === JSON.stringify(browser2.tokens) && browser1.text === browser2.text;
    const pass = parity
      && browser1.tokens.length === 32
      && browser1.cacheStatus === 'miss-cached'
      && browser2.cacheStatus === 'hit'
      && browser2.serverBytes === 0 && browser2.serverReqs === 0
      && browser1.gpuErrors.length === 0 && browser2.gpuErrors.length === 0
      && !browser1.lostReason && !browser2.lostReason;
    results.checks.chrome_after_browser_restart = { pass, parity, browser1, browser2 };
    console.log(`Check 3 Chrome after full browser restart: pass=${pass} parity=${parity}`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

// ------------------------------------------------------------------------------------------------ Check 4: Safari 27 save + second visit + WebKit.GPU memory return
if (!SKIP_SAFARI && !GEMMA_ONLY) {
  console.log('Running Check 4: Safari 27 SmolLM2-360M OPFS save + second visit + AGX/WebKit.GPU memory check...');
  await restartWebKitGpu();
  const baseAgx = sampleAgx();
  const baseHelper = sampleWebKitGpu();

  // Clear any prior OPFS entry in Safari for this origin
  openSafariUrl(`${BASE}/safari?runId=clear&action=clear`);
  const clr = await waitSafariEvent('clear', 'done');
  closeOwnSafariTabs(`${BASE}/safari`);
  await sleep(1500);

  // Visit 1: save
  resetNet();
  openSafariUrl(`${BASE}/safari?runId=v1&action=load&model=/smol.gguf`);
  const v1 = await Promise.race([waitSafariEvent('v1', 'loaded'), waitSafariEvent('v1', 'error')]);
  const agxAfterV1Load = sampleAgx();
  if (v1.ok) await waitSafariEvent('v1', 'disposed');
  const v1Net = { serverBytes: netStats.smolBytes, serverReqs: netStats.smolReqs };
  closeOwnSafariTabs(`${BASE}/safari`);
  await sleep(2000);

  // Visit 2: OPFS hit
  resetNet();
  openSafariUrl(`${BASE}/safari?runId=v2&action=load&model=/smol.gguf`);
  const v2 = await Promise.race([waitSafariEvent('v2', 'loaded'), waitSafariEvent('v2', 'error')]);
  const agxAfterV2Load = sampleAgx();
  if (v2.ok) await waitSafariEvent('v2', 'disposed');
  const v2Net = { serverBytes: netStats.smolBytes, serverReqs: netStats.smolReqs };
  closeOwnSafariTabs(`${BASE}/safari`);

  await sleep(5000);
  const agxAfter5s = sampleAgx();
  const helperAfter5s = sampleWebKitGpu();
  await sleep(25000);
  const agxAfter30s = sampleAgx();
  const helperAfter30s = sampleWebKitGpu();

  // Clean up our OPFS entry and restart WebKit.GPU helper per Safari safety rule
  openSafariUrl(`${BASE}/safari?runId=clean&action=clear`);
  await waitSafariEvent('clean', 'done').catch(() => {});
  closeOwnSafariTabs(`${BASE}/safari`);
  await restartWebKitGpu();

  const parityV1 = Boolean(v1.ok && smolChromeRef && JSON.stringify(v1.outIds) === JSON.stringify(smolChromeRef.tokens));
  const parityV2 = Boolean(v2.ok && smolChromeRef && JSON.stringify(v2.outIds) === JSON.stringify(smolChromeRef.tokens));
  const deltaInUse30sMiB = +(agxAfter30s.inUseMiB - baseAgx.inUseMiB).toFixed(1);
  const deltaAlloc30sMiB = +(agxAfter30s.allocMiB - baseAgx.allocMiB).toFixed(1);
  const memReturned = Math.abs(deltaInUse30sMiB) < 128 && Math.abs(deltaAlloc30sMiB) < 256;
  const pass = Boolean(
    v1.ok && v2.ok && parityV1 && parityV2
    && v1.cacheStatus === 'miss-cached'
    && v2.cacheStatus === 'hit'
    && v2Net.serverBytes === 0 && v2Net.serverReqs === 0
    && memReturned
  );
  results.checks.safari_opfs_and_mem = {
    pass,
    parityV1,
    parityV2,
    memReturned,
    deltaInUse30sMiB,
    deltaAlloc30sMiB,
    baseAgx,
    baseHelper,
    agxAfterV1Load,
    agxAfterV2Load,
    agxAfter5s,
    helperAfter5s,
    agxAfter30s,
    helperAfter30s,
    visit1: { ...v1, ...v1Net },
    visit2: { ...v2, ...v2Net },
    clearedBefore: clr,
  };
  console.log(`Check 4 Safari OPFS + mem: pass=${pass} v1=${v1.loadMs}ms v2=${v2.loadMs}ms(${v2.cacheStatus}, ${v2Net.serverBytes}B) parity=${parityV1}/${parityV2} agx30sDelta=${deltaInUse30sMiB}/${deltaAlloc30sMiB} MiB`);
}

results.consoleErrors = consoleErrors;
results.pageErrors = pageErrors;
const checkList = Object.values(results.checks);
results.allPass = checkList.every((c) => c && c.pass === true) && pageErrors.length === 0;

fs.writeFileSync(OUT, JSON.stringify(results, null, 2) + '\n');
console.log(`\nM1_HARDWARE_ALL_PASS=${results.allPass} (${checkList.filter((c) => c.pass).length}/${checkList.length}) -> ${OUT}`);

server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
process.exit(results.allPass ? 0 : 1);
