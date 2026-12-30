// SPDX-License-Identifier: Apache-2.0
// Measures macOS GPU helper memory (MEM and CMPRS from `top -l 1 -pid <pid> -stats pid,mem,cmprs`) across 5 load/close cycles
// of SmolLM2-360M Q4_0 in native Desktop Safari (`com.apple.WebKit.GPU`) and Chrome (`--type=gpu-process`).
// Compares 0.5.2 final, feat/keep-model (with OPFS cache), and WebLLM 0.2.89 control across:
//   1. dispose_then_close (dispose/unload, then close tab)
//   2. close_no_dispose (close tab without dispose/unload)
//   3. reload_no_dispose (reload tab 5x without dispose/unload, then close)
// Safety rules:
//   - Never quits Safari or closes unrelated tabs (only closes tabs starting with this script's 127.0.0.1 URL).
//   - Aborts immediately if com.apple.WebKit.GPU MEM or CMPRS or MEM+CMPRS reaches 4096 MiB (4 GB).
//   - Restarts com.apple.WebKit.GPU via `kill -TERM` after every Safari case so swap/compressed memory never accumulates.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execFileSync, execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const ENTRY_052 = path.resolve(arg('entry-052', 'dist/pkg/decoder/index.js'));
const ENTRY_KEEP = path.resolve(arg('entry-keep', 'dist/pkg/decoder/index.js'));
const WEBLLM_PKG = arg('webllm-pkg', '');
const MODELS_SMALL = path.resolve(arg('models-small', 'models'));
const OUT = path.resolve(arg('out', 'safari_gpu_mem_check.json'));
const CYCLES = +arg('cycles', 5);
const WAIT30_MODE = arg('wait30', 'firstlast'); // 'every' or 'firstlast'
const ARMS_FILTER = arg('arms', 'v052,webllm,keep_model,chrome').split(',').filter(Boolean);
const CHROME = arg('chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
const MAX_HELPER_MIB = 4096;

const sha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const SMOL_FILE = 'SmolLM2-360M-Instruct-Q4_0.gguf';
const PROMPT = 'The quick brown fox jumps over the lazy dog. Continue:';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function parseTopBytesToMiB(tok) {
  if (!tok) return 0;
  const m = /^(\d+(?:\.\d+)?)([BKMG])/.exec(tok.trim());
  if (!m) return 0;
  const v = Number(m[1]);
  const u = m[2];
  if (u === 'B') return +(v / (1024 * 1024)).toFixed(2);
  if (u === 'K') return +(v / 1024).toFixed(2);
  if (u === 'M') return +v.toFixed(1);
  if (u === 'G') return +(v * 1024).toFixed(1);
  return 0;
}

function getWebKitGpuPids() {
  try {
    const out = execSync('pgrep -f com.apple.WebKit.GPU || true', { encoding: 'utf8' }).trim();
    return out ? out.split(/\s+/).map(Number).filter((n) => Number.isFinite(n) && n > 0) : [];
  } catch {
    return [];
  }
}

function readTopMem(pid) {
  if (!pid) return { pid: null, memMiB: 0, cmprsMiB: 0, totalMiB: 0, raw: '' };
  try {
    const out = execSync(`top -l 1 -pid ${pid} -stats pid,mem,cmprs`, { encoding: 'utf8' });
    const lines = out.trim().split('\n');
    const row = lines[lines.length - 1]?.trim() || '';
    const parts = row.split(/\s+/);
    if (parts.length >= 3 && Number(parts[0]) === pid) {
      const memMiB = parseTopBytesToMiB(parts[1]);
      const cmprsMiB = parseTopBytesToMiB(parts[2]);
      return { pid, memMiB, cmprsMiB, totalMiB: +(memMiB + cmprsMiB).toFixed(1), raw: row };
    }
    return { pid, memMiB: 0, cmprsMiB: 0, totalMiB: 0, raw: row };
  } catch {
    return { pid, memMiB: 0, cmprsMiB: 0, totalMiB: 0, raw: 'gone' };
  }
}

function sampleSafariGpu() {
  const pids = getWebKitGpuPids();
  if (pids.length === 0) return { pid: null, memMiB: 0, cmprsMiB: 0, totalMiB: 0, raw: 'none' };
  const samples = pids.map(readTopMem);
  samples.sort((a, b) => b.totalMiB - a.totalMiB);
  return samples[0];
}

function check4GbGuard(sample) {
  if (sample.memMiB >= MAX_HELPER_MIB || sample.cmprsMiB >= MAX_HELPER_MIB || sample.totalMiB >= MAX_HELPER_MIB) {
    throw Object.assign(new Error(`4 GB guard hit: pid=${sample.pid} mem=${sample.memMiB}MiB cmprs=${sample.cmprsMiB}MiB`), { is4GbGuard: true, sample });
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

function reloadOwnSafariTab(prefixUrl, newUrl) {
  execFileSync('osascript', ['-e', `
tell application "Safari"
  repeat with w in windows
    repeat with t in tabs of w
      if (URL of t) starts with "${prefixUrl}" then
        set URL of t to "${newUrl}"
        return
      end if
    end repeat
  end repeat
  open location "${newUrl}"
end tell`]);
}

async function restartWebKitGpu() {
  const pids = getWebKitGpuPids();
  for (const pid of pids) {
    try { process.kill(pid, 'SIGTERM'); } catch {}
  }
  await sleep(3000);
}

function getChromeGpuPid(profileTag) {
  try {
    const out = execSync('ps -axo pid=,ppid=,command=', { encoding: 'utf8' });
    let rootPid = 0;
    const children = new Map();
    const rows = [];
    for (const line of out.split('\n')) {
      const m = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(line);
      if (!m) continue;
      const pid = +m[1], ppid = +m[2], cmd = m[3];
      rows.push({ pid, ppid, cmd });
      if (!children.has(ppid)) children.set(ppid, []);
      children.get(ppid).push(pid);
      if (!rootPid && cmd.includes(profileTag) && !cmd.includes('--type=')) rootPid = pid;
    }
    if (!rootPid) return null;
    const tree = new Set([rootPid]);
    const q = [rootPid];
    while (q.length) {
      const p = q.shift();
      for (const c of children.get(p) || []) if (!tree.has(c)) { tree.add(c); q.push(c); }
    }
    for (const r of rows) {
      if (tree.has(r.pid) && r.cmd.includes('--type=gpu-process')) return r.pid;
    }
  } catch {}
  return null;
}

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running; stop it before benchmarking');
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-safmem-'));
async function buildEngineBundle(name, entryPath, useOpfs) {
  const f = path.join(tmp, `${name}.entry.mjs`);
  fs.writeFileSync(f, `
import * as dec from ${JSON.stringify(entryPath)};
const params = new URLSearchParams(location.search);
const mode = params.get('mode') || 'dispose_then_close';
const runId = params.get('runId') || '0';
const clearOnly = params.get('clear') === '1';
const post = (ev, data) => fetch('/event?runId=' + encodeURIComponent(runId) + '&ev=' + encodeURIComponent(ev), {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data || {}),
});
async function go() {
  try {
    if (clearOnly) {
      if (typeof dec.listCachedModels === 'function') {
        const list = await dec.listCachedModels();
        for (const it of list) await dec.deleteCachedModel(it.id);
      }
      await post('cleared', { ok: true });
      return;
    }
    const opts = { maxContext: 2048 };
    if (${useOpfs ? 'true' : 'false'}) opts.cache = { mode: 'opfs', revision: 'safmem' };
    const t0 = performance.now();
    const eng = await dec.loadGguf('/models/${SMOL_FILE}', opts);
    const loadMs = +(performance.now() - t0).toFixed(1);
    const ids = eng.tok.encodeRawPrompt(${JSON.stringify(PROMPT)});
    let nt = 0;
    for await (const _ of eng.generateIds(ids, { maxNewTokens: 8 })) nt++;
    window.__eng = eng; // keep alive on page until dispose or tab close/reload
    await post('loaded', { loadMs, nt, tier: eng.adapterInfo?.tier, modelCache: eng.adapterInfo?.modelCache || 'none' });
    if (mode === 'dispose_then_close') {
      // Wait for harness to sample afterLoad before calling dispose()
      await fetch('/wait-dispose?runId=' + encodeURIComponent(runId));
      eng.dispose();
      window.__eng = null;
      await post('disposed', { ok: true });
    }
  } catch (err) {
    const msg = (err?.code ? '[' + err.code + '] ' : '') + (err?.name ? err.name + ': ' : '') + (err?.message || String(err));
    await post('error', { error: msg });
  }
}
go();
`);
  await build({ entryPoints: [f], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, `${name}.mjs`), logLevel: 'error' });
}

await buildEngineBundle('v052', ENTRY_052, false);
await buildEngineBundle('keep_model', ENTRY_KEEP, true);

let hasWebllm = false;
if (WEBLLM_PKG && fs.existsSync(WEBLLM_PKG)) {
  const f = path.join(tmp, 'webllm.entry.mjs');
  fs.writeFileSync(f, `
import * as webllm from ${JSON.stringify(WEBLLM_PKG)};
const params = new URLSearchParams(location.search);
const mode = params.get('mode') || 'dispose_then_close';
const runId = params.get('runId') || '0';
const post = (ev, data) => fetch('/event?runId=' + encodeURIComponent(runId) + '&ev=' + encodeURIComponent(ev), {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data || {}),
});
async function go() {
  try {
    const t0 = performance.now();
    const eng = await webllm.CreateMLCEngine('SmolLM2-360M-Instruct-q4f16_1-MLC', {}, { context_window_size: 2048 });
    const loadMs = +(performance.now() - t0).toFixed(1);
    await eng.chat.completions.create({
      messages: [{ role: 'user', content: ${JSON.stringify(PROMPT)} }],
      max_tokens: 8,
      temperature: 0,
    });
    window.__eng = eng;
    await post('loaded', { loadMs, nt: 8, tier: 'webllm' });
    if (mode === 'dispose_then_close') {
      await fetch('/wait-dispose?runId=' + encodeURIComponent(runId));
      await eng.unload();
      window.__eng = null;
      await post('disposed', { ok: true });
    }
  } catch (err) {
    const msg = (err?.name ? err.name + ': ' : '') + (err?.message || String(err));
    await post('error', { error: msg });
  }
}
go();
`);
  await build({ entryPoints: [f], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'webllm.mjs'), logLevel: 'error' });
  hasWebllm = true;
}

const waiters = new Map();
const disposeGates = new Map();
const releasedGates = new Set();
function waitForEvent(runId, evName, timeoutMs = 120_000) {
  const key = `${runId}:${evName}`;
  const errKey = `${runId}:error`;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { waiters.delete(key); waiters.delete(errKey); reject(new Error(`timeout waiting for ${key}`)); }, timeoutMs);
    waiters.set(key, (d) => { clearTimeout(timer); waiters.delete(key); waiters.delete(errKey); resolve(d); });
    waiters.set(errKey, (d) => { clearTimeout(timer); waiters.delete(key); waiters.delete(errKey); reject(new Error(d?.error || 'page error')); });
  });
}
function releaseDisposeGate(runId) {
  const fn = disposeGates.get(runId);
  if (fn) { disposeGates.delete(runId); fn(); }
  else { releasedGates.add(runId); }
}

const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url, 'http://127.0.0.1');
  const u = decodeURIComponent(urlObj.pathname);
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (u === '/wait-dispose') {
    const runId = urlObj.searchParams.get('runId') || '';
    if (releasedGates.delete(runId)) { res.writeHead(200); return res.end('go'); }
    disposeGates.set(runId, () => { res.writeHead(200); res.end('go'); });
    return;
  }
  if (u === '/event' && req.method === 'POST') {
    const runId = urlObj.searchParams.get('runId') || '';
    const ev = urlObj.searchParams.get('ev') || '';
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      res.writeHead(200); res.end('ok');
      const data = body ? JSON.parse(body) : {};
      const fn = waiters.get(`${runId}:${ev}`);
      if (fn) fn(data);
    });
    return;
  }
  let m = /^\/page\/(\w+)$/.exec(u);
  if (m) {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end(`<!doctype html><body><script type="module" src="/b/${m[1]}.mjs"></script></body>`);
  }
  if ((m = /^\/b\/([\w.]+)$/.exec(u))) {
    const f = path.join(tmp, m[1]);
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': 'application/javascript' });
    return fs.createReadStream(f).pipe(res);
  }
  if ((m = /^\/models\/([\w.-]+)$/.exec(u))) {
    const f = path.join(MODELS_SMALL, m[1]);
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    const st = fs.statSync(f);
    const hdr = { 'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes', ETag: `"${st.size}-${Math.floor(st.mtimeMs)}"` };
    if (req.method === 'HEAD') { res.writeHead(200, { ...hdr, 'Content-Length': st.size }); return res.end(); }
    const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
    if (!g) { res.writeHead(200, { ...hdr, 'Content-Length': st.size }); return fs.createReadStream(f).pipe(res); }
    const s = +g[1], e = g[2] ? Math.min(+g[2], st.size - 1) : st.size - 1;
    res.writeHead(206, { ...hdr, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 });
    return fs.createReadStream(f, { start: s, end: e }).pipe(res);
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

async function runSafariCase(arm, mode) {
  console.log(`\n=== SAFARI ${arm} | ${mode} (${CYCLES} cycles) ===`);
  await restartWebKitGpu();
  const caseRes = { arm, mode, cycles: [], abortedBy4GbGuard: false, error: null };
  try {
    for (let c = 1; c <= CYCLES; c++) {
      const runId = `${arm}-${mode}-c${c}-${Date.now()}`;
      const beforeLoad = sampleSafariGpu();
      check4GbGuard(beforeLoad);

      const pageUrl = `${BASE}/page/${arm}?mode=${mode}&runId=${runId}`;
      const loadedP = waitForEvent(runId, 'loaded', arm === 'webllm' && c === 1 ? 180_000 : 120_000);
      if (mode === 'reload_no_dispose' && c > 1) {
        reloadOwnSafariTab(BASE, pageUrl);
      } else {
        openSafariUrl(pageUrl);
      }
      const loadInfo = await loadedP;
      await sleep(800);
      const afterLoad = sampleSafariGpu();
      check4GbGuard(afterLoad);

      let afterDispose = null;
      if (mode === 'dispose_then_close') {
        const dispP = waitForEvent(runId, 'disposed', 30_000);
        releaseDisposeGate(runId);
        await dispP;
        await sleep(1000);
        afterDispose = sampleSafariGpu();
        check4GbGuard(afterDispose);
      }

      if (mode !== 'reload_no_dispose' || c === CYCLES) {
        closeOwnSafariTabs(BASE);
      }
      await sleep(1500);
      const afterClose = sampleSafariGpu();
      check4GbGuard(afterClose);

      let after30s = null;
      const doWait30 = WAIT30_MODE === 'every' || c === 1 || c === CYCLES;
      if (doWait30 && (mode !== 'reload_no_dispose' || c === CYCLES)) {
        await sleep(30_000);
        after30s = sampleSafariGpu();
        check4GbGuard(after30s);
      }
      const row = { cycle: c, loadMs: loadInfo.loadMs, modelCache: loadInfo.modelCache || null, beforeLoad, afterLoad, afterDispose, afterClose, after30s };
      caseRes.cycles.push(row);
      console.log(
        `  c${c} load=${loadInfo.loadMs}ms | before=${beforeLoad.memMiB}/${beforeLoad.cmprsMiB}M` +
        ` afterLoad=${afterLoad.memMiB}/${afterLoad.cmprsMiB}M` +
        (afterDispose ? ` afterDisp=${afterDispose.memMiB}/${afterDispose.cmprsMiB}M` : '') +
        ` afterClose=${afterClose.memMiB}/${afterClose.cmprsMiB}M` +
        (after30s ? ` after30s=${after30s.memMiB}/${after30s.cmprsMiB}M` : ''),
      );
    }
    const c1 = caseRes.cycles[0];
    const cN = caseRes.cycles[caseRes.cycles.length - 1];
    const startTotal = c1.beforeLoad.totalMiB;
    const endTotal = (cN.after30s || cN.afterClose).totalMiB;
    caseRes.summary = {
      startTotalMiB: startTotal,
      endTotalMiB: endTotal,
      netGrowthMiB: +(endTotal - startTotal).toFixed(1),
      growthPerCycleMiB: +((endTotal - startTotal) / CYCLES).toFixed(1),
      endMemMiB: (cN.after30s || cN.afterClose).memMiB,
      endCmprsMiB: (cN.after30s || cN.afterClose).cmprsMiB,
    };
    console.log(`  SUMMARY ${arm} ${mode}: start=${startTotal}M -> end=${endTotal}M (net +${caseRes.summary.netGrowthMiB}M, ${caseRes.summary.growthPerCycleMiB}M/cycle)`);
  } catch (err) {
    if (err?.is4GbGuard) caseRes.abortedBy4GbGuard = true;
    caseRes.error = String(err?.message || err);
    console.log(`  ERROR ${arm} ${mode}: ${caseRes.error}`);
  } finally {
    closeOwnSafariTabs(BASE);
    if (arm === 'keep_model') {
      try {
        const rid = `clear-${Date.now()}`;
        const p = waitForEvent(rid, 'cleared', 20_000);
        openSafariUrl(`${BASE}/page/keep_model?clear=1&runId=${rid}`);
        await p;
      } catch {}
      closeOwnSafariTabs(BASE);
    }
    await restartWebKitGpu();
  }
  return caseRes;
}

async function runChromeControl(arm) {
  console.log(`\n=== CHROME CONTROL ${arm} | dispose_then_close (${CYCLES} cycles) ===`);
  const pwEntry = process.env.PLAYWRIGHT_PATH
    ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
    : 'playwright';
  const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);
  const profileDir = path.join(tmp, `chrome-${arm}`);
  const profileTag = path.basename(profileDir);
  const ctx = await chromium.launchPersistentContext(profileDir, {
    executablePath: CHROME,
    headless: false,
    args: ['--enable-unsafe-webgpu', '--no-first-run'],
  });
  const caseRes = { browser: 'chrome', arm, mode: 'dispose_then_close', cycles: [], error: null };
  try {
    for (let c = 1; c <= CYCLES; c++) {
      const gpuPid = getChromeGpuPid(profileTag);
      const beforeLoad = readTopMem(gpuPid);
      const runId = `chrome-${arm}-c${c}-${Date.now()}`;
      const page = await ctx.newPage();
      const loadedP = waitForEvent(runId, 'loaded', 60_000);
      await page.goto(`${BASE}/page/${arm}?mode=dispose_then_close&runId=${runId}`);
      const loadInfo = await loadedP;
      await sleep(500);
      const afterLoad = readTopMem(getChromeGpuPid(profileTag));

      const dispP = waitForEvent(runId, 'disposed', 30_000);
      releaseDisposeGate(runId);
      await dispP;
      await sleep(800);
      const afterDispose = readTopMem(getChromeGpuPid(profileTag));

      await page.close();
      await sleep(1500);
      const afterClose = readTopMem(getChromeGpuPid(profileTag));

      let after30s = null;
      if (WAIT30_MODE === 'every' || c === 1 || c === CYCLES) {
        await sleep(30_000);
        after30s = readTopMem(getChromeGpuPid(profileTag));
      }
      caseRes.cycles.push({ cycle: c, loadMs: loadInfo.loadMs, beforeLoad, afterLoad, afterDispose, afterClose, after30s });
      console.log(
        `  c${c} load=${loadInfo.loadMs}ms | before=${beforeLoad.memMiB}/${beforeLoad.cmprsMiB}M` +
        ` afterLoad=${afterLoad.memMiB}/${afterLoad.cmprsMiB}M` +
        ` afterDisp=${afterDispose.memMiB}/${afterDispose.cmprsMiB}M` +
        ` afterClose=${afterClose.memMiB}/${afterClose.cmprsMiB}M` +
        (after30s ? ` after30s=${after30s.memMiB}/${after30s.cmprsMiB}M` : ''),
      );
    }
    const c1 = caseRes.cycles[0];
    const cN = caseRes.cycles[caseRes.cycles.length - 1];
    const startTotal = c1.beforeLoad.totalMiB;
    const endTotal = (cN.after30s || cN.afterClose).totalMiB;
    caseRes.summary = {
      startTotalMiB: startTotal,
      endTotalMiB: endTotal,
      netGrowthMiB: +(endTotal - startTotal).toFixed(1),
      growthPerCycleMiB: +((endTotal - startTotal) / CYCLES).toFixed(1),
    };
  } catch (err) {
    caseRes.error = String(err?.message || err);
  } finally {
    await ctx.close();
  }
  return caseRes;
}

const results = {
  script: 'scripts/bench-safari-gpu-mem.mjs',
  model: SMOL_FILE,
  entry052Sha256: sha(ENTRY_052),
  entryKeepSha256: sha(ENTRY_KEEP),
  cycles: CYCLES,
  wait30Mode: WAIT30_MODE,
  testedAt: new Date().toISOString(),
  safari: {},
  chrome: {},
};

const MODES = ['dispose_then_close', 'close_no_dispose', 'reload_no_dispose'];
for (const arm of ['v052', 'webllm', 'keep_model']) {
  if (!ARMS_FILTER.includes(arm)) continue;
  if (arm === 'webllm' && !hasWebllm) continue;
  results.safari[arm] = {};
  for (const mode of MODES) {
    results.safari[arm][mode] = await runSafariCase(arm, mode);
    fs.writeFileSync(OUT, JSON.stringify(results, null, 2) + '\n');
  }
}

if (ARMS_FILTER.includes('chrome')) {
  results.chrome.v052 = await runChromeControl('v052');
  results.chrome.keep_model = await runChromeControl('keep_model');
  fs.writeFileSync(OUT, JSON.stringify(results, null, 2) + '\n');
}

server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
console.log('\nWROTE', OUT);
process.exit(0);
