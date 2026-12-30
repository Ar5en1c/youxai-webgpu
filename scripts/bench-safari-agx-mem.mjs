// SPDX-License-Identifier: Apache-2.0
// Measures Apple Silicon AGXAccelerator hardware GPU memory (`"In use system memory"` and `"Alloc system memory"` from ioreg)
// across Safari load/dispose/close/abort/quota cycles on SmolLM2-360M and Qwen3.5-4B.
//
// Cases:
//   0. Gauge proof: SmolLM2-360M load in Safari must raise AGX "In use system memory" by >= 150 MiB, else abort immediately.
//   1. 0.5.2 final, SmolLM2-360M, 5 cycles: dispose_then_close, close_no_dispose, plus WebLLM 0.2.89 close_no_dispose control.
//   2. 0.5.2 final, Qwen3.5-4B, 2 cycles: dispose_then_close, close_no_dispose.
//   3. Unhappy paths (2 cycles each):
//      - 0.5.2 Qwen3.5-4B close tab halfway (~1.2 GB uploaded)
//      - 0.5.2 Qwen3.5-4B abort halfway (~1.2 GB uploaded)
//      - feat/keep-model Qwen3.5-4B synthetic mid-load STORAGE_QUOTA (~1.2 GB uploaded, no disk fill)
//
// Safety rules:
//   - Never quits Safari or closes unrelated tabs (only closes tabs starting with this script's 127.0.0.1 URL).
//   - Stops immediately if AGX "In use" stays > 4096 MiB above case baseline after a close.
//   - Restarts com.apple.WebKit.GPU via SIGTERM after every case.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execFileSync, execSync } from 'node:child_process';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const ENTRY_052 = path.resolve(arg('entry-052', 'dist/pkg/decoder/index.js'));
const ENTRY_KEEP = path.resolve(arg('entry-keep', 'dist/pkg/decoder/index.js'));
const WEBLLM_PKG = arg('webllm-pkg', '');
const MODELS_SMALL = path.resolve(arg('models-small', 'models'));
const MODELS_BIG = path.resolve(arg('models-big', 'models_big'));
const OUT = path.resolve(arg('out', 'safari_agx_mem_check.json'));
const MAX_LEAK_MIB = 4096;

const sha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const SMOL_FILE = 'SmolLM2-360M-Instruct-Q4_0.gguf';
const Q4B_FILE = 'Qwen3.5-4B-Q4_K_M.gguf';
const PROMPT = 'The quick brown fox jumps over the lazy dog. Continue:';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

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

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running; never measure AGXAccelerator next to another model');
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-agx-'));

async function buildEngineBundle(name, entryPath) {
  const f = path.join(tmp, `${name}.entry.mjs`);
  fs.writeFileSync(f, `
import * as dec from ${JSON.stringify(entryPath)};
const p = new URLSearchParams(location.search);
const mode = p.get('mode') || 'dispose_then_close';
const modelUrl = p.get('model') || '/small/${SMOL_FILE}';
const runId = p.get('runId') || '0';
const clearOnly = p.get('clear') === '1';
const post = (ev, data) => fetch('/event?runId=' + encodeURIComponent(runId) + '&ev=' + encodeURIComponent(ev), {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data || {}),
});

// Synthetic mid-load QuotaExceededError injector for OPFS Worker writes (~1.2 GB into 4B load, without filling disk).
if (mode === 'quota_mid_load' && typeof Worker !== 'undefined') {
  const OrigWorker = window.Worker;
  let bytesSeen = 0;
  let tripped = false;
  window.Worker = class QuotaProxyWorker extends OrigWorker {
    postMessage(msg, transfer) {
      if (msg && msg.op === 'write') {
        bytesSeen += (msg.byteLength || 0);
        if (bytesSeen >= (1200 << 20)) {
          if (!tripped) {
            tripped = true;
            void post('halfway', { bytesSeen });
          }
          setTimeout(() => {
            if (typeof this.onmessage === 'function') {
              this.onmessage({ data: { id: msg.id, ok: false, name: 'QuotaExceededError', message: 'Synthetic mid-load QuotaExceededError' } });
            }
          }, 80);
          return;
        }
      }
      return super.postMessage(msg, transfer);
    }
  };
}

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
    const ac = new AbortController();
    let halfwaySent = false;
    const opts = { maxContext: 2048, signal: ac.signal };
    if (mode === 'quota_mid_load') {
      opts.cache = { mode: 'opfs', revision: 'quota-test-' + runId };
    }
    if (mode === 'close_halfway' || mode === 'abort_halfway') {
      opts.onProgress = (pr) => {
        if (!halfwaySent && typeof pr.loaded === 'number' && pr.loaded >= (1200 << 20)) {
          halfwaySent = true;
          if (mode === 'close_halfway') {
            void post('halfway', { loaded: pr.loaded, total: pr.total });
          } else {
            void post('halfway', { loaded: pr.loaded, total: pr.total }).then(() => {
              setTimeout(() => ac.abort(new Error('intentional-mid-4b-abort')), 60);
            });
          }
        }
      };
    }
    const t0 = performance.now();
    const eng = await dec.loadGguf(modelUrl, opts);
    const loadMs = +(performance.now() - t0).toFixed(1);
    const ids = eng.tok.encodeRawPrompt(${JSON.stringify(PROMPT)});
    let nt = 0;
    for await (const _ of eng.generateIds(ids, { maxNewTokens: 8 })) nt++;
    window.__eng = eng;
    await post('loaded', { loadMs, nt, tier: eng.adapterInfo?.tier, vram: eng.vramReport?.() });
    if (mode === 'dispose_then_close') {
      await fetch('/wait-dispose?runId=' + encodeURIComponent(runId));
      eng.dispose();
      window.__eng = null;
      await post('disposed', { ok: true });
    }
  } catch (err) {
    const msg = (err?.code ? '[' + err.code + '] ' : '') + (err?.name ? err.name + ': ' : '') + (err?.message || String(err));
    await post('failed', { code: err?.code || null, error: msg });
  }
}
go();
`);
  await build({ entryPoints: [f], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, `${name}.mjs`), logLevel: 'error' });
}

await buildEngineBundle('v052', ENTRY_052);
await buildEngineBundle('keep_model', ENTRY_KEEP);

let hasWebllm = false;
if (WEBLLM_PKG && fs.existsSync(WEBLLM_PKG)) {
  const f = path.join(tmp, 'webllm.entry.mjs');
  fs.writeFileSync(f, `
import * as webllm from ${JSON.stringify(WEBLLM_PKG)};
const p = new URLSearchParams(location.search);
const runId = p.get('runId') || '0';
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
  } catch (err) {
    const msg = (err?.name ? err.name + ': ' : '') + (err?.message || String(err));
    await post('failed', { error: msg });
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
function addWaiter(key, fn) {
  let set = waiters.get(key);
  if (!set) { set = new Set(); waiters.set(key, set); }
  set.add(fn);
}
function delWaiter(key, fn) {
  const set = waiters.get(key);
  if (!set) return;
  set.delete(fn);
  if (set.size === 0) waiters.delete(key);
}
function waitForEvent(runId, evNames, timeoutMs = 180_000) {
  const names = Array.isArray(evNames) ? evNames : [evNames];
  return new Promise((resolve, reject) => {
    const entries = [];
    const cleanup = () => { for (const [k, f] of entries) delWaiter(k, f); };
    const timer = setTimeout(() => { cleanup(); reject(new Error(`timeout waiting for ${runId}:${names.join('|')}`)); }, timeoutMs);
    for (const n of names) {
      const fn = (d) => { clearTimeout(timer); cleanup(); resolve({ ev: n, data: d }); };
      entries.push([`${runId}:${n}`, fn]);
      addWaiter(`${runId}:${n}`, fn);
    }
    if (!names.includes('failed')) {
      const fn = (d) => { clearTimeout(timer); cleanup(); reject(new Error(d?.error || 'page failed')); };
      entries.push([`${runId}:failed`, fn]);
      addWaiter(`${runId}:failed`, fn);
    }
  });
}
function releaseDisposeGate(runId) {
  const fn = disposeGates.get(runId);
  if (fn) { disposeGates.delete(runId); fn(); }
  else releasedGates.add(runId);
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
      const set = waiters.get(`${runId}:${ev}`);
      if (set) { for (const fn of [...set]) fn(data); }
    });
    return;
  }
  let m = /^\/page\/(\w+)$/.exec(u);
  if (m) { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(`<!doctype html><body><script type="module" src="/b/${m[1]}.mjs"></script></body>`); }
  if ((m = /^\/b\/([\w.]+)$/.exec(u))) {
    const f = path.join(tmp, m[1]);
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': 'application/javascript' });
    return fs.createReadStream(f).pipe(res);
  }
  if ((m = /^\/(small|big)\/([\w.-]+)$/.exec(u))) {
    const f = path.join(m[1] === 'small' ? MODELS_SMALL : MODELS_BIG, m[2]);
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

async function runCase(label, { arm, modelPath, mode, cycles, requireMinRiseMiB = 0 }) {
  console.log(`\n=== ${label} (${cycles} cycles) ===`);
  await restartWebKitGpu();
  const caseStart = sampleAgx();
  const out = { label, arm, modelPath, mode, cyclesCount: cycles, caseStart, cycles: [], abortedBy4GbGuard: false, error: null };
  try {
    for (let c = 1; c <= cycles; c++) {
      const runId = `${arm}-${mode}-c${c}-${Date.now()}`;
      const beforeLoad = sampleAgx();
      const url = `${BASE}/page/${arm}?mode=${encodeURIComponent(mode)}&model=${encodeURIComponent(modelPath)}&runId=${encodeURIComponent(runId)}`;

      let afterLoad = null;
      let afterDispose = null;
      let eventDetail = null;

      if (mode === 'close_halfway') {
        const hwP = waitForEvent(runId, ['halfway', 'loaded'], 120_000);
        openSafariUrl(url);
        const ev = await hwP;
        eventDetail = ev;
        afterLoad = sampleAgx();
        closeOwnSafariTabs(BASE);
      } else if (mode === 'abort_halfway' || mode === 'quota_mid_load') {
        const hwP = waitForEvent(runId, ['halfway', 'failed', 'loaded'], 120_000);
        const failP = waitForEvent(runId, ['failed', 'loaded'], 120_000);
        openSafariUrl(url);
        const hw = await hwP;
        afterLoad = sampleAgx(); // peak mid-load right before abort/quota fires
        const ev = hw.ev === 'halfway' ? await failP : hw;
        eventDetail = ev;
        await sleep(500);
        afterDispose = sampleAgx(); // right after loadGguf rejected (before closing tab)
        closeOwnSafariTabs(BASE);
      } else {
        const loadP = waitForEvent(runId, 'loaded', arm === 'webllm' && c === 1 ? 180_000 : 120_000);
        openSafariUrl(url);
        const ev = await loadP;
        eventDetail = ev.data;
        await sleep(600);
        afterLoad = sampleAgx();

        if (mode === 'dispose_then_close') {
          const dispP = waitForEvent(runId, 'disposed', 30_000);
          releaseDisposeGate(runId);
          await dispP;
          await sleep(800);
          afterDispose = sampleAgx();
        }
        closeOwnSafariTabs(BASE);
      }

      await sleep(5000);
      const after5s = sampleAgx();
      if (after5s.inUseMiB - caseStart.inUseMiB > MAX_LEAK_MIB) {
        out.abortedBy4GbGuard = true;
        out.cycles.push({ cycle: c, beforeLoad, afterLoad, afterDispose, after5s, after30s: null, eventDetail });
        throw new Error(`4 GB guard hit at after5s: +${(after5s.inUseMiB - caseStart.inUseMiB).toFixed(1)} MiB above case start`);
      }

      await sleep(25_000);
      const after30s = sampleAgx();
      if (after30s.inUseMiB - caseStart.inUseMiB > MAX_LEAK_MIB) {
        out.abortedBy4GbGuard = true;
        out.cycles.push({ cycle: c, beforeLoad, afterLoad, afterDispose, after5s, after30s, eventDetail });
        throw new Error(`4 GB guard hit at after30s: +${(after30s.inUseMiB - caseStart.inUseMiB).toFixed(1)} MiB above case start`);
      }

      const riseInUse = +(afterLoad.inUseMiB - beforeLoad.inUseMiB).toFixed(1);
      if (c === 1 && requireMinRiseMiB > 0 && riseInUse < requireMinRiseMiB) {
        out.cycles.push({ cycle: c, beforeLoad, afterLoad, afterDispose, after5s, after30s, riseInUseMiB: riseInUse, left30sVsBeforeMiB: +(after30s.inUseMiB - beforeLoad.inUseMiB).toFixed(1), eventDetail });
        throw Object.assign(new Error(`Gauge proof failed on c1: rise=${riseInUse} MiB (< ${requireMinRiseMiB} MiB)`), { isGaugeFail: true });
      }
      const left30s = +(after30s.inUseMiB - beforeLoad.inUseMiB).toFixed(1);
      out.cycles.push({ cycle: c, beforeLoad, afterLoad, afterDispose, after5s, after30s, riseInUseMiB: riseInUse, left30sVsBeforeMiB: left30s, eventDetail });
      console.log(
        `  c${c} | before=${beforeLoad.inUseMiB}M afterLoad=${afterLoad.inUseMiB}M (rise ${riseInUse >= 0 ? '+' : ''}${riseInUse}M)` +
        (afterDispose ? ` afterDisp=${afterDispose.inUseMiB}M` : '') +
        ` after5s=${after5s.inUseMiB}M after30s=${after30s.inUseMiB}M (left ${left30s >= 0 ? '+' : ''}${left30s}M)` +
        (mode === 'quota_mid_load' || mode === 'abort_halfway' ? ` [${eventDetail?.data?.code || eventDetail?.data?.error || eventDetail?.ev}]` : ''),
      );
    }

    const first = out.cycles[0];
    const last = out.cycles[out.cycles.length - 1];
    const netLeftInUse = +(last.after30s.inUseMiB - caseStart.inUseMiB).toFixed(1);
    const netLeftAlloc = +(last.after30s.allocMiB - caseStart.allocMiB).toFixed(1);
    const medRise = out.cycles.map((x) => x.riseInUseMiB).sort((a, b) => a - b)[out.cycles.length >> 1];
    out.summary = {
      caseStartInUseMiB: caseStart.inUseMiB,
      endAfter30sInUseMiB: last.after30s.inUseMiB,
      medianRiseOnLoadMiB: medRise,
      netLeft30sInUseMiB: netLeftInUse,
      leftPerCycleMiB: +(netLeftInUse / cycles).toFixed(1),
      netLeft30sAllocMiB: netLeftAlloc,
      firstCycleRiseMiB: first.riseInUseMiB,
    };
    console.log(`  SUMMARY ${label}: rise=${medRise}M | netLeft30s=${netLeftInUse >= 0 ? '+' : ''}${netLeftInUse}M (${out.summary.leftPerCycleMiB}M/cycle) | allocDelta=${netLeftAlloc >= 0 ? '+' : ''}${netLeftAlloc}M`);
  } catch (err) {
    out.error = String(err?.message || err);
    console.log(`  ERROR ${label}: ${out.error}`);
  } finally {
    closeOwnSafariTabs(BASE);
    if (arm === 'keep_model') {
      try {
        const rid = `clr-${Date.now()}`;
        const p = waitForEvent(rid, 'cleared', 20_000);
        openSafariUrl(`${BASE}/page/keep_model?clear=1&runId=${rid}`);
        await p;
      } catch {}
      closeOwnSafariTabs(BASE);
    }
    await restartWebKitGpu();
  }
  return out;
}

const receipt = {
  script: 'scripts/bench-safari-agx-mem.mjs',
  entry052Sha256: sha(ENTRY_052),
  entryKeepSha256: sha(ENTRY_KEEP),
  testedAt: new Date().toISOString(),
  gaugeProof: null,
  cases: {},
};

// Step 0: Prove the gauge first on SmolLM2-360M (stops right after c1 if AGX rise < 150 MiB)
const proofCase = await runCase('0+1a. Gauge proof + 0.5.2 SmolLM2 dispose_then_close', {
  arm: 'v052', modelPath: `/small/${SMOL_FILE}`, mode: 'dispose_then_close', cycles: 5, requireMinRiseMiB: 150,
});
receipt.cases['v052_smol_dispose_close'] = proofCase;
const c1Rise = proofCase.cycles[0]?.riseInUseMiB ?? 0;
receipt.gaugeProof = { firstLoadRiseMiB: c1Rise, passed: c1Rise >= 150 };
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');

if (!receipt.gaugeProof.passed) {
  console.error(`GAUGE PROOF FAILED: SmolLM2-360M rose AGX In use by only ${c1Rise} MiB (< 150 MiB). Stopping.`);
  server.closeAllConnections?.(); server.close(); fs.rmSync(tmp, { recursive: true, force: true });
  process.exit(2);
}

// Step 1 remaining: 0.5.2 SmolLM2 close_no_dispose + WebLLM close_no_dispose control
receipt.cases['v052_smol_close_no_dispose'] = await runCase('1b. 0.5.2 SmolLM2 close_no_dispose', {
  arm: 'v052', modelPath: `/small/${SMOL_FILE}`, mode: 'close_no_dispose', cycles: 5,
});
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');

if (hasWebllm) {
  receipt.cases['webllm_smol_close_no_dispose'] = await runCase('1c. WebLLM SmolLM2 close_no_dispose', {
    arm: 'webllm', modelPath: '', mode: 'close_no_dispose', cycles: 5,
  });
  fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');
}

// Step 2: 0.5.2 Qwen3.5-4B, 2 cycles, both ways
receipt.cases['v052_4b_dispose_close'] = await runCase('2a. 0.5.2 Qwen3.5-4B dispose_then_close', {
  arm: 'v052', modelPath: `/big/${Q4B_FILE}`, mode: 'dispose_then_close', cycles: 2,
});
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');

receipt.cases['v052_4b_close_no_dispose'] = await runCase('2b. 0.5.2 Qwen3.5-4B close_no_dispose', {
  arm: 'v052', modelPath: `/big/${Q4B_FILE}`, mode: 'close_no_dispose', cycles: 2,
});
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');

// Step 3: Unhappy paths (2 cycles each)
receipt.cases['v052_4b_close_halfway'] = await runCase('3a. 0.5.2 Qwen3.5-4B close tab halfway', {
  arm: 'v052', modelPath: `/big/${Q4B_FILE}`, mode: 'close_halfway', cycles: 2,
});
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');

receipt.cases['v052_4b_abort_halfway'] = await runCase('3b. 0.5.2 Qwen3.5-4B abort halfway', {
  arm: 'v052', modelPath: `/big/${Q4B_FILE}`, mode: 'abort_halfway', cycles: 2,
});
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');

receipt.cases['keep_model_4b_quota_mid_load'] = await runCase('3c. feat/keep-model Qwen3.5-4B mid-load STORAGE_QUOTA', {
  arm: 'keep_model', modelPath: `/big/${Q4B_FILE}`, mode: 'quota_mid_load', cycles: 2,
});
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');

server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
console.log('\nWROTE', OUT);
process.exit(0);
