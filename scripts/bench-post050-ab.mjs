// SPDX-License-Identifier: Apache-2.0
// Same-run balanced alternating A/B benchmark (AB, BA, AB, BA across 4 rounds) across the 4 race Q4_0 models and 2 prompts (short / long).
// Compares a base build/options against a candidate build/options in one Chrome process, 4 alternating rounds,
// with warmup matching race.mjs and exact token-ID + text checks.
//
// Usage:
//   node scripts/bench-post050-ab.mjs \
//     --models-dir /path/to/models \
//     --prompts /path/to/prompts.json \
//     --base /path/to/base/dist/pkg/decoder/index.js \
//     --cand ./dist/pkg/decoder/index.js \
//     --base-ver 0.5.0 --base-sha <sha256> \
//     --cand-ver 0.5.1-rc.2 --cand-sha <sha256> \
//     --out /path/to/out.json \
//     [--base-opts '{}'] [--cand-opts '{}'] [--models smollm2-360m,qwen3-0.6b,qwen3.5-0.8b,llama-3.2-1b] \
//     [--rounds 4] [--trials 3] [--tokens 128] [--quality]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const flag = (k) => process.argv.includes('--' + k);
const inferPkgVer = (entry) => {
  let dir = path.dirname(path.resolve(entry));
  for (let i = 0; i < 5; i++) {
    const p = path.join(dir, 'package.json');
    if (fs.existsSync(p)) { try { return JSON.parse(fs.readFileSync(p, 'utf8')).version || null; } catch {} }
    dir = path.dirname(dir);
  }
  return null;
};

const MODELS_DIR = path.resolve(arg('models-dir', 'models'));
const PROMPTS_FILE = path.resolve(arg('prompts', 'prompts.json'));
const BASE_ENTRY = path.resolve(arg('base', 'dist/pkg/decoder/index.js'));
const CAND_ENTRY = path.resolve(arg('cand', 'dist/pkg/decoder/index.js'));
const BASE_PKG_VERSION = arg('base-ver', inferPkgVer(BASE_ENTRY));
const BASE_PKG_SHA256 = arg('base-sha', null);
const CAND_PKG_VERSION = arg('cand-ver', inferPkgVer(CAND_ENTRY));
const CAND_PKG_SHA256 = arg('cand-sha', null);
const fileSha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const BASE_ENTRY_SHA256 = fileSha(BASE_ENTRY);
const CAND_ENTRY_SHA256 = fileSha(CAND_ENTRY);
const BASE_OPTS = JSON.parse(arg('base-opts', '{}'));
const CAND_OPTS = JSON.parse(arg('cand-opts', '{}'));
const OUT = path.resolve(arg('out', 'ab_result.json'));
const ROUNDS = +arg('rounds', 4);
const TRIALS = +arg('trials', 3);
const NEW = +arg('tokens', 128);
const QUALITY = flag('quality');
const ALLOW_LLAMA = flag('allow-llama');
const CTX = +arg('ctx', 2048);
const CHROME = arg('chrome', process.platform === 'win32'
  ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
  : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');

const ALL_MODELS = [
  { key: 'smollm2-360m', file: 'SmolLM2-360M-Instruct-Q4_0.gguf' },
  { key: 'smollm2-360m-q4km', file: 'SmolLM2-360M-Instruct-Q4_K_M.gguf' },
  { key: 'qwen3-0.6b', file: 'Qwen3-0.6B-Q4_0.gguf' },
  { key: 'qwen3-0.6b-q4km', file: 'Qwen3-0.6B-Q4_K_M.gguf' },
  { key: 'qwen3.5-0.8b', file: 'Qwen3.5-0.8B-Q4_0.gguf' },
  { key: 'qwen3.5-0.8b-q4km', file: 'Qwen3.5-0.8B-Q4_K_M.gguf' },
  { key: 'llama-3.2-1b', file: 'Llama-3.2-1B-Instruct-Q4_0.gguf' },
  { key: 'llama-3.2-1b-q4km', file: 'Llama-3.2-1B-Instruct-Q4_K_M.gguf' },
];
const MODEL_FILTER = arg('models', '');
const MODELS = ALL_MODELS.filter((m) => !MODEL_FILTER || MODEL_FILTER.split(',').includes(m.key));
const PROMPTS = JSON.parse(fs.readFileSync(PROMPTS_FILE, 'utf8')).prompts;

const med = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const k = s.length >> 1;
  return s.length ? (s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2) : null;
};
const llamaCheck = () => {
  if (process.platform === 'win32') return '';
  try { return execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim(); } catch { return ''; }
};

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'post050-ab-'));
const makeBundle = async (name, entryPath) => {
  const entry = path.join(tmp, `${name}.entry.mjs`);
  fs.writeFileSync(entry, `
import * as dec from ${JSON.stringify(entryPath)};
const all = async (run, prompts, trials, n) => {
  await run('Say hi.', 8);
  const o = {};
  for (const k of Object.keys(prompts)) {
    await run(prompts[k], 8);
    o[k] = [];
    for (let i = 0; i < trials; i++) o[k].push(await run(prompts[k], n));
  }
  return o;
};
window.go = async ({ model, prompts, trials, n, opts, quality }) => {
  const t0 = performance.now();
  const eng = await dec.loadGguf(model, { maxContext: ${CTX}, ...opts });
  const loadMs = performance.now() - t0;
  const run = async (text, tokens) => {
    eng.reset();
    const s0 = performance.now();
    const ids = eng.tok.encodeRawPrompt(text);
    let a = 0, b = 0;
    const out = [];
    for await (const ch of eng.generateIds(ids, { maxNewTokens: tokens })) {
      b = performance.now();
      if (!a) a = b;
      out.push(ch.token);
    }
    return {
      pt: ids.length,
      nt: out.length,
      ttft: a - s0,
      tps: out.length > 1 ? (out.length - 1) * 1000 / (b - a) : 0,
      ids: out,
      text: eng.tok.decode(out),
    };
  };
  const runs = await all(run, prompts, trials, n);
  let logits = null;
  if (quality) {
    logits = {};
    for (const k of Object.keys(prompts)) {
      eng.reset();
      const ids = eng.tok.encodeRawPrompt(prompts[k]);
      await eng.prefill(ids);
      const v = await eng.readLogits();
      // Keep top-32 indices/values plus full Float32Array sent as base64? No, keep full logits in memory via Array.from?
      // 248K floats is ~1 MB; encode as base64 of Float32Array for fast exact transfer to Node.
      const bytes = new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
      let bin = '';
      for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      logits[k] = { vocab: v.length, b64: btoa(bin) };
    }
  }
  const e = eng.deviceErrors();
  const stats = eng.bufferStats ? eng.bufferStats() : null;
  const tier = eng.adapterInfo ? eng.adapterInfo.tier : null;
  const adapter = eng.adapterInfo || null;
  eng.dispose();
  return { loadMs, runs, logits, tier, adapter, stats, gpuErrors: e.errors.length, lost: e.lostReason || null };
};
window.__ready = true;
`);
  await build({
    entryPoints: [entry],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    outfile: path.join(tmp, `${name}.mjs`),
    logLevel: 'error',
  });
};

await makeBundle('base', BASE_ENTRY);
await makeBundle('cand', CAND_ENTRY);

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  let m = /^\/page\/(\w+)$/.exec(u);
  if (m) {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end(`<!doctype html><body><script type="module" src="/b/${m[1]}.mjs"></script></body>`);
  }
  const f = (m = /^\/b\/([\w.]+)$/.exec(u))
    ? path.join(tmp, m[1])
    : (m = /^\/models\/([\w.-]+)$/.exec(u))
      ? path.join(MODELS_DIR, m[1])
      : null;
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  const size = fs.statSync(f).size;
  const h = {
    'Content-Type': u.startsWith('/b/') ? 'application/javascript' : 'application/octet-stream',
    'Accept-Ranges': 'bytes',
  };
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (g) {
    const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
    return fs.createReadStream(f, { start: a, end: b }).pipe(res);
  }
  res.writeHead(200, { ...h, 'Content-Length': size });
  fs.createReadStream(f).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

const llamaStart = llamaCheck();
if (llamaStart && !ALLOW_LLAMA) {
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
  throw Error(`llama-server is running (PID ${llamaStart}); stop it before M1 benchmarks or pass --allow-llama`);
}
const browser = await chromium.launch({
  executablePath: CHROME,
  headless: false,
  args: ['--enable-unsafe-webgpu', '--no-first-run'],
});

function decodeF32(b64) {
  const buf = Buffer.from(b64, 'base64');
  return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
}
function compareLogits(a, b) {
  let maxAbs = 0, sumSq = 0, maxA = -Infinity, maxB = -Infinity, argA = 0, argB = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    const d = Math.abs(x - y);
    if (d > maxAbs) maxAbs = d;
    sumSq += d * d;
    if (x > maxA) { maxA = x; argA = i; }
    if (y > maxB) { maxB = y; argB = i; }
  }
  // KL(P_a || P_b) in nats
  let zA = 0, zB = 0;
  for (let i = 0; i < a.length; i++) { zA += Math.exp(a[i] - maxA); zB += Math.exp(b[i] - maxB); }
  const lZA = Math.log(zA), lZB = Math.log(zB);
  let kl = 0;
  for (let i = 0; i < a.length; i++) {
    const la = a[i] - maxA - lZA;
    const lb = b[i] - maxB - lZB;
    const pa = Math.exp(la);
    if (pa > 1e-12) kl += pa * (la - lb);
  }
  const top5 = (arr) => {
    const idx = [];
    for (let i = 0; i < arr.length; i++) {
      if (idx.length < 5 || arr[i] > arr[idx[idx.length - 1]]) {
        idx.push(i);
        idx.sort((u, v) => arr[v] - arr[u]);
        if (idx.length > 5) idx.pop();
      }
    }
    return idx;
  };
  const t5a = top5(a), t5b = new Set(top5(b));
  const top5Overlap = t5a.filter((x) => t5b.has(x)).length;
  return {
    maxAbsDiff: +maxAbs.toFixed(6),
    rmse: +Math.sqrt(sumSq / a.length).toFixed(6),
    klNats: +kl.toFixed(6),
    top1Match: argA === argB,
    argA, argB,
    top5Overlap,
  };
}

const results = {};
const logitsStore = {};
for (const m of MODELS) results[m.key] = { base: [], cand: [] };

for (let round = 0; round < ROUNDS; round++) {
  for (const m of MODELS) {
    const order = round % 2 === 0 ? ['base', 'cand'] : ['cand', 'base'];
    for (const arm of order) {
      const ctx = await browser.newContext();
      const page = await ctx.newPage();
      const pageErrors = [], consoleErrors = [];
      page.on('pageerror', (e) => pageErrors.push(String(e)));
      page.on('console', (msg) => { if (msg.type() === 'error') consoleErrors.push(msg.text()); });
      await page.goto(`${BASE_URL}/page/${arm}`);
      await page.waitForFunction(() => window.__ready === true);
      const wantQuality = QUALITY && round === 0;
      const r = await page.evaluate(
        (args) => window.go(args),
        {
          model: `${BASE_URL}/models/${m.file}`,
          prompts: PROMPTS,
          trials: TRIALS,
          n: NEW,
          opts: arm === 'base' ? BASE_OPTS : CAND_OPTS,
          quality: wantQuality,
        },
      );
      if (wantQuality && r.logits) {
        logitsStore[m.key] ??= {};
        logitsStore[m.key][arm] = r.logits;
        delete r.logits;
      }
      results[m.key][arm].push({ round, order, pageErrors, consoleErrors, ...r });
      await ctx.close();
      const s = r.runs.short, l = r.runs.long;
      console.log(
        `r${round + 1} ${m.key.padEnd(13)} ${arm.padEnd(4)} ` +
        `short: ${med(s.map((x) => x.ttft)).toFixed(1).padStart(6)}ms ${med(s.map((x) => x.tps)).toFixed(1).padStart(6)}t/s | ` +
        `long: ${med(l.map((x) => x.ttft)).toFixed(1).padStart(7)}ms ${med(l.map((x) => x.tps)).toFixed(1).padStart(6)}t/s | ` +
        `load=${r.loadMs.toFixed(0)}ms err=${r.gpuErrors + pageErrors.length + consoleErrors.length}`
      );
    }
  }
}

await browser.close();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });

const summary = {};
let allExact = true;
let maxGainPct = -Infinity;
let worstLossPct = Infinity;

for (const m of MODELS) {
  const bLoad = med(results[m.key].base.map((r) => r.loadMs));
  const cLoad = med(results[m.key].cand.map((r) => r.loadMs));
  summary[m.key] = {
    baseLoadMs: +bLoad.toFixed(1),
    candLoadMs: +cLoad.toFixed(1),
    loadSpeedup: +(bLoad / cLoad).toFixed(2),
  };
  for (const pk of Object.keys(PROMPTS)) {
    const bRounds = results[m.key].base.map((r) => r.runs[pk]);
    const cRounds = results[m.key].cand.map((r) => r.runs[pk]);
    const bTtft = med(bRounds.map((tr) => med(tr.map((x) => x.ttft))));
    const cTtft = med(cRounds.map((tr) => med(tr.map((x) => x.ttft))));
    const bTps = med(bRounds.map((tr) => med(tr.map((x) => x.tps))));
    const cTps = med(cRounds.map((tr) => med(tr.map((x) => x.tps))));
    // Speed gain %: positive means faster for BOTH ttft (bTtft/cTtft - 1) and tps (cTps/bTps - 1)
    const ttftSpeedPct = (bTtft / cTtft - 1) * 100;
    const ttftTimePct = (cTtft / bTtft - 1) * 100;
    const tpsGainPct = (cTps / bTps - 1) * 100;
    const baseText = bRounds[0][0].text;
    const candText = cRounds[0][0].text;
    const baseIds = bRounds[0][0].ids;
    const candIds = cRounds[0][0].ids;
    const idsExact = JSON.stringify(baseIds) === JSON.stringify(candIds)
      && bRounds.every((tr) => tr.every((x) => JSON.stringify(x.ids) === JSON.stringify(baseIds)))
      && cRounds.every((tr) => tr.every((x) => JSON.stringify(x.ids) === JSON.stringify(candIds)));
    const textExact = idsExact && baseText === candText && bRounds.every((tr) => tr.every((x) => x.text === baseText)) && cRounds.every((tr) => tr.every((x) => x.text === candText));
    let firstDiffTok = -1;
    let tokMatches = 0;
    for (let i = 0; i < Math.min(baseIds.length, candIds.length); i++) {
      if (baseIds[i] === candIds[i]) tokMatches++;
      else if (firstDiffTok === -1) firstDiffTok = i;
    }
    if (!textExact) allExact = false;
    maxGainPct = Math.max(maxGainPct, ttftSpeedPct, tpsGainPct);
    worstLossPct = Math.min(worstLossPct, ttftSpeedPct, tpsGainPct);
    let logitDiff = null;
    if (QUALITY && logitsStore[m.key]?.base?.[pk] && logitsStore[m.key]?.cand?.[pk]) {
      logitDiff = compareLogits(
        decodeF32(logitsStore[m.key].base[pk].b64),
        decodeF32(logitsStore[m.key].cand[pk].b64),
      );
    }
    summary[m.key][pk] = {
      pt: bRounds[0][0].pt,
      nt: bRounds[0][0].nt,
      baseTtftMs: +bTtft.toFixed(2),
      candTtftMs: +cTtft.toFixed(2),
      ttftTimePct: +ttftTimePct.toFixed(2),
      ttftSpeedPct: +ttftSpeedPct.toFixed(2),
      baseTps: +bTps.toFixed(2),
      candTps: +cTps.toFixed(2),
      tpsRatio: +(cTps / bTps).toFixed(3),
      tpsGainPct: +tpsGainPct.toFixed(2),
      textExact,
      idsExact,
      tokMatches,
      tokTotal: baseIds.length,
      firstDiffTok,
      ...(QUALITY ? { logitDiff, baseText, candText } : {}),
    };
  }
}

const out = {
  script: 'scripts/bench-post050-ab.mjs',
  platform: process.platform,
  basePkgVersion: BASE_PKG_VERSION,
  basePkgSha256: BASE_PKG_SHA256,
  baseEntrySha256: BASE_ENTRY_SHA256,
  candPkgVersion: CAND_PKG_VERSION,
  candPkgSha256: CAND_PKG_SHA256,
  candEntrySha256: CAND_ENTRY_SHA256,
  schedule: 'alternating-AB-BA',
  rounds: ROUNDS,
  trials: TRIALS,
  tokens: NEW,
  ctx: CTX,
  baseOpts: BASE_OPTS,
  candOpts: CAND_OPTS,
  llamaStart,
  llamaEnd: llamaCheck(),
  allExact,
  maxGainPct: +maxGainPct.toFixed(2),
  worstLossPct: +worstLossPct.toFixed(2),
  summary,
  results,
  testedAt: new Date().toISOString(),
};
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));

console.log('\n=== SUMMARY ===');
for (const m of MODELS) {
  const sm = summary[m.key];
  console.log(`${m.key.padEnd(18)} load ${sm.baseLoadMs.toFixed(1).padStart(6)} -> ${sm.candLoadMs.toFixed(1).padStart(6)} ms (${sm.loadSpeedup.toFixed(2)}x)`);
  for (const pk of Object.keys(PROMPTS)) {
    const s = summary[m.key][pk];
    console.log(
      `${m.key.padEnd(18)} ${pk.padEnd(5)} | ` +
      `TTFT ${s.baseTtftMs.toFixed(1).padStart(6)} -> ${s.candTtftMs.toFixed(1).padStart(6)} ms (${s.ttftTimePct >= 0 ? '+' : ''}${s.ttftTimePct.toFixed(1)}% time / ${s.ttftSpeedPct >= 0 ? '+' : ''}${s.ttftSpeedPct.toFixed(1)}% speed) | ` +
      `TPS ${s.baseTps.toFixed(1).padStart(5)} -> ${s.candTps.toFixed(1).padStart(5)} (${s.tpsGainPct >= 0 ? '+' : ''}${s.tpsGainPct.toFixed(1)}%) | ` +
      `exact=${s.textExact} (${s.tokMatches}/${s.tokTotal}, firstDiff=${s.firstDiffTok})` +
      (s.logitDiff ? ` | top1=${s.logitDiff.top1Match} KL=${s.logitDiff.klNats} maxDiff=${s.logitDiff.maxAbsDiff}` : '')
    );
  }
}
console.log(`allExact=${allExact} maxGainPct=${maxGainPct.toFixed(2)}% worstLossPct=${worstLossPct.toFixed(2)}%`);
