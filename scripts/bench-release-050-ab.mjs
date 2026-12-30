// SPDX-License-Identifier: Apache-2.0
// Interleaved 3-round A/B verification for release/0.5.0 vs v0.4.0 across Chrome and native macOS Safari.
// Measures:
//   1. All 3 kernel tier self-tests (fast-sg32-f16, portable-wg-f16, portable-wg-f32)
//   2. Exact token parity (5 prompts) + 3-round interleaved speed vs v0.4.0 + longest single GPU submit on:
//      SmolLM2-360M Q4_K_M, Qwen3-0.6B Q4_K_M, Qwen3.5-0.8B Q4_K_M, and fit-0.8b (scoreHead L16)
//   3. Runs on both Chrome and native Safari
// Usage:
//   node scripts/bench-release-050-ab.mjs --out=research/receipts/v050_step1_ab.json [--browsers=chrome,safari] [--baseRef=v0.4.0]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execFileSync, spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MODEL_DIR = process.env.MODEL_DIR ?? '/tmp/youxai-v050-models';
const FIT_DIR = process.env.FIT_DIR ?? '';
const FIT_HEAD = process.env.FIT_HEAD ?? '';
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);

const argv = Object.fromEntries(process.argv.slice(2).map((a) => {
  const m = /^--([^=]+)=(.*)$/.exec(a);
  return m ? [m[1], m[2]] : [a.replace(/^--/, ''), 'true'];
}));
const OUT = argv.out ?? path.join(REPO, 'research/receipts/v050_ab.json');
const BASE_REF = argv.baseRef ?? 'v0.4.0';
const BROWSERS = (argv.browsers ?? 'chrome,safari').split(',').map((s) => s.trim()).filter(Boolean);
const ROUNDS = Number(argv.rounds ?? 3);
const NEW_TOKENS = Number(argv.tokens ?? 32);
const ONLY_FIT = argv.onlyFit === 'true';

const PROMPTS = [
  'The capital of France is',
  'def fibonacci(n):',
  'Once upon a time, in a small village by the sea,',
  'Explain what a hash table is in one sentence:',
  '2 + 2 = 4, 3 + 3 = 6, 4 + 4 =',
];

const FIT_PROMPTS = {
  short65: [
    { role: 'system', content: 'Score candidate fit for this role.' },
    { role: 'user', content: 'Candidate: 6 years Python, PyTorch, CUDA kernels, distributed training, WebGPU compute shaders.\nJob: Senior ML Systems Engineer (PyTorch, GPU kernels, C++, Python).' },
  ],
  med153: [
    { role: 'system', content: 'You are a technical recruiter scoring candidate fit on role, skills, and seniority.' },
    { role: 'user', content: 'CANDIDATE PROFILE:\nStaff ML Systems Engineer with 8 years of experience building PyTorch inference runtimes, WebGPU compute kernels, quantized transformer serving, TypeScript browser extensions, and distributed CUDA training clusters. Led teams of 4 to 6 engineers shipping low-latency local AI products.\n\nJOB DESCRIPTION:\nSenior Staff Machine Learning Systems Engineer. Build on-device browser inference in WebGPU and WGSL, optimize 4-bit and ternary GEMV/GEMM kernels, maintain exact greedy parity against llama.cpp, and partner with product engineers on latency and memory budgets.' },
  ],
  long400: [
    { role: 'system', content: 'You are a technical recruiter scoring candidate fit on role, skills, and seniority. Weigh concrete hands-on systems experience over buzzwords.' },
    { role: 'user', content: 'CANDIDATE PROFILE:\nPrincipal Machine Learning Systems Engineer, 9 years industry experience.\nCore skills: WebGPU, WGSL compute shaders, CUDA, Metal, C++, TypeScript, Python, PyTorch, llama.cpp, GGUF quantization (Q4_K_M, Q4_0, Q6_K, Q8_0, ternary), speculative decoding, KV cache compression, browser extensions, Chrome DevTools profiling.\nExperience:\n- Lead Runtime Engineer (2023-2026): Designed a zero-WASM browser inference engine running Qwen3.5 hybrid DeltaNet and Llama/Qwen3 dense transformers across Apple Metal, NVIDIA D3D12, and portable WebGPU 1.0 tiers. Cut cold prefill latency with blocked GEMM tiles, built OPFS prefix caching, and shipped multi-stream batched LoRA decoding with SHA-256 greedy parity.\n- Senior ML Infrastructure Engineer (2020-2023): Built distributed training and evaluation pipelines on A100/H100 clusters, custom Triton kernels for attention and RMSNorm, and automated regression suites catching numerical drift.\n- Software Engineer (2017-2020): Full-stack TypeScript, React, Node.js, PostgreSQL, and browser automation tooling.\n\nJOB DESCRIPTION:\nStaff Machine Learning Systems Engineer (On-Device AI). We are building local-first AI features that run directly inside desktop browsers across Apple Silicon, NVIDIA, Intel, and AMD graphics chips with zero server inference cost.\nResponsibilities:\n- Design and optimize WGSL compute kernels for quantized matrix multiplication, FlashAttention prefill, and recurrent state-space layers.\n- Guarantee numerical parity and cross-vendor reliability across Chrome, Edge, Safari, and Firefox WebGPU implementations, including strict 16 KiB workgroup memory floors and Windows 2-second WDDM TDR submit budgets.\n- Profile and eliminate host-side stalls, memory leaks, and device-loss edge cases on integrated laptop GPUs.\n- Collaborate closely with extension and web product engineers on scoring heads, prompt caching, and graceful degradation when hardware falls short.\nRequirements:\n- 6+ years in systems programming (C++, Rust, or TypeScript) and GPU compute (WebGPU/WGSL, CUDA, Vulkan, or Metal).\n- Deep familiarity with LLM quantization formats, transformer attention/KV-cache mechanics, and empirical benchmarking.' },
  ],
};

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'v050-ab-'));
const baseDir = path.join(tmp, 'base-src');
fs.mkdirSync(baseDir, { recursive: true });
// Extract clean BASE_REF tree (e.g. v0.4.0) via git archive so we bundle both engines without touching working tree.
const tarPath = path.join(tmp, 'base.tar');
execFileSync('git', ['-C', REPO, 'archive', '--format=tar', `-o`, tarPath, BASE_REF]);
execFileSync('tar', ['-xf', tarPath, '-C', baseDir]);

const baseSha = execFileSync('git', ['-C', REPO, 'rev-parse', '--short', `${BASE_REF}^{commit}`], { encoding: 'utf8' }).trim();
const headSha = execFileSync('git', ['-C', REPO, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim();
const worktreeClean = execFileSync('git', ['-C', REPO, 'status', '--porcelain', '--', 'src', 'package.json'], { encoding: 'utf8' }).trim() === '';
const llamaCheck = () => {
  try { return execFileSync('pgrep', ['-lx', 'llama-server'], { encoding: 'utf8' }).trim(); } catch { return ''; }
};
const llamaServerStart = llamaCheck();
if (llamaServerStart) { console.error('llama-server is running: stop it before A/B timing'); process.exit(2); }

await Promise.all([
  build({
    entryPoints: [path.join(baseDir, 'src/decoder/index.ts')],
    bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
    outfile: path.join(tmp, 'v040.mjs'), logLevel: 'warning',
  }),
  build({
    entryPoints: [path.join(REPO, 'src/decoder/index.ts')],
    bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
    outfile: path.join(tmp, 'v050.mjs'), logLevel: 'warning',
  }),
]);

function serve(req, res, file, ct) {
  if (!fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
  const st = fs.statSync(file), range = req.headers.range;
  const h = { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Access-Control-Allow-Origin': '*' };
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    const s = Number(m[1]), e = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 });
    fs.createReadStream(file, { start: s, end: e }).pipe(res);
  } else {
    res.writeHead(200, { ...h, 'Content-Length': st.size });
    fs.createReadStream(file).pipe(res);
  }
}

const pageHtml = `<!doctype html><html><body><pre id="p">Loading...</pre><script type="module">
import * as v040 from '/v040.mjs';
import * as v050 from '/v050.mjs';

const PROMPTS = ${JSON.stringify(PROMPTS)};
const FIT_PROMPTS = ${JSON.stringify(FIT_PROMPTS)};
const ROUNDS = ${ROUNDS};
const NEW_TOKENS = ${NEW_TOKENS};
const ONLY_FIT = ${ONLY_FIT};
const inPageErrors = [];
window.addEventListener('error', (ev) => inPageErrors.push(String(ev.error || ev.message || ev)));
window.addEventListener('unhandledrejection', (ev) => inPageErrors.push(String(ev.reason || ev)));
const r1 = (n) => Math.round(n * 10) / 10;
const r2 = (n) => Math.round(n * 100) / 100;
const med = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)] : 0; };

let maxSub = 0, lastDone = 0, subCount = 0;
let pending = [];
const proto = GPUQueue.prototype;
if (!proto.__abTracked) {
  const orig = proto.submit;
  proto.submit = function (cbs) {
    const t0 = performance.now();
    subCount++;
    const ret = orig.call(this, cbs);
    try {
      const p = this.onSubmittedWorkDone().then(() => {
        const done = performance.now();
        const dt = done - Math.max(t0, lastDone);
        lastDone = Math.max(lastDone, done);
        if (dt > maxSub) maxSub = dt;
      }, () => {});
      pending.push(p);
      if (pending.length > 64) pending.splice(0, pending.length - 64);
    } catch {}
    return ret;
  };
  proto.__abTracked = true;
}
async function resetSub() {
  await Promise.allSettled(pending.splice(0));
  maxSub = 0; lastDone = 0; subCount = 0;
}
async function snapSub() {
  await Promise.allSettled(pending.splice(0));
  return { submits: subCount, maxSubmitMs: r1(maxSub) };
}

async function runAll() {
  const out = { userAgent: navigator.userAgent, selfTests: {}, models: {}, fit08b: {}, pageErrors: inPageErrors };
  const a0 = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!a0) return { ...out, error: 'no adapter' };
  const hasF16 = a0.features.has('shader-f16');
  const hasSg = a0.features.has('subgroups');
  const sgMin = a0.info?.subgroupMinSize, sgMax = a0.info?.subgroupMaxSize;
  const sg32 = sgMin === undefined || (sgMin === 32 && sgMax === 32);

  // 1. All supported tier self-tests on v0.5.0
  const tiers = [
    { name: 'fast-sg32-f16', xf16: true, reduce: 'subgroup', feats: ['shader-f16', 'subgroups'], ok: hasF16 && hasSg && sg32 },
    { name: 'portable-wg-f16', xf16: true, reduce: 'workgroup', feats: ['shader-f16'], ok: hasF16 },
    { name: 'portable-wg-f32', xf16: false, reduce: 'workgroup', feats: [], ok: true },
  ];
  for (const t of tiers) {
    if (!t.ok) { out.selfTests[t.name] = { skipped: true }; continue; }
    const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const dev = await ad.requestDevice({ requiredFeatures: t.feats });
    const t0 = performance.now();
    // Run full default verifyGgmlKernels suite (all 20 GGML quant types + 27 mixed pairs: 348 fast / 339 portable, zero skipped types).
    const rows = await v050.verifyGgmlKernels(dev, { xf16: t.xf16, reduce: t.reduce });
    const ms = r1(performance.now() - t0);
    const bad = rows.filter((r) => !r.ok);
    dev.destroy();
    out.selfTests[t.name] = { ok: bad.length === 0, passed: rows.length - bad.length, total: rows.length, ms, scope: 'all 20 GGML types + 27 mixed pairs' };
  }

  // 2. Interleaved 3-round A/B on SmolLM2-360M, Qwen3-0.6B, Qwen3.5-0.8B
  for (const key of ONLY_FIT ? [] : ['smollm2', 'qwen3', 'qwen35']) {
    const url = '/gguf/' + key + '.gguf';
    const e04 = await v040.loadGguf(url, { maxContext: 512 });
    const e05 = await v050.loadGguf(url, { maxContext: 512 });
    await e04.warmup();
    await resetSub();
    await e05.warmup();
    const warmSub = await snapSub();

    const perRound = [];
    let exactAll = true;
    let exactCount = 0;
    let totalChecks = 0;
    const toks04 = [], toks05 = [], ttft04 = [], ttft05 = [];
    let maxSub05 = warmSub.maxSubmitMs;

    for (let r = 0; r < ROUNDS; r++) {
      // Alternate order each round (AB / BA / AB) to eliminate thermal drift bias.
      const order = r % 2 === 0 ? ['v040', 'v050'] : ['v050', 'v040'];
      const rRes = { round: r + 1, v040: [], v050: [] };
      for (const which of order) {
        const eng = which === 'v040' ? e04 : e05;
        if (which === 'v050') await resetSub();
        for (let i = 0; i < PROMPTS.length; i++) {
          eng.reset();
          const ids = eng.tok.encodeRawPrompt(PROMPTS[i]);
          const s0 = performance.now(); let t1 = 0; const outIds = [];
          for await (const ch of eng.generateIds(ids, { maxNewTokens: NEW_TOKENS })) {
            if (!outIds.length) t1 = performance.now();
            outIds.push(ch.token);
          }
          const tEnd = performance.now();
          const ttft = t1 - s0;
          const decToks = outIds.length > 1 ? ((outIds.length - 1) * 1000) / (tEnd - t1) : 0;
          rRes[which].push({ i, ids: outIds, ttftMs: r1(ttft), decodeToks: r2(decToks) });
        }
        if (which === 'v050') {
          const sb = await snapSub();
          if (sb.maxSubmitMs > maxSub05) maxSub05 = sb.maxSubmitMs;
        }
      }
      for (let i = 0; i < PROMPTS.length; i++) {
        totalChecks++;
        const same = rRes.v040[i].ids.join(',') === rRes.v050[i].ids.join(',');
        if (same) exactCount++; else exactAll = false;
      }
      toks04.push(rRes.v040.reduce((a, x) => a + x.decodeToks, 0) / PROMPTS.length);
      toks05.push(rRes.v050.reduce((a, x) => a + x.decodeToks, 0) / PROMPTS.length);
      ttft04.push(rRes.v040.reduce((a, x) => a + x.ttftMs, 0) / PROMPTS.length);
      ttft05.push(rRes.v050.reduce((a, x) => a + x.ttftMs, 0) / PROMPTS.length);
      perRound.push({
        round: r + 1,
        v040Toks: r2(toks04.at(-1)), v050Toks: r2(toks05.at(-1)),
        v040TtftMs: r1(ttft04.at(-1)), v050TtftMs: r1(ttft05.at(-1)),
      });
    }
    const m04 = r2(med(toks04)), m05 = r2(med(toks05));
    const deltaPct = m04 > 0 ? r2(((m05 - m04) / m04) * 100) : 0;
    out.models[key] = {
      tier040: e04.adapterInfo.tier,
      tier050: e05.adapterInfo.tier,
      submitTokenLayers: e05.adapterInfo.submitTokenLayers ?? null,
      exactMatch: exactCount + '/' + totalChecks,
      exactAll,
      v040MedianToks: m04,
      v050MedianToks: m05,
      deltaPct,
      v040MedianTtftMs: r1(med(ttft04)),
      v050MedianTtftMs: r1(med(ttft05)),
      v050WarmupMaxSubmitMs: warmSub.maxSubmitMs,
      v050MaxSubmitMs: maxSub05,
      dawnErrors050: e05.deviceErrors().errors,
      perRound,
    };
    e04.dispose();
    e05.dispose();
  }

  // 3. fit-0.8b scorer A/B across realistic prompt lengths (65, ~153, ~400 tokens) and supported tiers (auto + portable-wg-f16 + portable-wg-f32)
  const headJson = await fetch('/fit-head.json').then((r) => r.json());
  const head04 = v040.parseScoreHead(headJson);
  const head05 = v050.parseScoreHead(headJson);
  const fitTierPlans = hasSg && hasF16 && sg32
    ? [
        { name: 'fast-sg32-f16', opts: { prefillPrecision: 'hmul', maxContext: 2048 } },
        { name: 'portable-wg-f16', opts: { reduce: 'workgroup', prefillPrecision: 'hmul', maxContext: 2048 } },
        { name: 'portable-wg-f32', opts: { reduce: 'workgroup', precision: 'f32', prefillPrecision: 'hmul', maxContext: 2048 } },
      ]
    : [
        { name: 'portable-wg-f16', opts: { reduce: 'workgroup', prefillPrecision: 'hmul', maxContext: 2048 } },
      ];
  out.fit08b = {};
  for (const tp of fitTierPlans) {
    const f04 = await v040.loadDecoder('/fit08b', tp.opts);
    const f05 = await v050.loadDecoder('/fit08b', tp.opts);
    await f04.warmup();
    await resetSub();
    await f05.warmup();
    const fitWarmSub = await snapSub();
    const tierOut = {
      tier040: f04.adapterInfo.tier,
      tier050: f05.adapterInfo.tier,
      submitTokenLayers: f05.adapterInfo.submitTokenLayers ?? null,
      v050WarmupMaxSubmitMs: fitWarmSub.maxSubmitMs,
      prompts: {},
      dawnErrors050: [],
    };
    for (const [pKey, msgs] of Object.entries(FIT_PROMPTS)) {
      const promptIds = f05.encodePrompt(msgs);
      const ms04 = [], ms05 = [];
      let maxScoreDiff = 0, lastAns04 = null, lastAns05 = null;
      let fitMaxSub = fitWarmSub.maxSubmitMs;
      for (let r = 0; r < ROUNDS; r++) {
        const order = r % 2 === 0 ? ['v040', 'v050'] : ['v050', 'v040'];
        for (const which of order) {
          const eng = which === 'v040' ? f04 : f05;
          const hd = which === 'v040' ? head04 : head05;
          if (which === 'v050') await resetSub();
          eng.reset();
          const s0 = performance.now();
          const ans = await eng.scoreHead(promptIds, { ...hd, round: false }, { stopAtLayer: 16, savePrefix: false });
          const dt = r1(performance.now() - s0);
          if (which === 'v040') { ms04.push(dt); lastAns04 = ans; }
          else {
            ms05.push(dt); lastAns05 = ans;
            const sb = await snapSub();
            if (sb.maxSubmitMs > fitMaxSub) fitMaxSub = sb.maxSubmitMs;
          }
        }
        for (const k of Object.keys(lastAns04)) {
          maxScoreDiff = Math.max(maxScoreDiff, Math.abs(lastAns04[k] - lastAns05[k]));
        }
      }
      const fMed04 = r1(med(ms04)), fMed05 = r1(med(ms05));
      tierOut.prompts[pKey] = {
        promptTokens: promptIds.length,
        v040MedianMs: fMed04,
        v050MedianMs: fMed05,
        deltaPct: fMed04 > 0 ? r2(((fMed04 - fMed05) / fMed04) * 100) : 0, // positive = faster
        maxAbsScoreDiff: Number(maxScoreDiff.toFixed(6)),
        v050MaxSubmitMs: fitMaxSub,
      };
    }
    tierOut.dawnErrors050 = f05.deviceErrors().errors;
    out.fit08b[tp.name] = tierOut;
    f04.dispose();
    f05.dispose();
  }

  return out;
}

window.__runAll = runAll;
if (location.search.includes('autorun=1')) {
  try {
    const res = await runAll();
    document.getElementById('p').textContent = 'DONE';
    await fetch('/done', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(res) });
  } catch (e) {
    document.getElementById('p').textContent = 'ERROR: ' + String(e);
    await fetch('/done', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ error: String(e) }) });
  }
}
</script></body></html>`;

let doneResolve = null;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/done' && req.method === 'POST') {
    let b = ''; req.on('data', (c) => b += c); req.on('end', () => { res.writeHead(200); res.end('ok'); doneResolve?.(JSON.parse(b)); }); return;
  }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(pageHtml); return; }
  if (u === '/v040.mjs') return serve(req, res, path.join(tmp, 'v040.mjs'), 'application/javascript');
  if (u === '/v050.mjs') return serve(req, res, path.join(tmp, 'v050.mjs'), 'application/javascript');
  if (u === '/fit-head.json') return serve(req, res, FIT_HEAD, 'application/json');
  const gm = /^\/gguf\/(smollm2|qwen3|qwen35)\.gguf$/.exec(u);
  if (gm) {
    const files = { smollm2: 'SmolLM2-360M-Instruct-Q4_K_M.gguf', qwen3: 'Qwen3-0.6B-Q4_K_M.gguf', qwen35: 'Qwen3.5-0.8B-Q4_K_M.gguf' };
    return serve(req, res, path.join(MODEL_DIR, files[gm[1]]), 'application/octet-stream');
  }
  const fm = /^\/fit08b\/(.+)$/.exec(u);
  if (fm) {
    const full = path.join(FIT_DIR, path.normalize(fm[1]).replace(/^(\.\.(\/|\\|$))+/, ''));
    return serve(req, res, full, full.endsWith('.json') ? 'application/json' : 'application/octet-stream');
  }
  if (u === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const baseUrl = `http://127.0.0.1:${server.address().port}/`;

const results = { baseRef: BASE_REF, baseSha, headSha, worktreeClean, llamaServerStart, llamaServerEnd: '', rounds: ROUNDS, browsers: {} };

for (const br of BROWSERS) {
  console.log(`\n=== Running 3-round A/B (${BASE_REF} ${baseSha} vs HEAD ${headSha}) on ${br} ===`);
  if (br === 'chrome') {
    const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu'] });
    const page = await browser.newPage();
    const consoleErrors = [], pageErrors = [];
    page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
    page.on('pageerror', (e) => pageErrors.push(String(e)));
    await page.goto(baseUrl, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => typeof window.__runAll === 'function');
    const r = await page.evaluate(() => window.__runAll());
    r.consoleErrors = consoleErrors;
    r.pageErrors = [...new Set([...(r.pageErrors ?? []), ...pageErrors])];
    results.browsers.chrome = r;
    await browser.close();
  } else if (br === 'safari') {
    const doneP = new Promise((r) => { doneResolve = r; });
    const url = `${baseUrl}?autorun=1&t=${Date.now()}`;
    spawn('open', ['-a', 'Safari', url], { stdio: 'ignore' });
    const timer = setTimeout(() => doneResolve?.({ error: 'Safari timeout 300s' }), 300000);
    results.browsers.safari = await doneP;
    clearTimeout(timer);
    doneResolve = null;
    try { execFileSync('osascript', ['-e', 'tell application "Safari" to close (every tab of every window whose URL starts with "http://127.0.0.1:")']); } catch {}
  }
  const r = results.browsers[br];
  console.log(`  selfTests:`, JSON.stringify(r.selfTests));
  for (const [k, m] of Object.entries(r.models ?? {})) {
    console.log(`  [${k}] match=${m.exactMatch} v040=${m.v040MedianToks} v050=${m.v050MedianToks} (${m.deltaPct >= 0 ? '+' : ''}${m.deltaPct}%) maxSub=${m.v050MaxSubmitMs}ms dawnErr=${m.dawnErrors050?.length}`);
  }
  if (r.fit08b) {
    for (const [tn, ft] of Object.entries(r.fit08b)) {
      for (const [pk, pr] of Object.entries(ft.prompts ?? {})) {
        console.log(`  [fit08b:${tn}:${pk}(${pr.promptTokens}t)] diff=${pr.maxAbsScoreDiff} v040=${pr.v040MedianMs}ms v050=${pr.v050MedianMs}ms (${pr.deltaPct >= 0 ? '+' : ''}${pr.deltaPct}%) maxSub=${pr.v050MaxSubmitMs}ms dawnErr=${ft.dawnErrors050?.length}`);
      }
    }
  }
}
results.llamaServerEnd = llamaCheck();

fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(results, null, 2));
console.log('\nSaved ->', OUT);
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
