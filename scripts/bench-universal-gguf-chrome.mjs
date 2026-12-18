// SPDX-License-Identifier: Apache-2.0
// Live Chrome WebGPU verification of the direct GGUF loader on all 3 kernel tiers (Apple M1):
//   fast-sg32-f16 / portable-wg-f16 (reduce 'workgroup') / portable-wg-f32 (reduce 'workgroup', precision 'f32').
// Per tier: the GGML kernel known-answer self test (every supported type), then >= 3 greedy prompts x >= 32 tokens from the real GGUF.
// Records Dawn / console / page errors, WebAssembly use, load ms, TTFT, decode tok/s, token parity across tiers and against llama.cpp text.
//   node scripts/bench-universal-gguf-chrome.mjs <model.gguf> [refDir]    (refDir: ref_1.out ... from llama-completion, optional)
// Device floor (Lane A): FLOOR=1 (or DEVICE_LIMITS=floor) loads with deviceLimits 'floor' (WebGPU 1.0 default limits); every tier records the
// granted limits, token SHA-256, the raw-logits SHA-256 of a last prefill and of every reply, a lookup-draft run (the C > 1 head GEMV), and the
// JS heap of loadGguf (performance.memory polled every 2 ms after a gc; Chrome runs with --enable-precise-memory-info). TIERS=a,b runs a subset.
// Before proofs only: DECODER_SRC=<dir>/src/decoder/index.ts bundles another checkout's decoder, and EMULATE_FLOOR=1 strips requiredLimits from
// every requestDevice in the page (a floor device for a build that has no deviceLimits option).
// Isolation only: FLOOR_ADAPTER_WG=1 gives a requestDevice that names no requiredLimits (deviceLimits 'floor') the ADAPTER's
// maxComputeWorkgroupStorageSize, so the buffer and binding limits stay at the floor (row slicing on) while every workgroup-size-dependent
// kernel choice (attn256 prefill BK, tiled prefill attention, f32 GEMM tile) is the one the adapter run makes.
import http from 'node:http';
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
// PLAYWRIGHT_PATH (a playwright package dir or its index.mjs) and CHROME_PATH override the Mac defaults, so the same script runs on Windows.
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const MODEL = process.argv[2];
const REF_DIR = process.argv[3] || null;
const OUT = process.argv[4] ?? path.join(REPO, 'research/receipts/universal_gguf_m1_receipt.json');
if (!MODEL || !fs.existsSync(MODEL)) { console.error('usage: node scripts/bench-universal-gguf-chrome.mjs <model.gguf> [refDir] [out.json]'); process.exit(2); }

const PROMPTS = ['The capital of France is', 'def fibonacci(n):', 'Once upon a time, in a small village by the sea,'];
// EXTRA_PROMPTS='["...", "..."]' (or EXTRA_PROMPTS_FILE=path.json) appends prompts (a JSON / math / code check on a new model); SKIP_GEMV=1 skips the slow GEMV-column prefill comparison.
if (process.env.EXTRA_PROMPTS_FILE) PROMPTS.push(...JSON.parse(fs.readFileSync(process.env.EXTRA_PROMPTS_FILE, 'utf8')));
else if (process.env.EXTRA_PROMPTS) PROMPTS.push(...JSON.parse(process.env.EXTRA_PROMPTS));
const SKIP_GEMV = process.env.SKIP_GEMV === '1';
const NEW_TOKENS = 40;
const sha = (ids) => crypto.createHash('sha256').update(ids.join(',')).digest('hex').slice(0, 16);
const sha256 = (s) => crypto.createHash('sha256').update(s).digest('hex');
const DEVICE_LIMITS = process.env.DEVICE_LIMITS ?? (process.env.FLOOR === '1' ? 'floor' : 'adapter');
const EMULATE_FLOOR = process.env.EMULATE_FLOOR === '1';
const FLOOR_ADAPTER_WG = process.env.FLOOR_ADAPTER_WG === '1';
const DECODER_SRC = process.env.DECODER_SRC ?? path.join(REPO, 'src/decoder/index.ts');
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const llamaServerRunning = () => sh('pgrep -x llama-server') !== '';

function serve(req, res, file, ct) {
  const st = fs.statSync(file), range = req.headers.range;
  const h = { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range', 'Access-Control-Expose-Headers': 'Content-Range' };
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    const s = Number(m[1]), e = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    if (s >= st.size) { res.writeHead(416, h); res.end(); return; }
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 });
    fs.createReadStream(file, { start: s, end: e }).pipe(res);
  } else { res.writeHead(200, { ...h, 'Content-Length': st.size }); fs.createReadStream(file).pipe(res); }
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'gguf-bench-'));
await build({ entryPoints: [DECODER_SRC], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (req.method === 'OPTIONS') { res.writeHead(204, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range' }); res.end(); return; }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/decoder.mjs') return serve(req, res, path.join(tmp, 'decoder.mjs'), 'application/javascript');
  if (u === '/model.gguf') return serve(req, res, MODEL, 'application/octet-stream');
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480', '--enable-precise-memory-info', '--js-flags=--expose-gc'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [], pageErrors = [];
const consoleGpu = [];
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); else if (/webgpu|dawn|validation|GPU/i.test(m.text())) consoleGpu.push(`${m.type()}: ${m.text()}`); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
await page.addInitScript(() => {
  window.__wasm = 0;
  for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) {
    const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); };
  }
  for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
});
if (FLOOR_ADAPTER_WG) await page.addInitScript(() => {
  const orig = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = function (d = {}) { return orig.call(this, d.requiredLimits ? d : { ...d, requiredLimits: { maxComputeWorkgroupStorageSize: this.limits.maxComputeWorkgroupStorageSize } }); };
});
if (EMULATE_FLOOR) await page.addInitScript(() => {
  const orig = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = function (d = {}) { const { requiredLimits, ...rest } = d; return orig.call(this, rest); };
});
await page.goto(base, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__ready === true);

const env = await page.evaluate(async () => {
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const i = a.info;
  return { userAgent: navigator.userAgent, features: [...a.features].filter((f) => /f16|subgroup/.test(f)), adapter: { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description, subgroupMinSize: i.subgroupMinSize ?? null, subgroupMaxSize: i.subgroupMaxSize ?? null },
    limits: { maxComputeWorkgroupStorageSize: a.limits.maxComputeWorkgroupStorageSize, maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize } };
});
console.log('Chrome GPU:', JSON.stringify(env.adapter), env.features.join(','));

const TIERS = [
  { name: 'fast-sg32-f16', opts: { maxContext: 1024 }, xf16: true, reduce: 'subgroup', feats: ['shader-f16', 'subgroups'] },
  { name: 'portable-wg-f16', opts: { reduce: 'workgroup', maxContext: 1024 }, xf16: true, reduce2: 'workgroup', reduce: 'workgroup', feats: ['shader-f16'] },
  { name: 'portable-wg-f32', opts: { reduce: 'workgroup', precision: 'f32', maxContext: 1024 }, xf16: false, reduce: 'workgroup', feats: [] },
];

if (process.env.TIERS) { const want = process.env.TIERS.split(','); TIERS.splice(0, TIERS.length, ...TIERS.filter((t) => want.includes(t.name))); }
for (const t of TIERS) t.opts = { ...t.opts, deviceLimits: DEVICE_LIMITS };
const loadavgStart = os.loadavg(), llamaAtStart = llamaServerRunning();
console.log(`deviceLimits=${DEVICE_LIMITS} emulateFloor=${EMULATE_FLOOR} floorAdapterWg=${FLOOR_ADAPTER_WG} loadavg=${loadavgStart.map((x) => x.toFixed(2)).join(',')} llama-server=${llamaAtStart}`);
const results = [];
for (const tier of TIERS) {
  const e0 = consoleErrors.length, p0 = pageErrors.length, g0 = consoleGpu.length;
  const loadavgBefore = os.loadavg();
  let r;
  try {
  r = await page.evaluate(async ({ url, tier, prompts, n, skipGemv }) => {
    const dec = window.__dec;
    const hex = async (b) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', b))].map((x) => x.toString(16).padStart(2, '0')).join('');
    // 1. kernel known-answer test on a device with exactly this tier's features
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const dev = await adapter.requestDevice({ requiredFeatures: tier.feats.filter((f) => adapter.features.has(f)) });
    const valErrors = []; dev.addEventListener('uncapturederror', (e) => valErrors.push(String(e.error?.message ?? e)));
    dev.pushErrorScope('validation');
    const selftest = await dec.verifyGgmlKernels(dev, { xf16: tier.xf16, reduce: tier.reduce });
    const scopeErr = await dev.popErrorScope();
    dev.destroy();
    // 2. the real GGUF through the engine. JS heap of loadGguf: a gc first, then usedJSHeapSize polled every 2 ms.
    if (window.gc) window.gc();
    const heapBase = performance.memory.usedJSHeapSize; let heapPeak = heapBase;
    const iv = setInterval(() => { heapPeak = Math.max(heapPeak, performance.memory.usedJSHeapSize); }, 2);
    const t0 = performance.now();
    let eng;
    try { eng = await dec.loadGguf(url, tier.opts); } finally { clearInterval(iv); }
    const loadMs = performance.now() - t0;
    const heapAfter = performance.memory.usedJSHeapSize; heapPeak = Math.max(heapPeak, heapAfter);
    const MB = (x) => +(x / 1e6).toFixed(1);
    const heap = { baseMB: MB(heapBase), peakMB: MB(heapPeak), afterMB: MB(heapAfter), peakAboveBaseMB: MB(heapPeak - heapBase), gcAvailable: !!window.gc };
    const runs = [];
    const one = async (text, keep) => {
      eng.reset();
      const ids = eng.tok.encodeRawPrompt(text); // BOS first when the GGUF says add_bos_token (Llama 3.x), as llama.cpp does
      const s0 = performance.now(); let tFirst = 0; const out = [];
      for await (const ch of eng.generateIds(ids, { maxNewTokens: n })) { if (!out.length) tFirst = performance.now(); out.push(ch.token); }
      const tEnd = performance.now();
      if (keep) runs.push({ prompt: text, promptTokens: ids.length, tokens: out.length, ids: out, text: eng.tok.decode(out), ttftMs: tFirst - s0, decodeToks: out.length > 1 ? ((out.length - 1) * 1000) / (tEnd - tFirst) : 0, stop: eng.lastStopReason, lastLogitsSha256: await hex((await eng.readLogits()).buffer) });
    };
    await one('Say hi.', false);
    // raw logits of a last prefill (the head GEMV over the whole vocabulary, every row slice)
    eng.reset();
    const pfIds = eng.tok.encodeRawPrompt(prompts[0]);
    await eng.prefillPrompt(pfIds, { savePrefix: false });
    const pfLogits = await eng.readLogits();
    const prefillLogits = { promptTokens: pfIds.length, sha256: await hex(pfLogits.buffer), nonZero: pfLogits.some((v) => v !== 0), first4: [...pfLogits.slice(0, 4)] };
    for (const p of prompts) await one(p, true);
    // lookup drafting (verify passes of up to 8 columns: the C > 1 head GEMV with dstStride = vocab) on a repetitive prompt; must equal plain greedy
    const drun = async (o) => { eng.reset(); const out = []; for await (const ch of eng.generateIds(eng.tok.encodeRawPrompt('one two three four five six seven eight nine ten. one two three four five six seven eight nine ten. one two three four five six seven eight nine ten. one two three'), { maxNewTokens: 48, ...o })) out.push(ch.token); return out; };
    const plainIds = await drun({}), draftIds = await drun({ draft: 7 });
    const draftRun = { plainIds, draftIds, equal: plainIds.join() === draftIds.join() };
    // long prompt: exercises the per-chunk submit split on portable tiers
    const long = 'The quick brown fox jumps over the lazy dog. '.repeat(14);
    eng.reset(); const lids = eng.tok.encodeRawPrompt(long); const l0 = performance.now(); let lt = 0; const lout = [];
    for await (const ch of eng.generateIds(lids, { maxNewTokens: 8 })) { if (!lout.length) lt = performance.now(); lout.push(ch.token); }
    const longRun = { promptTokens: lids.length, ttftMs: lt - l0, ids: lout };
    // Same prompt through the old GEMV columns (8 tokens a pass) in the same session: prefillChunk 0 turns the GEMM prefill off at run time.
    const timeLong = async () => { eng.reset(); const a = performance.now(); let f = 0; const o = []; for await (const ch of eng.generateIds(lids, { maxNewTokens: 8 })) { if (!o.length) f = performance.now(); o.push(ch.token); } return { ttftMs: f - a, ids: o }; };
    const gemmTrials = []; for (let i = 0; i < 3; i++) gemmTrials.push(await timeLong());
    const keep = eng.opts.prefillChunk; eng.opts.prefillChunk = 0;
    const gemvTrials = []; if (!skipGemv) for (let i = 0; i < 3; i++) gemvTrials.push(await timeLong());
    eng.opts.prefillChunk = keep;
    const med = (a) => [...a].sort((x, y) => x - y)[1];
    longRun.gemm = { ttftMsAll: gemmTrials.map((t) => t.ttftMs), ttftMsMedian: med(gemmTrials.map((t) => t.ttftMs)) };
    if (!skipGemv) longRun.gemv = { ttftMsAll: gemvTrials.map((t) => t.ttftMs), ttftMsMedian: med(gemvTrials.map((t) => t.ttftMs)), idsEqualGemm: gemvTrials.every((t) => t.ids.join() === lout.join()) && gemmTrials.every((t) => t.ids.join() === lout.join()) };
    const info = { ...eng.adapterInfo }, errs = eng.deviceErrors(), vram = eng.vramReport(), gg = eng.ggufInfo, loadReported = eng.loadMs;
    eng.dispose();
    return { loadMs, loadReported, heap, info, errs, vram, gg, prefillLogits, draftRun, runs, longRun, selftest, valErrors, scopeErr: scopeErr ? scopeErr.message : null, wasm: window.__wasm };
  }, { url: `${base}/model.gguf`, tier, prompts: PROMPTS, n: NEW_TOKENS, skipGemv: SKIP_GEMV });
  } catch (err) {
    // A load that fails (a floor device without row slicing) is a result: keep the exact error and go on to the next tier.
    r = { failed: String(err && err.message ? err.message : err), runs: [], selftest: [], errs: { errors: [], lostReason: null }, info: {}, wasm: null };
    console.log(`[${tier.name}] FAILED: ${r.failed.slice(0, 600)}`);
  }
  r.consoleErrors = consoleErrors.slice(e0); r.pageErrors = pageErrors.slice(p0); r.consoleGpu = consoleGpu.slice(g0);
  r.tier = tier.name; r.loadavgBefore = loadavgBefore; r.llamaServerRunning = llamaServerRunning();
  if (r.failed) { results.push(r); continue; }
  r.runs.forEach((x) => { x.sha = sha(x.ids); });
  r.tokenSha256 = sha256(JSON.stringify({ runs: r.runs.map((x) => x.ids), long: r.longRun.ids, draft: r.draftRun.draftIds, plain: r.draftRun.plainIds }));
  r.logitsSha256 = sha256(JSON.stringify({ prefill: r.prefillLogits.sha256, runs: r.runs.map((x) => x.lastLogitsSha256) }));
  console.log(`   heap ${JSON.stringify(r.heap)} prefillLogits ${r.prefillLogits.sha256.slice(0, 16)} tokenSha256 ${r.tokenSha256.slice(0, 16)} logitsSha256 ${r.logitsSha256.slice(0, 16)} draftEqualsPlain=${r.draftRun.equal} limits ${r.info['limit.maxStorageBufferBindingSize']}/${r.info['limit.maxBufferSize']}`);
  const bad = r.selftest.filter((x) => !x.ok);
  console.log(`[${tier.name}] tier=${r.info.tier} load=${r.loadMs.toFixed(0)}ms selftest ${r.selftest.length - bad.length}/${r.selftest.length} ok, dawn=${r.errs.errors.length} lost=${r.errs.lostReason} console=${r.consoleErrors.length} page=${r.pageErrors.length} wasm=${r.wasm}`);
  r.runs.forEach((x) => console.log(`   ${JSON.stringify(x.prompt)} -> ${x.tokens} tok, ttft ${x.ttftMs.toFixed(0)} ms, ${x.decodeToks.toFixed(1)} tok/s :: ${JSON.stringify(x.text.slice(0, 90))}`));
  results.push(r);
}

// parity across tiers and against llama.cpp
const ok = results.filter((r) => !r.failed);
const parity = ok.length < 3 ? [] : PROMPTS.map((p, i) => {
  const ids = ok.map((r) => r.runs[i].ids);
  const first = (a, b) => { const n = Math.min(a.length, b.length); for (let k = 0; k < n; k++) if (a[k] !== b[k]) return k; return a.length === b.length ? -1 : n; };
  const row = { prompt: p, fastVsWgF16: first(ids[0], ids[1]), fastVsWgF32: first(ids[0], ids[2]), wgF16VsWgF32: first(ids[1], ids[2]) };
  if (REF_DIR && fs.existsSync(path.join(REF_DIR, `ref_${i + 1}.out`))) {
    const ref = fs.readFileSync(path.join(REF_DIR, `ref_${i + 1}.out`), 'utf8').replace(/\n$/, '');
    row.llamaCpp = ok.map((r) => { const ours = p + r.runs[i].text; let k = 0; const m = Math.min(ours.length, ref.length); while (k < m && ours[k] === ref[k]) k++; return { tier: r.tier, matchingChars: k, oursChars: ours.length, refChars: ref.length, exactPrefix: k >= Math.min(ours.length, ref.length) - 1 }; });
  }
  return row;
});
console.log('parity (index of first differing token; -1 = identical):', JSON.stringify(parity));
const receipt = { when: new Date().toISOString(), model: path.basename(MODEL), modelBytes: fs.statSync(MODEL).size, deviceLimits: DEVICE_LIMITS, emulateFloor: EMULATE_FLOOR, floorAdapterWorkgroup: FLOOR_ADAPTER_WG,
  decoderSrc: path.relative(REPO, DECODER_SRC) || DECODER_SRC, commit: sh(`git -C "${REPO}" rev-parse --short HEAD`), dirty: sh(`git -C "${REPO}" status --porcelain -- src scripts`) !== '',
  loadavgStart, llamaServerAtStart: llamaAtStart, llamaServerAtEnd: llamaServerRunning(), env, newTokens: NEW_TOKENS, tiers: results, parity };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2));
console.log('receipt ->', OUT);
await browser.close(); server.close();
