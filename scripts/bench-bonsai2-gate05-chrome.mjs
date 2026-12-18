// SPDX-License-Identifier: Apache-2.0
// Wave 3 Gate 0.5: Ternary-Bonsai-2-4B (Q2_0 GGUF, blockwise Hadamard) in pure WebGPU on Chrome (Apple M1), no WASM, no conversion.
// Per tier (fast-sg32-f16 / portable-wg-f16 / portable-wg-f32): the GGML + Hadamard kernel known-answer test, then 12 prompts x 64 greedy tokens
// compared token by token with llama.cpp (refs.json from llama-server /completion return_tokens). The fast tier also measures plain decode tok/s,
// cold TTFT on a 1630 token prompt, and cached-prefix TTFT (1400 token prefix hit + ~230 token suffix).
//   node scripts/bench-bonsai2-gate05-chrome.mjs <model.gguf> <refs.json> [out.json]    (refDir: ref_1.out ... from llama-completion, optional)
// Device floor (Lane A): FLOOR=1 (or DEVICE_LIMITS=floor) loads with deviceLimits 'floor' (WebGPU 1.0 default limits); every tier records the
// granted limits, token SHA-256, the raw-logits SHA-256 of a last prefill and of every parity reply, a lookup-draft run (the C > 1 head GEMV),
// and the JS heap of loadGguf (performance.memory polled every 2 ms after a gc, Chrome runs with --enable-precise-memory-info).
// TIERS=a,b runs a subset. LOAD_ONLY=1 skips the parity prompts and perf (load, heap, logits, one short reply).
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
const REFS = process.argv[3];
const OUT = process.argv[4] ?? path.join(REPO, 'research/receipts/bonsai_2_4b_webgpu_m1_receipt.json');
if (!MODEL || !fs.existsSync(MODEL) || !REFS || !fs.existsSync(REFS)) { console.error('usage: node scripts/bench-bonsai2-gate05-chrome.mjs <model.gguf> <refs.json> [out.json]'); process.exit(2); }
const REF = JSON.parse(fs.readFileSync(REFS, 'utf8'));

const sha = (ids) => crypto.createHash('sha256').update(ids.join(',')).digest('hex').slice(0, 16);
const sha256 = (s) => crypto.createHash('sha256').update(s).digest('hex');
const DEVICE_LIMITS = process.env.DEVICE_LIMITS ?? (process.env.FLOOR === '1' ? 'floor' : 'adapter');
const EMULATE_FLOOR = process.env.EMULATE_FLOOR === '1';
const FLOOR_ADAPTER_WG = process.env.FLOOR_ADAPTER_WG === '1';
const LOAD_ONLY = process.env.LOAD_ONLY === '1';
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
  { name: 'fast-sg32-f16', opts: { maxContext: 2048, prefixCache: { maxBytes: 600e6 } }, xf16: true, reduce: 'subgroup', feats: ['shader-f16', 'subgroups'], perf: true },
  { name: 'portable-wg-f16', opts: { reduce: 'workgroup', maxContext: 2048 }, xf16: true, reduce: 'workgroup', feats: ['shader-f16'] },
  { name: 'portable-wg-f32', opts: { reduce: 'workgroup', precision: 'f32', maxContext: 2048 }, xf16: false, reduce: 'workgroup', feats: [] },
];
const PERF_ONLY = process.env.PERF_ONLY === '1';
if (process.env.TIERS) { const want = process.env.TIERS.split(','); TIERS.splice(0, TIERS.length, ...TIERS.filter((t) => want.includes(t.name))); }
for (const t of TIERS) t.opts = { ...t.opts, deviceLimits: DEVICE_LIMITS };
if (LOAD_ONLY) for (const t of TIERS) t.perf = false;
const loadavgStart = os.loadavg(), llamaAtStart = llamaServerRunning();
console.log(`deviceLimits=${DEVICE_LIMITS} emulateFloor=${EMULATE_FLOOR} floorAdapterWg=${FLOOR_ADAPTER_WG} loadavg=${loadavgStart.map((x) => x.toFixed(2)).join(',')} llama-server=${llamaAtStart}`);
// PERF_ALL=1 also runs the decode / cold / cached TTFT block on the two portable tiers (the f32 tier tiles its prefill GEMM differently).
if (process.env.PERF_ALL === '1') for (const t of TIERS) t.perf = true;
const results = [];
for (const tier of TIERS) {
  const e0 = consoleErrors.length, p0 = pageErrors.length, g0 = consoleGpu.length;
  const loadavgBefore = os.loadavg();
  let r;
  try {
  r = await page.evaluate(async ({ url, tier, refs, perfOnly, loadOnly }) => {
    const dec = window.__dec;
    const hex = async (b) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', b))].map((x) => x.toString(16).padStart(2, '0')).join('');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const dev = await adapter.requestDevice({ requiredFeatures: tier.feats.filter((f) => adapter.features.has(f)) });
    const valErrors = []; dev.addEventListener('uncapturederror', (e) => valErrors.push(String(e.error?.message ?? e)));
    dev.pushErrorScope('validation');
    const selftest = perfOnly ? [] : await dec.verifyGgmlKernels(dev, { xf16: tier.xf16, reduce: tier.reduce });
    const scopeErr = await dev.popErrorScope();
    dev.destroy();
    // JS heap of loadGguf: a gc first (so earlier garbage is not counted), then usedJSHeapSize polled every 2 ms.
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
    const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
    const gen = async (ids, n, o = {}) => {
      const s0 = performance.now(); let tf = 0; const out = [];
      for await (const ch of eng.generateIds(ids, { maxNewTokens: n, ...o })) { if (!out.length) tf = performance.now(); out.push(ch.token); }
      const te = performance.now();
      return { out, ttftMs: tf - s0, toks: out.length > 1 ? ((out.length - 1) * 1000) / (te - tf) : 0, stop: eng.lastStopReason };
    };
    await gen(eng.tok.encodeRawPrompt('Say hi.'), 4);
    // raw logits of a last prefill (the head GEMV over the whole vocabulary, every row slice), and a short reply
    eng.reset();
    const pfIds = eng.tok.encode(refs[0].prompt);
    await eng.prefillPrompt(pfIds, { savePrefix: false });
    const pfLogits = await eng.readLogits();
    const prefillLogits = { promptTokens: pfIds.length, sha256: await hex(pfLogits.buffer), nonZero: pfLogits.some((v) => v !== 0), first4: [...pfLogits.slice(0, 4)] };
    eng.reset();
    const short = await gen(eng.tok.encode(refs[0].prompt), 16);
    // lookup drafting (verify passes of up to 8 columns: the C > 1 head GEMV with dstStride = vocab) on a repetitive prompt; must equal plain greedy
    const rep = eng.tok.encodeRawPrompt('one two three four five six seven eight nine ten. one two three four five six seven eight nine ten. one two three four five six seven eight nine ten. one two three');
    eng.reset(); const plain = await gen(rep, 48);
    eng.reset(); const drafted = await gen(rep, 48, { draft: 7 });
    const draftRun = { plainIds: plain.out, draftIds: drafted.out, equal: plain.out.join() === drafted.out.join(), plainToks: plain.toks, draftToks: drafted.toks };
    // 12 prompt parity vs llama.cpp
    const parity = [];
    if (!perfOnly && !loadOnly) for (const ref of refs) {
      eng.reset();
      const ids = eng.tok.encode(ref.prompt);
      const promptEq = ids.length === ref.promptIds.length && ids.every((v, i) => v === ref.promptIds[i]);
      const g = await gen(ids, 64);
      const want = ref.ids;
      let first = -1; const n = Math.min(want.length, g.out.length);
      for (let k = 0; k < n; k++) if (want[k] !== g.out[k]) { first = k; break; }
      if (first < 0 && want.length !== g.out.length) first = n;
      const lg = await eng.readLogits();
      parity.push({ kind: ref.kind, promptTokens: ids.length, promptTokensEqual: promptEq, refTokens: ref.ids.length, ourTokens: g.out.length, firstDiff: first, exact: first < 0 && promptEq, text: eng.tok.decode(g.out).slice(0, 80), ids: g.out, lastLogitsSha256: await hex(lg.buffer) });
    }
    let perf = null;
    if (tier.perf) {
      // plain decode: 3 runs of up to 192 greedy tokens from a short prompt
      const dec1 = [];
      for (let i = 0; i < 3; i++) { eng.reset(); const g = await gen(eng.tok.encodeRawPrompt('Once upon a time, in a small village by the sea,'), 192); dec1.push({ toks: g.toks, n: g.out.length }); }
      // cold TTFT, 1630 token prompt
      const base = 'The quick brown fox jumps over the lazy dog while a hybrid delta network reads tokens in a browser. ';
      const li = eng.tok.encodeRawPrompt(base.repeat(160)).slice(0, 1630);
      const cold = [];
      await gen(li, 1);
      for (let i = 0; i < 3; i++) { eng.reset(); const g = await gen(li, 1); cold.push(g.ttftMs); }
      // cached prefix: save a 1400 token prefix, then the same prefix + a different ~230 token suffix
      const sfx = eng.tok.encode(' Meanwhile, in the harbor town, fishermen mended their nets and counted the morning catch while gulls wheeled overhead and the tide came slowly in across the sand. '.repeat(8)).slice(0, 230);
      const prefix = li.slice(0, 1400), second = [...prefix, ...sfx];
      const cached = [];
      for (let i = 0; i < 3; i++) {
        eng.reset();
        const a = await gen(li, 1, { savePrefixTokens: 1400 });
        const b = await gen(second, 1);
        const reused = eng.lastReusedTokens;
        cached.push({ saveRunTtftMs: a.ttftMs, hitTtftMs: b.ttftMs, reusedTokens: reused, suffixTokens: second.length - reused, firstTok: b.out[0] });
      }
      // the same second prompt, cold, must give the same first token
      eng.reset(); const cold2 = await gen(second, 1); const reusedCold = eng.lastReusedTokens;
      perf = { decodeRuns: dec1, decodeToksMedian: med(dec1.map((d) => d.toks)), coldPromptTokens: li.length, coldTtftMs: cold, coldTtftMsMedian: med(cold), cached, cachedHitTtftMsMedian: med(cached.map((c) => c.hitTtftMs)),
        cachedFirstTokEqualsCold: cached.every((c) => c.firstTok === cold2.out[0]), coldSecondTtftMs: cold2.ttftMs, coldSecondReused: reusedCold };
    }
    const info = { ...eng.adapterInfo }, errs = eng.deviceErrors(), vram = eng.vramReport(), gg = eng.ggufInfo, loadReported = eng.loadMs;
    eng.dispose();
    return { loadMs, loadReported, heap, info, errs, vram, gg, prefillLogits, short: { ids: short.out, text: eng.tok.decode(short.out) }, draftRun, parity, perf, selftest, valErrors, scopeErr: scopeErr ? scopeErr.message : null, wasm: window.__wasm };
  }, { url: `${base}/model.gguf`, tier, refs: REF, perfOnly: PERF_ONLY, loadOnly: LOAD_ONLY });
  } catch (err) {
    // A load that fails (a floor device without row slicing) is a result: keep the exact error and go on to the next tier.
    r = { failed: String(err && err.message ? err.message : err), selftest: [], parity: [], errs: { errors: [], lostReason: null }, info: {}, wasm: null };
    console.log(`[${tier.name}] FAILED: ${r.failed.slice(0, 600)}`);
  }
  r.consoleErrors = consoleErrors.slice(e0); r.pageErrors = pageErrors.slice(p0); r.consoleGpu = consoleGpu.slice(g0);
  r.tier = tier.name; r.loadavgBefore = loadavgBefore; r.llamaServerRunning = llamaServerRunning();
  if (!r.failed) {
    r.tokenSha256 = sha256(JSON.stringify({ short: r.short.ids, draft: r.draftRun.draftIds, plain: r.draftRun.plainIds, parity: r.parity.map((p) => p.ids) }));
    r.logitsSha256 = sha256(JSON.stringify({ prefill: r.prefillLogits.sha256, parity: r.parity.map((p) => p.lastLogitsSha256) }));
    console.log(`   heap ${JSON.stringify(r.heap)} prefillLogits ${r.prefillLogits.sha256.slice(0, 16)} tokenSha256 ${r.tokenSha256.slice(0, 16)} logitsSha256 ${r.logitsSha256.slice(0, 16)} draftEqualsPlain=${r.draftRun.equal} limits ${r.info['limit.maxStorageBufferBindingSize']}/${r.info['limit.maxBufferSize']}`);
  }
  if (r.failed) { results.push(r); continue; }
  const bad = r.selftest.filter((x) => !x.ok);
  console.log(`[${tier.name}] tier=${r.info.tier} load=${r.loadMs.toFixed(0)}ms KAT ${r.selftest.length - bad.length}/${r.selftest.length}, parity ${r.parity.filter((p) => p.exact).length}/${r.parity.length}, dawn=${r.errs.errors.length} lost=${r.errs.lostReason} console=${r.consoleErrors.length} page=${r.pageErrors.length} wasm=${r.wasm}`);
  r.parity.filter((p) => !p.exact).forEach((p) => console.log('   MISMATCH', JSON.stringify({ ...p, ids: undefined })));
  if (r.perf) console.log('   perf', JSON.stringify({ ...r.perf, decodeRuns: r.perf.decodeRuns }));
  results.push(r);
}
const receipt = { when: new Date().toISOString(), model: path.basename(MODEL), modelBytes: fs.statSync(MODEL).size, deviceLimits: DEVICE_LIMITS, emulateFloor: EMULATE_FLOOR, floorAdapterWorkgroup: FLOOR_ADAPTER_WG, loadOnly: LOAD_ONLY,
  decoderSrc: path.relative(REPO, DECODER_SRC) || DECODER_SRC, commit: sh(`git -C "${REPO}" rev-parse --short HEAD`), dirty: sh(`git -C "${REPO}" status --porcelain -- src scripts`) !== '',
  loadavgStart, llamaServerAtStart: llamaAtStart, llamaServerAtEnd: llamaServerRunning(), env, tiers: results };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2));
console.log('raw ->', OUT);
await browser.close(); server.close();
