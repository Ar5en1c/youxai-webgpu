// SPDX-License-Identifier: Apache-2.0
// Live Chrome (Apple M1) benchmark: Ternary-Bonsai-2-2B (Q2_0 GGUF, Hadamard 512, qwen35 hybrid) plus the unmerged LoRA hot-swap, on one live engine per tier.
// Per tier (fast-sg32-f16 / portable-wg-f16 / portable-wg-f32):
//   1. GGML + Hadamard kernel KAT and the LoRA kernel KAT (A and B, T = 1 and 16, f16 and f32 weights, non-zero dstOff);
//   2. 12 prompts x up to 64 greedy tokens against llama.cpp (refs.json from scripts/make-llama-refs.mjs), before any adapter exists;
//   3. fast tier only: plain decode tok/s (3 runs x 192 tokens), cold TTFT (1630 tokens, 3 runs), cached-prefix TTFT (1400 reused + 230 new, 3 runs);
//   4. the LoRA run on the SAME engine, no trunk reload: two synthetic adapters (r8 loaded through the PEFT parser as f16 safetensors, r32 as data) targeting every q/k/v/o/gate/up/down
//      or in_proj_qkv/in_proj_z/out_proj module; hot-swap latency; decode tok/s with null / r8 / r32 active; the zero-forgetting proof (null -> r8 -> r32 -> null, SHA-256 of the
//      tokens and of the raw logits bytes); the 12 llama.cpp prompts again after the swaps; zero-B and rank-duplication identities; prefix cache isolation.
//   node scripts/bench-lora-bonsai2-chrome.mjs <model.gguf> <refs.json> [out.json]
// Env: ONLY_TIER=<tier> runs one tier; PREFILL_CHUNK=<n> loads every tier with prefillChunk n (the GGUF prefill chunk sweep); SKIP_LORA=1 stops after the
// parity, perf and determinism control (no adapter is loaded); REAL_ADAPTER=<dir> also loads that PEFT adapter (adapter_config.json + adapter_model.safetensors,
// fetched over HTTP like a page would) as 'real' and adds it to the decode and logits runs; LOGITS_DIR=<dir> writes the raw f32 logits of the null / r8 / r32 /
// real prompt prefill per tier, for a cross-run diff (scripts compare them, not this one). Decode dispatches per token are read from the recorded pass.
// CHUNK_SWEEP=64,128,256 (with ONLY_TIER): instead of the run above, load one engine per prefill chunk in the same page, run the 12 llama.cpp prompts on each, then
// CHUNK_ROUNDS (default 5) rounds of one cold 1630 token TTFT per engine, the engines alternating inside every round, so background GPU load hits every chunk alike.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execSync } from 'node:child_process';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const MODEL = process.argv[2], REFS = process.argv[3];
const OUT = process.argv[4] ?? path.join(REPO, 'research/receipts/live_lora_hotswap_bonsai2_2b_raw.json');
const PREFILL_CHUNK = process.env.PREFILL_CHUNK ? Number(process.env.PREFILL_CHUNK) : null;
if (PREFILL_CHUNK !== null && !(Number.isInteger(PREFILL_CHUNK) && PREFILL_CHUNK > 8)) { console.error('PREFILL_CHUNK must be an integer above 8'); process.exit(2); }
const SKIP_LORA = process.env.SKIP_LORA === '1';
const REAL = process.env.REAL_ADAPTER ?? null;
if (REAL && !(fs.existsSync(path.join(REAL, 'adapter_config.json')) && fs.existsSync(path.join(REAL, 'adapter_model.safetensors')))) { console.error(`REAL_ADAPTER ${REAL} has no adapter_config.json + adapter_model.safetensors`); process.exit(2); }
const LOGITS_DIR = process.env.LOGITS_DIR ?? null;
const CHUNK_SWEEP = process.env.CHUNK_SWEEP ? process.env.CHUNK_SWEEP.split(',').map(Number) : null;
const CHUNK_ROUNDS = Number(process.env.CHUNK_ROUNDS ?? 5);
if (!MODEL || !fs.existsSync(MODEL) || !REFS || !fs.existsSync(REFS)) { console.error('usage: node scripts/bench-lora-bonsai2-chrome.mjs <model.gguf> <refs.json> [out.json]'); process.exit(2); }
const REF = JSON.parse(fs.readFileSync(REFS, 'utf8'));
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const contention = { when: new Date().toISOString(), loadAverage: os.loadavg().map((v) => Math.round(v * 100) / 100), llamaProcesses: sh('pgrep -fl "llama-server|llama-completion"').split('\n').filter(Boolean) };
console.log('M1 load average', contention.loadAverage.join(' '), '| llama processes:', contention.llamaProcesses.join(' ; ') || 'none');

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

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lora-bench-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (req.method === 'OPTIONS') { res.writeHead(204, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range' }); res.end(); return; }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/decoder.mjs') return serve(req, res, path.join(tmp, 'decoder.mjs'), 'application/javascript');
  if (u === '/model.gguf') return serve(req, res, MODEL, 'application/octet-stream');
  if (REAL && u === '/real/adapter_config.json') return serve(req, res, path.join(REAL, 'adapter_config.json'), 'application/json');
  if (REAL && u === '/real/adapter_model.safetensors') return serve(req, res, path.join(REAL, 'adapter_model.safetensors'), 'application/octet-stream');
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [], pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
await page.addInitScript(() => {
  window.__wasm = 0;
  for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) {
    const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); };
  }
  for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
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
const ONLY = process.env.ONLY_TIER;
const results = [];
for (const tier of TIERS) {
  if (ONLY && tier.name !== ONLY) continue;
  if (PREFILL_CHUNK !== null) tier.opts = { ...tier.opts, prefillChunk: PREFILL_CHUNK };
  if (CHUNK_SWEEP) {
    const e0 = consoleErrors.length, p0 = pageErrors.length;
    const sw = await page.evaluate(async ({ url, tier, refs, chunks, rounds }) => {
      const dec = window.__dec, engs = [];
      for (const ch of chunks) engs.push({ ch, eng: await dec.loadGguf(url, { ...tier.opts, prefixCache: undefined, prefillChunk: ch }) });
      const gen = async (eng, ids, n) => {
        const s0 = performance.now(); let tf = 0; const out = [];
        for await (const c of eng.generateIds(ids, { maxNewTokens: n })) { if (!out.length) tf = performance.now(); out.push(c.token); }
        return { out, ttftMs: tf - s0 };
      };
      const res = [];
      for (const { ch, eng } of engs) {
        await gen(eng, eng.tok.encodeRawPrompt('Say hi.'), 4);
        let exact = 0; const firstDiffs = [];
        for (const ref of refs) {
          eng.reset(); const ids = eng.tok.encode(ref.prompt); const g = await gen(eng, ids, 64);
          let k = 0; while (k < ref.ids.length && k < g.out.length && ref.ids[k] === g.out[k]) k++;
          const ok = k === ref.ids.length && g.out.length === ref.ids.length && ids.length === ref.promptIds.length && ids.every((v, i) => v === ref.promptIds[i]);
          if (ok) exact++; else firstDiffs.push({ kind: ref.kind, firstDiff: k });
        }
        res.push({ chunk: ch, parityExact: exact, parityTotal: refs.length, firstDiffs, cold: [], decodeProbe: [] });
      }
      const base = 'The quick brown fox jumps over the lazy dog while a hybrid delta network reads tokens in a browser. ';
      const li = engs[0].eng.tok.encodeRawPrompt(base.repeat(160)).slice(0, 1630);
      for (const { eng } of engs) { eng.reset(); await gen(eng, li, 1); }
      for (let r = 0; r < rounds; r++) {
        const order = r % 2 ? [...engs.keys()].reverse() : [...engs.keys()];
        for (const i of order) {
          const { eng } = engs[i];
          eng.reset(); res[i].cold.push((await gen(eng, li, 1)).ttftMs);
          // contention probe: 32 greedy decode tokens right after, same prompt for every engine
          eng.reset(); const p = eng.tok.encodeRawPrompt('Once upon a time,'); const t0 = performance.now(); const g = await gen(eng, p, 33); res[i].decodeProbe.push(32 * 1000 / (performance.now() - t0 - g.ttftMs));
        }
      }
      const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
      for (const r of res) { r.coldMedian = med(r.cold); r.decodeProbeMedian = med(r.decodeProbe); }
      const errs = engs.map(({ eng }) => eng.deviceErrors().errors.length);
      for (const { eng } of engs) eng.dispose();
      return { promptTokens: li.length, rounds, res, deviceErrors: errs, wasm: window.__wasm };
    }, { url: `${base}/model.gguf`, tier, refs: REF, chunks: CHUNK_SWEEP, rounds: CHUNK_ROUNDS });
    sw.consoleErrors = consoleErrors.slice(e0); sw.pageErrors = pageErrors.slice(p0); sw.tier = tier.name; sw.chunkSweep = true;
    for (const r of sw.res) console.log(`[${tier.name}] chunk ${r.chunk}: parity ${r.parityExact}/${r.parityTotal}, cold TTFT ${r.cold.map((v) => v.toFixed(0)).join(' ')} median ${r.coldMedian.toFixed(1)} ms, decode probe median ${r.decodeProbeMedian.toFixed(1)} tok/s`);
    console.log(`   device errors ${sw.deviceErrors.join(',')} console ${sw.consoleErrors.length} page ${sw.pageErrors.length} wasm ${sw.wasm}`);
    results.push(sw);
    continue;
  }
  const e0 = consoleErrors.length, p0 = pageErrors.length;
  const r = await page.evaluate(async ({ url, tier, refs, skipLora, realUrl, wantLogits }) => {
    const dec = window.__dec;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const dev = await adapter.requestDevice({ requiredFeatures: tier.feats.filter((f) => adapter.features.has(f)) });
    const valErrors = []; dev.addEventListener('uncapturederror', (e) => valErrors.push(String(e.error?.message ?? e)));
    dev.pushErrorScope('validation');
    const selftest = await dec.verifyGgmlKernels(dev, { xf16: tier.xf16, reduce: tier.reduce });
    const loraKat = await dec.verifyLoraKernels(dev, { f16: tier.xf16, reduce: tier.reduce });
    const scopeErr = await dev.popErrorScope();
    dev.destroy();
    const t0 = performance.now();
    const eng = await dec.loadGguf(url, tier.opts);
    const loadMs = performance.now() - t0;
    const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
    const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
    const shaIds = async (ids) => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(ids.join(','))));
    const shaF32 = async (f) => hex(await crypto.subtle.digest('SHA-256', f.buffer.slice(f.byteOffset, f.byteOffset + f.byteLength)));
    const gen = async (ids, n, o = {}) => {
      const s0 = performance.now(); let tf = 0; const out = [];
      for await (const ch of eng.generateIds(ids, { maxNewTokens: n, ...o })) { if (!out.length) tf = performance.now(); out.push(ch.token); }
      const te = performance.now();
      return { out, ttftMs: tf - s0, toks: out.length > 1 ? ((out.length - 1) * 1000) / (te - tf) : 0, stop: eng.lastStopReason };
    };
    // exact-match parity against llama.cpp (the 12 prompts), reused before and after the adapter swaps
    const runParity = async () => {
      const parity = [];
      for (const ref of refs) {
        eng.reset();
        const ids = eng.tok.encode(ref.prompt);
        const promptEq = ids.length === ref.promptIds.length && ids.every((v, i) => v === ref.promptIds[i]);
        const g = await gen(ids, 64);
        const want = ref.ids;
        let first = -1; const n = Math.min(want.length, g.out.length);
        for (let k = 0; k < n; k++) if (want[k] !== g.out[k]) { first = k; break; }
        if (first < 0 && want.length !== g.out.length) first = n;
        parity.push({ kind: ref.kind, promptTokens: ids.length, promptTokensEqual: promptEq, refTokens: ref.ids.length, ourTokens: g.out.length, firstDiff: first, exact: first < 0 && promptEq, text: eng.tok.decode(g.out).slice(0, 80), ids: g.out });
      }
      return parity;
    };
    await gen(eng.tok.encodeRawPrompt('Say hi.'), 4);
    const parity = await runParity();
    let perf = null;
    const base = 'The quick brown fox jumps over the lazy dog while a hybrid delta network reads tokens in a browser. ';
    const li = eng.tok.encodeRawPrompt(base.repeat(160)).slice(0, 1630);
    const sfx = eng.tok.encode(' Meanwhile, in the harbor town, fishermen mended their nets and counted the morning catch while gulls wheeled overhead and the tide came slowly in across the sand. '.repeat(8)).slice(0, 230);
    if (tier.perf) {
      const dec1 = [];
      for (let i = 0; i < 3; i++) { eng.reset(); const g = await gen(eng.tok.encodeRawPrompt('Once upon a time, in a small village by the sea,'), 192); dec1.push({ toks: g.toks, n: g.out.length }); }
      const cold = [];
      await gen(li, 1);
      for (let i = 0; i < 3; i++) { eng.reset(); const g = await gen(li, 1); cold.push(g.ttftMs); }
      const prefix = li.slice(0, 1400), second = [...prefix, ...sfx];
      const cached = [];
      for (let i = 0; i < 3; i++) {
        eng.reset();
        const a = await gen(li, 1, { savePrefixTokens: 1400 });
        const b = await gen(second, 1);
        cached.push({ saveRunTtftMs: a.ttftMs, hitTtftMs: b.ttftMs, reusedTokens: eng.lastReusedTokens, suffixTokens: second.length - eng.lastReusedTokens, firstTok: b.out[0] });
      }
      eng.reset(); const cold2 = await gen(second, 1); const reusedCold = eng.lastReusedTokens;
      perf = { decodeRuns: dec1, decodeToksMedian: med(dec1.map((d) => d.toks)), coldPromptTokens: li.length, coldTtftMs: cold, coldTtftMsMedian: med(cold), cached, cachedHitTtftMsMedian: med(cached.map((c) => c.hitTtftMs)),
        cachedFirstTokEqualsCold: cached.every((c) => c.firstTok === cold2.out[0]), coldSecondTtftMs: cold2.ttftMs, coldSecondReused: reusedCold };
    }
    const vramBeforeLora = eng.vramReport();
    // determinism control, no adapter ever loaded: four identical one prompt prefills; their raw logits say whether the trunk itself is run to run bit exact on this tier
    const P = eng.tok.encode('The three most important things to know about WebGPU are');
    const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
    const ctl = [];
    for (let i = 0; i < 4; i++) { eng.reset(); await eng.prefill(P); ctl.push(await eng.readLogits()); }
    const ctlHashes = []; for (const l of ctl) ctlHashes.push(await shaF32(l));
    const control = { runs: 4, logitsSha256: ctlHashes, trunkRunToRunBitExact: ctlHashes.every((h) => h === ctlHashes[0]), maxAbsLogitSpread: Math.max(...ctl.map((l) => maxAbs(ctl[0], l))) };
    // decode dispatches per token of the recorded pass (key 1 = C 1, conv parity 0) and the pipeline labels it runs, for the active adapter
    const passStat = () => { const rp = eng.passes?.get(1); return rp ? { dispatches: rp.ops.length, pipelines: rp.ops.map((o) => o.p.label) } : null; };
    const b64 = (f) => { const u8 = new Uint8Array(f.buffer, f.byteOffset, f.byteLength); let s = ''; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s); };
    const nullPass = passStat();
    if (skipLora) {
      const info = { ...eng.adapterInfo }, errs = eng.deviceErrors(), gg = eng.ggufInfo, prefillChunk = eng.opts?.prefillChunk ?? null;
      eng.dispose();
      return { loadMs, info, errs, vramBeforeLora, control, gg, parity, perf, selftest, loraKat, lora: null, nullPass, prefillChunk, valErrors, scopeErr: scopeErr ? scopeErr.message : null, wasm: window.__wasm };
    }

    // ------------------------------------------------------------------------------------ live LoRA hot-swap on the same engine
    const cfg = eng.deviceInfo().config;
    const lora = { loaded: [], swap: null, decode: null, proof: null, afterParity: null, identities: null, prefixIsolation: null, coldTtft: null };
    const dataR8 = dec.createSyntheticLoraAdapter(cfg, { r: 8, alpha: 16, seed: 801, bStd: 0.02 });
    const dataR32 = dec.createSyntheticLoraAdapter(cfg, { r: 32, alpha: 64, seed: 3201, bStd: 0.02 });
    const peft = dec.exportPeftAdapter(dataR8, cfg, 'F16');   // r8 goes through the real PEFT parser (adapter_config.json + F16 safetensors)
    if (realUrl) { const tr = performance.now(); lora.loaded.push({ id: 'real', via: 'PEFT adapterConfigUrl + safetensorsUrl (HTTP)', ...(await eng.loadLoraAdapter('real', { adapterConfigUrl: realUrl + '/adapter_config.json', safetensorsUrl: realUrl + '/adapter_model.safetensors' })), loadMs: performance.now() - tr }); }
    const tl0 = performance.now();
    lora.loaded.push({ id: 'r8', via: 'PEFT adapter_config.json + adapter_model.safetensors (F16)', safetensorsBytes: peft.safetensors.length, ...(await eng.loadLoraAdapter('r8', { adapterConfig: peft.adapterConfig, safetensors: peft.safetensors })), loadMs: performance.now() - tl0 });
    const tl1 = performance.now();
    lora.loaded.push({ id: 'r32', via: 'in-memory createSyntheticLoraAdapter', ...(await eng.loadLoraAdapter('r32', dataR32)), loadMs: performance.now() - tl1 });
    const stat = (a) => { const s = [...a].sort((x, y) => x - y); return { n: s.length, median: s[Math.floor(s.length / 2)], p99: s[Math.floor(s.length * 0.99)], max: s[s.length - 1], mean: s.reduce((p, c) => p + c, 0) / s.length }; };
    const warm = async (id) => { eng.setActiveLora(id); eng.reset(); await gen(P, 8); };
    // first activation of each adapter records its decode passes once: measure that separately from the swap itself
    const firstUse = {};
    for (const id of [null, 'r8', 'r32']) { const a0 = performance.now(); eng.setActiveLora(id); const a1 = performance.now(); eng.reset(); await gen(P, 8); firstUse[id ?? 'null'] = { swapMs: a1 - a0, firstGenerate8Ms: performance.now() - a1 }; }
    // swap latency: 1,000 round trips of 3 swaps, each setActiveLora timed on its own (performance.now), plus a batched mean
    const ids3 = [null, 'r8', 'r32'], each = { toNull: [], toR8: [], toR32: [] };
    for (let i = 0; i < 1000; i++) for (const id of ids3) {
      const a = performance.now(); eng.setActiveLora(id); const b = performance.now();
      (id === null ? each.toNull : id === 'r8' ? each.toR8 : each.toR32).push(b - a);
    }
    const b0 = performance.now(); for (let i = 0; i < 3000; i++) eng.setActiveLora(ids3[(i + 1) % 3]); const batchMs = performance.now() - b0;
    eng.setActiveLora(null);
    lora.swap = { firstUse, timerResolutionNote: 'performance.now() in this page', toNull: stat(each.toNull), toR8: stat(each.toR8), toR32: stat(each.toR32), batched3000: { totalMs: batchMs, meanMsPerSwap: batchMs / 3000 },
      allSwapsMedianMs: med([...each.toNull, ...each.toR8, ...each.toR32]), allSwapsMaxMs: Math.max(...each.toNull, ...each.toR8, ...each.toR32) };

    // decode overhead: 3 runs x 192 tokens per mode on the fast tier (1 run x 64 elsewhere), modes interleaved by block
    const nTok = tier.perf ? 192 : 64, runs = tier.perf ? 3 : 1;
    const modes = realUrl ? [null, 'r8', 'r32', 'real'] : [null, 'r8', 'r32'], dec2 = {}, passes = {};
    for (const m of modes) { await warm(m); dec2[m ?? 'null'] = []; passes[m ?? 'null'] = passStat(); }
    for (let i = 0; i < runs; i++) for (const m of modes) {
      eng.setActiveLora(m); eng.reset();
      const g = await gen(eng.tok.encodeRawPrompt('Once upon a time, in a small village by the sea,'), nTok);
      dec2[m ?? 'null'].push({ toks: g.toks, n: g.out.length });
    }
    const d = {}; for (const k of Object.keys(dec2)) d[k] = { runs: dec2[k], median: med(dec2[k].map((x) => x.toks)) };
    d.overheadPctR8 = (1 - d.r8.median / d.null.median) * 100; d.overheadPctR32 = (1 - d.r32.median / d.null.median) * 100;
    if (realUrl) d.overheadPctReal = (1 - d.real.median / d.null.median) * 100;
    lora.decode = d;
    lora.dispatches = Object.fromEntries(Object.entries(passes).map(([k, v]) => [k, v && { perToken: v.dispatches, extraVsNull: v.dispatches - passes.null.dispatches, pipelines: v.pipelines }]));
    eng.setActiveLora(null);

    // zero-forgetting proof: null -> r8 -> r32 -> null, tokens and raw logits hashed
    const stepRun = async (id) => {
      eng.setActiveLora(id); eng.reset();
      const g = await gen(P, 64);
      eng.reset(); await eng.prefill(P); const lg = await eng.readLogits();
      return { id: id ?? 'null', ids: g.out, idsSha256: await shaIds(g.out), logitsSha256: await shaF32(lg), lg, text: eng.tok.decode(g.out).slice(0, 80) };
    };
    const seq = [];
    for (const id of [null, 'r8', 'r32', null]) seq.push(await stepRun(id));
    const [s0, s1, s2, s3] = seq;
    const sReal = realUrl ? await stepRun('real') : null;
    eng.setActiveLora(null);   // the after-swap parity below runs with no adapter active
    lora.steps = [...seq, ...(sReal ? [sReal] : [])].map((s) => ({ id: s.id, ids: s.ids, logitsSha256: s.logitsSha256, logitsB64: wantLogits ? b64(s.lg) : undefined }));
    const tokDiff = (a, b) => { let k = 0; while (k < a.length && k < b.length && a[k] === b[k]) k++; return k === a.length && a.length === b.length ? -1 : k; };
    lora.proof = { prompt: 'The three most important things to know about WebGPU are', steps: seq.map((s) => ({ id: s.id, tokens: s.ids.length, idsSha256: s.idsSha256, logitsSha256: s.logitsSha256, text: s.text })),
      r8ChangesTokens: s1.idsSha256 !== s0.idsSha256, r8FirstDiff: tokDiff(s0.ids, s1.ids), r32ChangesTokens: s2.idsSha256 !== s0.idsSha256 && s2.idsSha256 !== s1.idsSha256, r32FirstDiffVsNull: tokDiff(s0.ids, s2.ids), r32FirstDiffVsR8: tokDiff(s1.ids, s2.ids),
      nullRestoredTokensBitExact: s3.idsSha256 === s0.idsSha256, nullRestoredLogitsBitExact: s3.logitsSha256 === s0.logitsSha256, nullRestoredMaxAbsLogitDiff: maxAbs(s0.lg, s3.lg), nullRestoredTokensEqualCount: (() => { let k = 0; while (k < s0.ids.length && k < s3.ids.length && s0.ids[k] === s3.ids[k]) k++; return k; })(), adaptersChangeLogits: s1.logitsSha256 !== s0.logitsSha256 && s2.logitsSha256 !== s0.logitsSha256 };
    lora.afterParity = await runParity();   // adapters stay loaded; no adapter active
    lora.afterParityIdsEqualBefore = lora.afterParity.every((p, i) => p.ids.length === parity[i].ids.length && p.ids.every((v, k) => v === parity[i].ids[k]));

    // identities that prove the plumbing: zero-B adapter == null (split SwiGLU path included); rank duplication (r16 = [A;A], [B B], alpha 8 -> scale 0.5) == r8 alpha 8 scale 1
    const zero = dec.createSyntheticLoraAdapter(cfg, { r: 8, alpha: 16, seed: 5, zeroB: true });
    await eng.loadLoraAdapter('zeroB', zero);
    const X = dec.createSyntheticLoraAdapter(cfg, { r: 8, alpha: 8, seed: 77, bStd: 0.02 });
    const Y = { r: 16, alpha: 8, rsLora: false, modules: new Map() };
    for (const [k, p] of X.modules) {
      const A2 = new Float32Array(2 * p.A.length); A2.set(p.A, 0); A2.set(p.A, p.A.length);
      const B2 = new Float32Array(p.outDim * 16); for (let o = 0; o < p.outDim; o++) { for (let j = 0; j < 8; j++) { B2[o * 16 + j] = p.B[o * 8 + j]; B2[o * 16 + 8 + j] = p.B[o * 8 + j]; } }
      Y.modules.set(k, { r: 16, inDim: p.inDim, outDim: p.outDim, scale: 8 / 16, A: A2, B: B2 });
    }
    await eng.loadLoraAdapter('dupX', X); await eng.loadLoraAdapter('dupY', Y);
    const logitsOf = async (id) => { eng.setActiveLora(id); eng.reset(); await eng.prefill(P); return eng.readLogits(); };
    const l0 = await logitsOf(null), lz = await logitsOf('zeroB'), lx = await logitsOf('dupX'), ly = await logitsOf('dupY');
    const absMax = (a) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i])); return m; };
    const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
    const gz = await (async () => { eng.setActiveLora('zeroB'); eng.reset(); return gen(P, 64); })();
    eng.setActiveLora(null); eng.reset(); const g0 = await gen(P, 64);
    eng.setActiveLora('dupX'); eng.reset(); const gx = await gen(P, 64);
    eng.setActiveLora('dupY'); eng.reset(); const gy = await gen(P, 64);
    eng.setActiveLora(null);
    lora.identities = { logitScale: absMax(l0),
      zeroB: { maxAbsLogitDiffVsNull: maxAbs(l0, lz), sameArgmax: argmax(l0) === argmax(lz), tokensEqualNull64: gz.out.length === g0.out.length && gz.out.every((v, i) => v === g0.out[i]) },
      rankDup: { maxAbsLogitDiff: maxAbs(lx, ly), maxAbsLogitDiffXvsNull: maxAbs(lx, l0), sameArgmax: argmax(lx) === argmax(ly), tokensEqual64: gx.out.length === gy.out.length && gx.out.every((v, i) => v === gy.out[i]), tokensDifferFromNull: gx.out.some((v, i) => v !== g0.out[i]) } };
    for (const id of ['zeroB', 'dupX', 'dupY']) eng.unloadLoraAdapter(id);

    // prefix cache isolation (fast tier has the cache on): a prefix saved under r8 is invisible to null and r32, and hits under r8
    if (tier.opts.prefixCache) {
      const prefix = li.slice(0, 400), second = [...prefix, ...sfx.slice(0, 40)];
      const reused = {};
      eng.setActiveLora('r8'); eng.reset();
      await gen([...prefix, ...sfx.slice(0, 5)], 1, { savePrefixTokens: 400 });
      const stats = eng.prefixCacheStats();
      for (const id of ['r8', null, 'r32', 'r8']) { eng.setActiveLora(id); eng.reset(); await gen(second, 1); reused[(id ?? 'null') + (id === 'r8' ? (reused.r8 === undefined ? '_first' : '_again') : '')] = eng.lastReusedTokens; }
      eng.setActiveLora(null);
      lora.prefixIsolation = { savedUnder: 'r8', prefixTokens: 400, slotsAfterSave: stats?.slotCount ?? null, reusedTokens: reused,
        isolated: reused.r8_first === 400 && reused.null === 0 && reused.r32 === 0, hitUnderSameAdapter: reused.r8_first === 400 };
      // cold TTFT (1630 tokens) with the adapters active, median of 3
      const cold = {};
      for (const m of [null, 'r8', 'r32']) { eng.setActiveLora(m); const xs = [], reused = []; await gen(li, 1); for (let i = 0; i < 3; i++) { eng.reset(); xs.push((await gen(li, 1)).ttftMs); reused.push(eng.lastReusedTokens); } cold[m ?? 'null'] = { runs: xs, median: med(xs), reusedTokens: reused }; }
      eng.setActiveLora(null);
      lora.coldTtft = cold;
      if (realUrl) { eng.setActiveLora('real'); const xs = []; await gen(li, 1); for (let i = 0; i < 3; i++) { eng.reset(); xs.push((await gen(li, 1)).ttftMs); } cold.real = { runs: xs, median: med(xs) }; eng.setActiveLora(null); }
    }
    lora.listed = eng.listLoraAdapters(); lora.activeAtEnd = eng.getActiveLora(); lora.adapterInfo = eng.loraAdapterInfo();
    const info = { ...eng.adapterInfo }, errs = eng.deviceErrors(), vram = eng.vramReport(), gg = eng.ggufInfo, loadReported = eng.loadMs;
    eng.dispose();
    return { loadMs, loadReported, info, errs, vram, vramBeforeLora, control, gg, parity, perf, selftest, loraKat, lora, nullPass, valErrors, scopeErr: scopeErr ? scopeErr.message : null, wasm: window.__wasm };
  }, { url: `${base}/model.gguf`, tier, refs: REF, skipLora: SKIP_LORA, realUrl: REAL ? `${base}/real` : null, wantLogits: !!LOGITS_DIR });
  r.consoleErrors = consoleErrors.slice(e0); r.pageErrors = pageErrors.slice(p0);
  r.tier = tier.name;
  const bad = r.selftest.filter((x) => !x.ok), badL = r.loraKat.filter((x) => !x.ok);
  console.log(`[${tier.name}] tier=${r.info.tier} load=${r.loadMs.toFixed(0)}ms KAT ${r.selftest.length - bad.length}/${r.selftest.length} + LoRA KAT ${r.loraKat.length - badL.length}/${r.loraKat.length}, parity ${r.parity.filter((p) => p.exact).length}/${r.parity.length}, dawn=${r.errs.errors.length} lost=${r.errs.lostReason} val=${r.valErrors.length} console=${r.consoleErrors.length} page=${r.pageErrors.length} wasm=${r.wasm}`);
  r.parity.filter((p) => !p.exact).forEach((p) => console.log('   MISMATCH', JSON.stringify({ ...p, ids: undefined })));
  badL.forEach((x) => console.log('   LoRA KAT FAIL', JSON.stringify(x)));
  { const fz = r.loraKat.filter((x) => x.kernel === 'lora-fused'); if (fz.length) console.log(`   fused epilogue KAT ${fz.filter((x) => x.ok).length}/${fz.length}, max |fused - two-pass| / scale ${Math.max(...fz.map((x) => x.maxAbsVsTwoPass)).toExponential(2)}, max rel vs f64 ${Math.max(...fz.map((x) => x.maxRel)).toExponential(2)}`); }
  if (r.perf) console.log('   perf', JSON.stringify({ decodeToksMedian: r.perf.decodeToksMedian, cold: r.perf.coldTtftMsMedian, cachedHit: r.perf.cachedHitTtftMsMedian }));
  if (LOGITS_DIR && r.lora) {
    fs.mkdirSync(LOGITS_DIR, { recursive: true });
    for (const st of r.lora.steps) if (st.logitsB64) { fs.writeFileSync(path.join(LOGITS_DIR, `${tier.name}.${st.id}.${r.lora.steps.indexOf(st)}.f32`), Buffer.from(st.logitsB64, 'base64')); delete st.logitsB64; }
  }
  console.log(`   null decode pass: ${r.nullPass?.dispatches} dispatches per token${r.lora?.dispatches ? ' | ' + Object.entries(r.lora.dispatches).map(([k, v]) => `${k} ${v?.perToken} (+${v?.extraVsNull})`).join(', ') : ''}`);
  if (!r.lora) { results.push(r); continue; }
  const L = r.lora;
  console.log('   lora swap median/max ms', L.swap.allSwapsMedianMs.toFixed(4), L.swap.allSwapsMaxMs.toFixed(3), 'batched mean', L.swap.batched3000.meanMsPerSwap.toFixed(5), '| decode tok/s null/r8/r32', L.decode.null.median.toFixed(2), L.decode.r8.median.toFixed(2), L.decode.r32.median.toFixed(2));
  console.log('   proof', JSON.stringify({ r8Changes: L.proof.r8ChangesTokens, r32Changes: L.proof.r32ChangesTokens, tokExact: L.proof.nullRestoredTokensBitExact, trunkBitExactRunToRun: r.control.trunkRunToRunBitExact, logitsExact: L.proof.nullRestoredLogitsBitExact, afterParityEqual: L.afterParityIdsEqualBefore, afterParity: L.afterParity.filter((p) => p.exact).length }));
  console.log('   identities', JSON.stringify(L.identities));
  if (L.prefixIsolation) console.log('   prefix isolation', JSON.stringify(L.prefixIsolation));
  results.push(r);
}
const receipt = { when: new Date().toISOString(), env_knobs: { ONLY_TIER: ONLY ?? null, PREFILL_CHUNK, CHUNK_SWEEP, CHUNK_ROUNDS, SKIP_LORA, REAL_ADAPTER: REAL, LOGITS_DIR }, model: path.basename(MODEL), modelBytes: fs.statSync(MODEL).size, modelSha256: crypto.createHash('sha256').update(fs.readFileSync(MODEL)).digest('hex'), contention, env, tiers: results };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2));
console.log('raw ->', OUT);
await browser.close(); server.close();
