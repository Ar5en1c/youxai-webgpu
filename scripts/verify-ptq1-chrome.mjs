// SPDX-License-Identifier: Apache-2.0
// Live Chrome WebGPU verification of the PTQ1_0 / TQ / K-quant GGUF loads on the 3 kernel tiers (fast-sg32-f16, portable-wg-f16, portable-wg-f32).
//   node scripts/verify-ptq1-chrome.mjs <model.gguf> <reference.gguf | -> <out.json> [--refs refs.json] [--tiers fast|all] [--only <tier name>] [--no-kat] [--tokens N]
//
// Modes
//   reference given  : per tier, load <model> and <reference> (for Ternary-Bonsai-2-4B: the PTQ1_0 file and its PQ2_0 twin), run the same greedy protocol on both and
//                      compare the SHA-256 of the 48 generated token ids and of the raw f32 logits (after prefill and after the last decode step). Bit identity is the gate.
//   reference "-"    : smoke test of one file (fast tier by default): load, decode tok/s, text, GPU bytes, errors.
//   --refs refs.json : llama.cpp parity (scripts/make-llama-refs.mjs output, 12 prompts x 64 greedy tokens), token by token, on every selected tier.
// Every run records: GGML kernel known-answer test (unless --no-kat), load ms, standalone repack ms (every weight tensor through repackForGpu, read time excluded),
// decode tok/s (median of 3), M1 load average before the tier, Dawn / validation / console / page errors, WebAssembly calls, GPU bytes. llama-server must be stopped:
// the script refuses to run while one is alive.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
// PLAYWRIGHT_PATH (a playwright package dir or its index.mjs) and CHROME_PATH override the Mac defaults, so the same script runs on Windows.
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const argv = process.argv.slice(2), pos = [], flags = {};
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === '--refs' || argv[i] === '--tiers' || argv[i] === '--tokens' || argv[i] === '--only') flags[argv[i].slice(2)] = argv[++i];
  else if (argv[i] === '--no-kat') flags.noKat = true;
  else pos.push(argv[i]);
}
const [MODEL, REFMODEL, OUT] = pos;
const REFMODEL_ON = REFMODEL && REFMODEL !== '-';
if (!MODEL || !fs.existsSync(MODEL) || !REFMODEL || !OUT || (REFMODEL_ON && !fs.existsSync(REFMODEL))) {
  console.error('usage: node scripts/verify-ptq1-chrome.mjs <model.gguf> <reference.gguf | -> <out.json> [--refs refs.json] [--tiers fast|all] [--no-kat] [--tokens N]');
  process.exit(2);
}
const LLAMA_REFS = flags.refs ? JSON.parse(fs.readFileSync(flags.refs, 'utf8')) : null;
const NTOK = Number(flags.tokens ?? 48);
const TIER_SET = flags.tiers ?? (REFMODEL_ON || LLAMA_REFS ? 'all' : 'fast');

// llama-server and stray Chrome checks: timing is only valid on a quiet machine
const pg = (pat) => { try { return execFileSync('pgrep', ['-f', pat], { encoding: 'utf8' }).trim().split('\n').filter(Boolean); } catch { return []; } };
const llamaPids = pg('llama-server');
if (llamaPids.length) { console.error('llama-server is running (pid ' + llamaPids.join(',') + '): stop it before timing'); process.exit(3); }

// Other Chrome main processes (the user's own browser) are left alone; their count is recorded in the receipt so a timing can be read in that context.
const otherChromeMains = pg('Google Chrome.app/Contents/MacOS/Google Chrome$').length;
const loadavgAtStart = os.loadavg().map((x) => Number(x.toFixed(2)));

const sha = (u8) => crypto.createHash('sha256').update(u8).digest('hex');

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

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ptq1-chrome-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (req.method === 'OPTIONS') { res.writeHead(204, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range' }); res.end(); return; }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/decoder.mjs') return serve(req, res, path.join(tmp, 'decoder.mjs'), 'application/javascript');
  if (u === '/model.gguf') return serve(req, res, MODEL, 'application/octet-stream');
  if (u === '/ref.gguf' && REFMODEL_ON) return serve(req, res, REFMODEL, 'application/octet-stream');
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
    limits: { maxComputeWorkgroupStorageSize: a.limits.maxComputeWorkgroupStorageSize, maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize } };
});
console.log('Chrome GPU:', JSON.stringify(env.adapter), env.features.join(','));

const CTX = Number(process.env.MAX_CONTEXT ?? 1024);
const ALL_TIERS = [
  { name: 'fast-sg32-f16', opts: { maxContext: CTX }, xf16: true, reduce: 'subgroup', feats: ['shader-f16', 'subgroups'] },
  { name: 'portable-wg-f16', opts: { reduce: 'workgroup', maxContext: CTX }, xf16: true, reduce: 'workgroup', feats: ['shader-f16'] },
  { name: 'portable-wg-f32', opts: { reduce: 'workgroup', precision: 'f32', maxContext: CTX }, xf16: false, reduce: 'workgroup', feats: [] },
];
const TIERS = flags.only ? ALL_TIERS.filter((t) => t.name === flags.only) : TIER_SET === 'all' ? ALL_TIERS : ALL_TIERS.slice(0, 1);
const PROMPT = 'The capital of France is';
const TEXT_PROMPT = 'Once upon a time, in a small village by the sea,';

const results = [];
for (const tier of TIERS) {
  const e0 = consoleErrors.length, p0 = pageErrors.length;
  const loadavgBefore = os.loadavg().map((x) => Number(x.toFixed(2)));
  const r = await page.evaluate(async ({ tier, models, ntok, refs, kat, prompt, textPrompt }) => {
    const dec = window.__dec, out = { models: {} };
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    // 1. kernel known-answer test of every supported type on a device with exactly this tier's features
    if (kat) {
      const dev = await adapter.requestDevice({ requiredFeatures: tier.feats.filter((f) => adapter.features.has(f)) });
      const valErrors = []; dev.addEventListener('uncapturederror', (e) => valErrors.push(String(e.error?.message ?? e)));
      dev.pushErrorScope('validation');
      const rows = await dec.verifyGgmlKernels(dev, { xf16: tier.xf16, reduce: tier.reduce });
      const scope = await dev.popErrorScope();
      dev.destroy();
      const bad = rows.filter((x) => !x.ok), worst = {};
      for (const x of rows) { const k = x.type + (x.type2 ? '+' + x.type2 : ''); worst[k] = Math.max(worst[k] ?? 0, x.maxRel); }
      out.kat = { cases: rows.length, failed: bad.length, failures: bad.slice(0, 8), valErrors, scope: scope ? scope.message : null, worstRelErrByType: worst };
    }
    const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
    for (const [key, url] of Object.entries(models)) {
      // 2. standalone repack time: every weight tensor of the file through repackForGpu (reads excluded)
      let repack = null;
      {
        // parseGguf + Range reads, independent of the model config, so a file the engine refuses to configure can still be repacked and measured
        const src = dec.toByteSource(url), file = await dec.parseGguf(src);
        const readRaw = async (t) => {
          const o = new Uint8Array(t.byteLength);
          for (let at = 0; at < t.byteLength; at += 32 << 20) {
            const n = Math.min(32 << 20, t.byteLength - at); let got = 0;
            while (got < n) { const b = await src.read(t.absOffset + at + got, n - got); if (!b.length) throw Error('short read of ' + t.name); const take = Math.min(b.length, n - got); o.set(take === b.length ? b : b.subarray(0, take), at + got); got += take; }
          }
          return o;
        };
        let readMs = 0, repackMs = 0, rawBytes = 0, gpuBytes = 0, tensors = 0;
        const byType = {}, fileTypes = {};
        for (const t of file.tensors.values()) {
          const nm = dec.ggmlTypeName(t.type); fileTypes[nm] = (fileTypes[nm] ?? 0) + 1;
          if (!/\.weight$/.test(t.name)) continue;
          let supported = true; try { dec.gpuQuant(t.type); } catch { supported = false; }
          if (!supported || t.ne.length !== 2) continue;
          const a0 = performance.now(); const raw = await readRaw(t); readMs += performance.now() - a0;
          const b0 = performance.now(); const g = dec.repackForGpu(t.type, raw); const dt = performance.now() - b0; repackMs += dt;
          rawBytes += raw.length; gpuBytes += g.length; tensors++;
          byType[nm] = (byType[nm] ?? 0) + 1;
        }
        repack = { repackMs, readMs, tensors, rawBytes, gpuBytes, tensorsByType: byType, fileTensorTypes: fileTypes, arch: String(file.kv.get('general.architecture') ?? ''), name: String(file.kv.get('general.name') ?? '') };
      }
      // 3. the engine load and the decode protocol
      const t0 = performance.now();
      let eng;
      try { eng = await dec.loadGguf(url, tier.opts); } catch (e) { out.models[key] = { loadError: String(e?.message ?? e), loadMs: null, repack, decodeToksMedian: null, deviceErrors: 0 }; continue; }
      const loadMs = performance.now() - t0;
      const gen = async (ids, n) => {
        const s0 = performance.now(); let tf = 0; const o = [];
        for await (const ch of eng.generateIds(ids, { maxNewTokens: n })) { if (!o.length) tf = performance.now(); o.push(ch.token); }
        const te = performance.now();
        return { out: o, ttftMs: tf - s0, toks: o.length > 1 ? ((o.length - 1) * 1000) / (te - tf) : 0, stop: eng.lastStopReason };
      };
      const f32sha = async () => { const l = await eng.readLogits(); const u = new Uint8Array(l.buffer, l.byteOffset, l.byteLength); const h = await crypto.subtle.digest('SHA-256', u); return { sha: [...new Uint8Array(h)].map((b) => b.toString(16).padStart(2, '0')).join(''), n: l.length, finite: l.every((v) => Number.isFinite(v)) }; };
      const idsSha = async (ids) => { const h = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(ids.join(','))); return [...new Uint8Array(h)].map((b) => b.toString(16).padStart(2, '0')).join(''); };
      await gen(eng.tok.encodeRawPrompt('Say hi.'), 4); // warm the pipelines
      const pids = eng.tok.encodeRawPrompt(prompt);
      eng.reset(); await gen(pids, 1);
      const logitsPrefill = await f32sha();
      eng.reset(); const g48 = await gen(pids, ntok);
      const logitsDecode = await f32sha();
      const tokensSha = await idsSha(g48.out);
      // decode speed: 3 runs of up to 128 tokens from a short prompt
      const dec1 = [];
      for (let i = 0; i < 3; i++) { eng.reset(); const g = await gen(eng.tok.encodeRawPrompt(textPrompt), 128); dec1.push({ toks: g.toks, n: g.out.length, ttftMs: g.ttftMs }); }
      eng.reset(); const gt = await gen(eng.tok.encodeRawPrompt(textPrompt), 64);
      // llama.cpp parity
      let parity = null;
      if (refs && key === 'model') {
        parity = [];
        for (const ref of refs) {
          eng.reset();
          const ids = eng.tok.encode(ref.prompt);
          const promptEq = ids.length === ref.promptIds.length && ids.every((v, i) => v === ref.promptIds[i]);
          const g = await gen(ids, 64);
          let first = -1; const n = Math.min(ref.ids.length, g.out.length);
          for (let k = 0; k < n; k++) if (ref.ids[k] !== g.out[k]) { first = k; break; }
          if (first < 0 && ref.ids.length !== g.out.length) first = n;
          parity.push({ kind: ref.kind, promptTokens: ids.length, promptTokensEqual: promptEq, refTokens: ref.ids.length, ourTokens: g.out.length, firstDiff: first, exact: first < 0 && promptEq, text: eng.tok.decode(g.out).slice(0, 80) });
        }
      }
      const info = { ...eng.adapterInfo }, errs = eng.deviceErrors(), vram = eng.vramReport(), loadReported = eng.loadMs;
      eng.dispose();
      out.models[key] = { loadMs, loadReportedMs: loadReported, repack, tier: info.tier, vram, deviceErrors: errs.errors.length, deviceErrorSamples: errs.errors.slice(0, 3).map(String), lostReason: errs.lostReason,
        promptTokens: pids.length, tokens: g48.out, tokensSha256: tokensSha, tokenCount: g48.out.length, logitsPrefill, logitsDecode,
        decodeToksRuns: dec1, decodeToksMedian: med(dec1.map((d) => d.toks)), sampleText: eng.tok.decode(gt.out), sampleTokens: gt.out.length, sampleStop: gt.stop, parity };
    }
    out.wasm = window.__wasm;
    return out;
  }, { tier, models: { model: `${base}/model.gguf`, ...(REFMODEL_ON ? { reference: `${base}/ref.gguf` } : {}) }, ntok: NTOK, refs: LLAMA_REFS, kat: !flags.noKat, prompt: PROMPT, textPrompt: TEXT_PROMPT });
  r.tier = tier.name;
  r.loadavgBeforeTier = loadavgBefore;
  r.consoleErrors = consoleErrors.slice(e0); r.pageErrors = pageErrors.slice(p0);
  const A = r.models.model, B = r.models.reference;
  if (A.loadError) { console.log(`[${tier.name}] ENGINE LOAD FAILED: ${A.loadError} | standalone repack ${A.repack.repackMs.toFixed(0)} ms over ${A.repack.tensors} tensors, ${(A.repack.gpuBytes / 1e6).toFixed(1)} MB GPU layout`); r.errorTotals = { dawnAndValidation: 0, console: consoleErrors.length - e0, page: pageErrors.length - p0, wasmCalls: r.wasm, loadFailed: true }; results.push(r); continue; }
  if (B) {
    r.compare = {
      tokensEqual: A.tokensSha256 === B.tokensSha256, logitsPrefillEqual: A.logitsPrefill.sha === B.logitsPrefill.sha, logitsDecodeEqual: A.logitsDecode.sha === B.logitsDecode.sha,
      loadMsModel: A.loadMs, loadMsReference: B.loadMs, repackMsModel: A.repack.repackMs, repackMsReference: B.repack.repackMs, decodeToksModel: A.decodeToksMedian, decodeToksReference: B.decodeToksMedian,
    };
  }
  const dawn = Object.values(r.models).reduce((s, m) => s + m.deviceErrors, 0) + (r.kat ? r.kat.valErrors.length + (r.kat.scope ? 1 : 0) : 0);
  r.errorTotals = { dawnAndValidation: dawn, console: r.consoleErrors.length, page: r.pageErrors.length, wasmCalls: r.wasm };
  const kat = r.kat ? `KAT ${r.kat.cases - r.kat.failed}/${r.kat.cases}` : 'KAT skipped';
  const par = A.parity ? `, llama parity ${A.parity.filter((p) => p.exact).length}/${A.parity.length}` : '';
  const cmp = r.compare ? `, tokens ${r.compare.tokensEqual ? 'EQUAL' : 'DIFFER'}, logits prefill ${r.compare.logitsPrefillEqual ? 'EQUAL' : 'DIFFER'} decode ${r.compare.logitsDecodeEqual ? 'EQUAL' : 'DIFFER'}` : '';
  console.log(`[${tier.name}] ${kat}${cmp}${par} | load ${A.loadMs.toFixed(0)} ms, repack ${A.repack.repackMs.toFixed(0)} ms, decode ${A.decodeToksMedian.toFixed(1)} tok/s${B ? ` (ref ${B.decodeToksMedian.toFixed(1)})` : ''} | dawn ${dawn} console ${r.consoleErrors.length} page ${r.pageErrors.length} wasm ${r.wasm} | load avg ${loadavgBefore.join(' ')}`);
  if (A.parity) A.parity.filter((p) => !p.exact).forEach((p) => console.log('   MISMATCH', JSON.stringify(p)));
  if (r.kat?.failed) r.kat.failures.forEach((f) => console.log('   KAT FAIL', JSON.stringify(f)));
  console.log('   text:', JSON.stringify(A.sampleText.slice(0, 160)));
  results.push(r);
}

const stats = (m) => m && (m.loadError ? { loadError: m.loadError, repackMs: m.repack.repackMs, gpuLayoutBytes: m.repack.gpuBytes } : { loadMs: m.loadMs, repackMs: m.repack.repackMs, gpuWeightBytes: m.vram.weightBytes, gpuLayoutBytes: m.repack.gpuBytes, decodeToksMedian: m.decodeToksMedian });
const receipt = {
  when: new Date().toISOString(), mode: REFMODEL_ON ? 'compare-with-reference' : LLAMA_REFS ? 'llama-parity' : 'smoke',
  model: path.basename(MODEL), modelBytes: fs.statSync(MODEL).size, reference: REFMODEL_ON ? path.basename(REFMODEL) : null, referenceBytes: REFMODEL_ON ? fs.statSync(REFMODEL).size : null,
  host: { platform: os.platform(), cpus: os.cpus().length, loadavgAtStart, llamaServerRunning: false, otherChromeMainProcessesBeforeLaunch: otherChromeMains },
  env, protocol: { prompt: PROMPT, greedyTokens: NTOK, decodeRuns: 3, decodeTokensPerRun: 128, maxContext: CTX, llamaRefs: LLAMA_REFS ? LLAMA_REFS.length : 0 },
  tiers: results,
  summary: results.map((r) => ({ tier: r.tier, katFailed: r.kat ? r.kat.failed : null, tokensEqual: r.compare?.tokensEqual ?? null, logitsPrefillEqual: r.compare?.logitsPrefillEqual ?? null, logitsDecodeEqual: r.compare?.logitsDecodeEqual ?? null,
    llamaParityExact: r.models.model.parity ? r.models.model.parity.filter((p) => p.exact).length : null, llamaParityTotal: r.models.model.parity ? r.models.model.parity.length : null,
    model: stats(r.models.model), reference: stats(r.models.reference), errors: r.errorTotals, loadavgBeforeTier: r.loadavgBeforeTier })),
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2));
console.log('receipt ->', OUT);
await browser.close(); server.close();
fs.rmSync(tmp, { recursive: true, force: true });
const bad = results.some((r) => r.errorTotals.loadFailed || (r.kat && r.kat.failed) || r.errorTotals.dawnAndValidation || r.errorTotals.console || r.errorTotals.page || r.errorTotals.wasmCalls
  || (r.compare && !(r.compare.tokensEqual && r.compare.logitsPrefillEqual && r.compare.logitsDecodeEqual)) || (r.models.model.parity && r.models.model.parity.some((p) => !p.exact)));
process.exit(bad ? 1 : 0);
