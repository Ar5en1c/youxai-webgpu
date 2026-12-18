// SPDX-License-Identifier: Apache-2.0
// Wave 2A live Chrome (Apple M1, fast-sg32-f16) receipts for the two big ternary GGUF runs:
//   smoke <model.gguf> <out.json>   one load per device limit set (DEVICE_LIMITS, default "adapter,floor"; a set that fails to load is recorded, not fatal):
//                                   load ms, GPU bytes (vramReport), peak JS heap during the load and the run, decode tok/s (3 runs x 128 tokens), a chat sample,
//                                   then the standalone repack time of every weight tensor (read time excluded, after the engine is disposed).
//                                   Ternary-Bonsai-2-9B PTQ1_0 has prism.hadamard.block_size 4096 (the two stage FWHT).
//   dual <model.gguf> <adapterA> <adapterB> <out.json>
//                                   one deviceLimits 'floor' engine (WebGPU 1.0 limits), two real 10 module PEFT adapters loaded from disk over HTTP as a page would:
//                                   base (null) -> A -> B -> null. Per step: load and setActiveLora latency, decode tok/s (3 runs x 128 tokens), the sample outputs of a
//                                   general, an Apply and a DOM prompt; the SHA-256 of the base tokens and of the raw f32 logits before and after the swaps (the
//                                   bit exact restore); peak GPU bytes (vramReport peakLiveBytes) and peak JS heap.
// JS heap: performance.memory.usedJSHeapSize sampled every 50 ms in the page (and at every phase change), per phase; plus Chrome DevTools Protocol
// Performance.getMetrics JSHeapUsedSize sampled every 100 ms from Node (served on the page's main thread, so it misses peaks inside long load tasks).
// Counts WASM calls, Dawn / validation (engine deviceErrors), console and page errors. Refuses to run while llama-server is alive.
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
const LAB = '/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab';
const [MODE, MODEL, ...rest] = process.argv.slice(2);
const OUT = rest[rest.length - 1];
if (!['smoke', 'dual'].includes(MODE) || !MODEL || !fs.existsSync(MODEL) || !OUT || (MODE === 'dual' && rest.length !== 3)) {
  console.error('usage: node scripts/verify-wave2a-big-chrome.mjs smoke <model.gguf> <out.json> | dual <model.gguf> <adapterA dir> <adapterB dir> <out.json>'); process.exit(2);
}
const ADAPTERS = MODE === 'dual' ? { A: rest[0], B: rest[1] } : {};
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const host = () => ({ when: new Date().toISOString(), loadavg: os.loadavg().map((v) => Math.round(v * 100) / 100), llamaServer: sh('pgrep -fl "llama-server|llama-completion"').split('\n').filter(Boolean), runDev: sh('ps aux | grep run_dev | grep -v grep').split('\n').filter(Boolean).length, topCpu: sh('ps -Ao pcpu,comm -r | head -4').split('\n').slice(1).map((l) => l.trim()) });
const sha256File = (f) => { const h = crypto.createHash('sha256'); const fd = fs.openSync(f, 'r'), b = Buffer.alloc(8 << 20); let n; while ((n = fs.readSync(fd, b, 0, b.length, null)) > 0) h.update(b.subarray(0, n)); fs.closeSync(fd); return h.digest('hex'); };
const hostStart = host();
console.log('host', JSON.stringify(hostStart));
if (hostStart.llamaServer.length) { console.error('llama-server is running: stop it before Chrome timing'); process.exit(2); }

const firstLine = (f) => JSON.parse(fs.readFileSync(f, 'utf8').split('\n')[0]);
const PROMPTS = {
  general: [{ role: 'user', content: 'Explain in three short paragraphs why the sky is blue.' }],
  apply: firstLine(`${LAB}/wave3-bonsai/data/apply_bench_v2_360.jsonl`).messages,
  dom: firstLine(`${LAB}/youxai-dom-2b/data/dom_action_bench_200.jsonl`).messages,
};

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'wave2a-big-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const files = { '/decoder.mjs': path.join(tmp, 'decoder.mjs'), '/model.gguf': MODEL };
for (const [k, d] of Object.entries(ADAPTERS)) { files[`/${k}/adapter_config.json`] = path.join(d, 'adapter_config.json'); files[`/${k}/adapter_model.safetensors`] = path.join(d, 'adapter_model.safetensors'); }
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  const f = files[u];
  if (!f) { res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end(); return; }
  const st = fs.statSync(f), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? ''), ct = f.endsWith('.mjs') ? 'application/javascript' : f.endsWith('.json') ? 'application/json' : 'application/octet-stream';
  if (m) {
    const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 });
    fs.createReadStream(f, { start: a, end: b }).pipe(res);
  } else { res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size }); fs.createReadStream(f).pipe(res); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480', '--enable-precise-memory-info'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [], pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) consoleErrors.push(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
await page.addInitScript(() => {
  window.__wasm = 0;
  for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) { const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); }; }
  for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
});
await page.goto(base);
await page.waitForFunction(() => window.__ready === true);

// peak JS heap: CDP samples from Node every 100 ms, labelled with the phase the page reports
const cdp = await page.context().newCDPSession(page);
await cdp.send('Performance.enable');
const heap = { peak: 0, byPhase: {} };
let phase = 'idle', sampling = true;
await page.exposeFunction('__phase', (p) => { phase = p; });
const sampler = (async () => {
  while (sampling) {
    try {
      const { metrics } = await cdp.send('Performance.getMetrics');
      const v = metrics.find((m) => m.name === 'JSHeapUsedSize')?.value ?? 0;
      heap.peak = Math.max(heap.peak, v); heap.byPhase[phase] = Math.max(heap.byPhase[phase] ?? 0, v);
    } catch { /* page busy or closing */ }
    await new Promise((r) => setTimeout(r, 100));
  }
})();

const env = await page.evaluate(async () => { const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); const i = a.info; return { userAgent: navigator.userAgent, adapter: { vendor: i.vendor, architecture: i.architecture }, features: [...a.features].filter((f) => /f16|subgroup/.test(f)) }; });
console.log('Chrome GPU', JSON.stringify(env));

const r = await page.evaluate(async ({ MODE, PROMPTS, limitsList }) => {
  const dec = window.__dec, MiB = 1048576;
  const hexOf = async (u8) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', u8))].map((b) => b.toString(16).padStart(2, '0')).join('');
  const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
  const jsHeap = () => (performance.memory ? performance.memory.usedJSHeapSize : null);
  let pagePeak = 0, cur = 'idle'; const byPhase = {};
  const tick = () => { const h = jsHeap(); if (h) { pagePeak = Math.max(pagePeak, h); byPhase[cur] = Math.max(byPhase[cur] ?? 0, h); } };
  const timer = setInterval(tick, 50);
  const realPhase = window.__phase; window.__phase = async (p) => { tick(); cur = p; tick(); await realPhase(p); };
  const mk = (eng) => {
    const gen = async (ids, n) => {
      const s0 = performance.now(); let tf = 0; const toks = [];
      for await (const c of eng.generateIds(ids, { maxNewTokens: n })) { if (!toks.length) tf = performance.now(); toks.push(c.token); }
      const te = performance.now();
      return { toks, ttftMs: tf - s0, tokPerSec: toks.length > 1 ? ((toks.length - 1) * 1000) / (te - tf) : 0 };
    };
    const chat = (m) => { try { return eng.tok.encodeChat(m, { enableThinking: false }); } catch { return eng.encodePrompt(m); } };
    const decodeRuns = async () => { const a = []; for (let i = 0; i < 3; i++) { eng.reset(); a.push((await gen(eng.tok.encodeRawPrompt('Once upon a time, in a small village by the sea,'), 128)).tokPerSec); } return { runs: a, median: med(a) }; };
    const sample = async (key, n) => { eng.reset(); const g = await gen(chat(PROMPTS[key]), n); return { prompt: key, promptTokens: chat(PROMPTS[key]).length, newTokens: g.toks.length, ttftMs: g.ttftMs, tokPerSec: g.tokPerSec, tokensSha256: await hexOf(new Uint32Array(g.toks)), text: eng.tok.decode(g.toks) }; };
    const logitsSha = async () => { const l = await eng.readLogits(); return await hexOf(new Uint8Array(l.buffer, l.byteOffset, l.byteLength)); };
    return { gen, chat, decodeRuns, sample, logitsSha };
  };
  const out = { runs: [] };
  if (MODE === 'smoke') {
    for (const lim of limitsList) {
      const row = { deviceLimits: lim };
      await window.__phase('load-' + lim);
      const t0 = performance.now();
      let eng;
      try { eng = await dec.loadGguf('/model.gguf', { maxContext: 2048, deviceLimits: lim }); } catch (e) { row.loadError = String(e?.message ?? e); row.loadMsUntilError = performance.now() - t0; out.runs.push(row); continue; }
      row.loadMs = performance.now() - t0; row.loadReportedMs = eng.loadMs; row.tier = eng.adapterInfo?.tier ?? null; row.deviceLimitsGranted = eng.adapterInfo?.deviceLimits ?? null;
      row.vramAfterLoad = eng.vramReport(); row.grantedLimits = Object.fromEntries(Object.entries(eng.adapterInfo ?? {}).filter(([k]) => k.startsWith('limit.'))); row.verifyCols = eng.verifyCols;
      await window.__phase('run-' + lim);
      const h = mk(eng);
      await h.gen(eng.tok.encodeRawPrompt('Say hi.'), 4);
      row.decode = await h.decodeRuns();
      row.sample = await h.sample('general', 160);
      row.vramPeak = eng.vramReport();
      const errs = eng.deviceErrors(); row.deviceErrors = errs.errors.length; row.deviceErrorSamples = errs.errors.slice(0, 3).map(String); row.lostReason = errs.lostReason;
      eng.dispose();
      out.runs.push(row);
      await new Promise((res) => setTimeout(res, 500));
    }
    // standalone repack time of every weight tensor (reads excluded), after the engines are gone
    await window.__phase('repack');
    const src = dec.toByteSource('/model.gguf'), file = await dec.parseGguf(src);
    let readMs = 0, repackMs = 0, tensors = 0, gpuBytes = 0, rawBytes = 0;
    for (const t of file.tensors.values()) {
      if (!/\.weight$/.test(t.name) || t.ne.length !== 2) continue;
      try { dec.gpuQuant(t.type); } catch { continue; }
      const a0 = performance.now(); const raw = new Uint8Array(t.byteLength);
      for (let at = 0; at < t.byteLength; at += 32 << 20) { const n = Math.min(32 << 20, t.byteLength - at); let got = 0; while (got < n) { const b = await src.read(t.absOffset + at + got, n - got); const take = Math.min(b.length, n - got); raw.set(b.subarray(0, take), at + got); got += take; } }
      readMs += performance.now() - a0;
      const b0 = performance.now(); const g = dec.repackForGpu(t.type, raw); repackMs += performance.now() - b0;
      tensors++; gpuBytes += g.length; rawBytes += raw.length;
    }
    out.repack = { repackMs, readMs, tensors, rawBytes, gpuBytes, arch: String(file.kv.get('general.architecture') ?? ''), hadamardBlock: Number(file.kv.get('prism.hadamard.block_size') ?? 0) || null };
  } else {
    const row = { deviceLimits: 'floor' };
    await window.__phase('load');
    const t0 = performance.now();
    const eng = await dec.loadGguf('/model.gguf', { maxContext: 2048, deviceLimits: 'floor' });
    row.loadMs = performance.now() - t0; row.tier = eng.adapterInfo?.tier ?? null; row.deviceLimitsGranted = eng.adapterInfo?.deviceLimits ?? null; row.vramAfterLoad = eng.vramReport();
    row.grantedLimits = Object.fromEntries(Object.entries(eng.adapterInfo ?? {}).filter(([k]) => k.startsWith('limit.')));
    const h = mk(eng);
    await window.__phase('base');
    await h.gen(eng.tok.encodeRawPrompt('Say hi.'), 4);
    const probe = eng.tok.encodeRawPrompt('The three most important things to know about WebGPU are');
    const baseProof = async () => { eng.reset(); const g = await h.gen(probe, 48); return { tokensSha256: await hexOf(new Uint32Array(g.toks)), logitsSha256: await h.logitsSha(), text: eng.tok.decode(g.toks) }; };
    const arm = async (name) => ({ arm: name, decode: await h.decodeRuns(), samples: [await h.sample('general', 96), await h.sample('apply', 96), await h.sample('dom', 96)], vram: eng.vramReport() });
    row.steps = [];
    const proofBefore = await baseProof();
    row.steps.push({ step: 'base', ...(await arm('base')), proof: proofBefore });
    row.adapterLoads = {};
    for (const id of ['A', 'B']) {
      await window.__phase('load-' + id);
      const a0 = performance.now();
      const info = await eng.loadLoraAdapter(id, { adapterConfigUrl: `/${id}/adapter_config.json`, safetensorsUrl: `/${id}/adapter_model.safetensors` });
      row.adapterLoads[id] = { ...info, loadMs: performance.now() - a0, vramAfter: eng.vramReport() };
    }
    for (const id of ['A', 'B', null]) {
      await window.__phase('swap-' + (id ?? 'null'));
      const s0 = performance.now(); eng.setActiveLora(id); const swapMs = performance.now() - s0;
      // swap to first token: the set plus one short greedy request
      eng.reset(); const f0 = performance.now(); await h.gen(eng.tok.encodeRawPrompt('Hello'), 1); const firstTokenMs = performance.now() - f0;
      const st = { step: id ?? 'restore-null', swapMs, swapToFirstTokenMs: swapMs + firstTokenMs, ...(await arm(id ?? 'base')) };
      if (id === null) { st.proof = await baseProof(); st.bitExactRestore = st.proof.tokensSha256 === proofBefore.tokensSha256 && st.proof.logitsSha256 === proofBefore.logitsSha256; }
      row.steps.push(st);
    }
    row.adapters = eng.loraAdapterInfo();
    row.vramPeak = eng.vramReport();
    const errs = eng.deviceErrors(); row.deviceErrors = errs.errors.length; row.deviceErrorSamples = errs.errors.slice(0, 3).map(String); row.lostReason = errs.lostReason;
    eng.dispose();
    out.runs.push(row);
  }
  clearInterval(timer); tick();
  out.pageHeapPeakBytes = pagePeak || null;
  out.pageHeapPeakByPhaseMiB = Object.fromEntries(Object.entries(byPhase).map(([k, v]) => [k, Math.round((v / MiB) * 10) / 10]));
  out.wasm = window.__wasm;
  return out;
}, { MODE, PROMPTS, limitsList: (process.env.DEVICE_LIMITS ?? 'adapter,floor').split(',') });
sampling = false; await sampler;
const MiB = 1048576;
const res = {
  when: hostStart.when, mode: MODE, model: path.basename(MODEL), modelBytes: fs.statSync(MODEL).size, modelMB: +(fs.statSync(MODEL).size / 1e6).toFixed(1), modelSha256: sha256File(MODEL),
  adapters: Object.fromEntries(Object.entries(ADAPTERS).map(([k, d]) => [k, { dir: d, safetensorsSha256: sha256File(path.join(d, 'adapter_model.safetensors')), safetensorsBytes: fs.statSync(path.join(d, 'adapter_model.safetensors')).size }])),
  repoHead: sh(`git -C ${REPO} rev-parse HEAD`), hostStart, hostEnd: host(), env,
  jsHeapPeakMiB: +(heap.peak / MiB).toFixed(1), jsHeapPeakByPhaseMiB: Object.fromEntries(Object.entries(heap.byPhase).map(([k, v]) => [k, +(v / MiB).toFixed(1)])), pageHeapPeakMiB: r.pageHeapPeakBytes ? +(r.pageHeapPeakBytes / MiB).toFixed(1) : null,
  ...r, consoleErrors, pageErrors,
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(res, null, 1) + '\n');
for (const row of r.runs) {
  if (row.loadError) { console.log(`[${row.deviceLimits}] LOAD FAILED: ${row.loadError}`); continue; }
  console.log(`[${row.deviceLimits}] tier ${row.tier} load ${row.loadMs.toFixed(0)} ms, GPU weights ${(row.vramAfterLoad.weightBytes / MiB).toFixed(1)} MiB, peak live ${(row.vramPeak.peakLiveBytes / MiB).toFixed(1)} MiB, device errors ${row.deviceErrors}`);
  if (row.decode) console.log(`   decode ${row.decode.median.toFixed(2)} tok/s ${JSON.stringify(row.decode.runs.map((v) => +v.toFixed(2)))}`);
  if (row.sample) console.log('   sample:', JSON.stringify(row.sample.text.slice(0, 240)));
  for (const s of row.steps ?? []) {
    console.log(`   step ${s.step}: ${s.swapMs !== undefined ? `swap ${s.swapMs.toFixed(2)} ms, to first token ${s.swapToFirstTokenMs.toFixed(0)} ms, ` : ''}decode ${s.decode.median.toFixed(2)} tok/s${s.bitExactRestore !== undefined ? `, bit exact restore ${s.bitExactRestore}` : ''}`);
    for (const x of s.samples) console.log(`      ${x.prompt}: ${JSON.stringify(x.text.slice(0, 140))}`);
  }
  for (const [k, v] of Object.entries(row.adapterLoads ?? {})) console.log(`   adapter ${k}: load ${v.loadMs.toFixed(0)} ms, ${v.modules} modules, ${(v.gpuBytes / MiB).toFixed(1)} MiB GPU`);
}
if (r.repack) console.log('repack', JSON.stringify(r.repack));
console.log(`JS heap peak page ${res.pageHeapPeakMiB} MiB ${JSON.stringify(r.pageHeapPeakByPhaseMiB)} (CDP ${res.jsHeapPeakMiB}) | wasm ${r.wasm} console ${consoleErrors.length} page ${pageErrors.length}`);
await browser.close(); server.close();
fs.rmSync(tmp, { recursive: true, force: true });
