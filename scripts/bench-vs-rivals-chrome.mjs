// SPDX-License-Identifier: Apache-2.0
// Same machine, same Chrome, same prompt, same token budget: youxai-webgpu (loadGguf on the unmodified GGUF) against @mlc-ai/web-llm and
// @huggingface/transformers (WebGPU backend). The rivals are installed OUTSIDE this repo, so package.json keeps zero dependencies:
//   mkdir -p /tmp/youxai_bench_compare/rivals && cd /tmp/youxai_bench_compare/rivals && npm init -y && npm i @mlc-ai/web-llm @huggingface/transformers
//   node scripts/bench-vs-rivals-chrome.mjs --work /tmp/youxai_bench_compare --out research/receipts/small_model_matrix_vs_rivals_m1.json [--only qwen3-0.6b,llama-3.2-1b] [--engines ours,webllm,tjs]
// Per engine and model: load ms (cold = first download, warm = browser cache primed; ours reads the file from a local server in both), a short
// warm-up, then TRIALS runs of the same ~141 token raw prompt (greedy, 64 new tokens): TTFT = call -> first generated token, decode tok/s =
// (n - 1) / (t_last - t_first). WASM bytes come from the page's resource timing (*.wasm) and a WebAssembly constructor hook. A rival that fails to
// load or run a model is recorded with its exact error, never skipped silently.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { build } from 'esbuild';
import { chromium } from '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';

const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const WORK = arg('work', '/tmp/youxai_bench_compare');
const OUT = arg('out', path.join(REPO, 'research/receipts/small_model_matrix_vs_rivals_m1.json'));
const ONLY = arg('only', '').split(',').filter(Boolean);
const ENGINES = arg('engines', 'ours,webllm,tjs').split(',');
const TRIALS = Number(arg('trials', '3')), NEW_TOKENS = Number(arg('tokens', '64'));
const PROMPT = 'The quick brown fox jumps over the lazy dog. '.repeat(14);

const MODELS = [
  { key: 'qwen3-0.6b', label: 'Qwen3-0.6B', gguf: 'Qwen3-0.6B-Q4_K_M.gguf', webllm: 'Qwen3-0.6B-q4f16_1-MLC', tjs: { id: 'onnx-community/Qwen3-0.6B-ONNX', dtype: 'q4f16' } },
  { key: 'llama-3.2-1b', label: 'Llama-3.2-1B-Instruct', gguf: 'Llama-3.2-1B-Instruct-Q4_K_M.gguf', webllm: 'Llama-3.2-1B-Instruct-q4f16_1-MLC', tjs: { id: 'onnx-community/Llama-3.2-1B-Instruct-ONNX', dtype: 'q4f16' } },
  { key: 'smollm2-360m', label: 'SmolLM2-360M-Instruct', gguf: 'SmolLM2-360M-Instruct-Q4_K_M.gguf', webllm: 'SmolLM2-360M-Instruct-q4f16_1-MLC', tjs: { id: 'HuggingFaceTB/SmolLM2-360M-Instruct', dtype: 'q4f16' } },
  { key: 'qwen3.5-0.8b', label: 'Qwen3.5-0.8B', gguf: 'Qwen3.5-0.8B-Q4_K_M.gguf', webllm: 'Qwen3.5-0.8B-q4f16_1-MLC', tjs: { id: 'onnx-community/Qwen3.5-0.8B-Text-ONNX', dtype: 'q4f16' } },
].filter((m) => !ONLY.length || ONLY.includes(m.key));

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rival-bench-'));
const nodePaths = [path.join(WORK, 'rivals/node_modules')];
const bundle = async (name, code) => {
  const entry = path.join(tmp, name + '.entry.mjs'); fs.writeFileSync(entry, code);
  await build({ entryPoints: [entry], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, name + '.mjs'), nodePaths, logLevel: 'error', define: { 'process.env.NODE_ENV': '"production"' } });
};

// Shared page helpers: median, WebAssembly hook, resource timing for wasm and model files.
const COMMON = `
window.__wasm = 0; window.__wasmBytes = [];
const note = (src) => {
  try {
    if (src instanceof ArrayBuffer || ArrayBuffer.isView(src)) window.__wasmBytes.push(src.byteLength);
    else Promise.resolve(src).then((r) => { if (r && typeof r.clone === 'function') r.clone().arrayBuffer().then((b) => window.__wasmBytes.push(b.byteLength)).catch(() => {}); }).catch(() => {});
  } catch (e) { /* counting must never break the engine under test */ }
};
for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) { const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; note(a[0]); return o.apply(this, a); }; }
for (const k of ['Module']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; note(a[0]); return Reflect.construct(t, a); } }); }
window.__resources = () => performance.getEntriesByType('resource').map((r) => ({ url: r.name, enc: r.encodedBodySize, dec: r.decodedBodySize, xfer: r.transferSize }));
window.__wasmFiles = () => window.__resources().filter((r) => /\\.wasm(\\?|$)/.test(r.url)).map((r) => ({ url: r.url.split('/').slice(-1)[0].split('?')[0], decodedBytes: r.dec, transferBytes: r.xfer }));
window.__wasmTotal = () => new Promise((res) => setTimeout(() => res(window.__wasmBytes.reduce((a, b) => a + b, 0)), 500));
`;
await bundle('ours', `${COMMON}
import * as dec from ${JSON.stringify(path.join(REPO, 'src/decoder/index.ts'))};
window.runOurs = async ({ url, prompt, trials, n }) => {
  const t0 = performance.now();
  const eng = await dec.loadGguf(url, { maxContext: 2048 });
  const loadMs = performance.now() - t0;
  const run = async (text, tokens) => {
    eng.reset();
    const ids = eng.tok.encodeRawPrompt(text);
    const s0 = performance.now(); let tFirst = 0; const out = [];
    for await (const ch of eng.generateIds(ids, { maxNewTokens: tokens })) { if (!out.length) tFirst = performance.now(); out.push(ch.token); }
    const tEnd = performance.now();
    return { promptTokens: ids.length, ttftMs: tFirst - s0, decodeToks: out.length > 1 ? ((out.length - 1) * 1000) / (tEnd - tFirst) : 0, newTokens: out.length, ids: out, text: eng.tok.decode(out) };
  };
  await run('Say hi.', 8);
  const runs = []; for (let i = 0; i < trials; i++) runs.push(await run(prompt, n));
  const info = { ...eng.adapterInfo }, errs = eng.deviceErrors(), gg = eng.ggufInfo;
  eng.dispose();
  return { loadMs, runs, info, dawnErrors: errs.errors, lost: errs.lostReason, arch: gg && gg.arch, quantTypes: gg && gg.quantTypes, wasmCalls: window.__wasm, wasmFiles: window.__wasmFiles(), wasmBytes: await window.__wasmTotal() };
};
window.__ready = true;`);
await bundle('webllm', `${COMMON}
import * as webllm from '@mlc-ai/web-llm';
window.runWebLLM = async ({ model, prompt, trials, n }) => {
  const t0 = performance.now(); let lastProgress = '';
  const eng = await webllm.CreateMLCEngine(model, { initProgressCallback: (p) => { lastProgress = p.text; } });
  const loadMs = performance.now() - t0;
  const run = async (text, tokens) => {
    const s0 = performance.now(); let tFirst = 0, nChunks = 0, usage = null, out = '';
    const stream = await eng.completions.create({ prompt: text, max_tokens: tokens, temperature: 0, stream: true, stream_options: { include_usage: true } });
    for await (const ch of stream) {
      if (ch.usage) usage = ch.usage;
      const t = ch.choices && ch.choices[0] && ch.choices[0].text;
      if (t) { if (!tFirst) tFirst = performance.now(); nChunks++; out += t; }
    }
    const tEnd = performance.now();
    const completion = usage ? usage.completion_tokens : nChunks;
    return { promptTokens: usage ? usage.prompt_tokens : null, ttftMs: tFirst - s0, decodeToks: completion > 1 ? ((completion - 1) * 1000) / (tEnd - tFirst) : 0, newTokens: completion, text: out, engineReported: usage && usage.extra ? usage.extra : null };
  };
  await run('Say hi.', 8);
  const runs = []; for (let i = 0; i < trials; i++) runs.push(await run(prompt, n));
  const ret = { loadMs, lastProgress, runs, wasmCalls: window.__wasm, wasmFiles: window.__wasmFiles(), wasmBytes: await window.__wasmTotal(), fetched: window.__resources().filter((r) => !/\\.wasm/.test(r.url)).reduce((a, r) => a + (r.xfer || 0), 0) };
  try { await eng.unload(); } catch (e) { /* ignore */ }
  return ret;
};
window.__ready = true;`);
await bundle('tjs', `${COMMON}
import { pipeline, TextStreamer, env } from '@huggingface/transformers';
window.runTjs = async ({ id, dtype, prompt, trials, n }) => {
  const t0 = performance.now();
  const gen = await pipeline('text-generation', id, { device: 'webgpu', dtype });
  const loadMs = performance.now() - t0;
  const run = async (text, tokens) => {
    const s0 = performance.now(); let tFirst = 0, count = 0, tLast = 0;
    const streamer = new TextStreamer(gen.tokenizer, { skip_prompt: true, skip_special_tokens: false, callback_function: () => {}, token_callback_function: () => { const t = performance.now(); if (!tFirst) tFirst = t; tLast = t; count++; } });
    const promptTokens = gen.tokenizer(text).input_ids.dims.slice(-1)[0];
    const res = await gen(text, { max_new_tokens: tokens, do_sample: false, streamer, return_full_text: false });
    const tEnd = performance.now();
    return { promptTokens, ttftMs: tFirst - s0, decodeToks: count > 1 ? ((count - 1) * 1000) / (tLast - tFirst) : 0, newTokens: count, text: res[0].generated_text };
  };
  await run('Say hi.', 8);
  const runs = []; for (let i = 0; i < trials; i++) runs.push(await run(prompt, n));
  const ret = { loadMs, runs, wasmCalls: window.__wasm, wasmFiles: window.__wasmFiles(), wasmBytes: await window.__wasmTotal(), backend: String(env.backends && env.backends.onnx && env.backends.onnx.wasm && env.backends.onnx.wasm.wasmPaths || '') };
  try { await gen.dispose(); } catch (e) { /* ignore */ }
  return ret;
};
window.__ready = true;`);

function serve(req, res, file, ct) {
  const st = fs.statSync(file), range = req.headers.range;
  const h = { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range', 'Access-Control-Expose-Headers': 'Content-Range' };
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range); const s = Number(m[1]), e = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 }); fs.createReadStream(file, { start: s, end: e }).pipe(res);
  } else { res.writeHead(200, { ...h, 'Content-Length': st.size }); fs.createReadStream(file).pipe(res); }
}
const server = http.createServer((req, res) => {
  const u = decodeURIComponent((req.url || '/').split('?')[0]);
  if (req.method === 'OPTIONS') { res.writeHead(204, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range' }); res.end(); return; }
  const m = /^\/page\/(ours|webllm|tjs)$/.exec(u);
  if (m) { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(`<!doctype html><html><body><script type="module" src="/b/${m[1]}.mjs"></script></body></html>`); return; }
  if (u.startsWith('/b/')) return serve(req, res, path.join(tmp, u.slice(3)), 'application/javascript');
  if (u.startsWith('/models/')) { const f = path.join(WORK, 'models', path.basename(u)); if (fs.existsSync(f)) return serve(req, res, f, 'application/octet-stream'); }
  res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

// Exact bytes of the files a rival downloads for a model, from the Hugging Face file list (cross-origin resource timing reports 0 for them).
async function hfBytes(repo, pick) {
  try {
    const d = await (await fetch(`https://huggingface.co/api/models/${repo}?blobs=true`)).json();
    const files = (d.siblings ?? []).filter((f) => pick(f.rfilename));
    return { repo, bytes: files.reduce((a, f) => a + (f.size ?? 0), 0), files: files.map((f) => `${f.rfilename} ${f.size}`) };
  } catch (e) { return { repo, error: String(e) }; }
}
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : null; };
async function inPage(profileDir, engine, fn, arg0, timeoutMs) {
  const ctx = await chromium.launchPersistentContext(profileDir, { executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
  const page = ctx.pages()[0] ?? await ctx.newPage();
  const consoleErrors = [], pageErrors = [];
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text().slice(0, 300)); });
  page.on('pageerror', (e) => pageErrors.push(String(e).slice(0, 300)));
  try {
    await page.goto(`${base}/page/${engine}`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 60000 });
    const result = await Promise.race([page.evaluate(({ fn, a }) => window[fn](a), { fn, a: arg0 }), new Promise((_, rej) => setTimeout(() => rej(new Error(`timeout after ${timeoutMs} ms`)), timeoutMs))]);
    return { ok: true, result, consoleErrors, pageErrors };
  } catch (e) {
    return { ok: false, error: String(e && e.message || e).slice(0, 1500), consoleErrors, pageErrors };
  } finally { await ctx.close().catch(() => {}); }
}
const summarize = (runs) => ({ promptTokens: runs[0]?.promptTokens ?? null, newTokens: runs[0]?.newTokens ?? null, ttftMsMedian: median(runs.map((r) => r.ttftMs)), ttftMsAll: runs.map((r) => Math.round(r.ttftMs)), decodeToksMedian: median(runs.map((r) => r.decodeToks)), decodeToksAll: runs.map((r) => Number(r.decodeToks.toFixed(1))), textHead: (runs[0]?.text ?? '').slice(0, 80) });

const env = { when: new Date().toISOString(), machine: 'Apple M1', prompt: PROMPT.slice(0, 45) + ' x 14', newTokens: NEW_TOKENS, trials: TRIALS };
const rows = [];
for (const m of MODELS) {
  const row = { key: m.key, label: m.label };
  if (ENGINES.includes('ours')) {
    const f = path.join(WORK, 'models', m.gguf);
    const profile = fs.mkdtempSync(path.join(WORK, 'profile-ours-'));
    const r = await inPage(profile, 'ours', 'runOurs', { url: `${base}/models/${m.gguf}`, prompt: PROMPT, trials: TRIALS, n: NEW_TOKENS }, 600000);
    fs.rmSync(profile, { recursive: true, force: true });
    row.ours = r.ok ? { engine: 'youxai-webgpu loadGguf', file: m.gguf, fileBytes: fs.statSync(f).size, quant: r.result.quantTypes, tier: r.result.info?.tier, loadMs: Math.round(r.result.loadMs), ...summarize(r.result.runs), wasmCalls: r.result.wasmCalls, wasmBytes: r.result.wasmBytes, dawnErrors: r.result.dawnErrors.length, deviceLost: r.result.lost, consoleErrors: r.consoleErrors.length, pageErrors: r.pageErrors.length }
      : { error: r.error, consoleErrors: r.consoleErrors, pageErrors: r.pageErrors };
    console.log(m.key, 'ours', JSON.stringify(row.ours).slice(0, 400));
  }
  if (ENGINES.includes('webllm')) {
    const profile = path.join(WORK, `profile-webllm-${m.key}`); fs.rmSync(profile, { recursive: true, force: true });
    const args = { model: m.webllm, prompt: PROMPT, trials: TRIALS, n: NEW_TOKENS };
    const cold = await inPage(profile, 'webllm', 'runWebLLM', args, 1200000);
    const warm = cold.ok ? await inPage(profile, 'webllm', 'runWebLLM', args, 600000) : null;
    const wl = await hfBytes(`mlc-ai/${m.webllm}`, (f) => /params_shard_\d+\.bin$|tokenizer|mlc-chat-config|ndarray-cache\.json/.test(f));
    row.webllm = { engine: '@mlc-ai/web-llm 0.2.89', model: m.webllm, modelFiles: { repo: wl.repo, bytes: wl.bytes, error: wl.error }, cold: cold.ok ? { loadMs: Math.round(cold.result.loadMs), bytesTransferred: cold.result.fetched } : { error: cold.error },
      ...(warm?.ok ? { loadMsWarm: Math.round(warm.result.loadMs), ...summarize(warm.result.runs), wasmCalls: warm.result.wasmCalls, wasmBytes: warm.result.wasmBytes, wasmFiles: warm.result.wasmFiles, consoleErrors: warm.consoleErrors.length, pageErrors: warm.pageErrors.length, engineReported: warm.result.runs[0].engineReported } : { error: warm ? warm.error : cold.error }) };
    console.log(m.key, 'webllm', JSON.stringify(row.webllm).slice(0, 500));
    fs.rmSync(profile, { recursive: true, force: true });
  }
  if (ENGINES.includes('tjs')) {
    const profile = path.join(WORK, `profile-tjs-${m.key}`); fs.rmSync(profile, { recursive: true, force: true });
    const args = { id: m.tjs.id, dtype: m.tjs.dtype, prompt: PROMPT, trials: TRIALS, n: NEW_TOKENS };
    const cold = await inPage(profile, 'tjs', 'runTjs', args, 1200000);
    const warm = cold.ok ? await inPage(profile, 'tjs', 'runTjs', args, 600000) : null;
    const tj = await hfBytes(m.tjs.id, (f) => new RegExp(`^onnx/(model|decoder_model_merged|embed_tokens)_${m.tjs.dtype}\\.onnx(_data(_\\d+)?)?$`).test(f) || /(^|\/)(tokenizer\.json|tokenizer_config\.json|config\.json|generation_config\.json)$/.test(f));
    row.tjs = { engine: '@huggingface/transformers 4.3.2 (webgpu)', model: m.tjs.id, dtype: m.tjs.dtype, modelFiles: { repo: tj.repo, bytes: tj.bytes, files: tj.files, error: tj.error }, cold: cold.ok ? { loadMs: Math.round(cold.result.loadMs) } : { error: cold.error },
      ...(warm?.ok ? { loadMsWarm: Math.round(warm.result.loadMs), ...summarize(warm.result.runs), wasmCalls: warm.result.wasmCalls, wasmBytes: warm.result.wasmBytes, wasmFiles: warm.result.wasmFiles, consoleErrors: warm.consoleErrors.length, pageErrors: warm.pageErrors.length } : { error: warm ? warm.error : cold.error }) };
    console.log(m.key, 'tjs', JSON.stringify(row.tjs).slice(0, 500));
    fs.rmSync(profile, { recursive: true, force: true });
  }
  rows.push(row);
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify({ ...env, rows }, null, 2));
}
console.log('receipt ->', OUT);
server.close();
process.exit(0);
