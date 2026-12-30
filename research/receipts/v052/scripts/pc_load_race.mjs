// (b) 4-engine RTX 5070 load race (4 small models, Round 0 cold + 3 warm rotated rounds, fresh context + page per load).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { pathToFileURL } from 'node:url';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const RACE_DIR = path.resolve(arg('race-dir', '.'));
const MODELS_DIR = path.resolve(arg('models-dir', path.join(RACE_DIR, 'models')));
const OURS_ENTRY = path.resolve(arg('ours', 'cand_pkg/dist/pkg/decoder/index.js'));
const COMMIT = arg('commit', 'unknown');
const OUT = path.resolve(arg('out', 'rtx5070_4engine_load_race.json'));
const PROFILES_DIR = path.resolve(arg('profiles-dir', path.join(path.dirname(OUT), 'load_race_profiles')));
const MODELS_FILTER = arg('models', '');
const WARM_ROUNDS = +arg('rounds', 3);
const CHROME = arg('chrome', 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe');
const CTX = 2048;

const { build } = await import(pathToFileURL(path.join(RACE_DIR, 'node_modules/esbuild/lib/main.js')).href);
const pwMod = fs.existsSync(path.join(RACE_DIR, 'node_modules/playwright-core/index.mjs'))
  ? path.join(RACE_DIR, 'node_modules/playwright-core/index.mjs')
  : path.join(RACE_DIR, 'node_modules/playwright-core/index.js');
const { chromium } = await import(pathToFileURL(pwMod).href);

const MODELS = [
  { key: 'smollm2-360m', file: 'SmolLM2-360M-Instruct-Q4_0.gguf', webllm: 'SmolLM2-360M-Instruct-q4f16_1-MLC', tjs: 'HuggingFaceTB/SmolLM2-360M-Instruct' },
  { key: 'qwen3-0.6b', file: 'Qwen3-0.6B-Q4_0.gguf', webllm: 'Qwen3-0.6B-q4f16_1-MLC', tjs: 'onnx-community/Qwen3-0.6B-ONNX' },
  { key: 'qwen3.5-0.8b', file: 'Qwen3.5-0.8B-Q4_0.gguf', webllm: 'Qwen3.5-0.8B-q4f16_1-MLC', tjs: 'onnx-community/Qwen3.5-0.8B-Text-ONNX' },
  { key: 'llama-3.2-1b', file: 'Llama-3.2-1B-Instruct-Q4_0.gguf', webllm: 'Llama-3.2-1B-Instruct-q4f16_1-MLC', tjs: 'onnx-community/Llama-3.2-1B-Instruct-ONNX' },
].filter((m) => !MODELS_FILTER || MODELS_FILTER.split(',').includes(m.key));
const ARMS = ['ours', 'wllama', 'webllm', 'tjs'];

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'load-race-rtx-'));
const SRC = {
  ours: `import * as dec from ${JSON.stringify(OURS_ENTRY)};
window.go = async ({ model }) => {
  const t0 = performance.now();
  const eng = await dec.loadGguf(model, { maxContext: ${CTX} });
  const loadMs = performance.now() - t0;
  const s0 = performance.now();
  const ids = eng.tok.encodeRawPrompt('Hello');
  let firstMs = 0, out = [];
  for await (const ch of eng.generateIds(ids, { maxNewTokens: 8 })) {
    if (!firstMs) firstMs = performance.now() - s0;
    out.push(ch.token);
  }
  const e = eng.deviceErrors();
  const tier = eng.adapterInfo?.tier ?? null;
  eng.dispose();
  return { loadMs: +loadMs.toFixed(1), coldFirstTokMs: +firstMs.toFixed(1), tokens: out.length, tier, gpuErrors: e.errors.length };
};
window.__ready = true;`,
  wllama: `import { Wllama, LoggerWithoutDebug } from '@wllama/wllama';
window.go = async ({ model }) => {
  const t0 = performance.now();
  const eng = new Wllama({ default: '/wasm/wllama.wasm' }, { logger: LoggerWithoutDebug, suppressNativeLog: true });
  const webgpu = eng.isSupportWebGPU();
  await eng.loadModelFromUrl(model, { n_ctx: ${CTX}, n_parallel: 1, useCache: false });
  const loadMs = performance.now() - t0;
  const s0 = performance.now();
  let firstMs = 0, n = 0;
  for await (const ch of await eng.createCompletion({ prompt: 'Hello', max_tokens: 8, temperature: 0, stream: true, cache_prompt: false })) {
    const t = ch.choices && ch.choices[0] && ch.choices[0].text;
    if (t) { if (!firstMs) firstMs = performance.now() - s0; n++; }
  }
  await eng.exit().catch(() => {});
  return { loadMs: +loadMs.toFixed(1), coldFirstTokMs: +firstMs.toFixed(1), tokens: n, webgpu };
};
window.__ready = true;`,
  webllm: `import * as webllm from '@mlc-ai/web-llm';
window.go = async ({ model }) => {
  const t0 = performance.now();
  const eng = await webllm.CreateMLCEngine(model, {}, { context_window_size: ${CTX} });
  const loadMs = performance.now() - t0;
  const s0 = performance.now();
  let firstMs = 0, n = 0;
  for await (const ch of await eng.completions.create({ prompt: 'Hello', max_tokens: 8, temperature: 0, stream: true })) {
    const t = ch.choices && ch.choices[0] && ch.choices[0].text;
    if (t) { if (!firstMs) firstMs = performance.now() - s0; n++; }
  }
  await eng.unload().catch(() => {});
  return { loadMs: +loadMs.toFixed(1), coldFirstTokMs: +firstMs.toFixed(1), tokens: n };
};
window.__ready = true;`,
  tjs: `import { pipeline, TextStreamer } from '@huggingface/transformers';
window.go = async ({ model }) => {
  const t0 = performance.now();
  const gen = await pipeline('text-generation', model, { device: 'webgpu', dtype: 'q4f16' });
  const loadMs = performance.now() - t0;
  const s0 = performance.now();
  let firstMs = 0, n = 0;
  const streamer = new TextStreamer(gen.tokenizer, {
    skip_prompt: true,
    callback_function: () => {},
    token_callback_function: () => { if (!firstMs) firstMs = performance.now() - s0; n++; },
  });
  await gen('Hello', { max_new_tokens: 8, do_sample: false, streamer, return_full_text: false });
  return { loadMs: +loadMs.toFixed(1), coldFirstTokMs: +firstMs.toFixed(1), tokens: n };
};
window.__ready = true;`,
};

for (const [k, code] of Object.entries(SRC)) {
  const f = path.join(tmp, `${k}.entry.mjs`);
  fs.writeFileSync(f, code);
  await build({ entryPoints: [f], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, `${k}.mjs`), nodePaths: [path.join(RACE_DIR, 'node_modules')], logLevel: 'error' });
}

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  for (const [k, v] of [['Cross-Origin-Opener-Policy', 'same-origin'], ['Cross-Origin-Embedder-Policy', 'credentialless'], ['Cross-Origin-Resource-Policy', 'same-origin']]) res.setHeader(k, v);
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  let m = /^\/page\/(\w+)$/.exec(u);
  if (m) { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(`<!doctype html><body><script type="module" src="/b/${m[1]}.mjs"></script></body>`); }
  const f = (m = /^\/b\/([\w.]+)$/.exec(u)) ? path.join(tmp, m[1])
    : (m = /^\/models\/([\w.-]+)$/.exec(u)) ? path.join(MODELS_DIR, m[1])
    : u === '/wasm/wllama.wasm' ? path.join(RACE_DIR, 'node_modules/@wllama/wllama/esm/wasm/wllama.wasm') : null;
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  const size = fs.statSync(f).size;
  const h = { 'Content-Type': u.startsWith('/b/') ? 'application/javascript' : u.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream', 'Accept-Ranges': 'bytes' };
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (!g) { res.writeHead(200, { ...h, 'Content-Length': size }); return fs.createReadStream(f).pipe(res); }
  const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
  res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
  fs.createReadStream(f, { start: a, end: b }).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;
fs.mkdirSync(PROFILES_DIR, { recursive: true });
const profDir = (arm, mk) => path.join(PROFILES_DIR, `prof-${arm}-${mk}`);

async function runOne(arm, m, timeoutMs = 900000) {
  let ctx;
  const errors = [];
  let externalRequests = 0;
  try {
    ctx = await chromium.launchPersistentContext(profDir(arm, m.key), {
      executablePath: CHROME,
      headless: false,
      ignoreDefaultArgs: ['--disable-gpu'],
      args: ['--enable-unsafe-webgpu', '--no-first-run'],
    });
    const page = ctx.pages()[0] ?? await ctx.newPage();
    page.on('console', (msg) => { if (msg.type() === 'error') errors.push(msg.text().slice(0, 200)); });
    page.on('pageerror', (e) => errors.push(String(e).slice(0, 200)));
    page.on('response', (resp) => {
      const url = resp.url();
      if (!url.startsWith(BASE) && !url.startsWith('data:') && !url.startsWith('blob:') && !resp.fromServiceWorker()) externalRequests++;
    });
    await page.goto(`${BASE}/page/${arm}`);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 60000 });
    const model = (arm === 'ours' || arm === 'wllama') ? `${BASE}/models/${m.file}` : m[arm];
    const r = await Promise.race([
      page.evaluate((a) => window.go(a), { model }),
      new Promise((_, j) => setTimeout(() => j(new Error(`timeout ${Math.round(timeoutMs / 1000)}s`)), timeoutMs)),
    ]);
    return { ...r, externalRequests, errors };
  } catch (e) {
    return { error: String(e?.message ?? e).slice(0, 400), externalRequests, errors };
  } finally {
    await ctx?.close().catch(() => {});
  }
}

const med = (a) => { const s = [...a].sort((x, y) => x - y), k = s.length >> 1; return s.length ? +(s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2).toFixed(1) : null; };
const ROTATIONS = [
  ['ours', 'wllama', 'webllm', 'tjs'],
  ['wllama', 'webllm', 'tjs', 'ours'],
  ['webllm', 'tjs', 'ours', 'wllama'],
];

const existing = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT, 'utf8')) : null;
const receipt = {
  script: 'pc_load_race.mjs',
  platform: process.platform,
  commit: COMMIT,
  versions: JSON.parse(fs.readFileSync(path.join(RACE_DIR, 'package.json'), 'utf8')).dependencies,
  warmStateNote: 'Round 0 is cold/first download (reported apart). In Rounds 1..3 (rotated, fresh browser context and page per load): ours and wllama read the same local Q4_0 GGUF file from local HTTP 127.0.0.1; webllm and tjs read from Chrome on-disk cache populated in Round 0.',
  warmRounds: WARM_ROUNDS,
  models: existing?.models ? { ...existing.models } : {},
  testedAt: new Date().toISOString(),
};

for (const m of MODELS) {
  const prev = receipt.models[m.key];
  if (prev?.summary && ARMS.every((a) => prev.summary[a]?.warmCount === WARM_ROUNDS)) {
    console.log(`${m.key.padEnd(13)} SKIP (already complete in ${OUT})`);
    continue;
  }
  receipt.models[m.key] = { firstDownload: {}, warmRounds: { ours: [], wllama: [], webllm: [], tjs: [] }, summary: {} };
  for (const arm of ARMS) {
    const r = await runOne(arm, m, 900000);
    receipt.models[m.key].firstDownload[arm] = r;
    console.log(`${m.key.padEnd(13)} COLD  ${arm.padEnd(6)} | ${r.error ? 'ERR ' + r.error : `load=${r.loadMs}ms 1st=${r.coldFirstTokMs}ms extReq=${r.externalRequests}`}`);
  }
  for (let ri = 0; ri < WARM_ROUNDS; ri++) {
    const order = ROTATIONS[ri % ROTATIONS.length];
    for (const arm of order) {
      const r = await runOne(arm, m, 180000);
      receipt.models[m.key].warmRounds[arm].push({ round: ri + 1, order, ...r });
      console.log(`${m.key.padEnd(13)} warm${ri + 1} ${arm.padEnd(6)} | ${r.error ? 'ERR ' + r.error : `load=${r.loadMs}ms 1st=${r.coldFirstTokMs}ms extReq=${r.externalRequests} err=${r.errors.length}`}`);
    }
  }
  for (const arm of ARMS) {
    const ok = receipt.models[m.key].warmRounds[arm].filter((x) => !x.error && typeof x.loadMs === 'number');
    const loads = ok.map((x) => x.loadMs);
    receipt.models[m.key].summary[arm] = {
      firstDownloadMs: receipt.models[m.key].firstDownload[arm].loadMs ?? null,
      warmCount: loads.length,
      warmMedianMs: med(loads),
      warmMinMs: loads.length ? Math.min(...loads) : null,
      warmMaxMs: loads.length ? Math.max(...loads) : null,
      warmAllMs: loads,
      coldFirstTokMedianMs: med(ok.map((x) => x.coldFirstTokMs)),
      warmTotalMedianMs: med(ok.map((x) => +(x.loadMs + x.coldFirstTokMs).toFixed(1))),
    };
  }
  fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2));
}

console.log('\n=== RTX 5070 4-ENGINE LOAD RACE SUMMARY (3 ROTATED WARM ROUNDS) ===');
for (const m of MODELS) {
  const s = receipt.models[m.key].summary;
  console.log(`${m.key.padEnd(13)} | ` + ARMS.map((a) => `${a}=${s[a].warmMedianMs}ms [${s[a].warmMinMs}..${s[a].warmMaxMs}]`).join(' | '));
}
server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
console.log('Saved ->', OUT);
process.exit(0);
