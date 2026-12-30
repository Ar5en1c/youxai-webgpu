import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const REPO = process.cwd();
const RACE_DIR = '<local-path>/exp1_race';
const { build } = await import(pathToFileURL(path.join(REPO, 'node_modules/esbuild/lib/main.js')).href);
const { chromium } = await import(pathToFileURL('<local-path>/index.mjs').href);

const MODELS_DIR = path.join(RACE_DIR, 'models');
const OUT = '<local-path>/loadfast_m1_4engine_load_race.json';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const CTX = 2048;
const WARM_ROUNDS = 6;

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running');
}

const MODELS = [
  { key: 'smollm2-360m', file: 'SmolLM2-360M-Instruct-Q4_0.gguf', webllm: 'SmolLM2-360M-Instruct-q4f16_1-MLC', tjs: 'HuggingFaceTB/SmolLM2-360M-Instruct' },
  { key: 'qwen3-0.6b', file: 'Qwen3-0.6B-Q4_0.gguf', webllm: 'Qwen3-0.6B-q4f16_1-MLC', tjs: 'onnx-community/Qwen3-0.6B-ONNX' },
  { key: 'qwen3.5-0.8b', file: 'Qwen3.5-0.8B-Q4_0.gguf', webllm: 'Qwen3.5-0.8B-q4f16_1-MLC', tjs: 'onnx-community/Qwen3.5-0.8B-Text-ONNX' },
  { key: 'llama-3.2-1b', file: 'Llama-3.2-1B-Instruct-Q4_0.gguf', webllm: 'Llama-3.2-1B-Instruct-q4f16_1-MLC', tjs: 'onnx-community/Llama-3.2-1B-Instruct-ONNX' },
];
const ARMS = ['ours', 'wllama', 'webllm', 'tjs'];

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'load-race-m1-'));
const OURS_ENTRY = path.join(REPO, 'dist/pkg/decoder/index.js');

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
  await build({
    entryPoints: [f],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    outfile: path.join(tmp, `${k}.mjs`),
    nodePaths: [path.join(RACE_DIR, 'node_modules')],
    logLevel: 'error',
  });
}

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  for (const [k, v] of [
    ['Cross-Origin-Opener-Policy', 'same-origin'],
    ['Cross-Origin-Embedder-Policy', 'credentialless'],
    ['Cross-Origin-Resource-Policy', 'same-origin'],
  ]) res.setHeader(k, v);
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
      : u === '/wasm/wllama.wasm'
        ? path.join(RACE_DIR, 'node_modules/@wllama/wllama/esm/wasm/wllama.wasm')
        : null;
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  const size = fs.statSync(f).size;
  const h = {
    'Content-Type': u.startsWith('/b/') ? 'application/javascript' : u.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream',
    'Accept-Ranges': 'bytes',
  };
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (!g) { res.writeHead(200, { ...h, 'Content-Length': size }); return fs.createReadStream(f).pipe(res); }
  const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
  res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
  fs.createReadStream(f, { start: a, end: b }).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

const profDir = (arm, modelKey) => path.join(tmp, `prof-${arm}-${modelKey}`);

async function runOne(arm, m, roundLabel) {
  let ctx;
  const errors = [];
  let externalBytes = 0;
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
      if (!url.startsWith(BASE_URL) && !url.startsWith('data:') && !url.startsWith('blob:')) {
        if (!resp.fromServiceWorker()) {
          externalRequests++;
          const cl = Number(resp.headers()['content-length'] || 0);
          if (cl > 0) externalBytes += cl;
        }
      }
    });
    await page.goto(`${BASE_URL}/page/${arm}`);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 60000 });
    const model = (arm === 'ours' || arm === 'wllama') ? `${BASE_URL}/models/${m.file}` : m[arm];
    const r = await Promise.race([
      page.evaluate((a) => window.go(a), { model }),
      new Promise((_, j) => setTimeout(() => j(new Error('timeout 300s')), 300000)),
    ]);
    return { ...r, externalRequests, externalBytes, errors };
  } catch (e) {
    return { error: String(e?.message ?? e).slice(0, 400), externalRequests, externalBytes, errors };
  } finally {
    await ctx?.close().catch(() => {});
  }
}

const med = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const k = s.length >> 1;
  return s.length ? +(s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2).toFixed(1) : null;
};

const receipt = {
  script: 'bench_m1_load_race.mjs',
  commit: execSync('git rev-parse --short HEAD', { encoding: 'utf8' }).trim(),
  versions: JSON.parse(fs.readFileSync(path.join(RACE_DIR, 'package.json'), 'utf8')).dependencies,
  warmStateNote: 'Round 0 is first download / cold cache (reported apart). In Rounds 1..6 (6 rotated rounds, fresh browser context and page per load): ours and wllama read the same local Q4_0 GGUF file from local HTTP 127.0.0.1 server (no internet); webllm and tjs read from Chrome persistent on-disk browser cache (CacheStorage/IndexedDB) populated in Round 0.',
  warmRounds: WARM_ROUNDS,
  models: {},
  testedAt: new Date().toISOString(),
};

// Rotated orders across 6 warm rounds (every engine goes 1st/2nd/3rd/4th evenly)
const ROTATIONS = [
  ['ours', 'wllama', 'webllm', 'tjs'],
  ['wllama', 'webllm', 'tjs', 'ours'],
  ['webllm', 'tjs', 'ours', 'wllama'],
  ['tjs', 'ours', 'wllama', 'webllm'],
  ['ours', 'webllm', 'wllama', 'tjs'],
  ['tjs', 'wllama', 'webllm', 'ours'],
];

for (const m of MODELS) {
  receipt.models[m.key] = { firstDownload: {}, warmRounds: { ours: [], wllama: [], webllm: [], tjs: [] }, summary: {} };
  // Round 0: first download / cold cache fill (kept separate from Rounds 1..6)
  for (const arm of ARMS) {
    const r = await runOne(arm, m, 'r0-cold');
    receipt.models[m.key].firstDownload[arm] = r;
    console.log(`${m.key.padEnd(13)} COLD  ${arm.padEnd(6)} | ${r.error ? 'ERR ' + r.error : `load=${r.loadMs}ms 1st=${r.coldFirstTokMs}ms extReq=${r.externalRequests}`}`);
  }
  // Rounds 1..6: rotated warm loads, fresh page/context per load
  for (let ri = 0; ri < WARM_ROUNDS; ri++) {
    const order = ROTATIONS[ri];
    for (const arm of order) {
      const r = await runOne(arm, m, `r${ri + 1}`);
      receipt.models[m.key].warmRounds[arm].push({ round: ri + 1, order, ...r });
      console.log(`${m.key.padEnd(13)} warm${ri + 1} ${arm.padEnd(6)} | ${r.error ? 'ERR ' + r.error : `load=${r.loadMs}ms 1st=${r.coldFirstTokMs}ms extReq=${r.externalRequests} err=${r.errors.length}`}`);
    }
  }
  for (const arm of ARMS) {
    const ok = receipt.models[m.key].warmRounds[arm].filter((x) => !x.error && typeof x.loadMs === 'number');
    const loads = ok.map((x) => x.loadMs);
    const firsts = ok.map((x) => x.coldFirstTokMs);
    receipt.models[m.key].summary[arm] = {
      firstDownloadMs: receipt.models[m.key].firstDownload[arm].loadMs ?? null,
      warmCount: loads.length,
      warmMedianMs: med(loads),
      warmMinMs: loads.length ? Math.min(...loads) : null,
      warmMaxMs: loads.length ? Math.max(...loads) : null,
      warmAllMs: loads,
      coldFirstTokMedianMs: med(firsts),
      warmTotalMedianMs: med(ok.map((x) => +(x.loadMs + x.coldFirstTokMs).toFixed(1))),
    };
  }
  fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2));
}

console.log('\n=== 4-ENGINE M1 LOAD RACE SUMMARY (6 ROTATED WARM ROUNDS) ===');
for (const m of MODELS) {
  const s = receipt.models[m.key].summary;
  console.log(
    `${m.key.padEnd(13)} | ` +
    ARMS.map((a) => `${a}=${s[a].warmMedianMs}ms [${s[a].warmMinMs}..${s[a].warmMaxMs}] (r0:${s[a].firstDownloadMs})`).join(' | ')
  );
}
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
console.log('Saved ->', OUT);
