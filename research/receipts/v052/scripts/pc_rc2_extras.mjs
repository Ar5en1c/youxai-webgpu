// RTX 5070 extras on 0.5.2-rc.2 (1d8278d5):
// 1) Early stop (break after 1, 2, 3 tokens) + mid-stream abort + immediate restart (50 cycles) at depths 2, 3 (NVIDIA default), 4
//    on SmolLM2-360M (dense), Qwen3.5-0.8B (hybrid), and Bonsai-4B MTP (drafting on).
// 2) One warm load round (1 warmup + 1 measured warm load in fresh context) of the 4 small Q4_0 models.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const RACE_DIR = path.resolve(arg('race-dir', '.'));
const MODELS_SMALL = path.resolve(arg('models-small', path.join(RACE_DIR, 'models')));
const MODELS_BIG = path.resolve(arg('models-big', path.join(RACE_DIR, 'models_big')));
const ENTRY = path.resolve(arg('entry', 'rc2_pkg/package/dist/pkg/decoder/index.js'));
const PKG_SHA = arg('pkg-sha', '5f3ca20eb28bea4aa5c8b6237393b08b5c4e5bad6fba9ba5ec5a09d79c50c488');
const OUT = path.resolve(arg('out', 'rtx5070_rc2_extras.json'));
const CHROME = arg('chrome', 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe');

const sha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const ENTRY_SHA = sha(ENTRY);

const { build } = await import(pathToFileURL(path.join(RACE_DIR, 'node_modules/esbuild/lib/main.js')).href);
const pwMod = fs.existsSync(path.join(RACE_DIR, 'node_modules/playwright-core/index.mjs'))
  ? path.join(RACE_DIR, 'node_modules/playwright-core/index.mjs')
  : path.join(RACE_DIR, 'node_modules/playwright-core/index.js');
const { chromium } = await import(pathToFileURL(pwMod).href);

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rtx-rc2-extras-'));
const entryFile = path.join(tmp, 'entry.mjs');
fs.writeFileSync(entryFile, `
import * as dec from ${JSON.stringify(ENTRY)};

window.runEarlyStop = async ({ model, sidecar, mtp, depths, cycles }) => {
  const out = {};
  for (const depth of depths) {
    const opts = { maxContext: 1024 };
    if (depth !== 'default') opts.decodeDepth = depth;
    if (mtp && sidecar) opts.ggufMtpSource = sidecar;
    const eng = await dec.loadGguf(model, opts);
    const genOpts = mtp ? { drafter: 'mtp' } : {};
    const ids = eng.tok.encodeRawPrompt('Explain why WebGPU shaders run fast in one sentence.');
    const full = async () => {
      eng.reset();
      const t = [];
      for await (const ch of eng.generateIds(ids, { maxNewTokens: 20, ...genOpts })) t.push(ch.token);
      return t;
    };
    const ref = await full();
    const refStr = JSON.stringify(ref);
    let mismatches = 0;
    let abortsHandled = 0;
    for (let c = 0; c < cycles; c++) {
      const stopAt = (c % 3) + 1;
      eng.reset();
      let got = 0;
      if (c % 10 === 9) {
        const gen = eng.generateIds(ids, { maxNewTokens: 20, ...genOpts });
        try {
          for await (const _ of gen) {
            if (++got >= stopAt) {
              await gen.throw(new Error('mid-abort'));
            }
          }
        } catch (err) {
          if (String(err?.message || err).includes('mid-abort')) abortsHandled++;
        }
      } else {
        for await (const _ of eng.generateIds(ids, { maxNewTokens: 20, ...genOpts })) {
          if (++got >= stopAt) break;
        }
      }
      // Immediate next generate right after early stop or abort
      const after = await full();
      if (JSON.stringify(after) !== refStr) mismatches++;
    }
    const e = eng.deviceErrors();
    const info = { tier: eng.adapterInfo?.tier, fastNormSg: eng.adapterInfo?.fastNormSg, fastWhtSg: eng.adapterInfo?.fastWhtSg, fastLoadProbeMs: eng.adapterInfo?.fastLoadProbeMs };
    eng.dispose();
    out['depth_' + depth] = { cycles, abortsHandled, mismatches, allMatch: mismatches === 0 && e.errors.length === 0, gpuErrors: e.errors.length, info };
  }
  return out;
};

window.runWarmLoad = async ({ model }) => {
  const t0 = performance.now();
  const eng = await dec.loadGguf(model, { maxContext: 2048 });
  const loadMs = performance.now() - t0;
  const ids = eng.tok.encodeRawPrompt('Say hi.');
  const s0 = performance.now();
  let firstMs = 0;
  let tok = -1;
  for await (const ch of eng.generateIds(ids, { maxNewTokens: 4 })) {
    if (!firstMs) { firstMs = performance.now() - s0; tok = ch.token; }
  }
  const e = eng.deviceErrors();
  const info = { tier: eng.adapterInfo?.tier, fastLoadProbeMs: eng.adapterInfo?.fastLoadProbeMs };
  eng.dispose();
  return { loadMs: +loadMs.toFixed(1), coldFirstTokMs: +firstMs.toFixed(1), firstTok: tok, gpuErrors: e.errors.length, info };
};

window.__ready = true;
`);
await build({ entryPoints: [entryFile], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'app.mjs'), logLevel: 'error' });

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/page') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end('<!doctype html><body><script type="module" src="/app.mjs"></script></body>'); }
  if (u === '/app.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); return fs.createReadStream(path.join(tmp, 'app.mjs')).pipe(res); }
  let m = /^\/small\/([\w.-]+)$/.exec(u);
  let f = m ? path.join(MODELS_SMALL, m[1]) : null;
  if (!f && (m = /^\/big\/([\w.-]+)$/.exec(u))) f = path.join(MODELS_BIG, m[1]);
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  const size = fs.statSync(f).size;
  const h = { 'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes' };
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (!g) { res.writeHead(200, { ...h, 'Content-Length': size }); return fs.createReadStream(f).pipe(res); }
  const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
  res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
  fs.createReadStream(f, { start: a, end: b }).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--no-first-run'] });

let pageErrors = 0;
let consoleErrors = 0;
async function withPage(fn) {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  page.on('pageerror', () => pageErrors++);
  page.on('console', (msg) => { if (msg.type() === 'error') consoleErrors++; });
  await page.goto(`${BASE}/page`);
  await page.waitForFunction(() => window.__ready === true);
  const r = await fn(page);
  await ctx.close();
  return r;
}

const earlyStop = {};
earlyStop['smollm2-dense'] = await withPage((p) => p.evaluate((a) => window.runEarlyStop(a), {
  model: `${BASE}/small/SmolLM2-360M-Instruct-Q4_0.gguf`, depths: ['default', 2, 3, 4], cycles: 50,
}));
console.log('earlyStop smollm2-dense:', JSON.stringify(earlyStop['smollm2-dense']));

earlyStop['qwen35-08b-hybrid'] = await withPage((p) => p.evaluate((a) => window.runEarlyStop(a), {
  model: `${BASE}/small/Qwen3.5-0.8B-Q4_0.gguf`, depths: ['default', 2, 3, 4], cycles: 50,
}));
console.log('earlyStop qwen35-08b-hybrid:', JSON.stringify(earlyStop['qwen35-08b-hybrid']));

earlyStop['bonsai4b-mtp'] = await withPage((p) => p.evaluate((a) => window.runEarlyStop(a), {
  model: `${BASE}/big/Ternary-Bonsai-2-4B-Q2_0.gguf`,
  sidecar: `${BASE}/big/Ternary-Bonsai-2-4B-MTP-Q4_0.sideload.gguf`,
  mtp: true,
  depths: ['default'],
  cycles: 15,
}));
console.log('earlyStop bonsai4b-mtp:', JSON.stringify(earlyStop['bonsai4b-mtp']));

const SMALL = [
  { key: 'smollm2-360m', file: 'SmolLM2-360M-Instruct-Q4_0.gguf' },
  { key: 'qwen3-0.6b', file: 'Qwen3-0.6B-Q4_0.gguf' },
  { key: 'qwen3.5-0.8b', file: 'Qwen3.5-0.8B-Q4_0.gguf' },
  { key: 'llama-3.2-1b', file: 'Llama-3.2-1B-Instruct-Q4_0.gguf' },
];
const warmLoad = {};
for (const m of SMALL) {
  const cold = await withPage((p) => p.evaluate((a) => window.runWarmLoad(a), { model: `${BASE}/small/${m.file}` }));
  const warm = await withPage((p) => p.evaluate((a) => window.runWarmLoad(a), { model: `${BASE}/small/${m.file}` }));
  warmLoad[m.key] = { cold, warm };
  console.log(`warmLoad ${m.key.padEnd(13)} cold=${cold.loadMs}ms warm=${warm.loadMs}ms 1st=${warm.coldFirstTokMs}ms err=${warm.gpuErrors}`);
}

await browser.close();
server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });

const allEarlyStopPass = Object.values(earlyStop).every((g) => Object.values(g).every((v) => v.allMatch));
const allWarmLoadOk = Object.values(warmLoad).every((v) => v.cold.gpuErrors === 0 && v.warm.gpuErrors === 0);
fs.writeFileSync(OUT, JSON.stringify({
  script: 'pc_rc2_extras.mjs',
  packageVersion: '0.5.2-rc.2',
  packageSha256: PKG_SHA,
  entrySha256: ENTRY_SHA,
  allEarlyStopPass,
  allWarmLoadOk,
  pageErrors,
  consoleErrors,
  earlyStop,
  warmLoad,
  testedAt: new Date().toISOString(),
}, null, 2));
console.log(`DONE allEarlyStopPass=${allEarlyStopPass} allWarmLoadOk=${allWarmLoadOk} pageErr=${pageErrors} consoleErr=${consoleErrors}`);
process.exit(0);
