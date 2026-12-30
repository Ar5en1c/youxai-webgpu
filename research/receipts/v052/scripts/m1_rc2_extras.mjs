// M1 Chrome live verification of rc.2 audit extras:
// 1. Live break-after-1/2/3 + immediate restart on SmolLM2-360M (dense) and Qwen3.5-0.8B (hybrid), depth 2 & 3, 10x each -> exact vs fresh run.
// 2. Real Lfm3Engine.loadGguf() on LFM3-Omni-2B-Q4_K_M.gguf with byte-counting Range server -> proves ~1.00x requested bytes & 0 GPU errors.
// 3. Real Qwen3Engine.load() on a local purrview-g32 model -> proves fastNormSg verified + plain & prompt-lookup drafted parity & 0 GPU errors.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { pathToFileURL } from 'node:url';
const { build } = await import(pathToFileURL(path.join(process.cwd(), 'node_modules/esbuild/lib/main.js')).href);

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const ENTRY = path.resolve(arg('entry', 'dist/pkg/decoder/index.js'));
const BASE_ENTRY = path.resolve(arg('base', ''));
const OUT = path.resolve(arg('out', 'rc2_052_m1_extras.json'));
const MODELS_SMALL = '<local-path>/models';
const LFM3_FILE = '<local-path>/LFM3-Omni-2B-Q4_K_M.gguf';
const G32_DIR = '<local-path>/apex-qwen3-1.7b-v2.1-g32';
const G32_EB8_DIR = '<local-path>/youxai_svg_0.8b_v2_q4_v4096';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const { chromium } = await import(pathToFileURL('<local-path>/index.mjs').href);

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'm1-rc2-extras-'));
const buildBundle = async (name, entry) => {
  const f = path.join(tmp, `${name}.mjs`);
  fs.writeFileSync(f, `import * as dec from ${JSON.stringify(entry)}; window.dec = dec; window.__ready = true;`);
  const out = path.join(tmp, `${name}.bundle.mjs`);
  await build({ entryPoints: [f], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: out, logLevel: 'error' });
  return out;
};
const candBundle = await buildBundle('cand', ENTRY);
const baseBundle = BASE_ENTRY ? await buildBundle('base', BASE_ENTRY) : null;

const stats = { lfmReqs: 0, lfmBytes: 0, lfmBackJumps: 0, lfmLastOff: -1 };
const resetLfmStats = () => { stats.lfmReqs = 0; stats.lfmBytes = 0; stats.lfmBackJumps = 0; stats.lfmLastOff = -1; };

const serveFile = (filePath, req, res, trackLfm = false) => {
  if (!fs.existsSync(filePath)) { res.writeHead(404); res.end('not found'); return; }
  const st = fs.statSync(filePath);
  const rng = req.headers.range;
  if (rng) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(rng);
    const s = +m[1], e = m[2] ? Math.min(+m[2], st.size - 1) : st.size - 1;
    if (trackLfm) {
      stats.lfmReqs++;
      stats.lfmBytes += (e - s + 1);
      if (s < stats.lfmLastOff) stats.lfmBackJumps++;
      stats.lfmLastOff = s;
    }
    res.writeHead(206, { 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Accept-Ranges': 'bytes', 'Content-Length': e - s + 1, 'Content-Type': 'application/octet-stream' });
    fs.createReadStream(filePath, { start: s, end: e }).pipe(res);
  } else {
    res.writeHead(200, { 'Accept-Ranges': 'bytes', 'Content-Length': st.size, 'Content-Type': 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  }
};

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/cand.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); return fs.createReadStream(candBundle).pipe(res); }
  if (u === '/base.mjs' && baseBundle) { res.writeHead(200, { 'Content-Type': 'application/javascript' }); return fs.createReadStream(baseBundle).pipe(res); }
  if (u.startsWith('/small/')) return serveFile(path.join(MODELS_SMALL, u.slice(7)), req, res, false);
  if (u === '/lfm3.gguf') return serveFile(LFM3_FILE, req, res, true);
  if (u.startsWith('/g32/')) return serveFile(path.join(G32_DIR, u.slice(5)), req, res, false);
  if (u.startsWith('/g32eb8/')) return serveFile(path.join(G32_EB8_DIR, u.slice(8)), req, res, false);
  const which = u === '/base' ? '/base.mjs' : '/cand.mjs';
  res.writeHead(200, { 'Content-Type': 'text/html' });
  res.end(`<!doctype html><script type="module" src="${which}"></script>`);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({
  executablePath: CHROME, headless: false,
  args: ['--enable-unsafe-webgpu', '--window-size=900,700'],
});

const out = { entry: ENTRY, results: {} };
try {
  // 1. Live break-after-1/2/3 + immediate restart (SmolLM2 dense + Qwen3.5-0.8B hybrid, depths 2 & 3)
  {
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    const errs = [];
    page.on('pageerror', (e) => errs.push(String(e)));
    await page.goto(`${BASE_URL}/cand`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__ready === true);
    out.results.earlyStopRestart = await page.evaluate(async (baseUrl) => {
      const dec = window.dec;
      const report = {};
      for (const [key, file] of [['smollm2-dense', 'SmolLM2-360M-Instruct-Q4_0.gguf'], ['qwen35-08b-hybrid', 'Qwen3.5-0.8B-Q4_0.gguf']]) {
        report[key] = {};
        for (const depth of [2, 3]) {
          const eng = await dec.loadGguf(`${baseUrl}/small/${file}`, { maxContext: 512, decodeDepth: depth });
          const ids = eng.tok.encodeRawPrompt('Explain why WebGPU compute shaders avoid branches in one short paragraph:');
          const runN = async (n) => {
            const toks = []; let text = '';
            for await (const ch of eng.generateIds(ids, { maxNewTokens: n })) { toks.push(ch.token); text = ch.text; }
            return { toks, text };
          };
          const ref = await runN(32);
          let allMatch = true;
          for (let i = 0; i < 10; i++) {
            const cut = (i % 3) + 1;
            let c = 0;
            for await (const _ch of eng.generateIds(ids, { maxNewTokens: 32 })) { if (++c === cut) break; }
            const got = await runN(32);
            if (JSON.stringify(got.toks) !== JSON.stringify(ref.toks)) { allMatch = false; break; }
          }
          const e = eng.deviceErrors();
          const info = { fastNormSg: eng.adapterInfo.fastNormSg, fastLoadProbeMs: eng.adapterInfo.fastLoadProbeMs };
          eng.dispose();
          report[key][`depth${depth}`] = { allMatch, gpuErrors: e.length, info };
        }
      }
      return report;
    }, BASE_URL);
    out.results.earlyStopRestart.pageErrors = errs;
    await ctx.close();
  }

  // 2. Real Lfm3Engine.loadGguf() byte count + generation
  if (fs.existsSync(LFM3_FILE)) {
    resetLfmStats();
    const fileSize = fs.statSync(LFM3_FILE).size;
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    const errs = [];
    page.on('pageerror', (e) => errs.push(String(e)));
    await page.goto(`${BASE_URL}/cand`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__ready === true);
    const lfmRes = await page.evaluate(async (baseUrl) => {
      const dec = window.dec;
      const t0 = performance.now();
      const eng = await dec.Lfm3Engine.loadGguf(`${baseUrl}/lfm3.gguf`, { maxContext: 512 });
      const loadMs = performance.now() - t0;
      const ids = eng.tok.encodeRawPrompt('Hello, what is 2 + 2?');
      const toks = []; let text = '';
      for await (const ch of eng.generateIds(ids, { maxNewTokens: 24 })) { toks.push(ch.token); text = ch.text; }
      const e = eng.errors ?? [];
      const tier = eng.adapterInfo?.tier;
      eng.dispose();
      return { loadMs: +loadMs.toFixed(1), tier, tokens: toks.length, text: text.slice(0, 120), gpuErrors: e.length };
    }, BASE_URL);
    out.results.lfm3 = {
      ...lfmRes,
      fileBytes: fileSize,
      requestedBytes: stats.lfmBytes,
      byteRatio: +(stats.lfmBytes / fileSize).toFixed(4),
      httpRequests: stats.lfmReqs,
      backwardJumps: stats.lfmBackJumps,
      pageErrors: errs,
    };
    await ctx.close();
  }

  // 3. Real Qwen3Engine.load() g32 model (plain + prompt-lookup drafted parity + fastNormSg verified)
  if (fs.existsSync(path.join(G32_DIR, 'model.safetensors'))) {
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    const errs = [];
    page.on('pageerror', (e) => errs.push(String(e)));
    await page.goto(`${BASE_URL}/cand`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__ready === true);
    const g32Cand = await page.evaluate(async (baseUrl) => {
      const dec = window.dec;
      let embedBits8Error = null;
      try { await dec.Qwen3Engine.load(`${baseUrl}/g32eb8`, { maxContext: 512 }); } catch (err) { embedBits8Error = String(err?.message ?? err); }
      const t0 = performance.now();
      const eng = await dec.Qwen3Engine.load(`${baseUrl}/g32`, { maxContext: 512 });
      const loadMs = performance.now() - t0;
      const ids = eng.tok.encodeRawPrompt('Explain why WebGPU shaders run fast in one sentence:');
      const run = async (draft) => {
        eng.reset();
        const toks = []; let text = '';
        for await (const ch of eng.generateIds(ids, { maxNewTokens: 32, draft })) { toks.push(ch.token); text = ch.text; }
        return { toks, text };
      };
      const plain = await run(0);
      const drafted = await run(4);
      const e = eng.deviceErrors();
      const info = { tier: eng.adapterInfo.tier, fastNormSg: eng.adapterInfo.fastNormSg, fastLoadProbeMs: eng.adapterInfo.fastLoadProbeMs };
      eng.dispose();
      return {
        embedBits8Error,
        loadMs: +loadMs.toFixed(1), info, gpuErrors: e.length,
        plainVsDraftedExact: JSON.stringify(plain.toks) === JSON.stringify(drafted.toks),
        plainToks: plain.toks, text: plain.text.slice(0, 120),
      };
    }, BASE_URL);
    await ctx.close();
    let baseMatch = null;
    if (baseBundle) {
      const ctxB = await browser.newContext();
      const pageB = await ctxB.newPage();
      await pageB.goto(`${BASE_URL}/base`, { waitUntil: 'domcontentloaded' });
      await pageB.waitForFunction(() => window.__ready === true);
      const baseToks = await pageB.evaluate(async (baseUrl) => {
        const dec = window.dec;
        const eng = await dec.Qwen3Engine.load(`${baseUrl}/g32`, { maxContext: 512 });
        const ids = eng.tok.encodeRawPrompt('Explain why WebGPU shaders run fast in one sentence:');
        const toks = [];
        for await (const ch of eng.generateIds(ids, { maxNewTokens: 32, draft: 0 })) toks.push(ch.token);
        eng.dispose();
        return toks;
      }, BASE_URL);
      baseMatch = JSON.stringify(baseToks) === JSON.stringify(g32Cand.plainToks);
      await ctxB.close();
    }
    out.results.g32 = { ...g32Cand, exactVs051: baseMatch, pageErrors: errs };
  }
} finally {
  await browser.close();
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
}
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
console.log(JSON.stringify(out.results, null, 2));
