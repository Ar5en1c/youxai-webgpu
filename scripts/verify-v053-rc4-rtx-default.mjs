// SPDX-License-Identifier: Apache-2.0
// Windows RTX 5070 Chrome default-load (cache: 'none') and text parity check for 0.5.3-rc.4 vs 0.5.2 final.
// Runs one default load + 32-token greedy generation on SmolLM2-360M-Instruct-Q4_0.gguf (and Qwen3.5-4B-Q4_K_M.gguf if supplied).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const require = createRequire(import.meta.url);
const { chromium } = require(arg('playwright', 'playwright'));

const PKG_RC4 = path.resolve(arg('pkg-rc4', 'dist/pkg'));
const PKG_052 = path.resolve(arg('pkg-052', ''));
const SMOL_FILE = path.resolve(arg('smol-file', 'SmolLM2-360M-Instruct-Q4_0.gguf'));
const Q4B_FILE = arg('q4b-file', '') ? path.resolve(arg('q4b-file', '')) : '';
const OUT = path.resolve(arg('out', 'rc4_rtx5070_default_verify.json'));

const shaFile = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const PROMPT = 'The quick brown fox jumps over the lazy dog. Continue:';

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-rc4-rtx-'));
async function buildBundle(name, entryPath, globalName) {
  const stub = path.join(tmp, `${name}.stub.mjs`);
  fs.writeFileSync(stub, `import * as mod from ${JSON.stringify(entryPath)}; window[${JSON.stringify(globalName)}] = mod;\n`);
  await build({
    entryPoints: [stub],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    outfile: path.join(tmp, `${name}.mjs`),
    logLevel: 'error',
  });
}

await buildBundle('rc4_dec', path.join(PKG_RC4, 'decoder/index.js'), '__rc4');
const has052 = Boolean(PKG_052 && fs.existsSync(path.join(PKG_052, 'decoder/index.js')));
if (has052) await buildBundle('v052_dec', path.join(PKG_052, 'decoder/index.js'), '__v052');

function serveRange(req, res, fp, etag) {
  const st = fs.statSync(fp);
  const hdrs = {
    'Content-Type': 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    'ETag': etag,
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Expose-Headers': 'Accept-Ranges, Content-Length, Content-Range, ETag',
    'Cache-Control': 'no-store',
  };
  if (req.method === 'HEAD') {
    res.writeHead(200, { ...hdrs, 'Content-Length': String(st.size) });
    return res.end();
  }
  const m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  const s = m ? Number(m[1]) : 0;
  const e = m && m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
  hdrs['Content-Length'] = String(e - s + 1);
  if (m) hdrs['Content-Range'] = `bytes ${s}-${e}/${st.size}`;
  res.writeHead(m ? 206 : 200, hdrs);
  const strm = fs.createReadStream(fp, { start: s, end: e });
  res.on('close', () => { if (!strm.destroyed) strm.destroy(); });
  strm.pipe(res);
}

const server = http.createServer((req, res) => {
  const u = new URL(req.url, 'http://127.0.0.1').pathname;
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (u === '/page') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end(`<!doctype html><body><script type="module" src="/rc4_dec.mjs"></script>${has052 ? '<script type="module" src="/v052_dec.mjs"></script>' : ''}</body>`);
  }
  if (u === '/rc4_dec.mjs' || (has052 && u === '/v052_dec.mjs')) {
    res.writeHead(200, { 'Content-Type': 'application/javascript' });
    return fs.createReadStream(path.join(tmp, u.slice(1))).pipe(res);
  }
  if (u === '/smol.gguf') return serveRange(req, res, SMOL_FILE, '"smol-rtx-v1"');
  if (u === '/q4b.gguf' && Q4B_FILE && fs.existsSync(Q4B_FILE)) return serveRange(req, res, Q4B_FILE, '"q4b-rtx-v1"');
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-rc4-rtx-prof-'));
const ctx = await chromium.launchPersistentContext(userData, {
  headless: true,
  channel: 'chrome',
  args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox'],
});

const consoleErrors = [];
const pageErrors = [];
const page = await ctx.newPage();
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => { pageErrors.push(e.message); });
await page.goto(`${BASE}/page`, { waitUntil: 'load' });
await page.waitForFunction(() => window.__rc4);

async function runModel(globalKey, modelPath) {
  return await page.evaluate(async ({ gk, url, prompt }) => {
    const dec = window[gk];
    const t0 = performance.now();
    const eng = await dec.Qwen3Engine.loadGguf(url); // default load (cache: 'none')
    const loadMs = +(performance.now() - t0).toFixed(1);
    const info = { ...eng.adapterInfo };
    const ids = eng.tok.encode(prompt);
    const tGen0 = performance.now();
    let ttftMs = 0;
    const tokens = [];
    for await (const tok of eng.generateIds(ids, { maxNewTokens: 32 })) {
      if (tokens.length === 0) ttftMs = +(performance.now() - tGen0).toFixed(1);
      tokens.push(tok.token);
    }
    const genMs = +(performance.now() - tGen0).toFixed(1);
    const text = eng.tok.decode(tokens);
    const devErrs = eng.deviceErrors ? eng.deviceErrors() : { lostReason: null, errors: [] };
    eng.dispose();
    return { loadMs, ttftMs, genMs, adapterInfo: info, tokens, text, lostReason: devErrs.lostReason, gpuErrors: devErrs.errors };
  }, { gk: globalKey, url: `${BASE}${modelPath}`, prompt: PROMPT });
}

const results = {
  testedAt: new Date().toISOString(),
  rc4DecoderSha256: shaFile(path.join(PKG_RC4, 'decoder/index.js')),
  v052DecoderSha256: has052 ? shaFile(path.join(PKG_052, 'decoder/index.js')) : null,
  models: {},
  consoleErrors,
  pageErrors,
  allPass: false,
};

const modelList = [['smollm2_360m_q4_0', '/smol.gguf']];
if (Q4B_FILE && fs.existsSync(Q4B_FILE)) modelList.push(['qwen35_4b_q4_k_m', '/q4b.gguf']);

for (const [name, route] of modelList) {
  const rc4 = await runModel('__rc4', route);
  const v052 = has052 ? await runModel('__v052', route) : null;
  const parity = v052 ? (JSON.stringify(rc4.tokens) === JSON.stringify(v052.tokens) && rc4.text === v052.text) : true;
  const pass = rc4.tokens.length === 32 && rc4.adapterInfo.modelCache === 'none' && !rc4.lostReason && rc4.gpuErrors.length === 0 && parity;
  results.models[name] = { pass, parity, rc4, v052 };
  console.log(`${name}: pass=${pass} loadMs=${rc4.loadMs} ttftMs=${rc4.ttftMs} parity=${parity} gpu=${rc4.adapterInfo.vendor}/${rc4.adapterInfo.architecture}/${rc4.adapterInfo.tier}`);
}

results.allPass = Object.values(results.models).every((m) => m.pass) && pageErrors.length === 0;
fs.writeFileSync(OUT, JSON.stringify(results, null, 2) + '\n');
console.log(`RTX_DEFAULT_ALL_PASS=${results.allPass} -> ${OUT}`);

await ctx.close();
server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
fs.rmSync(userData, { recursive: true, force: true });
process.exit(results.allPass ? 0 : 1);
