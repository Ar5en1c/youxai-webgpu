// Paired alternating A/B on RTX 5070 for the 4 small Q4_0 models (short and long prompts, 128 tokens, exact token+text parity).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const RACE_DIR = path.resolve(arg('race-dir', '.'));
const MODELS_DIR = path.resolve(arg('models-dir', path.join(RACE_DIR, 'models')));
const PROMPTS_FILE = path.resolve(arg('prompts', path.join(RACE_DIR, 'prompts.json')));
const BASE_ENTRY = path.resolve(arg('base', 'v051_pkg/package/dist/pkg/decoder/index.js'));
const CAND_ENTRY = path.resolve(arg('cand', 'rc2_pkg/package/dist/pkg/decoder/index.js'));
const BASE_VER = arg('base-ver', '0.5.1');
const BASE_SHA = arg('base-sha', 'ba6ece13c6279e1b4fef5258f87c9954c7bf3de3d9c0fbed6553e2dcc496061b');
const CAND_VER = arg('cand-ver', '0.5.2-rc.2');
const CAND_SHA = arg('cand-sha', '5f3ca20eb28bea4aa5c8b6237393b08b5c4e5bad6fba9ba5ec5a09d79c50c488');
const BASE_LOAD_OPTS = JSON.parse(arg('base-load', '{}'));
const CAND_LOAD_OPTS = JSON.parse(arg('cand-load', '{}'));
const OUT = path.resolve(arg('out', 'rtx5070_small_q4_ab.json'));
const ROUNDS = +arg('rounds', 4);
const TRIALS = +arg('trials', 3);
const TOKENS = +arg('tokens', 128);
const CHROME = arg('chrome', 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe');

const sha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const BASE_ENTRY_SHA = sha(BASE_ENTRY);
const CAND_ENTRY_SHA = sha(CAND_ENTRY);

const { build } = await import(pathToFileURL(path.join(RACE_DIR, 'node_modules/esbuild/lib/main.js')).href);
const pwMod = fs.existsSync(path.join(RACE_DIR, 'node_modules/playwright-core/index.mjs'))
  ? path.join(RACE_DIR, 'node_modules/playwright-core/index.mjs')
  : path.join(RACE_DIR, 'node_modules/playwright-core/index.js');
const { chromium } = await import(pathToFileURL(pwMod).href);

const PROMPTS = JSON.parse(fs.readFileSync(PROMPTS_FILE, 'utf8')).prompts;
const MODELS = [
  { key: 'smollm2-360m', file: 'SmolLM2-360M-Instruct-Q4_0.gguf' },
  { key: 'qwen3-0.6b', file: 'Qwen3-0.6B-Q4_0.gguf' },
  { key: 'qwen3.5-0.8b', file: 'Qwen3.5-0.8B-Q4_0.gguf' },
  { key: 'llama-3.2-1b', file: 'Llama-3.2-1B-Instruct-Q4_0.gguf' },
];

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rtx-rc2-small-'));
async function makeBundle(name, entryPath) {
  const f = path.join(tmp, `${name}.entry.mjs`);
  fs.writeFileSync(f, `
import * as dec from ${JSON.stringify(entryPath)};
window.go = async ({ model, prompts, trials, tokens, loadOpts }) => {
  const t0 = performance.now();
  const eng = await dec.loadGguf(model, { maxContext: 2048, ...loadOpts });
  const loadMs = performance.now() - t0;
  const run = async (text, n) => {
    eng.reset();
    const ids = eng.tok.encodeRawPrompt(text);
    const s0 = performance.now();
    let a = 0, b = 0;
    const out = [];
    for await (const ch of eng.generateIds(ids, { maxNewTokens: n })) {
      b = performance.now();
      if (!a) a = b;
      out.push(ch.token);
    }
    return {
      pt: ids.length, nt: out.length,
      ttft: +(a - s0).toFixed(2),
      tps: +(out.length > 1 ? (out.length - 1) * 1000 / (b - a) : 0).toFixed(2),
      ids: out,
      text: eng.tok.decode(out),
    };
  };
  await run('Say hi.', 8);
  const runs = {};
  for (const [k, p] of Object.entries(prompts)) {
    await run(p, 8);
    runs[k] = [];
    for (let i = 0; i < trials; i++) runs[k].push(await run(p, tokens));
  }
  const e = eng.deviceErrors();
  const info = { ...eng.adapterInfo };
  eng.dispose();
  return { loadMs: +loadMs.toFixed(1), runs, gpuErrors: e.errors.length, info };
};
window.__ready = true;
`);
  await build({ entryPoints: [f], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, `${name}.mjs`), logLevel: 'error' });
}
await makeBundle('base', BASE_ENTRY);
await makeBundle('cand', CAND_ENTRY);

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  let m = /^\/page\/(\w+)$/.exec(u);
  if (m) { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(`<!doctype html><body><script type="module" src="/b/${m[1]}.mjs"></script></body>`); }
  const f = (m = /^\/b\/([\w.]+)$/.exec(u)) ? path.join(tmp, m[1]) : (m = /^\/models\/([\w.-]+)$/.exec(u)) ? path.join(MODELS_DIR, m[1]) : null;
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  const size = fs.statSync(f).size;
  const h = { 'Content-Type': u.startsWith('/b/') ? 'application/javascript' : 'application/octet-stream', 'Accept-Ranges': 'bytes' };
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (!g) { res.writeHead(200, { ...h, 'Content-Length': size }); return fs.createReadStream(f).pipe(res); }
  const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
  res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
  fs.createReadStream(f, { start: a, end: b }).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--no-first-run'] });

const med = (a) => { const s = [...a].sort((x, y) => x - y), k = s.length >> 1; return s.length ? +(s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2).toFixed(2) : null; };
const results = {};
for (const m of MODELS) results[m.key] = { base: [], cand: [] };
let pageErrors = 0;
let consoleErrors = 0;

for (let r = 0; r < ROUNDS; r++) {
  const order = r % 2 === 0 ? ['base', 'cand'] : ['cand', 'base'];
  for (const m of MODELS) {
    for (const arm of order) {
      const ctx = await browser.newContext();
      const page = await ctx.newPage();
      page.on('pageerror', () => pageErrors++);
      page.on('console', (msg) => { if (msg.type() === 'error') consoleErrors++; });
      await page.goto(`${BASE}/page/${arm}`);
      await page.waitForFunction(() => window.__ready === true);
      const res = await page.evaluate((a) => window.go(a), {
        model: `${BASE}/models/${m.file}`,
        prompts: PROMPTS,
        trials: TRIALS,
        tokens: TOKENS,
        loadOpts: arm === 'base' ? BASE_LOAD_OPTS : CAND_LOAD_OPTS,
      });
      results[m.key][arm].push({ round: r + 1, ...res });
      await ctx.close();
      const sTps = med(res.runs.short.map((x) => x.tps));
      const lTps = med(res.runs.long.map((x) => x.tps));
      console.log(`r${r + 1} ${m.key.padEnd(13)} ${arm.padEnd(4)} load=${res.loadMs}ms | short:${sTps}t/s | long:${lTps}t/s | err=${res.gpuErrors}`);
    }
  }
}

await browser.close();
server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });

const summary = {};
let allExact = true;
for (const m of MODELS) {
  const bLoad = med(results[m.key].base.map((x) => x.loadMs));
  const cLoad = med(results[m.key].cand.map((x) => x.loadMs));
  summary[m.key] = { baseLoadMs: bLoad, candLoadMs: cLoad, loadSpeedup: +(bLoad / cLoad).toFixed(2) };
  for (const pk of ['short', 'long']) {
    const bAll = results[m.key].base.flatMap((x) => x.runs[pk]);
    const cAll = results[m.key].cand.flatMap((x) => x.runs[pk]);
    const bt = med(bAll.map((x) => x.tps));
    const ct = med(cAll.map((x) => x.tps));
    const btt = med(bAll.map((x) => x.ttft));
    const ctt = med(cAll.map((x) => x.ttft));
    const refIds = JSON.stringify(bAll[0].ids);
    const refText = bAll[0].text;
    const exact = bAll.every((x) => JSON.stringify(x.ids) === refIds && x.text === refText)
      && cAll.every((x) => JSON.stringify(x.ids) === refIds && x.text === refText);
    if (!exact) allExact = false;
    const gain = +((ct / bt - 1) * 100).toFixed(2);
    summary[m.key][pk] = { baseTps: bt, candTps: ct, tpsGainPct: gain, baseTtft: btt, candTtft: ctt, exact };
    console.log(`SUMMARY ${m.key.padEnd(13)} ${pk.padEnd(5)} | TPS ${bt} -> ${ct} (${gain >= 0 ? '+' : ''}${gain}%) | TTFT ${btt} -> ${ctt} ms | load ${bLoad} -> ${cLoad} (${summary[m.key].loadSpeedup}x) | exact=${exact}`);
  }
}
console.log(`allExact=${allExact} | pageErr=${pageErrors} consoleErr=${consoleErrors}`);
fs.writeFileSync(OUT, JSON.stringify({
  script: 'pc_rc2_small_ab.mjs',
  basePkgVersion: BASE_VER,
  basePkgSha256: BASE_SHA,
  baseEntrySha256: BASE_ENTRY_SHA,
  candPkgVersion: CAND_VER,
  candPkgSha256: CAND_SHA,
  candEntrySha256: CAND_ENTRY_SHA,
  baseLoadOpts: BASE_LOAD_OPTS,
  candLoadOpts: CAND_LOAD_OPTS,
  schedule: 'alternating-AB-BA',
  rounds: ROUNDS,
  trials: TRIALS,
  tokens: TOKENS,
  allExact,
  pageErrors,
  consoleErrors,
  summary,
  results,
  testedAt: new Date().toISOString(),
}, null, 2));
process.exit(0);
