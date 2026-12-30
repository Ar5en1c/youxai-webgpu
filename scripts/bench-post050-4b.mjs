// SPDX-License-Identifier: Apache-2.0
// Same-run balanced alternating A/B benchmark (AB, BA, AB, BA across 4 rounds) on the 4B race models
// (Qwen3.5-4B-Q4_K_M and Ternary-Bonsai-2-4B-Q2_0 + MTP sidecar) across the 4 race_big prompts
// (code, json, prose, reasoning), 128 generated tokens, ctx 2048.
//
// Usage:
//   node scripts/bench-post050-4b.mjs \
//     --models-dir /path/to/models_big \
//     --base /path/to/base/dist/pkg/decoder/index.js \
//     --cand ./dist/pkg/decoder/index.js \
//     --base-ver 0.5.0 --base-sha <sha256> \
//     --cand-ver 0.5.1-rc.2 --cand-sha <sha256> \
//     --model qwen35-4b [--base-mtp] [--cand-mtp] \
//     --out /path/to/out.json [--rounds 4] [--tokens 128]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const flag = (k) => process.argv.includes('--' + k);
const inferPkgVer = (entry) => {
  let dir = path.dirname(path.resolve(entry));
  for (let i = 0; i < 5; i++) {
    const p = path.join(dir, 'package.json');
    if (fs.existsSync(p)) { try { return JSON.parse(fs.readFileSync(p, 'utf8')).version || null; } catch {} }
    dir = path.dirname(dir);
  }
  return null;
};

const MODELS_DIR = path.resolve(arg('models-dir', 'models_big'));
const BASE_ENTRY = path.resolve(arg('base', 'dist/pkg/decoder/index.js'));
const CAND_ENTRY = path.resolve(arg('cand', 'dist/pkg/decoder/index.js'));
const BASE_PKG_VERSION = arg('base-ver', inferPkgVer(BASE_ENTRY));
const BASE_PKG_SHA256 = arg('base-sha', null);
const CAND_PKG_VERSION = arg('cand-ver', inferPkgVer(CAND_ENTRY));
const CAND_PKG_SHA256 = arg('cand-sha', null);
const fileSha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const BASE_ENTRY_SHA256 = fileSha(BASE_ENTRY);
const CAND_ENTRY_SHA256 = fileSha(CAND_ENTRY);
const MODEL_KEY = arg('model', 'qwen35-4b');
const BASE_LOAD_OPTS = JSON.parse(arg('base-load', '{}'));
const CAND_LOAD_OPTS = JSON.parse(arg('cand-load', '{}'));
const BASE_GEN_OPTS = { ...(flag('base-mtp') ? { drafter: 'mtp' } : {}), ...JSON.parse(arg('base-gen', '{}')) };
const CAND_GEN_OPTS = { ...(flag('cand-mtp') ? { drafter: 'mtp' } : {}), ...JSON.parse(arg('cand-gen', '{}')) };
const OUT = path.resolve(arg('out', 'ab_4b_result.json'));
const ROUNDS = +arg('rounds', 4);
const NEW = +arg('tokens', 128);
const CTX = +arg('ctx', 2048);
const ALLOW_LLAMA = flag('allow-llama');
const CHROME = arg('chrome', process.platform === 'win32'
  ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
  : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');

const MODEL_SPECS = {
  'qwen35-4b': { label: 'Qwen3.5-4B-Q4_K_M', file: 'Qwen3.5-4B-Q4_K_M.gguf', sidecar: null },
  'bonsai4b': { label: 'Ternary-Bonsai-2-4B-Q2_0', file: 'Ternary-Bonsai-2-4B-Q2_0.gguf', sidecar: 'Ternary-Bonsai-2-4B-MTP-Q4_0.sideload.gguf' },
};
const SPEC = MODEL_SPECS[MODEL_KEY];
if (!SPEC) throw Error(`Unknown --model ${MODEL_KEY}`);

const PROMPTS = {
  code:
    'Implement a TypeScript function `mergeIntervals(intervals: [number, number][]): [number, number][]` ' +
    'that merges overlapping or adjacent closed integer intervals in O(n log n) time without mutating the input array. ' +
    'Handle empty arrays, negative bounds, and single-point intervals cleanly. Then write three concise unit assertions ' +
    'covering unsorted input, nested intervals, and disjoint intervals.\n\n```ts\n',
  json:
    'Convert the following release note into one valid JSON object with keys `version`, `date`, `runtime`, ' +
    '`features` (array of short strings), `knownLimits` (array of short strings), and `breakingChanges` (boolean). ' +
    'Output raw JSON only.\n\n' +
    'Release note: On December 23, 2026, YouxAI Labs staged runtime 0.5.0-rc.1 for Chrome and Safari WebGPU. ' +
    'It adds per-device speculative draft selection, empty-round chat state preservation, and timed prefill splitting ' +
    'to prevent Windows driver timeouts. Known limits: Q4_K trunks still decode plain when MTP is requested, and ' +
    'adapters without shader-f16 fall back to portable f32 kernels. No public API signatures changed.\n\n{',
  prose:
    'The Time Traveller (for so it will be convenient to speak of him) was expounding a recondite matter to us. ' +
    'His grey eyes shone and twinkled, and his usually pale face was flushed and animated. The fire burnt brightly, ' +
    'and the soft radiance of the incandescent lights in the lilies of silver caught the bubbles that flashed and ' +
    'passed in our glasses. Our chairs, being his patents, embraced and caressed us rather than submitted to be sat ' +
    'upon, and there was that luxurious after-dinner atmosphere, when thought runs gracefully free of the trammels ' +
    'of precision. Continue this scene in the same Victorian narrative voice, describing how the guests react when ' +
    'he sets a small brass contrivance upon the table.',
  reasoning:
    'A regional rail depot schedules three express trains on a single north-south corridor: Train A leaves South Station ' +
    'at 08:00 averaging 90 km/h with a 6-minute stop at Midpoint (90 km north); Train B leaves North Station (240 km from ' +
    'South Station) at 08:15 averaging 110 km/h nonstop southbound; Train C leaves South Station at 08:30 averaging 120 km/h ' +
    'nonstop northbound. Step by step, compute (1) the exact clock time and distance from South Station where Train A and ' +
    'Train B pass each other, and (2) whether Train C overtakes Train A before North Station.',
};

const med = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const k = s.length >> 1;
  return s.length ? (s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2) : null;
};
const llamaCheck = () => {
  if (process.platform === 'win32') return '';
  try { return execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim(); } catch { return ''; }
};

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'post050-4b-'));
const makeBundle = async (name, entryPath) => {
  const entry = path.join(tmp, `${name}.entry.mjs`);
  fs.writeFileSync(entry, `
import * as dec from ${JSON.stringify(entryPath)};
window.go = async ({ model, sidecar, prompts, n, loadOpts, genOpts }) => {
  const opts = { maxContext: ${CTX}, ...loadOpts };
  if (sidecar && genOpts.drafter === 'mtp') opts.ggufMtpSource = sidecar;
  const t0 = performance.now();
  const eng = await dec.loadGguf(model, opts);
  const loadMs = performance.now() - t0;
  const run = async (text, tokens) => {
    eng.reset();
    const ids = eng.tok.encodeRawPrompt(text);
    const s0 = performance.now();
    let a = 0, b = 0;
    const out = [];
    for await (const ch of eng.generateIds(ids, { maxNewTokens: tokens, ...genOpts })) {
      b = performance.now();
      if (!a) a = b;
      out.push(ch.token);
    }
    const st = eng.lastEagleStats || eng.lastStats || null;
    return {
      pt: ids.length,
      nt: out.length,
      ttft: a - s0,
      tps: out.length > 1 ? (out.length - 1) * 1000 / (b - a) : 0,
      ids: out,
      text: eng.tok.decode(out),
      mtpGated: !!eng.lastMtpGated,
      stats: st,
    };
  };
  await run('Say hi.', 8);
  const runs = {};
  for (const k of Object.keys(prompts)) {
    await run(prompts[k], 8);
    runs[k] = await run(prompts[k], n);
  }
  const e = eng.deviceErrors();
  const tier = eng.adapterInfo ? eng.adapterInfo.tier : null;
  const adapter = eng.adapterInfo || null;
  const verifyCols = eng.verifyCols;
  eng.dispose();
  return { loadMs, runs, tier, adapter, verifyCols, gpuErrors: e.errors.length, lost: e.lostReason || null };
};
window.__ready = true;
`);
  await build({
    entryPoints: [entry],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    outfile: path.join(tmp, `${name}.mjs`),
    logLevel: 'error',
  });
};

await makeBundle('base', BASE_ENTRY);
await makeBundle('cand', CAND_ENTRY);

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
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
      : null;
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  const size = fs.statSync(f).size;
  const h = {
    'Content-Type': u.startsWith('/b/') ? 'application/javascript' : 'application/octet-stream',
    'Accept-Ranges': 'bytes',
  };
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (g) {
    const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
    return fs.createReadStream(f, { start: a, end: b }).pipe(res);
  }
  res.writeHead(200, { ...h, 'Content-Length': size });
  fs.createReadStream(f).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

const llamaStart = llamaCheck();
if (llamaStart && !ALLOW_LLAMA) {
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
  throw Error(`llama-server is running (PID ${llamaStart}); stop it before M1 benchmarks or pass --allow-llama`);
}
const browser = await chromium.launch({
  executablePath: CHROME,
  headless: false,
  args: ['--enable-unsafe-webgpu', '--no-first-run'],
});

const results = { base: [], cand: [] };
for (let round = 0; round < ROUNDS; round++) {
  const order = round % 2 === 0 ? ['base', 'cand'] : ['cand', 'base'];
  for (const arm of order) {
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    const pageErrors = [], consoleErrors = [];
    page.on('pageerror', (e) => pageErrors.push(String(e)));
    page.on('console', (msg) => { if (msg.type() === 'error') consoleErrors.push(msg.text()); });
    await page.goto(`${BASE_URL}/page/${arm}`);
    await page.waitForFunction(() => window.__ready === true);
    const r = await page.evaluate(
      (args) => window.go(args),
      {
        model: `${BASE_URL}/models/${SPEC.file}`,
        sidecar: SPEC.sidecar ? `${BASE_URL}/models/${SPEC.sidecar}` : null,
        prompts: PROMPTS,
        n: NEW,
        loadOpts: arm === 'base' ? BASE_LOAD_OPTS : CAND_LOAD_OPTS,
        genOpts: arm === 'base' ? BASE_GEN_OPTS : CAND_GEN_OPTS,
      },
    );
    results[arm].push({ round, order, pageErrors, consoleErrors, ...r });
    await ctx.close();
    const line = Object.keys(PROMPTS).map((pk) => {
      const x = r.runs[pk];
      const acc = x.stats && x.stats.passes ? ` acc=${((x.stats.eagleAccepted ?? x.stats.accepted ?? 0) / x.stats.passes).toFixed(2)}` : '';
      return `${pk}:${x.ttft.toFixed(0)}ms/${x.tps.toFixed(1)}t/s${acc}`;
    }).join(' | ');
    console.log(`r${round + 1} ${MODEL_KEY} ${arm.padEnd(4)} load=${r.loadMs.toFixed(0)}ms probe=${r.adapter?.fastLoadProbeMs ?? '-'}ms vcols=${r.verifyCols} | ${line} | err=${r.gpuErrors + pageErrors.length + consoleErrors.length}`);
  }
}

await browser.close();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });

const summary = {};
let allExact = true;
for (const pk of Object.keys(PROMPTS)) {
  const bTtft = med(results.base.map((r) => r.runs[pk].ttft));
  const cTtft = med(results.cand.map((r) => r.runs[pk].ttft));
  const bTps = med(results.base.map((r) => r.runs[pk].tps));
  const cTps = med(results.cand.map((r) => r.runs[pk].tps));
  const baseText = results.base[0].runs[pk].text;
  const candText = results.cand[0].runs[pk].text;
  const baseIds = results.base[0].runs[pk].ids;
  const candIds = results.cand[0].runs[pk].ids;
  const idsExact = JSON.stringify(baseIds) === JSON.stringify(candIds)
    && results.base.every((r) => JSON.stringify(r.runs[pk].ids) === JSON.stringify(baseIds))
    && results.cand.every((r) => JSON.stringify(r.runs[pk].ids) === JSON.stringify(candIds));
  const textExact = idsExact && baseText === candText && results.base.every((r) => r.runs[pk].text === baseText) && results.cand.every((r) => r.runs[pk].text === candText);
  if (!textExact) allExact = false;
  const cStats = results.cand[0].runs[pk].stats;
  summary[pk] = {
    pt: results.base[0].runs[pk].pt,
    nt: results.base[0].runs[pk].nt,
    baseTtftMs: +bTtft.toFixed(2),
    candTtftMs: +cTtft.toFixed(2),
    ttftTimePct: +((cTtft / bTtft - 1) * 100).toFixed(2),
    ttftSpeedPct: +((bTtft / cTtft - 1) * 100).toFixed(2),
    baseTps: +bTps.toFixed(2),
    candTps: +cTps.toFixed(2),
    tpsRatio: +(cTps / bTps).toFixed(3),
    tpsGainPct: +((cTps / bTps - 1) * 100).toFixed(2),
    textExact,
    idsExact,
    candMtpGated: results.cand[0].runs[pk].mtpGated,
    candStats: cStats,
  };
}

const baseLoadMs = +med(results.base.map((r) => r.loadMs)).toFixed(1);
const candLoadMs = +med(results.cand.map((r) => r.loadMs)).toFixed(1);
const loadSpeedup = +(baseLoadMs / candLoadMs).toFixed(2);
const out = {
  script: 'scripts/bench-post050-4b.mjs',
  platform: process.platform,
  modelKey: MODEL_KEY,
  model: SPEC.label,
  modelFile: SPEC.file,
  baseLoadMs,
  candLoadMs,
  loadSpeedup,
  basePkgVersion: BASE_PKG_VERSION,
  basePkgSha256: BASE_PKG_SHA256,
  baseEntrySha256: BASE_ENTRY_SHA256,
  candPkgVersion: CAND_PKG_VERSION,
  candPkgSha256: CAND_PKG_SHA256,
  candEntrySha256: CAND_ENTRY_SHA256,
  schedule: 'alternating-AB-BA',
  rounds: ROUNDS,
  tokens: NEW,
  ctx: CTX,
  baseLoadOpts: BASE_LOAD_OPTS,
  candLoadOpts: CAND_LOAD_OPTS,
  baseGenOpts: BASE_GEN_OPTS,
  candGenOpts: CAND_GEN_OPTS,
  llamaStart,
  llamaEnd: llamaCheck(),
  allExact,
  summary,
  results,
  testedAt: new Date().toISOString(),
};
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));

console.log('\n=== 4B SUMMARY ===');
console.log(`${MODEL_KEY} load ${baseLoadMs.toFixed(1)} -> ${candLoadMs.toFixed(1)} ms (${loadSpeedup.toFixed(2)}x)`);
for (const pk of Object.keys(PROMPTS)) {
  const s = summary[pk];
  console.log(
    `${MODEL_KEY} ${pk.padEnd(9)} | TTFT ${s.baseTtftMs.toFixed(1).padStart(6)} -> ${s.candTtftMs.toFixed(1).padStart(6)} ms (${s.ttftTimePct >= 0 ? '+' : ''}${s.ttftTimePct.toFixed(1)}%) | ` +
    `TPS ${s.baseTps.toFixed(2).padStart(5)} -> ${s.candTps.toFixed(2).padStart(5)} (${s.tpsRatio.toFixed(3)}x / ${s.tpsGainPct >= 0 ? '+' : ''}${s.tpsGainPct.toFixed(1)}%) | ` +
    `exact=${s.textExact} gated=${s.candMtpGated}`
  );
}
console.log(`allExact=${allExact}`);
