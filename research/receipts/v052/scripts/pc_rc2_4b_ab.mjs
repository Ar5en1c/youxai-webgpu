// Paired alternating A/B on RTX 5070 for 4B models (Ternary-Bonsai-2-4B-Q2_0 or Qwen3.5-4B-Q4_K_M, plain or MTP).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const flag = (k) => process.argv.includes('--' + k);
const RACE_DIR = path.resolve(arg('race-dir', '.'));
const MODELS_BIG = path.resolve(arg('models-big', path.join(RACE_DIR, 'models_big')));
const MODEL_FILE = arg('model', 'Ternary-Bonsai-2-4B-Q2_0.gguf');
const SIDECAR_FILE = arg('sidecar', '');
const BASE_ENTRY = path.resolve(arg('base', 'v051_pkg/package/dist/pkg/decoder/index.js'));
const CAND_ENTRY = path.resolve(arg('cand', 'rc2_pkg/package/dist/pkg/decoder/index.js'));
const BASE_VER = arg('base-ver', '0.5.1');
const BASE_SHA = arg('base-sha', 'ba6ece13c6279e1b4fef5258f87c9954c7bf3de3d9c0fbed6553e2dcc496061b');
const CAND_VER = arg('cand-ver', '0.5.2-rc.2');
const CAND_SHA = arg('cand-sha', '5f3ca20eb28bea4aa5c8b6237393b08b5c4e5bad6fba9ba5ec5a09d79c50c488');
const OUT = path.resolve(arg('out', 'rtx5070_4b_ab.json'));
const ROUNDS = +arg('rounds', 4);
const TOKENS = +arg('tokens', 128);
const MTP = flag('mtp');
const BASE_LOAD_OPTS = JSON.parse(arg('base-load', '{}'));
const CAND_LOAD_OPTS = JSON.parse(arg('cand-load', '{}'));
const CHROME = arg('chrome', 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe');

const sha = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const BASE_ENTRY_SHA = sha(BASE_ENTRY);
const CAND_ENTRY_SHA = sha(CAND_ENTRY);

const { build } = await import(pathToFileURL(path.join(RACE_DIR, 'node_modules/esbuild/lib/main.js')).href);
const pwMod = fs.existsSync(path.join(RACE_DIR, 'node_modules/playwright-core/index.mjs'))
  ? path.join(RACE_DIR, 'node_modules/playwright-core/index.mjs')
  : path.join(RACE_DIR, 'node_modules/playwright-core/index.js');
const { chromium } = await import(pathToFileURL(pwMod).href);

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

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rtx-rc2-4b-'));
async function makeBundle(name, entryPath) {
  const f = path.join(tmp, `${name}.entry.mjs`);
  fs.writeFileSync(f, `
import * as dec from ${JSON.stringify(entryPath)};
window.go = async ({ model, sidecar, prompts, tokens, loadOpts, mtp }) => {
  const opts = { maxContext: 2048, ...loadOpts };
  if (mtp && sidecar) opts.ggufMtpSource = sidecar;
  const t0 = performance.now();
  const eng = await dec.loadGguf(model, opts);
  const loadMs = performance.now() - t0;
  const genOpts = mtp ? { drafter: 'mtp' } : {};
  const run = async (text, n) => {
    eng.reset();
    const ids = eng.tok.encodeRawPrompt(text);
    const s0 = performance.now();
    let a = 0, b = 0;
    const out = [];
    for await (const ch of eng.generateIds(ids, { maxNewTokens: n, ...genOpts })) {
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
    runs[k] = await run(p, tokens);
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
  const f = (m = /^\/b\/([\w.]+)$/.exec(u)) ? path.join(tmp, m[1]) : (m = /^\/models\/([\w.-]+)$/.exec(u)) ? path.join(MODELS_BIG, m[1]) : null;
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

const results = { base: [], cand: [] };
let pageErrors = 0;
let consoleErrors = 0;
for (let r = 0; r < ROUNDS; r++) {
  const order = r % 2 === 0 ? ['base', 'cand'] : ['cand', 'base'];
  for (const arm of order) {
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    page.on('pageerror', () => pageErrors++);
    page.on('console', (msg) => { if (msg.type() === 'error') consoleErrors++; });
    await page.goto(`${BASE}/page/${arm}`);
    await page.waitForFunction(() => window.__ready === true);
    const res = await page.evaluate((a) => window.go(a), {
      model: `${BASE}/models/${MODEL_FILE}`,
      sidecar: SIDECAR_FILE ? `${BASE}/models/${SIDECAR_FILE}` : '',
      prompts: PROMPTS,
      tokens: TOKENS,
      loadOpts: arm === 'base' ? BASE_LOAD_OPTS : CAND_LOAD_OPTS,
      mtp: MTP,
    });
    results[arm].push({ round: r + 1, ...res });
    await ctx.close();
    console.log(`r${r + 1} ${arm.padEnd(4)} load=${res.loadMs}ms | ` + Object.entries(res.runs).map(([k, v]) => `${k}:${v.tps}t/s`).join(' | ') + ` | err=${res.gpuErrors}`);
  }
}

await browser.close();
server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });

const med = (a) => { const s = [...a].sort((x, y) => x - y), k = s.length >> 1; return s.length ? +(s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2).toFixed(2) : null; };
const summary = {};
let allExact = true;
for (const pk of Object.keys(PROMPTS)) {
  const bt = med(results.base.map((x) => x.runs[pk].tps));
  const ct = med(results.cand.map((x) => x.runs[pk].tps));
  const btt = med(results.base.map((x) => x.runs[pk].ttft));
  const ctt = med(results.cand.map((x) => x.runs[pk].ttft));
  const refIds = JSON.stringify(results.base[0].runs[pk].ids);
  const refText = results.base[0].runs[pk].text;
  const exact = results.base.every((x) => JSON.stringify(x.runs[pk].ids) === refIds && x.runs[pk].text === refText)
    && results.cand.every((x) => JSON.stringify(x.runs[pk].ids) === refIds && x.runs[pk].text === refText);
  if (!exact) allExact = false;
  summary[pk] = { baseTps: bt, candTps: ct, tpsGainPct: +((ct / bt - 1) * 100).toFixed(2), baseTtft: btt, candTtft: ctt, exact };
  console.log(`SUMMARY ${pk.padEnd(9)} | TPS ${bt} -> ${ct} (${summary[pk].tpsGainPct >= 0 ? '+' : ''}${summary[pk].tpsGainPct}%) | TTFT ${btt} -> ${ctt} ms | exact=${exact}`);
}
const bLoad = med(results.base.map((x) => x.loadMs));
const cLoad = med(results.cand.map((x) => x.loadMs));
console.log(`LOAD ${bLoad} -> ${cLoad} ms (${(bLoad / cLoad).toFixed(2)}x) | allExact=${allExact} | pageErr=${pageErrors} consoleErr=${consoleErrors}`);
fs.writeFileSync(OUT, JSON.stringify({
  script: 'pc_rc2_4b_ab.mjs',
  model: MODEL_FILE,
  sidecar: SIDECAR_FILE || null,
  mtp: MTP,
  basePkgVersion: BASE_VER,
  basePkgSha256: BASE_SHA,
  baseEntrySha256: BASE_ENTRY_SHA,
  candPkgVersion: CAND_VER,
  candPkgSha256: CAND_SHA,
  candEntrySha256: CAND_ENTRY_SHA,
  schedule: 'alternating-AB-BA',
  rounds: ROUNDS,
  tokens: TOKENS,
  baseLoadMs: bLoad,
  candLoadMs: cLoad,
  allExact,
  pageErrors,
  consoleErrors,
  summary,
  results,
  testedAt: new Date().toISOString(),
}, null, 2));
process.exit(0);
