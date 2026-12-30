#!/usr/bin/env node
// Balanced 4-round cold loadMs comparison (0.5.0 vs 0.5.1-rc.2 vs 0.5.1-rc.3) in Chrome WebGPU.
// Runs fresh browser pages per load so pipeline compilation & load-time self-test start cold.
// Order alternates ABC, CBA, ABC, CBA across rounds to eliminate thermal or OS cache drift.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const arg = (flag, fallback) => {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};

const V050_ENTRY = path.resolve(arg('--v050', ''));
const RC2_ENTRY = path.resolve(arg('--rc2', ''));
const RC3_ENTRY = path.resolve(arg('--rc3', 'dist/pkg/decoder/index.js'));
const V050_SHA = arg('--v050-sha', '');
const RC2_SHA = arg('--rc2-sha', '');
const RC3_SHA = arg('--rc3-sha', '');
const ROUNDS = Number(arg('--rounds', '4'));
const OUT = path.resolve(arg('--out', 'loadms_receipt.json'));
const MODELS_ARG = arg('--models', '');
const PLAYWRIGHT_PATH = process.env.PLAYWRIGHT_PATH || 'playwright';
const CHROME_PATH = process.env.CHROME_PATH || (process.platform === 'win32'
  ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
  : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');

if (!V050_ENTRY || !RC2_ENTRY || !MODELS_ARG) {
  console.error('Usage: bench-rc3-loadms.mjs --v050 <entry> --rc2 <entry> --rc3 <entry> --models "name=path,..." [--rounds 4] --out <json>');
  process.exit(2);
}

// On macOS, guard against llama-server running in background
if (process.platform === 'darwin') {
  try {
    const pids = execFileSync('pgrep', ['-x', 'llama-server'], { encoding: 'utf8' }).trim();
    if (pids) { console.error(`ERROR: llama-server is running (pids ${pids}); stop it before M1 timing runs.`); process.exit(2); }
  } catch { /* pgrep exits 1 when no process matches */ }
}

const MODELS = MODELS_ARG.split(',').filter(Boolean).map((pair) => {
  const eq = pair.indexOf('=');
  const name = pair.slice(0, eq).trim();
  const filePath = path.resolve(pair.slice(eq + 1).trim());
  if (!fs.existsSync(filePath)) throw new Error(`Missing model file for ${name}: ${filePath}`);
  return { name, filePath, bytes: fs.statSync(filePath).size };
});

const sha256File = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) >> 1] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

// Bundle each engine entry into a standalone browser ESM file using esbuild
const esbuild = await import('esbuild');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-loadms-'));
const engines = [
  { id: 'v050', label: '0.5.0', entry: V050_ENTRY, tarballSha256: V050_SHA || null, entrySha256: sha256File(V050_ENTRY) },
  { id: 'rc2', label: '0.5.1-rc.2', entry: RC2_ENTRY, tarballSha256: RC2_SHA || null, entrySha256: sha256File(RC2_ENTRY) },
  { id: 'rc3', label: '0.5.1-rc.3', entry: RC3_ENTRY, tarballSha256: RC3_SHA || null, entrySha256: sha256File(RC3_ENTRY) },
];

for (const e of engines) {
  const outJs = path.join(tmp, `${e.id}.mjs`);
  await esbuild.build({
    entryPoints: [e.entry],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    outfile: outJs,
    logLevel: 'silent',
  });
  e.bundlePath = outJs;
}

const modelMap = new Map(MODELS.map((m) => [m.name, m]));
const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (url.pathname === '/favicon.ico') {
    res.writeHead(204);
    res.end();
    return;
  }
  if (url.pathname === '/test.html') {
    res.writeHead(200, { 'content-type': 'text/html' });
    res.end('<!doctype html><meta charset="utf-8"><title>loadMs</title>');
    return;
  }
  const eng = engines.find((e) => url.pathname === `/${e.id}.mjs`);
  if (eng) {
    res.writeHead(200, { 'content-type': 'application/javascript' });
    fs.createReadStream(eng.bundlePath).pipe(res);
    return;
  }
  if (url.pathname.startsWith('/model/')) {
    const name = decodeURIComponent(url.pathname.slice('/model/'.length));
    const m = modelMap.get(name);
    if (!m) { res.writeHead(404); res.end('not found'); return; }
    const total = m.bytes;
    const range = req.headers.range;
    if (range) {
      const mt = /bytes=(\d+)-(\d*)/.exec(range);
      const start = Number(mt[1]);
      const end = mt[2] ? Math.min(Number(mt[2]), total - 1) : total - 1;
      res.writeHead(206, {
        'content-type': 'application/octet-stream',
        'content-length': end - start + 1,
        'content-range': `bytes ${start}-${end}/${total}`,
        'accept-ranges': 'bytes',
      });
      fs.createReadStream(m.filePath, { start, end }).pipe(res);
    } else {
      res.writeHead(200, { 'content-type': 'application/octet-stream', 'content-length': total, 'accept-ranges': 'bytes' });
      fs.createReadStream(m.filePath).pipe(res);
    }
    return;
  }
  res.writeHead(404); res.end('not found');
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const baseUrl = `http://127.0.0.1:${port}`;

const pw = await import(PLAYWRIGHT_PATH === 'playwright' ? 'playwright' : pathToFileURL(PLAYWRIGHT_PATH).href);
const chromium = pw.chromium || pw.default?.chromium;
const launchArgs = [
  '--enable-unsafe-webgpu',
  '--disable-gpu-sandbox',
  '--ignore-gpu-blocklist',
  '--no-first-run',
  '--no-default-browser-check',
  ...(process.platform === 'win32' ? ['--use-angle=d3d11'] : []),
];
const browser = await chromium.launch({
  executablePath: CHROME_PATH,
  headless: process.platform !== 'win32',
  args: launchArgs,
});

const consoleErrors = [];
const pageErrors = [];
let adapterMeta = null;

async function measureOne(engId, modelName) {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  page.on('console', (msg) => { if (msg.type() === 'error') consoleErrors.push(`${engId}:${modelName}:${msg.text()}`); });
  page.on('pageerror', (err) => { pageErrors.push(`${engId}:${modelName}:${err.message}`); });
  await page.goto(`${baseUrl}/test.html`);
  const res = await page.evaluate(async ({ engUrl, modelUrl }) => {
    const mod = await import(engUrl);
    const t0 = performance.now();
    const eng = await mod.Qwen3Engine.loadGguf(modelUrl, { maxContext: 512 });
    const wallLoadMs = performance.now() - t0;
    const info = { ...eng.adapterInfo };
    const loadMs = eng.loadMs;
    const gpuErrors = [...(eng.errors || [])];
    eng.dispose();
    return {
      loadMs: +loadMs.toFixed(2),
      wallLoadMs: +wallLoadMs.toFixed(2),
      fastLoadProbeMs: info.fastLoadProbeMs !== undefined ? Number(info.fastLoadProbeMs) : null,
      fastQ4: info.fastQ4 ?? null,
      fastK: info.fastK ?? null,
      fastBlk: info.fastBlk ?? null,
      tier: info.tier ?? null,
      adapter: { vendor: info.vendor ?? '', architecture: info.architecture ?? '', device: info.device ?? '', description: info.description ?? '' },
      gpuErrors,
    };
  }, { engUrl: `${baseUrl}/${engId}.mjs`, modelUrl: `${baseUrl}/model/${encodeURIComponent(modelName)}` });
  await ctx.close();
  if (!adapterMeta) adapterMeta = res.adapter;
  return res;
}

const results = [];
try {
  // Warm OS page cache once on each model file so disk I/O is uniform across rounds,
  // while every browser load still uses a fresh context/page for cold WebGPU pipelines & self-test.
  for (const m of MODELS) {
    console.log(`\n=== ${m.name} (${(m.bytes / 1e6).toFixed(1)} MB) ===`);
    const rounds = [];
    for (let r = 0; r < ROUNDS; r++) {
      const order = r % 2 === 0 ? ['v050', 'rc2', 'rc3'] : ['rc3', 'rc2', 'v050'];
      const row = { round: r + 1, order: order.join(',') };
      for (const id of order) {
        const out = await measureOne(id, m.name);
        row[id] = out;
        console.log(`  r${r + 1} ${id.padEnd(4)} loadMs=${out.loadMs.toFixed(1).padStart(7)} ms  probeMs=${out.fastLoadProbeMs !== null ? out.fastLoadProbeMs.toFixed(1).padStart(6) : '   n/a'}  fastQ4=${out.fastQ4 ?? '-'} fastK=${out.fastK ?? '-'} fastBlk=${out.fastBlk ?? '-'} errs=${out.gpuErrors.length}`);
      }
      rounds.push(row);
    }
    const med050 = median(rounds.map((r) => r.v050.loadMs));
    const medRc2 = median(rounds.map((r) => r.rc2.loadMs));
    const medRc3 = median(rounds.map((r) => r.rc3.loadMs));
    const medProbe = median(rounds.map((r) => r.rc3.fastLoadProbeMs ?? 0));
    const summary = {
      model: m.name,
      bytes: m.bytes,
      v050LoadMs: +med050.toFixed(1),
      rc2LoadMs: +medRc2.toFixed(1),
      rc3LoadMs: +medRc3.toFixed(1),
      rc2DeltaMs: +(medRc2 - med050).toFixed(1),
      rc3DeltaMs: +(medRc3 - med050).toFixed(1),
      rc3SavedVsRc2Ms: +(medRc2 - medRc3).toFixed(1),
      rc3ProbeMs: +medProbe.toFixed(1),
      rc3Status: {
        fastQ4: rounds[0].rc3.fastQ4,
        fastK: rounds[0].rc3.fastK,
        fastBlk: rounds[0].rc3.fastBlk,
        tier: rounds[0].rc3.tier,
      },
      rounds,
    };
    console.log(`  MEDIAN: 0.5.0=${summary.v050LoadMs} ms | rc.2=${summary.rc2LoadMs} ms (${summary.rc2DeltaMs >= 0 ? '+' : ''}${summary.rc2DeltaMs} ms) | rc.3=${summary.rc3LoadMs} ms (${summary.rc3DeltaMs >= 0 ? '+' : ''}${summary.rc3DeltaMs} ms, probe=${summary.rc3ProbeMs} ms)`);
    results.push(summary);
  }

  const receipt = {
    schema: 'youxai-loadms-v1',
    createdAt: new Date().toISOString(),
    platform: process.platform,
    arch: process.arch,
    rounds: ROUNDS,
    adapter: adapterMeta,
    engines: engines.map(({ id, label, tarballSha256, entrySha256 }) => ({ id, label, tarballSha256, entrySha256 })),
    consoleErrors,
    pageErrors,
    models: results,
  };
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');
  console.log(`\nSaved receipt: ${path.basename(OUT)} (consoleErrors=${consoleErrors.length}, pageErrors=${pageErrors.length})`);
  if (consoleErrors.length || pageErrors.length) process.exit(1);
} finally {
  await browser.close();
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
}
