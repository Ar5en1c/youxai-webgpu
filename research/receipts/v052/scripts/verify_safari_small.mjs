import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execFileSync, execSync, spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const REPO = process.cwd();
const { build } = await import(pathToFileURL(path.join(REPO, 'node_modules/esbuild/lib/main.js')).href);

const MODELS_DIR = '<local-path>/models';
const PROMPTS = JSON.parse(fs.readFileSync('<local-path>/prompts.json', 'utf8')).prompts;
const REF_AB = JSON.parse(fs.readFileSync('<local-path>/loadfast_m1_small_16pairs_ab.json', 'utf8'));
const OUT = '<local-path>/loadfast_m1_safari_small.json';

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running');
}

const MODELS = [
  { key: 'smollm2-360m', file: 'SmolLM2-360M-Instruct-Q4_0.gguf' },
  { key: 'qwen3-0.6b', file: 'Qwen3-0.6B-Q4_0.gguf' },
  { key: 'qwen3.5-0.8b', file: 'Qwen3.5-0.8B-Q4_0.gguf' },
  { key: 'llama-3.2-1b', file: 'Llama-3.2-1B-Instruct-Q4_0.gguf' },
];

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'safari-small-'));
const entry = path.join(tmp, 'entry.mjs');
fs.writeFileSync(entry, `
import * as dec from ${JSON.stringify(path.join(REPO, 'dist/pkg/decoder/index.js'))};
const MODELS = ${JSON.stringify(MODELS)};
const PROMPTS = ${JSON.stringify(PROMPTS)};
const log = (s) => { const el = document.getElementById('s'); if (el) el.textContent += s + '\\n'; };

async function run() {
  const out = { ua: navigator.userAgent, models: {} };
  try {
    for (const m of MODELS) {
      log('Loading ' + m.key + '...');
      const t0 = performance.now();
      const eng = await dec.loadGguf('/models/' + m.file, { maxContext: 2048 });
      const loadMs = performance.now() - t0;
      const runs = {};
      for (const pk of ['short', 'long']) {
        eng.reset();
        const ids = eng.tok.encodeRawPrompt(PROMPTS[pk]);
        const s0 = performance.now();
        let a = 0, b = 0;
        const toks = [];
        for await (const ch of eng.generateIds(ids, { maxNewTokens: 128 })) {
          b = performance.now();
          if (!a) a = b;
          toks.push(ch.token);
        }
        runs[pk] = {
          pt: ids.length,
          nt: toks.length,
          ttft: +(a - s0).toFixed(1),
          tps: +(toks.length > 1 ? (toks.length - 1) * 1000 / (b - a) : 0).toFixed(1),
          ids: toks,
          text: eng.tok.decode(toks),
        };
        log('  ' + m.key + ' ' + pk + ': ' + runs[pk].ttft + 'ms ' + runs[pk].tps + ' tok/s');
      }
      const errs = eng.deviceErrors();
      out.models[m.key] = {
        loadMs: +loadMs.toFixed(1),
        tier: eng.adapterInfo?.tier ?? null,
        adapter: eng.adapterInfo ?? null,
        gpuErrors: errs.errors.length,
        lost: errs.lostReason || null,
        runs,
      };
      eng.dispose();
    }
    await fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ok: true, out }) });
  } catch (e) {
    log('ERROR: ' + String(e?.stack || e));
    await fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ok: false, error: String(e?.stack || e), out }) });
  }
}
run();
`);
await build({ entryPoints: [entry], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'bundle.mjs'), logLevel: 'error' });

let resolver = null;
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/report' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"ok":true}');
      if (resolver) { const fn = resolver; resolver = null; fn(JSON.parse(body)); }
    });
    return;
  }
  if (u === '/bundle.mjs') {
    res.writeHead(200, { 'Content-Type': 'application/javascript' });
    return fs.createReadStream(path.join(tmp, 'bundle.mjs')).pipe(res);
  }
  const mm = /^\/models\/([\w.-]+)$/.exec(u);
  if (mm) {
    const f = path.join(MODELS_DIR, mm[1]);
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    const size = fs.statSync(f).size;
    const h = { 'Content-Type': 'application/octet-stream', 'Accept-Ranges': 'bytes' };
    const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
    if (!g) { res.writeHead(200, { ...h, 'Content-Length': size }); return fs.createReadStream(f).pipe(res); }
    const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
    return fs.createReadStream(f, { start: a, end: b }).pipe(res);
  }
  res.writeHead(200, { 'Content-Type': 'text/html' });
  res.end('<!doctype html><body><pre id="s">running...</pre><script type="module" src="/bundle.mjs"></script></body>');
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

let msg;
try {
  const p = new Promise((resolve, reject) => {
    const timer = setTimeout(() => { resolver = null; reject(new Error('Safari timed out after 300s')); }, 300000);
    resolver = (data) => { clearTimeout(timer); resolve(data); };
  });
  spawn('open', ['-a', 'Safari', `${BASE_URL}/?autorun=1`], { stdio: 'ignore' });
  msg = await p;
  try { execFileSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL starts with "${BASE_URL}")`], { stdio: 'ignore' }); } catch {}
} finally {
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
}

if (!msg.ok) {
  console.error('Safari failed:', msg.error);
  process.exit(1);
}

const parity = {};
let allExact = true;
for (const m of MODELS) {
  const sr = msg.out.models[m.key];
  parity[m.key] = { loadMs: sr.loadMs, tier: sr.tier, gpuErrors: sr.gpuErrors, prompts: {} };
  for (const pk of ['short', 'long']) {
    const refRun = REF_AB.results[m.key].base[0].runs[pk][0];
    const safRun = sr.runs[pk];
    const idsExact = JSON.stringify(safRun.ids) === JSON.stringify(refRun.ids);
    const textExact = safRun.text === refRun.text;
    let firstDiff = -1;
    for (let i = 0; i < Math.min(safRun.ids.length, refRun.ids.length); i++) {
      if (safRun.ids[i] !== refRun.ids[i]) { firstDiff = i; break; }
    }
    if (!idsExact || !textExact) allExact = false;
    parity[m.key].prompts[pk] = {
      ttft: safRun.ttft,
      tps: safRun.tps,
      idsExact,
      textExact,
      firstDiff,
      nt: safRun.nt,
    };
    console.log(`Safari ${m.key.padEnd(13)} ${pk.padEnd(5)} | load=${sr.loadMs}ms tier=${sr.tier} | ttft=${safRun.ttft}ms tps=${safRun.tps} | exact=${idsExact && textExact} (firstDiff=${firstDiff}) err=${sr.gpuErrors}`);
  }
}

const receipt = {
  browser: 'Safari (macOS M1)',
  ua: msg.out.ua,
  commit: execSync('git rev-parse --short HEAD', { encoding: 'utf8' }).trim(),
  allExact,
  parity,
  models: msg.out.models,
  testedAt: new Date().toISOString(),
};
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2));
console.log(`Safari allExact=${allExact} -> ${OUT}`);
