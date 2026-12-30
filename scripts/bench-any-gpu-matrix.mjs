// SPDX-License-Identifier: Apache-2.0
// Coverage matrix runner for youxai-webgpu across browsers, stripped WebGPU features/limits, and software adapters.
// Runs SmolLM2-360M Q4_K_M, Qwen3-0.6B Q4_K_M, Qwen3.5-0.8B Q4_K_M (GGUF), plus fit-0.8b (g32 + scoreHead).
// Usage:
//   node scripts/bench-any-gpu-matrix.mjs [--rows=chrome-default,...] [--models=smollm2,qwen3,qwen35,fit08b] [--out=path.json] [--refs=path.json]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execFileSync, spawn } from 'node:child_process';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';

const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium, firefox, webkit } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MODEL_DIR = process.env.MODEL_DIR ?? '/tmp/youxai-anygpu-models';
const FIT_DIR = process.env.FIT_DIR ?? '';
const FIT_HEAD = process.env.FIT_HEAD ?? '';
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const EDGE = process.env.EDGE_PATH ?? '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge';

const argv = Object.fromEntries(process.argv.slice(2).map((a) => {
  const m = /^--([^=]+)=(.*)$/.exec(a);
  return m ? [m[1], m[2]] : [a.replace(/^--/, ''), 'true'];
}));

const OUT = argv.out ?? path.join(REPO, 'research/receipts/any_gpu_coverage_before.json');
const REFS_PATH = argv.refs ?? path.join(MODEL_DIR, 'llama_refs_5p.json');
const NEW_TOKENS = Number(argv.tokens ?? 32);
const SWIFTSHADER_TOKENS = Number(argv.swiftTokens ?? 6);

export const PROMPTS = [
  'The capital of France is',
  'def fibonacci(n):',
  'Once upon a time, in a small village by the sea,',
  'Explain what a hash table is in one sentence:',
  '2 + 2 = 4, 3 + 3 = 6, 4 + 4 =',
];

const FIT_PROMPTS = [
  'Candidate: 6 years Python, PyTorch, CUDA kernels, distributed training. Job: Senior ML Systems Engineer (PyTorch, CUDA, C++).',
  'Candidate: 5 years React, TypeScript, Chrome extensions, WebGPU. Job: Staff Frontend Engineer (TypeScript, React, browser performance).',
  'Candidate: 2 years retail store manager, inventory scheduling. Job: Principal Distributed Database Kernel Engineer (Rust, Raft, Linux IO).',
  'Candidate: 8 years Go, Kubernetes, Terraform, AWS multi-region SRE. Job: Staff Site Reliability Engineer (Kubernetes, Go, AWS).',
  'Candidate: 4 years SQL, dbt, Airflow, Snowflake analytics. Job: Senior Analytics Engineer (SQL, dbt, Snowflake, Python).',
];

const MODELS = {
  smollm2: { kind: 'gguf', name: 'SmolLM2-360M Q4_K_M', file: path.join(MODEL_DIR, 'SmolLM2-360M-Instruct-Q4_K_M.gguf') },
  qwen3: { kind: 'gguf', name: 'Qwen3-0.6B Q4_K_M', file: path.join(MODEL_DIR, 'Qwen3-0.6B-Q4_K_M.gguf') },
  qwen35: { kind: 'gguf', name: 'Qwen3.5-0.8B Q4_K_M', file: path.join(MODEL_DIR, 'Qwen3.5-0.8B-Q4_K_M.gguf') },
  fit08b: { kind: 'g32', name: 'fit-0.8b (Qwen3.5-0.8B g32)', dir: FIT_DIR, head: FIT_HEAD },
};

const ALL_ROWS = [
  { id: 'chrome-default', label: 'Chrome 159 (default)', engine: 'chrome', patch: null },
  { id: 'edge-default', label: 'Edge 159 (default)', engine: 'edge', patch: null },
  { id: 'firefox-default', label: 'Firefox 148 (Playwright)', engine: 'firefox', patch: null },
  { id: 'firefox-native', label: 'Firefox 162 (macOS native)', engine: 'firefox-native', patch: null },
  { id: 'webkit-default', label: 'WebKit 26.4 (Playwright)', engine: 'webkit', patch: null },
  { id: 'safari-native', label: 'Safari 27 (macOS native)', engine: 'safari', patch: null },
  { id: 'chrome-no-subgroups', label: 'Chrome (no subgroups)', engine: 'chrome', patch: { hideFeatures: ['subgroups'] } },
  { id: 'chrome-no-f16', label: 'Chrome (no shader-f16)', engine: 'chrome', patch: { hideFeatures: ['shader-f16'] } },
  { id: 'chrome-sg-intel-8-32', label: 'Chrome (sg 8..32 Intel spoof)', engine: 'chrome', patch: { spoofInfo: { vendor: 'intel', subgroupMinSize: 8, subgroupMaxSize: 32 } } },
  { id: 'chrome-sg-amd-32-64', label: 'Chrome (sg 32..64 AMD spoof)', engine: 'chrome', patch: { spoofInfo: { vendor: 'amd', subgroupMinSize: 32, subgroupMaxSize: 64 } } },
  { id: 'chrome-sg-amd-64-64', label: 'Chrome (sg 64..64 AMD spoof)', engine: 'chrome', patch: { spoofInfo: { vendor: 'amd', subgroupMinSize: 64, subgroupMaxSize: 64 } } },
  { id: 'chrome-floor-limits', label: 'Chrome (WebGPU 1.0 spec defaults)', engine: 'chrome', patch: { capLimits: { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456, maxStorageBuffersPerShaderStage: 8, maxComputeWorkgroupStorageSize: 16384, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 } } },
  { id: 'chrome-small-wg-f32', label: 'Chrome (floor limits + no f16 + no sg)', engine: 'chrome', patch: { hideFeatures: ['shader-f16', 'subgroups'], capLimits: { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456, maxStorageBuffersPerShaderStage: 8, maxComputeWorkgroupStorageSize: 16384, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 } } },
  { id: 'chrome-swiftshader', label: 'Chrome SwiftShader (CPU fallback)', engine: 'swiftshader', patch: { forceFallback: true }, slow: true },
];

const wantModels = argv.models ? argv.models.split(',') : Object.keys(MODELS);
const wantRows = argv.rows ? ALL_ROWS.filter((r) => argv.rows.split(',').includes(r.id)) : ALL_ROWS;

function buildLlamaRefs() {
  if (fs.existsSync(REFS_PATH) && argv.regenRefs !== 'true') {
    return JSON.parse(fs.readFileSync(REFS_PATH, 'utf8'));
  }
  const refs = {};
  for (const key of ['smollm2', 'qwen3', 'qwen35']) {
    if (!wantModels.includes(key)) continue;
    const m = MODELS[key];
    if (!fs.existsSync(m.file)) continue;
    refs[key] = [];
    for (const p of PROMPTS) {
      const out = execFileSync('llama-completion', [
        '-m', m.file,
        '-p', p,
        '-n', String(NEW_TOKENS),
        '--temp', '0',
        '--top-k', '1',
        '--no-display-prompt',
        '--no-conversation',
        '-ngl', '99',
        '--simple-io',
      ], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
      refs[key].push(out.replace(/\n$/, ''));
    }
    console.log(`[refs] generated 5 llama-completion refs for ${key}`);
  }
  fs.writeFileSync(REFS_PATH, JSON.stringify(refs, null, 2));
  return refs;
}

function serveFile(req, res, filePath, ct) {
  if (!fs.existsSync(filePath)) { res.writeHead(404); res.end('Not found'); return; }
  const st = fs.statSync(filePath);
  const h = {
    'Content-Type': ct,
    'Accept-Ranges': 'bytes',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Headers': 'Range',
    'Access-Control-Expose-Headers': 'Content-Range',
  };
  const range = req.headers.range;
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    const s = Number(m[1]), e = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    if (s >= st.size) { res.writeHead(416, h); res.end(); return; }
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 });
    fs.createReadStream(filePath, { start: s, end: e }).pipe(res);
  } else {
    res.writeHead(200, { ...h, 'Content-Length': st.size });
    fs.createReadStream(filePath).pipe(res);
  }
}

function makeAdapterPatchScript(patch) {
  if (!patch) return '';
  return `(() => {
    const cfg = ${JSON.stringify(patch)};
    if (!navigator.gpu) return;
    const origReq = navigator.gpu.requestAdapter.bind(navigator.gpu);
    navigator.gpu.requestAdapter = async function (opts) {
      const nextOpts = cfg.forceFallback ? { ...(opts || {}), forceFallbackAdapter: true } : opts;
      const real = await origReq(nextOpts);
      if (!real) return null;
      const hidden = new Set(cfg.hideFeatures || []);
      const featArr = [...real.features].filter((f) => !hidden.has(f));
      const fakeFeatures = new Set(featArr);
      const fakeLimits = {};
      for (const k in real.limits) {
        const v = real.limits[k];
        if (typeof v === 'number') {
          fakeLimits[k] = cfg.capLimits && cfg.capLimits[k] !== undefined ? Math.min(v, cfg.capLimits[k]) : v;
        }
      }
      const realInfo = real.info || {};
      const fakeInfo = {
        vendor: cfg.spoofInfo?.vendor ?? realInfo.vendor ?? '',
        architecture: cfg.spoofInfo?.architecture ?? realInfo.architecture ?? '',
        device: cfg.spoofInfo?.device ?? realInfo.device ?? '',
        description: cfg.spoofInfo?.description ?? realInfo.description ?? '',
        subgroupMinSize: cfg.spoofInfo?.subgroupMinSize !== undefined ? cfg.spoofInfo.subgroupMinSize : realInfo.subgroupMinSize,
        subgroupMaxSize: cfg.spoofInfo?.subgroupMaxSize !== undefined ? cfg.spoofInfo.subgroupMaxSize : realInfo.subgroupMaxSize,
      };
      return new Proxy(real, {
        get(target, prop) {
          if (prop === 'features') return fakeFeatures;
          if (prop === 'limits') return fakeLimits;
          if (prop === 'info') return fakeInfo;
          if (prop === 'requestDevice') {
            return function (desc = {}) {
              const reqFeats = (desc.requiredFeatures || []).filter((f) => !hidden.has(f));
              let reqLimits = desc.requiredLimits ? { ...desc.requiredLimits } : undefined;
              if (cfg.capLimits) {
                if (reqLimits) {
                  for (const [k, cap] of Object.entries(cfg.capLimits)) {
                    if (reqLimits[k] !== undefined) reqLimits[k] = Math.min(reqLimits[k], cap);
                  }
                }
                // If floor limits are being enforced, omit requiredLimits when all caps match WebGPU 1.0 defaults so the browser device enforces true floor limits.
                const isFloor = cfg.capLimits.maxStorageBufferBindingSize === 134217728 && cfg.capLimits.maxBufferSize === 268435456 && cfg.capLimits.maxComputeWorkgroupStorageSize === 16384;
                if (isFloor) reqLimits = undefined;
              }
              const nextDesc = { ...desc, requiredFeatures: reqFeats };
              if (reqLimits) nextDesc.requiredLimits = reqLimits;
              else delete nextDesc.requiredLimits;
              return target.requestDevice(nextDesc);
            };
          }
          const val = Reflect.get(target, prop, target);
          return typeof val === 'function' ? val.bind(target) : val;
        },
      });
    };
  })();`;
}

// Browser-side benchmark runner shared by Playwright pages and Safari native runner
const RUNNER_FN_SRC = `
async function runMatrixInPage({ baseUrl, modelKeys, prompts, fitPrompts, newTokens, slow }) {
  const dec = window.__dec;
  const out = { userAgent: navigator.userAgent, webgpu: !!navigator.gpu, adapter: null, selfTest: null, models: {} };
  if (!navigator.gpu) { out.error = 'navigator.gpu is undefined'; return out; }
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch (e) { out.error = 'requestAdapter failed: ' + String(e); return out; }
  if (!adapter) { out.error = 'requestAdapter returned null'; return out; }
  const info = adapter.info || {};
  out.adapter = {
    vendor: info.vendor || '',
    architecture: info.architecture || '',
    device: info.device || '',
    description: info.description || '',
    subgroupMinSize: info.subgroupMinSize ?? null,
    subgroupMaxSize: info.subgroupMaxSize ?? null,
    features: [...adapter.features].sort(),
    limits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
    },
  };

  // Determine natural tier via openDevice (zero overrides) and run GGML kernel self-test on that natural tier
  try {
    const dv = await dec.Qwen3Engine.openDevice({});
    const xf16 = dv.hasF16;
    const reduce = dv.reduce;
    const naturalTier = !xf16 ? 'portable-wg-f32' : reduce === 'subgroup' ? 'fast-sg32-f16' : 'portable-wg-f16';
    const valErrors = [];
    dv.device.addEventListener('uncapturederror', (e) => valErrors.push(String(e.error?.message ?? e)));
    dv.device.pushErrorScope('validation');
    const st0 = performance.now();
    // On slow software adapters run the core types used by our 3 models to keep runtime reasonable
    const stTypes = slow ? [2, 6, 8, 12, 13, 14, 0, 1] : undefined;
    const stMixed = slow ? [[12, 14], [6, 8]] : undefined;
    const rows = await dec.verifyGgmlKernels(dv.device, { xf16, reduce, types: stTypes, mixed: stMixed });
    const scope = await dv.device.popErrorScope();
    const stMs = performance.now() - st0;
    dv.device.destroy();
    const failed = rows.filter((r) => !r.ok);
    out.selfTest = {
      naturalTier,
      reduce,
      reduceWhy: dv.reduceWhy,
      precisionWhy: dv.precisionWhy,
      total: rows.length,
      passed: rows.length - failed.length,
      ok: failed.length === 0 && valErrors.length === 0 && !scope,
      ms: Number(stMs.toFixed(1)),
      valErrors,
      scope: scope ? scope.message : null,
      failures: failed.slice(0, 10),
    };
  } catch (e) {
    out.selfTest = { ok: false, error: String(e && e.message ? e.message : e) };
  }

  for (const key of modelKeys) {
    const res = { key, loadOk: false, loadMs: 0, tier: null, runs: [], error: null, dawnErrors: [], lostReason: null };
    try {
      if (key === 'fit08b') {
        const headJson = await fetch(baseUrl + '/fit-head.json').then((r) => r.json());
        const head = dec.parseScoreHead(headJson);
        const t0 = performance.now();
        const eng = await dec.Qwen3Engine.load(baseUrl + '/fit08b', { maxContext: 1024 });
        res.loadMs = Number((performance.now() - t0).toFixed(1));
        res.loadOk = true;
        res.tier = eng.adapterInfo.tier;
        res.adapterInfo = { ...eng.adapterInfo };

        // Cold first call (includes shader compile time)
        eng.reset();
        const c0 = performance.now();
        const wIds = eng.tok.encodeChat([{ role: 'user', content: fitPrompts[0] }]);
        await eng.scoreHead(wIds, head);
        res.firstCompileMs = Number((performance.now() - c0).toFixed(1));

        const scores = [];
        for (let i = 0; i < fitPrompts.length; i++) {
          eng.reset();
          const ids = eng.tok.encodeChat([{ role: 'user', content: fitPrompts[i] }]);
          const s0 = performance.now();
          const sc = await eng.scoreHead(ids, head);
          scores.push({ i, ms: Number((performance.now() - s0).toFixed(2)), scores: sc });
        }
        res.scoreRuns = scores;

        const dTok = slow ? Math.min(newTokens, 4) : Math.min(newTokens, 16);
        for (let i = 0; i < (slow ? 2 : 5); i++) {
          eng.reset();
          const s0 = performance.now();
          let tFirst = 0;
          const ids = [];
          let text = '';
          for await (const ch of eng.generate([{ role: 'user', content: fitPrompts[i] + ' Give a 1-sentence fit verdict.' }], { maxNewTokens: dTok })) {
            if (!ids.length) tFirst = performance.now();
            ids.push(ch.token);
            text = ch.text;
          }
          const tEnd = performance.now();
          const dt = ids.length > 1 ? tEnd - tFirst : 0;
          res.runs.push({ i, ids, text, ttftMs: Number((tFirst - s0).toFixed(1)), decodeToks: dt > 0 ? Number((((ids.length - 1) * 1000) / dt).toFixed(2)) : 0 });
        }
        const de = eng.deviceErrors();
        res.dawnErrors = de.errors;
        res.lostReason = de.lostReason;
        eng.dispose();
      } else {
        const t0 = performance.now();
        const eng = await dec.loadGguf(baseUrl + '/gguf/' + key + '.gguf', { maxContext: 512 });
        res.loadMs = Number((performance.now() - t0).toFixed(1));
        res.loadOk = true;
        res.tier = eng.adapterInfo.tier;
        res.adapterInfo = { ...eng.adapterInfo };

        // Cold warmup (captures first-load shader compile time!)
        eng.reset();
        const c0 = performance.now();
        for await (const _ of eng.generateIds(eng.tok.encodeRawPrompt('Hi'), { maxNewTokens: 2 })) { /* drain */ }
        res.firstCompileMs = Number((performance.now() - c0).toFixed(1));

        for (let i = 0; i < prompts.length; i++) {
          eng.reset();
          const ids = eng.tok.encodeRawPrompt(prompts[i]);
          const s0 = performance.now();
          let tFirst = 0;
          const outIds = [];
          for await (const ch of eng.generateIds(ids, { maxNewTokens: newTokens })) {
            if (!outIds.length) tFirst = performance.now();
            outIds.push(ch.token);
          }
          const tEnd = performance.now();
          const dt = outIds.length > 1 ? tEnd - tFirst : 0;
          res.runs.push({
            i,
            prompt: prompts[i],
            ids: outIds,
            text: eng.tok.decode(outIds),
            ttftMs: Number((tFirst - s0).toFixed(1)),
            decodeToks: dt > 0 ? Number((((outIds.length - 1) * 1000) / dt).toFixed(2)) : 0,
            stop: eng.lastStopReason,
          });
        }
        const de = eng.deviceErrors();
        res.dawnErrors = de.errors;
        res.lostReason = de.lostReason;
        eng.dispose();
      }
    } catch (e) {
      res.error = String(e && e.message ? e.message : e);
    }
    out.models[key] = res;
  }
  return out;
}
`;

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'anygpu-matrix-'));
await build({
  entryPoints: [path.join(REPO, 'src/decoder/index.ts')],
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  outfile: path.join(tmp, 'decoder.mjs'),
  logLevel: 'warning',
});

let safariResolver = null;
const html = `<!doctype html><html><body><pre id="log">Ready</pre><script type="module">
import * as dec from '/decoder.mjs';
window.__dec = dec;
${RUNNER_FN_SRC}
window.__runMatrix = runMatrixInPage;
window.__ready = true;
const q = new URLSearchParams(location.search);
if (q.get('autorun') === '1') {
  const cfg = JSON.parse(decodeURIComponent(q.get('cfg')));
  document.getElementById('log').textContent = 'Running matrix...';
  runMatrixInPage(cfg).then(async (res) => {
    document.getElementById('log').textContent = 'Done. Posting result...';
    await fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(res) });
    document.getElementById('log').textContent = 'Reported OK.';
  }).catch(async (err) => {
    await fetch('/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ error: String(err) }) });
  });
}
</script></body></html>`;

const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (req.method === 'OPTIONS') { res.writeHead(204, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range, Content-Type' }); res.end(); return; }
  if (u === '/report' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'text/plain', 'Access-Control-Allow-Origin': '*' });
      res.end('ok');
      if (safariResolver) { const fn = safariResolver; safariResolver = null; fn(JSON.parse(body)); }
    });
    return;
  }
  if (u === '/' || u === '/index.html') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/decoder.mjs') return serveFile(req, res, path.join(tmp, 'decoder.mjs'), 'application/javascript');
  if (u === '/fit-head.json') return serveFile(req, res, FIT_HEAD, 'application/json');
  const gm = /^\/gguf\/(smollm2|qwen3|qwen35)\.gguf$/.exec(u);
  if (gm) return serveFile(req, res, MODELS[gm[1]].file, 'application/octet-stream');
  const fm = /^\/fit08b\/(.+)$/.exec(u);
  if (fm) {
    const safe = path.normalize(fm[1]).replace(/^(\.\.(\/|\\|$))+/, '');
    const full = path.join(FIT_DIR, safe);
    return serveFile(req, res, full, full.endsWith('.json') ? 'application/json' : 'application/octet-stream');
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const baseUrl = `http://127.0.0.1:${server.address().port}`;
console.log('Server at', baseUrl);

const refs = buildLlamaRefs();
const results = [];

async function runRow(row) {
  console.log(`\n=== ROW: ${row.id} (${row.label}) ===`);
  const consoleErrors = [];
  const pageErrors = [];
  const rowTokens = row.slow ? SWIFTSHADER_TOKENS : NEW_TOKENS;
  const runModels = row.slow ? wantModels.filter((k) => k === 'smollm2' || k === 'qwen35') : wantModels;
  const cfg = { baseUrl, modelKeys: runModels, prompts: PROMPTS, fitPrompts: FIT_PROMPTS, newTokens: rowTokens, slow: !!row.slow };

  if (row.engine === 'firefox-native') {
    const prof = fs.mkdtempSync(path.join(os.tmpdir(), 'ff-webgpu-prof-'));
    fs.writeFileSync(path.join(prof, 'user.js'), [
      'user_pref("dom.webgpu.enabled", true);',
      'user_pref("gfx.webgpu.ignore-blocklist", true);',
      'user_pref("browser.shell.checkDefaultBrowser", false);',
      'user_pref("browser.tabs.warnOnClose", false);',
      'user_pref("datareporting.policy.firstRunURL", "");',
      'user_pref("trailhead.firstrun.didSeeAboutWelcome", true);',
    ].join('\n'));
    let child = null;
    try {
      const p = new Promise((resolve, reject) => {
        const timer = setTimeout(() => { safariResolver = null; reject(new Error('Firefox native timed out after 240s')); }, 240000);
        safariResolver = (data) => { clearTimeout(timer); resolve(data); };
      });
      const url = `${baseUrl}/?autorun=1&cfg=${encodeURIComponent(JSON.stringify(cfg))}`;
      child = spawn('/Applications/Firefox.app/Contents/MacOS/firefox', ['--no-remote', '--profile', prof, url], { stdio: 'ignore' });
      const data = await p;
      return { id: row.id, label: row.label, data, consoleErrors, pageErrors };
    } catch (e) {
      return { id: row.id, label: row.label, data: { error: String(e) }, consoleErrors, pageErrors };
    } finally {
      if (child) { try { child.kill('SIGTERM'); } catch {} }
      setTimeout(() => { try { fs.rmSync(prof, { recursive: true, force: true }); } catch {} }, 1000);
    }
  }

  if (row.engine === 'safari') {
    try {
      const p = new Promise((resolve, reject) => {
        const timer = setTimeout(() => { safariResolver = null; reject(new Error('Safari timed out after 180s')); }, 180000);
        safariResolver = (data) => { clearTimeout(timer); resolve(data); };
      });
      const url = `${baseUrl}/?autorun=1&cfg=${encodeURIComponent(JSON.stringify(cfg))}`;
      spawn('open', ['-a', 'Safari', url], { stdio: 'ignore' });
      const data = await p;
      // Close the opened Safari tab via AppleScript if possible (best-effort)
      try { execFileSync('osascript', ['-e', `tell application "Safari" to close (every tab of every window whose URL starts with "${baseUrl}")`], { stdio: 'ignore' }); } catch {}
      return { id: row.id, label: row.label, data, consoleErrors, pageErrors };
    } catch (e) {
      return { id: row.id, label: row.label, data: { error: String(e) }, consoleErrors, pageErrors };
    }
  }

  let browser;
  try {
    if (row.engine === 'chrome') {
      browser = await chromium.launch({
        executablePath: CHROME,
        headless: false,
        args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'],
      });
    } else if (row.engine === 'edge') {
      if (!fs.existsSync(EDGE)) return { id: row.id, label: row.label, data: { error: `Edge not found at ${EDGE}` }, consoleErrors, pageErrors };
      browser = await chromium.launch({
        executablePath: EDGE,
        headless: false,
        args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'],
      });
    } else if (row.engine === 'swiftshader') {
      browser = await chromium.launch({
        executablePath: CHROME,
        headless: false,
        args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--use-gl=angle', '--use-angle=swiftshader', '--disable-gpu-sandbox', '--window-size=640,480'],
      });
    } else if (row.engine === 'firefox') {
      browser = await firefox.launch({
        headless: false,
        firefoxUserPrefs: {
          'dom.webgpu.enabled': true,
          'gfx.webgpu.ignore-blocklist': true,
          'dom.webgpu.testing.assert-hardware-adapter': false,
        },
      });
    } else if (row.engine === 'webkit') {
      browser = await webkit.launch({ headless: false });
    }
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
    page.on('pageerror', (e) => pageErrors.push(String(e)));
    const patchScript = makeAdapterPatchScript(row.patch);
    if (patchScript) await page.addInitScript(patchScript);
    await page.goto(baseUrl, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 15000 });
    const data = await page.evaluate((c) => window.__runMatrix(c), cfg);
    return { id: row.id, label: row.label, data, consoleErrors, pageErrors };
  } catch (e) {
    return { id: row.id, label: row.label, data: { error: String(e && e.message ? e.message : e) }, consoleErrors, pageErrors };
  } finally {
    if (browser) await browser.close().catch(() => {});
  }
}

for (const row of wantRows) {
  const r = await runRow(row);
  // Compare tokens against llama-completion refs
  if (r.data?.models) {
    for (const [k, m] of Object.entries(r.data.models)) {
      if (refs[k] && m.runs?.length) {
        let exact = 0;
        for (let i = 0; i < m.runs.length; i++) {
          const refText = refs[k][i] ?? '';
          const gotText = m.runs[i].text ?? '';
          const cmpLen = Math.min(refText.length, gotText.length);
          const match = cmpLen > 0 && refText.slice(0, cmpLen) === gotText.slice(0, cmpLen);
          m.runs[i].refMatch = match;
          if (!match) m.runs[i].refHead = refText.slice(0, 60);
          if (match) exact++;
        }
        m.refMatched = `${exact}/${m.runs.length}`;
      }
      const meanTps = m.runs?.length ? m.runs.reduce((a, x) => a + x.decodeToks, 0) / m.runs.length : 0;
      const meanTtft = m.runs?.length ? m.runs.reduce((a, x) => a + x.ttftMs, 0) / m.runs.length : 0;
      m.meanDecodeToks = Number(meanTps.toFixed(2));
      m.meanTtftMs = Number(meanTtft.toFixed(1));
      console.log(`  [${k}] load=${m.loadOk} tier=${m.tier} loadMs=${m.loadMs} compileMs=${m.firstCompileMs ?? '-'} match=${m.refMatched ?? '-'} ttft=${m.meanTtftMs}ms decode=${m.meanDecodeToks}tok/s dawnErr=${m.dawnErrors?.length ?? 0} err=${m.error ?? 'none'}`);
    }
  } else {
    console.log('  ERROR:', r.data?.error);
  }
  if (r.data?.selfTest) {
    const st = r.data.selfTest;
    console.log(`  [selfTest] ok=${st.ok} tier=${st.naturalTier} ${st.passed ?? 0}/${st.total ?? 0} (${st.ms ?? 0}ms) err=${st.error ?? st.scope ?? 'none'}`);
  }
  results.push(r);
}

// Also compute fit-0.8b parity against chrome-default
const fitRef = results.find((r) => r.id === 'chrome-default')?.data?.models?.fit08b;
if (fitRef?.scoreRuns?.length) {
  for (const r of results) {
    const m = r.data?.models?.fit08b;
    if (!m?.scoreRuns?.length) continue;
    let maxDiff = 0, exactScores = 0, totalScores = 0, exactDecode = 0;
    for (let i = 0; i < Math.min(fitRef.scoreRuns.length, m.scoreRuns.length); i++) {
      const a = fitRef.scoreRuns[i].scores, b = m.scoreRuns[i].scores;
      for (const k of Object.keys(a)) {
        const d = Math.abs(a[k] - b[k]);
        if (d > maxDiff) maxDiff = d;
        if (Math.round(a[k]) === Math.round(b[k])) exactScores++;
        totalScores++;
      }
    }
    for (let i = 0; i < Math.min(fitRef.runs.length, m.runs.length); i++) {
      if (fitRef.runs[i].ids.slice(0, m.runs[i].ids.length).join(',') === m.runs[i].ids.join(',')) exactDecode++;
    }
    m.fitParity = { maxAbsScoreDiff: Number(maxDiff.toFixed(4)), exactScores: `${exactScores}/${totalScores}`, exactDecode: `${exactDecode}/${m.runs.length}` };
  }
}

fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify({ when: new Date().toISOString(), newTokens: NEW_TOKENS, prompts: PROMPTS, rows: results }, null, 2));
console.log('\nSaved coverage receipt ->', OUT);

server.close();
fs.rmSync(tmp, { recursive: true, force: true });
