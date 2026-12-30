// SPDX-License-Identifier: Apache-2.0
// Step-by-step live WebGPU diagnostic for macOS Firefox 162 (wgpu/Naga).
// Streams every phase back to stdout over HTTP POST /log so we see the exact line where Firefox passes, fails, or stalls.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MODEL_DIR = '/tmp/youxai-anygpu-models';
const FIT_DIR = process.env.FIT_DIR ?? '';
const FIT_HEAD = process.env.FIT_HEAD ?? '';
const OUT = path.join(REPO, 'research/receipts/any_gpu_before_firefox_diag.json');
const REFS = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, 'llama_refs_5p.json'), 'utf8'));

const PROMPTS = [
  'The capital of France is',
  'def fibonacci(n):',
  'Once upon a time, in a small village by the sea,',
  'Explain what a hash table is in one sentence:',
  '2 + 2 = 4, 3 + 3 = 6, 4 + 4 =',
];

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ff-diag-'));
await build({
  entryPoints: [path.join(REPO, 'src/decoder/index.ts')],
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  outfile: path.join(tmp, 'decoder.mjs'),
  logLevel: 'warning',
});

function serve(req, res, file, ct) {
  const st = fs.statSync(file), range = req.headers.range;
  const h = { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Access-Control-Allow-Origin': '*' };
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    const s = Number(m[1]), e = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 });
    fs.createReadStream(file, { start: s, end: e }).pipe(res);
  } else {
    res.writeHead(200, { ...h, 'Content-Length': st.size });
    fs.createReadStream(file).pipe(res);
  }
}

const html = `<!doctype html><html><body><pre id="p">Starting...</pre><script type="module">
const log = async (msg) => {
  document.getElementById('p').textContent += '\\n' + msg;
  try { await fetch('/log', { method: 'POST', body: msg }); } catch {}
};
const done = async (obj) => {
  try { await fetch('/done', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(obj) }); } catch {}
};
window.addEventListener('error', (e) => log('PAGEERROR: ' + e.message));
window.addEventListener('unhandledrejection', (e) => log('REJECTION: ' + String(e.reason)));

(async () => {
  const out = { userAgent: navigator.userAgent, webgpu: !!navigator.gpu, adapter: null, selfTest: null, models: {} };
  try {
    await log('UA: ' + navigator.userAgent + ' webgpu=' + !!navigator.gpu);
    if (!navigator.gpu) { out.error = 'navigator.gpu undefined'; await done(out); return; }
    const dec = await import('/decoder.mjs');
    await log('decoder imported OK');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) { out.error = 'requestAdapter null'; await done(out); return; }
    const info = adapter.info || {};
    out.adapter = {
      vendor: info.vendor || '', architecture: info.architecture || '', device: info.device || '', description: info.description || '',
      subgroupMinSize: info.subgroupMinSize ?? null, subgroupMaxSize: info.subgroupMaxSize ?? null,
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
    await log('ADAPTER: ' + JSON.stringify(out.adapter));

    const dv = await dec.Qwen3Engine.openDevice({});
    const naturalTier = !dv.hasF16 ? 'portable-wg-f32' : dv.reduce === 'subgroup' ? 'fast-sg32-f16' : 'portable-wg-f16';
    await log('OPEN_DEVICE: tier=' + naturalTier + ' reduce=' + dv.reduce + ' (' + dv.reduceWhy + ') prec=' + dv.precisionWhy);

    // Quick 1-type self-test first, then core types
    const st0 = performance.now();
    const valErrors = [];
    dv.device.addEventListener('uncapturederror', (e) => valErrors.push(String(e.error?.message ?? e)));
    dv.device.pushErrorScope('validation');
    const rows = await dec.verifyGgmlKernels(dv.device, { xf16: dv.hasF16, reduce: dv.reduce, types: [2, 6, 8, 12, 13, 14, 0, 1], mixed: [[12, 14], [6, 8]] });
    const scope = await dv.device.popErrorScope();
    const stMs = performance.now() - st0;
    dv.device.destroy();
    const bad = rows.filter((r) => !r.ok);
    out.selfTest = { naturalTier, passed: rows.length - bad.length, total: rows.length, ok: bad.length === 0 && valErrors.length === 0 && !scope, ms: Number(stMs.toFixed(1)), valErrors: valErrors.slice(0, 10), scope: scope?.message ?? null, failures: bad.slice(0, 10) };
    await log('SELFTEST: ' + JSON.stringify({ ok: out.selfTest.ok, passed: out.selfTest.passed, total: out.selfTest.total, ms: out.selfTest.ms, valErrs: valErrors.length, scope: out.selfTest.scope }));

    const PROMPTS = ${JSON.stringify(PROMPTS)};
    for (const key of ['smollm2', 'qwen3', 'qwen35']) {
      const mr = { loadOk: false, tier: null, runs: [], error: null, dawnErrors: [], lostReason: null };
      try {
        await log('LOAD ' + key + '...');
        const t0 = performance.now();
        const eng = await dec.loadGguf('/gguf/' + key + '.gguf', { maxContext: 512 });
        mr.loadMs = Number((performance.now() - t0).toFixed(1));
        mr.loadOk = true;
        mr.tier = eng.adapterInfo.tier;
        await log('LOADED ' + key + ' in ' + mr.loadMs + 'ms tier=' + mr.tier);
        eng.reset();
        const c0 = performance.now();
        for await (const _ of eng.generateIds(eng.tok.encodeRawPrompt('Hi'), { maxNewTokens: 2 })) {}
        mr.firstCompileMs = Number((performance.now() - c0).toFixed(1));
        await log('WARMED ' + key + ' in ' + mr.firstCompileMs + 'ms');
        for (let i = 0; i < PROMPTS.length; i++) {
          eng.reset();
          const ids = eng.tok.encodeRawPrompt(PROMPTS[i]);
          const s0 = performance.now(); let tFirst = 0; const outIds = [];
          for await (const ch of eng.generateIds(ids, { maxNewTokens: 32 })) {
            if (!outIds.length) tFirst = performance.now();
            outIds.push(ch.token);
          }
          const tEnd = performance.now();
          const dt = outIds.length > 1 ? tEnd - tFirst : 0;
          mr.runs.push({ i, ids: outIds, text: eng.tok.decode(outIds), ttftMs: Number((tFirst - s0).toFixed(1)), decodeToks: dt > 0 ? Number((((outIds.length - 1) * 1000) / dt).toFixed(2)) : 0 });
        }
        const de = eng.deviceErrors();
        mr.dawnErrors = de.errors.slice(0, 10);
        mr.lostReason = de.lostReason;
        eng.dispose();
        const meanTps = mr.runs.reduce((a, x) => a + x.decodeToks, 0) / mr.runs.length;
        await log('DONE ' + key + ' decode=' + meanTps.toFixed(1) + ' tok/s dawnErr=' + mr.dawnErrors.length + ' lost=' + mr.lostReason);
      } catch (e) {
        mr.error = String(e && e.message ? e.message : e);
        await log('ERR ' + key + ': ' + mr.error);
      }
      out.models[key] = mr;
    }

    // fit-0.8b
    {
      const mr = { loadOk: false, tier: null, scoreRuns: [], error: null, dawnErrors: [], lostReason: null };
      try {
        await log('LOAD fit08b...');
        const headJson = await fetch('/fit-head.json').then((r) => r.json());
        const head = dec.parseScoreHead(headJson);
        const t0 = performance.now();
        const eng = await dec.Qwen3Engine.load('/fit08b', { maxContext: 1024 });
        mr.loadMs = Number((performance.now() - t0).toFixed(1));
        mr.loadOk = true; mr.tier = eng.adapterInfo.tier;
        eng.reset();
        const ids = eng.tok.encodeChat([{ role: 'user', content: 'Candidate: 6 years Python, PyTorch, CUDA kernels, distributed training. Job: Senior ML Systems Engineer (PyTorch, CUDA, C++).' }]);
        const s0 = performance.now();
        const sc = await eng.scoreHead(ids, head);
        mr.scoreRuns.push({ ms: Number((performance.now() - s0).toFixed(1)), scores: sc });
        const de = eng.deviceErrors();
        mr.dawnErrors = de.errors.slice(0, 10);
        mr.lostReason = de.lostReason;
        eng.dispose();
        await log('DONE fit08b scores=' + JSON.stringify(sc) + ' dawnErr=' + mr.dawnErrors.length);
      } catch (e) {
        mr.error = String(e && e.message ? e.message : e);
        await log('ERR fit08b: ' + mr.error);
      }
      out.models.fit08b = mr;
    }
    await done(out);
  } catch (e) {
    out.error = String(e && e.message ? e.message : e);
    await log('FATAL: ' + out.error);
    await done(out);
  }
})();
</script></body></html>`;

let doneResolve;
const donePromise = new Promise((r) => { doneResolve = r; });

const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/log' && req.method === 'POST') {
    let b = ''; req.on('data', (c) => b += c); req.on('end', () => { console.log('[FF]', b); res.writeHead(200); res.end('ok'); }); return;
  }
  if (u === '/done' && req.method === 'POST') {
    let b = ''; req.on('data', (c) => b += c); req.on('end', () => { res.writeHead(200); res.end('ok'); doneResolve(JSON.parse(b)); }); return;
  }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/decoder.mjs') return serve(req, res, path.join(tmp, 'decoder.mjs'), 'application/javascript');
  if (u === '/fit-head.json') return serve(req, res, FIT_HEAD, 'application/json');
  const gm = /^\/gguf\/(smollm2|qwen3|qwen35)\.gguf$/.exec(u);
  if (gm) {
    const files = { smollm2: 'SmolLM2-360M-Instruct-Q4_K_M.gguf', qwen3: 'Qwen3-0.6B-Q4_K_M.gguf', qwen35: 'Qwen3.5-0.8B-Q4_K_M.gguf' };
    return serve(req, res, path.join(MODEL_DIR, files[gm[1]]), 'application/octet-stream');
  }
  const fm = /^\/fit08b\/(.+)$/.exec(u);
  if (fm) {
    const full = path.join(FIT_DIR, path.normalize(fm[1]).replace(/^(\.\.(\/|\\|$))+/, ''));
    return serve(req, res, full, full.endsWith('.json') ? 'application/json' : 'application/octet-stream');
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
console.log('Firefox diag server at', url);

const prof = fs.mkdtempSync(path.join(os.tmpdir(), 'ff-diag-prof-'));
fs.writeFileSync(path.join(prof, 'user.js'), [
  'user_pref("dom.webgpu.enabled", true);',
  'user_pref("gfx.webgpu.ignore-blocklist", true);',
  'user_pref("browser.shell.checkDefaultBrowser", false);',
  'user_pref("browser.tabs.warnOnClose", false);',
  'user_pref("datareporting.policy.firstRunURL", "");',
  'user_pref("trailhead.firstrun.didSeeAboutWelcome", true);',
].join('\n'));

const child = spawn('/Applications/Firefox.app/Contents/MacOS/firefox', ['--no-remote', '--profile', prof, url], { stdio: ['ignore', 'pipe', 'pipe'] });
child.stderr.on('data', (d) => { const s = d.toString().trim(); if (s && /gpu|webgpu|wgpu|naga|metal|error/i.test(s)) console.log('[FF-STDERR]', s.slice(0, 200)); });

const timer = setTimeout(() => { console.log('[TIMEOUT] 120s reached'); doneResolve({ timeout: true }); }, 120000);
const result = await donePromise;
clearTimeout(timer);

// Compare against refs
if (result.models) {
  for (const k of ['smollm2', 'qwen3', 'qwen35']) {
    const m = result.models[k];
    if (!m?.runs?.length) continue;
    let ex = 0;
    for (let i = 0; i < m.runs.length; i++) {
      const r = REFS[k][i] ?? '', g = m.runs[i].text ?? '';
      const n = Math.min(r.length, g.length);
      m.runs[i].refMatch = n > 0 && r.slice(0, n) === g.slice(0, n);
      if (m.runs[i].refMatch) ex++;
    }
    m.refMatched = `${ex}/${m.runs.length}`;
    m.meanDecodeToks = Number((m.runs.reduce((a, x) => a + x.decodeToks, 0) / m.runs.length).toFixed(2));
    m.meanTtftMs = Number((m.runs.reduce((a, x) => a + x.ttftMs, 0) / m.runs.length).toFixed(1));
    console.log(`[SUMMARY] ${k}: match=${m.refMatched} decode=${m.meanDecodeToks} tok/s ttft=${m.meanTtftMs} ms dawnErr=${m.dawnErrors.length}`);
  }
}

fs.writeFileSync(OUT, JSON.stringify(result, null, 2));
console.log('Saved ->', OUT);
try { child.kill('SIGTERM'); } catch {}
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
setTimeout(() => { try { fs.rmSync(prof, { recursive: true, force: true }); } catch {} process.exit(0); }, 1000);
