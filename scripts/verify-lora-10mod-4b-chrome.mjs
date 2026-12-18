// SPDX-License-Identifier: Apache-2.0
// Live Chrome (Apple M1, fast-sg32-f16) check of a REAL 10 module PEFT adapter on the unequal head Ternary-Bonsai-2-4B (16 key heads, 32 value heads):
// q/k/v/o_proj on the attention layers, in_proj_qkv / in_proj_z / out_proj on the Gated DeltaNet layers, gate/up/down_proj everywhere (Wave 3 gate 2,
// bonsai2_4b_apply_10mod_r32). The 22 locked YouxAI-Apply v1 prompts of verify-real-peft-chrome.mjs, greedy, three arms on one engine:
//   null        the frozen trunk;
//   ten         the adapter as trained (HF grouped value heads, re-ordered to the engine's tiled heads by loraToEngineOrder at load);
//   tenNoOrder  control: the same adapter with the DeltaNet modules pre-permuted by the inverse head map, so after the engine's re-order they sit in HF order,
//               i.e. exactly what a loader that skipped the re-order would run.
// Every arm is graded by the locked score_bench.grade (scripts/grade-youxai-bench.py) and compared with the PyTorch (bf16, L4) generations of the same adapter on
// the same prompts (gate 2 receipt A_apply10_v1_fp16.json): first 32 characters equal, and the common prefix length.
//   node scripts/verify-lora-10mod-4b-chrome.mjs <Ternary-Bonsai-2-4B.gguf> [out.json]      env ARMS=null,ten,tenNoOrder (default all three)
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execSync, spawnSync } from 'node:child_process';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const LAB = '/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab';
const SCORER_DIR = `${LAB}/youxai-apply-2b/eval`, BENCH = `${SCORER_DIR}/youxai_apply_bench.jsonl`;
const ADAPTER = process.env.ADAPTER_DIR ?? `${LAB}/wave3-bonsai/adapters/bonsai2_4b_apply_10mod_r32`;
const PT_REF = `${LAB}/wave3-bonsai/receipts/gate2/A_apply10_v1_fp16.json`;
const YOUXAI_CATS = ['resume_tailoring', 'anti_hallucination', 'recruiter_outreach', 'jd_gap_json', 'screening_qa', 'ats_form_json'];
const GENERAL_CATS = ['general_strict_json', 'general_code_python', 'general_math_gsm', 'general_ifeval'];
const GGUF = process.argv[2];
const OUT = process.argv[3] ?? path.join(REPO, 'research/receipts/lora_10mod_bonsai2_4b_m1_receipt.json');
const ARMS = (process.env.ARMS ?? 'null,ten,tenNoOrder').split(',');
if (!GGUF || !fs.existsSync(GGUF)) { console.error('usage: node scripts/verify-lora-10mod-4b-chrome.mjs <Ternary-Bonsai-2-4B.gguf> [out.json]'); process.exit(2); }
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const sha256File = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');

const bench = fs.readFileSync(BENCH, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const pick = [];
for (const c of YOUXAI_CATS) pick.push(...bench.filter((b) => b.category === c).slice(0, 3));
for (const c of GENERAL_CATS) pick.push(...bench.filter((b) => b.category === c).slice(0, 1));
const prompts = pick.map((b) => ({ id: b.id, category: b.category, group: b.group, messages: b.messages, maxTokens: b.max_tokens }));
const ptRows = new Map(JSON.parse(fs.readFileSync(PT_REF, 'utf8')).rows.map((r) => [r.id, r]));

function grade(outputs) {
  const r = spawnSync('python3', [path.join(REPO, 'scripts/grade-youxai-bench.py')], { input: JSON.stringify({ bench: BENCH, scorer_dir: SCORER_DIR, outputs }), encoding: 'utf8', maxBuffer: 1 << 28 });
  if (r.status !== 0) throw Error('grader failed: ' + r.stderr);
  return JSON.parse(r.stdout);
}
function serve(req, res, file, ct) {
  const st = fs.statSync(file), range = req.headers.range;
  const h = { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range', 'Access-Control-Expose-Headers': 'Content-Range' };
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    const s = Number(m[1]), e = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    if (s >= st.size) { res.writeHead(416, h); res.end(); return; }
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${s}-${e}/${st.size}`, 'Content-Length': e - s + 1 });
    fs.createReadStream(file, { start: s, end: e }).pipe(res);
  } else { res.writeHead(200, { ...h, 'Content-Length': st.size }); fs.createReadStream(file).pipe(res); }
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lora10-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (req.method === 'OPTIONS') { res.writeHead(204, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range' }); res.end(); return; }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  if (u === '/decoder.mjs') return serve(req, res, path.join(tmp, 'decoder.mjs'), 'application/javascript');
  if (u === '/model.gguf') return serve(req, res, GGUF, 'application/octet-stream');
  if (u === '/adapter_config.json') return serve(req, res, path.join(ADAPTER, 'adapter_config.json'), 'application/json');
  if (u === '/adapter_model.safetensors') return serve(req, res, path.join(ADAPTER, 'adapter_model.safetensors'), 'application/octet-stream');
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;
const contention = { when: new Date().toISOString(), loadAverage: os.loadavg().map((v) => Math.round(v * 100) / 100), llamaProcesses: sh('pgrep -fl "llama-server|llama-completion"').split('\n').filter(Boolean) };
console.log('M1 load average', contention.loadAverage.join(' '), '| llama processes:', contention.llamaProcesses.join(' ; ') || 'none');

const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [], pageErrors = [];
page.on('console', (m) => { const t = m.text(); if (m.type() === 'error') consoleErrors.push(t); if (t.startsWith('[prog]')) console.log(t); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
await page.addInitScript(() => {
  window.__wasm = 0; window.__dawn = [];
  for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) { const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); }; }
  for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
  const ro = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...a) { const d = await ro.apply(this, a); d.addEventListener('uncapturederror', (e) => window.__dawn.push(String(e.error?.message ?? e))); return d; };
});
await page.goto(base, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__ready === true);
const env = await page.evaluate(async () => { const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); const i = a.info; return { userAgent: navigator.userAgent, adapter: { vendor: i.vendor, architecture: i.architecture } }; });

const raw = await page.evaluate(async ({ base, prompts, arms }) => {
  const dec = window.__dec;
  const t0 = performance.now();
  const eng = await dec.loadGguf(`${base}/model.gguf`, { maxContext: 4096 });
  const loadMs = performance.now() - t0;
  const cfg = eng.deviceInfo().config, hy = cfg.hybrid, H = hy.deltaHeads, Hk = hy.keyHeads ?? H, HD = 128;
  const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
  const shaIds = async (ids) => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(ids.join(','))));
  const eos = new Set(eng.tok.eosIds);
  // the adapter as a page would fetch it, parsed once by the engine's PEFT parser
  const [cj, st] = await Promise.all([fetch(`${base}/adapter_config.json`).then((r) => r.text()), fetch(`${base}/adapter_model.safetensors`).then((r) => r.arrayBuffer())]);
  const data = dec.parsePeftAdapter(cj, st, cfg);
  const perModule = {}; for (const k of data.modules.keys()) { const m = k.slice(k.indexOf('.') + 1); perModule[m] = (perModule[m] ?? 0) + 1; }
  const loaded = {};
  if (arms.includes('ten')) loaded.ten = await eng.loadLoraAdapter('ten', { adapterConfigUrl: `${base}/adapter_config.json`, safetensorsUrl: `${base}/adapter_model.safetensors` });
  if (arms.includes('tenNoOrder')) {
    // inverse head map: put HF block e where the engine's re-order will fetch it from, so the engine ends up running the HF (grouped) order unchanged
    const mods = new Map();
    let moved = 0;
    for (const [key, p] of data.modules) {
      const li = Number(key.slice(0, key.indexOf('.'))), mod = key.slice(key.indexOf('.') + 1);
      if (hy.layerTypes[li] !== 'delta' || !['in_proj_qkv', 'in_proj_z', 'out_proj'].includes(mod) || H === Hk) { mods.set(key, p); continue; }
      if (mod === 'out_proj') {
        const A = new Float32Array(p.A.length), K = p.inDim;
        for (let j = 0; j < p.r; j++) for (let e = 0; e < H; e++) A.set(p.A.subarray(j * K + e * HD, j * K + (e + 1) * HD), j * K + dec.deltaHeadSource(H, Hk, e) * HD);
        mods.set(key, { ...p, A }); moved++; continue;
      }
      const B = new Float32Array(p.B), r = p.r, b0 = mod === 'in_proj_qkv' ? 2 * Hk * HD : 0;
      for (let e = 0; e < H; e++) B.set(p.B.subarray((b0 + e * HD) * r, (b0 + (e + 1) * HD) * r), (b0 + dec.deltaHeadSource(H, Hk, e) * HD) * r);
      mods.set(key, { ...p, B }); moved++;
    }
    loaded.tenNoOrder = { ...(await eng.loadLoraAdapter('tenNoOrder', { ...data, modules: mods })), movedModules: moved };
  }
  const gen = async (ids, n) => {
    const s0 = performance.now(); let tf = 0; const out = [];
    for await (const ch of eng.generateIds(ids, { maxNewTokens: n })) { if (!out.length) tf = performance.now(); out.push(ch.token); }
    const te = performance.now();
    return { out, ttftMs: tf - s0, toks: out.length > 1 ? ((out.length - 1) * 1000) / (te - tf) : 0, stop: eng.lastStopReason };
  };
  await gen(eng.tok.encodeRawPrompt('Say hi.'), 4);
  const out = {};
  for (const arm of arms) {
    eng.setActiveLora(arm === 'null' ? null : arm);
    const rows = [];
    for (const p of prompts) {
      eng.reset();
      const ids = eng.encodePrompt(p.messages);
      const g = await gen(ids, p.maxTokens);
      rows.push({ id: p.id, promptTokens: ids.length, newTokens: g.out.length, stop: g.stop, decodeToks: g.toks, idsSha256: await shaIds(g.out), text: eng.tok.decode(g.out.filter((t) => !eos.has(t))) });
      console.log(`[prog] ${arm} ${p.id} prompt=${ids.length} new=${g.out.length} ${g.toks.toFixed(1)} tok/s`);
    }
    out[arm] = rows;
  }
  eng.setActiveLora(null);
  const errs = eng.deviceErrors(), tier = eng.adapterInfo?.tier ?? null, adapters = eng.loraAdapterInfo();
  eng.dispose();
  return { loadMs, tier, geometry: { layers: cfg.layers, hidden: cfg.hidden, deltaHeads: H, keyHeads: Hk, deltaLayers: hy.layerTypes.filter((t) => t === 'delta').length, attnLayers: hy.layerTypes.filter((t) => t === 'attn').length },
    adapter: { r: data.r, alpha: data.alpha, modules: data.modules.size, perModule }, loaded, adapters, out, errs, wasm: window.__wasm, dawn: window.__dawn };
}, { base, prompts, arms: ARMS });
await browser.close(); server.close();

const commonPrefix = (a, b) => { let k = 0; while (k < a.length && k < b.length && a[k] === b[k]) k++; return k; };
const arms = {};
for (const arm of ARMS) {
  const g = grade(raw.out[arm].map((r) => ({ id: r.id, text: r.text })));
  const rows = raw.out[arm].map((r, i) => {
    const pt = ptRows.get(r.id), cp = pt ? commonPrefix(r.text, pt.output) : null;
    return { ...r, passed: g[i].passed, reasons: g[i].reasons, ptPassed: pt?.passed ?? null, ptPrefixChars: cp, ptFirst32Equal: pt ? cp >= Math.min(32, pt.output.length) : null };
  });
  const y = rows.filter((r) => prompts.find((p) => p.id === r.id).group === 'youxai');
  arms[arm] = { passed: rows.filter((r) => r.passed).length, youxaiPassed: y.filter((r) => r.passed).length, youxaiTotal: y.length, total: rows.length,
    ptFirst32Equal: rows.filter((r) => r.ptFirst32Equal).length, ptPrefixCharsMedian: [...rows.map((r) => r.ptPrefixChars)].sort((a, b) => a - b)[Math.floor(rows.length / 2)],
    passAgreesWithPyTorch: rows.filter((r) => r.ptPassed !== null && r.passed === r.ptPassed).length, decodeToksMedian: [...rows.map((r) => r.decodeToks)].sort((a, b) => a - b)[Math.floor(rows.length / 2)], rows };
  console.log(`[${arm}] graded ${arms[arm].passed}/${rows.length} (YouxAI ${arms[arm].youxaiPassed}/${y.length}) | vs PyTorch 10mod: first 32 chars equal ${arms[arm].ptFirst32Equal}/${rows.length}, median common prefix ${arms[arm].ptPrefixCharsMedian} chars, pass/fail agrees ${arms[arm].passAgreesWithPyTorch}/${rows.length} | decode ${arms[arm].decodeToksMedian.toFixed(1)} tok/s`);
}
console.log(`tier ${raw.tier} | wasm ${raw.wasm} dawn ${raw.dawn.length} device errors ${raw.errs.errors.length} console ${consoleErrors.length} page ${pageErrors.length}`);
const receipt = { when: new Date().toISOString(), method: 'real 10 module PEFT adapter served from disk, parsed by parsePeftAdapter and loaded by loadLoraAdapter; greedy; chat template via engine.encodePrompt; graded by the locked score_bench.grade; compared with the gate 2 PyTorch generations of the same adapter',
  repoHead: sh(`git -C ${REPO} rev-parse HEAD`) || null, contention, env, gguf: path.basename(GGUF), ggufBytes: fs.statSync(GGUF).size, ggufSha256: sha256File(GGUF), adapterDir: ADAPTER, adapterSha256: sha256File(path.join(ADAPTER, 'adapter_model.safetensors')),
  pytorchReference: PT_REF, promptIds: prompts.map((p) => p.id), loadMs: raw.loadMs, tier: raw.tier, geometry: raw.geometry, adapter: raw.adapter, loaded: raw.loaded, adapters: raw.adapters, arms,
  errors: { wasmCalls: raw.wasm, dawnValidation: raw.dawn, deviceErrors: raw.errs, console: consoleErrors, page: pageErrors } };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2).replace(/[\u2013\u2014]/g, '[dash]'));
console.log('raw ->', OUT);
