// SPDX-License-Identifier: Apache-2.0
// Live Chrome (Apple M1, fast-sg32-f16) proof: REAL Colab-trained PEFT LoRA adapters on frozen Ternary-Bonsai-2 Q2_0 trunks, straight from adapter_config.json + adapter_model.safetensors.
// Per trunk: 18 stratified YouxAI prompts (first 3 of each of the 6 YouxAI categories) + 4 general prompts (first of each general category) of the locked YouxAI-Apply bench, greedy,
//   null (frozen base)  ->  apply_r32  ->  null again (SHA-256 restore proof). Outputs are graded by the locked score_bench.py grade() (via scripts/grade-youxai-bench.py), unchanged.
//   node scripts/verify-real-peft-chrome.mjs <2B.gguf> <4B.gguf> [out.json]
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
const GATE1 = `${LAB}/wave3-bonsai/receipts/gate1/gate1_summary.json`;
const YOUXAI_CATS = ['resume_tailoring', 'anti_hallucination', 'recruiter_outreach', 'jd_gap_json', 'screening_qa', 'ats_form_json'];
const GENERAL_CATS = ['general_strict_json', 'general_code_python', 'general_math_gsm', 'general_ifeval'];
const TESTS = [
  { label: 'bonsai2_2b', gguf: process.argv[2], adapterDir: `${LAB}/wave3-bonsai/adapters/bonsai2_2b_apply_r32`, colabKey: 'bonsai2_2b_apply_r32' },
  { label: 'bonsai2_4b', gguf: process.argv[3], adapterDir: `${LAB}/wave3-bonsai/adapters/bonsai2_4b_apply_r32`, colabKey: 'bonsai2_4b_apply_r32' },
];
const OUT = process.argv[4] ?? path.join(REPO, 'research/receipts/real_trained_peft_lora_m1_chrome_receipt.json');
if (!TESTS.every((t) => t.gguf && fs.existsSync(t.gguf))) { console.error('usage: node scripts/verify-real-peft-chrome.mjs <2B.gguf> <4B.gguf> [out.json]'); process.exit(2); }
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const sha256File = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');

// ---- deterministic prompt selection from the locked bench
const bench = fs.readFileSync(BENCH, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const pick = [];
for (const c of YOUXAI_CATS) pick.push(...bench.filter((b) => b.category === c).slice(0, 3));
for (const c of GENERAL_CATS) pick.push(...bench.filter((b) => b.category === c).slice(0, 1));
const prompts = pick.map((b) => ({ id: b.id, category: b.category, group: b.group, messages: b.messages, maxTokens: b.max_tokens }));
console.log('prompts', prompts.length, prompts.map((p) => p.id).join(' '));

function grade(outputs) {
  const r = spawnSync('python3', [path.join(REPO, 'scripts/grade-youxai-bench.py')], { input: JSON.stringify({ bench: BENCH, scorer_dir: SCORER_DIR, outputs }), encoding: 'utf8', maxBuffer: 1 << 28 });
  if (r.status !== 0) throw Error('grader failed: ' + r.stderr);
  return JSON.parse(r.stdout);
}
function summarize(graded) {
  const by = {}; let y = 0, yn = 0, g = 0, gn = 0;
  for (const x of graded) {
    const c = (by[x.category] ??= { hits: 0, total: 0 }); c.total++; if (x.passed) c.hits++;
    if (x.group === 'youxai') { yn++; if (x.passed) y++; } else { gn++; if (x.passed) g++; }
  }
  for (const c of Object.values(by)) c.pct = Math.round((c.hits / c.total) * 1000) / 10;
  return { youxaiHits: y, youxaiTotal: yn, youxaiPct: Math.round((y / yn) * 1000) / 10, generalHits: g, generalTotal: gn, generalPct: Math.round((g / gn) * 1000) / 10, overallHits: y + g, overallTotal: yn + gn, byCategory: by };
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

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'peft-live-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
let curTest = null;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (req.method === 'OPTIONS') { res.writeHead(204, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range' }); res.end(); return; }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  if (u === '/decoder.mjs') return serve(req, res, path.join(tmp, 'decoder.mjs'), 'application/javascript');
  if (u === '/model.gguf') return serve(req, res, curTest.gguf, 'application/octet-stream');
  if (u === '/adapter_config.json') return serve(req, res, path.join(curTest.adapterDir, 'adapter_config.json'), 'application/json');
  if (u === '/adapter_model.safetensors') return serve(req, res, path.join(curTest.adapterDir, 'adapter_model.safetensors'), 'application/octet-stream');
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;
const gate1 = JSON.parse(fs.readFileSync(GATE1, 'utf8'));

const contention = { when: new Date().toISOString(), loadAverage: os.loadavg().map((v) => Math.round(v * 100) / 100), llamaProcesses: sh('pgrep -fl "llama-server|llama-completion"').split('\n').filter(Boolean) };
console.log('M1 load average', contention.loadAverage.join(' '));
const receiptTests = [];
let env = null;

for (const T of TESTS) {
  curTest = T;
  const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
  const page = await (await browser.newContext()).newPage();
  const consoleErrors = [], pageErrors = [];
  page.on('console', (m) => { const t = m.text(); if (m.type() === 'error') consoleErrors.push(t); if (t.startsWith('[prog]')) console.log(t); });
  page.on('pageerror', (e) => pageErrors.push(String(e)));
  const failedRequests = [];
  page.on('response', (r) => { if (r.status() >= 400) failedRequests.push({ url: r.url().replace(/:\d+\//, ':PORT/'), status: r.status() }); });
  await page.addInitScript(() => {
    window.__wasm = 0; window.__dawn = [];
    for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) { const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); }; }
    for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
    const ro = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...a) { const d = await ro.apply(this, a); d.addEventListener('uncapturederror', (e) => window.__dawn.push(String(e.error?.message ?? e))); return d; };
  });
  await page.goto(base, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__ready === true);
  env ??= await page.evaluate(async () => { const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); const i = a.info; return { userAgent: navigator.userAgent, features: [...a.features].filter((f) => /f16|subgroup/.test(f)), adapter: { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description } }; });
  console.log(`\n=== ${T.label} ===`);
  const raw = await page.evaluate(async ({ base, prompts, label }) => {
    const dec = window.__dec;
    const t0 = performance.now();
    const eng = await dec.loadGguf(`${base}/model.gguf`, { maxContext: 4096 });
    const loadMs = performance.now() - t0;
    const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
    const shaIds = async (ids) => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(ids.join(','))));
    const shaF32 = async (f) => hex(await crypto.subtle.digest('SHA-256', f.buffer.slice(f.byteOffset, f.byteOffset + f.byteLength)));
    const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
    const eos = new Set(eng.tok.eosIds);
    const info = { tier: eng.adapterInfo?.tier ?? null, deviceInfo: eng.deviceInfo?.() ?? null };
    const tl = performance.now();
    const loaded = await eng.loadLoraAdapter('apply_r32', { adapterConfigUrl: `${base}/adapter_config.json`, safetensorsUrl: `${base}/adapter_model.safetensors` });
    const loraLoadMs = performance.now() - tl;
    const swapLog = [];
    const swap = (id) => { const a = performance.now(); eng.setActiveLora(id); const ms = performance.now() - a; swapLog.push({ to: id ?? 'null', ms }); return ms; };
    const gen = async (ids, n) => {
      const s0 = performance.now(); let tf = 0; const out = [];
      for await (const ch of eng.generateIds(ids, { maxNewTokens: n })) { if (!out.length) tf = performance.now(); out.push(ch.token); }
      const te = performance.now();
      return { out, ttftMs: tf - s0, toks: out.length > 1 ? ((out.length - 1) * 1000) / (te - tf) : 0, stop: eng.lastStopReason };
    };
    const runSet = async (mode) => {
      const rows = [];
      for (const p of prompts) {
        eng.reset();
        const ids = eng.encodePrompt(p.messages);
        const g = await gen(ids, p.maxTokens);
        const body = g.out.filter((t) => !eos.has(t));
        const text = eng.tok.decode(body);
        rows.push({ id: p.id, category: p.category, promptTokens: ids.length, newTokens: g.out.length, stop: g.stop, ttftMs: g.ttftMs, decodeToks: g.toks, idsSha256: await shaIds(g.out), text });
        console.log(`[prog] ${label} ${mode} ${p.id} prompt=${ids.length} new=${g.out.length} ${g.toks.toFixed(1)} tok/s stop=${g.stop}`);
      }
      return rows;
    };
    // proof prompts: first YouxAI and first general prompt
    const proofPrompts = [prompts[0], prompts[prompts.length - 4]];
    const proofRun = async (id) => {
      swap(id);
      const res = [];
      for (const p of proofPrompts) {
        eng.reset(); const ids = eng.encodePrompt(p.messages);
        const g = await gen(ids, 64);
        eng.reset(); await eng.prefill(ids); const lg = await eng.readLogits();
        res.push({ id: p.id, tokens: g.out.length, idsSha256: await shaIds(g.out), logitsSha256: await shaF32(lg), lg });
      }
      return res;
    };
    await gen(eng.tok.encodeRawPrompt('Say hi.'), 4);
    // first activation of each state records its decode passes once; measure it apart from steady state swaps
    const firstUse = {};
    for (const id of [null, 'apply_r32', null]) { const ms = swap(id); eng.reset(); const g0 = performance.now(); await gen(eng.tok.encodeRawPrompt('Say hi.'), 8); firstUse[(id ?? 'null') + '_' + Object.keys(firstUse).length] = { swapMs: ms, firstGenerate8Ms: performance.now() - g0 }; }
    swapLog.length = 0;
    // phase A: frozen base
    swap(null);
    const baseRows = await runSet('null');
    const vramA = eng.vramReport();
    const swapToApply = swap('apply_r32');
    const tunedRows = await runSet('apply_r32');
    const vramB = eng.vramReport();
    const swapBack = swap(null);
    // proof: null -> apply_r32 -> null on two prompts (tokens and raw logits hashed)
    const pr0 = await proofRun(null), pr1 = await proofRun('apply_r32'), pr2 = await proofRun(null);
    const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
    const proof = pr0.map((_, i) => ({ id: pr0[i].id, nullTokensSha256: pr0[i].idsSha256, adapterTokensSha256: pr1[i].idsSha256, restoredTokensSha256: pr2[i].idsSha256, nullLogitsSha256: pr0[i].logitsSha256, adapterLogitsSha256: pr1[i].logitsSha256, restoredLogitsSha256: pr2[i].logitsSha256,
      adapterChangesTokens: pr1[i].idsSha256 !== pr0[i].idsSha256, adapterChangesLogits: pr1[i].logitsSha256 !== pr0[i].logitsSha256, restoredTokensBitExact: pr2[i].idsSha256 === pr0[i].idsSha256, restoredLogitsBitExact: pr2[i].logitsSha256 === pr0[i].logitsSha256, restoredMaxAbsLogitDiff: maxAbs(pr0[i].lg, pr2[i].lg) }));
    // swap micro benchmark: 1000 round trips, each call timed on its own
    const each = [];
    for (let i = 0; i < 1000; i++) for (const id of ['apply_r32', null]) each.push(swap(id));
    swapLog.length = 0;
    const s = [...each].sort((x, y) => x - y);
    const swapStat = { n: s.length, median: s[Math.floor(s.length / 2)], p99: s[Math.floor(s.length * 0.99)], max: s[s.length - 1], mean: s.reduce((p, c) => p + c, 0) / s.length };
    const b0 = performance.now(); for (let i = 0; i < 3000; i++) eng.setActiveLora(i % 2 ? null : 'apply_r32'); const batchMs = performance.now() - b0; swapStat.batched3000 = { totalMs: batchMs, meanMsPerSwap: batchMs / 3000 }; eng.setActiveLora(null);
    const vramEnd = eng.vramReport();
    const errs = eng.deviceErrors(), gg = eng.ggufInfo, active = eng.getActiveLora();
    eng.dispose();
    return { loadMs, loraLoadMs, loaded, firstUse, swapToApplyMs: swapToApply, swapBackMs: swapBack, swapStat, baseRows, tunedRows, vramA, vramB, vramEnd, proof, errs, gg, activeAtEnd: active, wasm: window.__wasm, dawn: window.__dawn, info };
  }, { base, prompts, label: T.label });
  await browser.close();

  const baseGraded = grade(raw.baseRows.map((r) => ({ id: r.id, text: r.text })));
  const tunedGraded = grade(raw.tunedRows.map((r) => ({ id: r.id, text: r.text })));
  const baseSum = summarize(baseGraded), tunedSum = summarize(tunedGraded);
  const rows = prompts.map((p, i) => ({ id: p.id, category: p.category, group: p.group, base: { passed: baseGraded[i].passed, reasons: baseGraded[i].reasons, newTokens: raw.baseRows[i].newTokens, stop: raw.baseRows[i].stop, decodeToks: raw.baseRows[i].decodeToks, idsSha256: raw.baseRows[i].idsSha256, text: raw.baseRows[i].text },
    tuned: { passed: tunedGraded[i].passed, reasons: tunedGraded[i].reasons, newTokens: raw.tunedRows[i].newTokens, stop: raw.tunedRows[i].stop, decodeToks: raw.tunedRows[i].decodeToks, idsSha256: raw.tunedRows[i].idsSha256, text: raw.tunedRows[i].text }, promptTokens: raw.baseRows[i].promptTokens }));
  const tokRate = (rs) => { const t = rs.map((r) => r.decodeToks).filter((v) => v > 0).sort((a, b) => a - b); const n = rs.reduce((p, r) => p + r.newTokens, 0); return { medianToks: t[Math.floor(t.length / 2)], meanToks: t.reduce((p, c) => p + c, 0) / t.length, totalNewTokens: n }; };
  const colab = gate1.arms[T.colabKey];
  const colabSum = { v1_fp16: { youxaiPct: colab.v1_fp16.youxai_pct, youxaiHits: colab.v1_fp16.youxai_hits, youxaiTotal: colab.v1_fp16.youxai_total, generalPct: colab.v1_fp16.general_pct, byCategory: colab.v1_fp16.by_category } };
  const flips = { failToPass: rows.filter((r) => !r.base.passed && r.tuned.passed).map((r) => r.id), passToFail: rows.filter((r) => r.base.passed && !r.tuned.passed).map((r) => r.id) };
  const bothRestore = raw.proof.every((p) => p.restoredTokensBitExact && p.restoredLogitsBitExact);
  const test = { label: T.label, gguf: path.basename(T.gguf), ggufBytes: fs.statSync(T.gguf).size, ggufSha256: sha256File(T.gguf), adapterDir: T.adapterDir, adapterConfigSha256: sha256File(path.join(T.adapterDir, 'adapter_config.json')), adapterSha256: sha256File(path.join(T.adapterDir, 'adapter_model.safetensors')), adapterBytes: fs.statSync(path.join(T.adapterDir, 'adapter_model.safetensors')).size,
    tier: raw.info.tier, loadMs: raw.loadMs, loraLoadMs: raw.loraLoadMs, loaded: raw.loaded, baseline: baseSum, tuned: tunedSum, flips, decode: { base: tokRate(raw.baseRows), tuned: tokRate(raw.tunedRows) },
    swap: { toApplyMs: raw.swapToApplyMs, backToNullMs: raw.swapBackMs, firstUse: raw.firstUse, steady: raw.swapStat }, vram: { afterBaseRun: raw.vramA, afterTunedRun: raw.vramB, end: raw.vramEnd, peakLiveBytes: raw.vramEnd.peakLiveBytes },
    proof: { prompts: raw.proof, allRestoredBitExact: bothRestore }, errors: { failedRequests, wasmCalls: raw.wasm, dawnValidation: raw.dawn, deviceErrors: raw.errs, console: consoleErrors, page: pageErrors }, activeAtEnd: raw.activeAtEnd, colabGate1: colabSum, rows };
  receiptTests.push(test);
  console.log(`[${T.label}] load ${raw.loadMs.toFixed(0)}ms adapter ${raw.loaded.gpuBytes}B in ${raw.loraLoadMs.toFixed(0)}ms | YouxAI base ${baseSum.youxaiHits}/${baseSum.youxaiTotal} -> tuned ${tunedSum.youxaiHits}/${tunedSum.youxaiTotal} | general base ${baseSum.generalHits}/${baseSum.generalTotal} -> tuned ${tunedSum.generalHits}/${tunedSum.generalTotal}`);
  console.log(`   batched mean ${raw.swapStat.batched3000.meanMsPerSwap.toFixed(5)}ms/swap; swap to apply ${raw.swapToApplyMs.toFixed(4)}ms back ${raw.swapBackMs.toFixed(4)}ms steady median ${raw.swapStat.median.toFixed(5)} max ${raw.swapStat.max.toFixed(4)} | tok/s median base ${test.decode.base.medianToks.toFixed(1)} tuned ${test.decode.tuned.medianToks.toFixed(1)} | peak GPU ${raw.vramEnd.peakLiveBytes}`);
  console.log(`   restore bit exact ${bothRestore} | wasm ${raw.wasm} dawn ${raw.dawn.length} console ${consoleErrors.length} (failed requests ${JSON.stringify(failedRequests)}) page ${pageErrors.length}`);
}
const receipt = { when: new Date().toISOString(), method: 'real PEFT adapter_config.json + adapter_model.safetensors served from disk and loaded by engine.loadLoraAdapter (adapterConfigUrl + safetensorsUrl), no conversion, no WASM; greedy decode; chat template via engine.encodePrompt; grading by the locked score_bench.grade', tierName: 'fast-sg32-f16', contention, env, promptIds: prompts.map((p) => p.id), tests: receiptTests };
fs.mkdirSync(path.dirname(OUT), { recursive: true });
// model text can contain dashes (the scorer even fails them); the stored copy spells them out so the receipt itself carries none
fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2).replace(/[\u2013\u2014]/g, '[dash]'));
console.log('raw ->', OUT);
server.close();
