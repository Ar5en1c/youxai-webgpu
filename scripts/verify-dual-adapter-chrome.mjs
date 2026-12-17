// SPDX-License-Identifier: Apache-2.0
// Live Chrome (Apple M1, fast-sg32-f16) dual adapter hot swap proof on ONE frozen Ternary-Bonsai-2 2B Q2_0 trunk.
// One loadGguf call, two real Colab-trained PEFT adapters (apply_r32, motion_r32) loaded from disk, three capabilities:
//   null (General base) -> apply_r32 (YouxAI Apply) -> motion_r32 (text brief to editorial video script) -> null (zero forgetting proof)
// Chrome outputs of the Motion adapter are compiled with the real youxai-motion compiler, rendered to 1920x1080 30fps MP4 and pixel verified.
// All heavy outputs (raw JSON log, MP4s, contact sheet) go OUTSIDE this repo.
//   node scripts/verify-dual-adapter-chrome.mjs [gguf] [outDir]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execSync, spawnSync, spawn, execFileSync } from 'node:child_process';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const LAB = '/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab';
const MOTION = `${LAB}/youxai-motion`;
const SCORER_DIR = `${LAB}/youxai-apply-2b/eval`, BENCH = `${SCORER_DIR}/youxai_apply_bench.jsonl`;
const OUT_DIR = process.argv[3] ?? `${MOTION}/gate1/chrome_dual_demo`;
const GGUF = process.argv[2] ?? `${OUT_DIR}/_model/Ternary-Bonsai-2-2B-Q2_0.gguf`;
const FPS = 30;
const ADAPTERS = {
  apply_r32: `${LAB}/wave3-bonsai/adapters/bonsai2_2b_apply_r32`,
  motion_r32: `${MOTION}/adapters/youxai_motion_bonsai2_2b_r32`,
};
if (!fs.existsSync(GGUF)) { console.error('usage: node scripts/verify-dual-adapter-chrome.mjs [2B Q2_0 gguf] [outDir]'); process.exit(2); }
fs.mkdirSync(OUT_DIR, { recursive: true });
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const sha256File = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');

// ---- locked bench prompts: first of each Apply category in the requested set, first of each general category
const bench = fs.readFileSync(BENCH, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const firstOf = (c) => bench.find((b) => b.category === c);
const toPrompt = (b) => ({ id: b.id, category: b.category, group: b.group, messages: b.messages, maxTokens: b.max_tokens });
const GENERAL = ['general_strict_json', 'general_code_python', 'general_math_gsm', 'general_ifeval'].map((c) => toPrompt(firstOf(c)));
const APPLY = ['anti_hallucination', 'jd_gap_json', 'recruiter_outreach', 'screening_qa'].map((c) => toPrompt(firstOf(c)));

// ---- Motion training prompt, verbatim from gate0/prompts.json arm_a, user turn "Brief: " + brief, greedy, 768 new tokens, thinking off (the engine chat template)
const SYSTEM = JSON.parse(fs.readFileSync(`${MOTION}/gate0/prompts.json`, 'utf8')).arm_a;
const eval120 = JSON.parse(fs.readFileSync(`${MOTION}/gate1/eval_briefs_120.json`, 'utf8'));
const briefs60 = JSON.parse(fs.readFileSync(`${MOTION}/gate0/briefs_60.json`, 'utf8'));
const primary = (b) => (b.expectedUnsupported ? 'unsupported' : (b.expectedSceneTypes ?? ['other'])[0]);
const firstPrimary = (arr, t) => { const b = arr.find((x) => primary(x) === t); if (!b) throw Error('no brief of type ' + t); return b; };
const MOTION_BRIEFS = [
  ...['bars', 'versus', 'stat', 'hook', 'takeaway', 'timeline', 'flow', 'code_highlight'].map((t) => ({ split: 'eval_120', ...firstPrimary(eval120, t) })),
  ...['line', 'unsupported', 'bars', 'versus'].map((t) => ({ split: 'gate0_briefs_60', ...firstPrimary(briefs60, t) })),
].map((b) => ({ split: b.split, id: b.id, bucket: b.bucket, brief: b.brief, expectedSceneTypes: b.expectedSceneTypes, expectedUnsupported: !!b.expectedUnsupported, primary: primary(b) }));
const NULL_BRIEF_IDS = [MOTION_BRIEFS[0].id, MOTION_BRIEFS[1].id, MOTION_BRIEFS.find((b) => b.primary === 'unsupported').id];
const motionMsgs = (b) => [{ role: 'system', content: SYSTEM }, { role: 'user', content: 'Brief: ' + b.brief }];
console.log('motion briefs', MOTION_BRIEFS.map((b) => `${b.id}:${b.primary}`).join(' '), '| null runs', NULL_BRIEF_IDS.join(' '));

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

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dual-live-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (req.method === 'OPTIONS') { res.writeHead(204, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Range' }); res.end(); return; }
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  if (u === '/decoder.mjs') return serve(req, res, path.join(tmp, 'decoder.mjs'), 'application/javascript');
  if (u === '/model.gguf') return serve(req, res, GGUF, 'application/octet-stream');
  const m = /^\/(apply_r32|motion_r32)\/(adapter_config\.json|adapter_model\.safetensors)$/.exec(u);
  if (m) return serve(req, res, path.join(ADAPTERS[m[1]], m[2]), m[2].endsWith('json') ? 'application/json' : 'application/octet-stream');
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

const contention = { when: new Date().toISOString(), loadAverage: os.loadavg().map((v) => Math.round(v * 100) / 100), llamaProcesses: sh('pgrep -fl "llama-server|llama-completion"').split('\n').filter(Boolean) };
console.log('M1 load average', contention.loadAverage.join(' '));

const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [], pageErrors = [], failedRequests = [];
page.on('console', (m) => { const t = m.text(); if (m.type() === 'error') consoleErrors.push(t); if (t.startsWith('[prog]')) console.log(t); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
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
const env = await page.evaluate(async () => { const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); const i = a.info; return { userAgent: navigator.userAgent, features: [...a.features].filter((f) => /f16|subgroup/.test(f)), adapter: { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description } }; });

const raw = await page.evaluate(async ({ base, general, apply, briefs, nullBriefIds }) => {
  const dec = window.__dec;
  const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
  const shaIds = async (ids) => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(ids.join(','))));
  const shaF32 = async (f) => hex(await crypto.subtle.digest('SHA-256', f.buffer.slice(f.byteOffset, f.byteOffset + f.byteLength)));
  const t0 = performance.now();
  let loadGgufCalls = 0;
  const eng = (loadGgufCalls++, await dec.loadGguf(`${base}/model.gguf`, { maxContext: 4096 }));
  const loadMs = performance.now() - t0;
  const eos = new Set(eng.tok.eosIds);
  const info = { tier: eng.adapterInfo?.tier ?? null, deviceInfo: eng.deviceInfo?.() ?? null };
  const loaded = {}, loadMsByAdapter = {};
  for (const id of ['apply_r32', 'motion_r32']) {
    const a = performance.now();
    loaded[id] = await eng.loadLoraAdapter(id, { adapterConfigUrl: `${base}/${id}/adapter_config.json`, safetensorsUrl: `${base}/${id}/adapter_model.safetensors` });
    loadMsByAdapter[id] = performance.now() - a;
  }
  const vramLoaded = eng.vramReport();
  const swapLog = [];
  const swap = (id) => { const a = performance.now(); eng.setActiveLora(id); const ms = performance.now() - a; swapLog.push({ to: id ?? 'null', ms }); return ms; };
  const gen = async (ids, n) => {
    const s0 = performance.now(); let tf = 0; const out = [];
    for await (const ch of eng.generateIds(ids, { maxNewTokens: n })) { if (!out.length) tf = performance.now(); out.push(ch.token); }
    const te = performance.now();
    return { out, ttftMs: tf - s0, toks: out.length > 1 ? ((out.length - 1) * 1000) / (te - tf) : 0, stop: eng.lastStopReason };
  };
  const run = async (tag, p, withLogits) => {
    eng.reset();
    const ids = eng.encodePrompt(p.messages);
    const g = await gen(ids, p.maxTokens);
    const body = g.out.filter((t) => !eos.has(t));
    const row = { id: p.id, category: p.category, promptTokens: ids.length, newTokens: g.out.length, stop: g.stop, ttftMs: g.ttftMs, decodeToks: g.toks, idsSha256: await shaIds(g.out), text: eng.tok.decode(body) };
    if (withLogits) { eng.reset(); await eng.prefill(ids); const lg = await eng.readLogits(); row.logitsSha256 = await shaF32(lg); row.lg = lg; }
    console.log(`[prog] ${tag} ${p.id} prompt=${ids.length} new=${g.out.length} ${g.toks.toFixed(1)} tok/s ttft=${g.ttftMs.toFixed(0)}ms stop=${g.stop}`);
    return row;
  };
  const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

  // warmup of every adapter state (first activation records its decode passes once), then back to null
  await gen(eng.tok.encodeRawPrompt('Say hi.'), 4);
  const firstUse = [];
  for (const id of [null, 'apply_r32', 'motion_r32', null]) { const ms = swap(id); eng.reset(); const g0 = performance.now(); await gen(eng.tok.encodeRawPrompt('Say hi.'), 8); firstUse.push({ to: id ?? 'null', swapMs: ms, firstGenerate8Ms: performance.now() - g0 }); }
  swapLog.length = 0;

  // STAGE 1: activeLora null, general base, plus the 4 Apply prompts on the untuned base for the Stage 2 comparison
  const stages = {};
  stages.s1Swap = swap(null);
  stages.s1General = [];
  for (const p of general) stages.s1General.push(await run('S1 null general', p, true));
  stages.s1ApplyNull = [];
  for (const p of apply) stages.s1ApplyNull.push(await run('S1 null apply', p, false));
  stages.vramS1 = eng.vramReport();

  // STAGE 2: apply_r32
  stages.s2Swap = swap('apply_r32');
  stages.s2Apply = [];
  for (const p of apply) stages.s2Apply.push(await run('S2 apply_r32', p, false));
  stages.vramS2 = eng.vramReport();

  // STAGE 3: motion_r32 (12 briefs), then 3 of the same briefs on null
  stages.s3Swap = swap('motion_r32');
  stages.s3Motion = [];
  for (const b of briefs) stages.s3Motion.push({ briefId: b.id, ...(await run('S3 motion_r32 ' + b.id, { id: b.id, category: b.primary, messages: [{ role: 'system', content: b.system }, { role: 'user', content: 'Brief: ' + b.brief }], maxTokens: 768 }, false)) });
  stages.vramS3 = eng.vramReport();
  stages.s3NullSwap = swap(null);
  stages.s3Null = [];
  for (const b of briefs.filter((x) => nullBriefIds.includes(x.id))) stages.s3Null.push({ briefId: b.id, ...(await run('S3 null ' + b.id, { id: b.id, category: b.primary, messages: [{ role: 'system', content: b.system }, { role: 'user', content: 'Brief: ' + b.brief }], maxTokens: 768 }, false)) });

  // STAGE 4: restore null (the swap above already restored it, so route through motion again to make the restore an actual swap back)
  swap('motion_r32');
  stages.s4Swap = swap(null);
  stages.s4General = [];
  for (const p of general) stages.s4General.push(await run('S4 null general', p, true));
  stages.parity = stages.s1General.map((a, i) => { const b = stages.s4General[i]; const d = maxAbs(a.lg, b.lg); return { id: a.id, s1TokensSha256: a.idsSha256, s4TokensSha256: b.idsSha256, s1LogitsSha256: a.logitsSha256, s4LogitsSha256: b.logitsSha256, tokensBitExact: a.idsSha256 === b.idsSha256, logitsBitExact: a.logitsSha256 === b.logitsSha256, maxAbsLogitDiff: d }; });
  for (const r of [...stages.s1General, ...stages.s4General]) delete r.lg;

  // swap microbenchmark across all three states
  const each = [];
  for (let i = 0; i < 500; i++) for (const id of ['apply_r32', 'motion_r32', null]) each.push(swap(id));
  const s = [...each].sort((x, y) => x - y);
  const swapStat = { n: s.length, median: s[Math.floor(s.length / 2)], p99: s[Math.floor(s.length * 0.99)], max: s[s.length - 1], mean: s.reduce((p, c) => p + c, 0) / s.length };
  const cyc = [null, 'apply_r32', 'motion_r32'];
  const b0 = performance.now(); for (let i = 0; i < 3000; i++) eng.setActiveLora(cyc[i % 3]); swapStat.batched3000 = { totalMs: performance.now() - b0, meanMsPerSwap: (performance.now() - b0) / 3000 }; eng.setActiveLora(null);
  const vramEnd = eng.vramReport();
  const errs = eng.deviceErrors(), gg = eng.ggufInfo, active = eng.getActiveLora();
  eng.dispose();
  return { loadMs, loadGgufCalls, loadMsByAdapter, loaded, vramLoaded, vramEnd, firstUse, stages, swapStat, errs, gg, activeAtEnd: active, wasm: window.__wasm, dawn: window.__dawn, info };
}, { base, general: GENERAL, apply: APPLY, briefs: MOTION_BRIEFS.map((b) => ({ ...b, system: SYSTEM })), nullBriefIds: NULL_BRIEF_IDS });
await browser.close();
server.close();

// ---- grade Apply outputs with the locked scorer
const gradeRows = (rows) => grade(rows.map((r) => ({ id: r.id, text: r.text })));
const applyNullG = gradeRows(raw.stages.s1ApplyNull), applyTunedG = gradeRows(raw.stages.s2Apply);
const generalS1G = gradeRows(raw.stages.s1General), generalS4G = gradeRows(raw.stages.s4General);
const hits = (g) => g.filter((x) => x.passed).length;

// ---- compile Chrome outputs with the REAL youxai-motion compiler and layout verifier
const { compileSceneScript, CompileError } = await import(pathToFileURL(`${MOTION}/src/compiler.mjs`).href);
const { verifyCompiledLayout } = await import(pathToFileURL(`${MOTION}/src/verifier.mjs`).href);
const stripModel = (r) => { let s = String(r || '').replace(/<think>[\s\S]*?<\/think>/g, '').replace(/<\/?think>/g, '').trim(); const f = s.match(/```[a-zA-Z0-9_-]*\n([\s\S]*?)(?:```|$)/); if (f) s = f[1].trim(); return s; };
const extractJson = (s) => { const a = s.indexOf('{'), b = s.lastIndexOf('}'); return a !== -1 && b > a ? s.slice(a, b + 1) : s; };
function evalOut(b, text) {
  const r = { compileOk: false, rightScene: false, usable: false, layoutClean: false, barPropOk: true, errorCode: '', errorMsg: '', sceneTypes: [], compiled: null, layout: null };
  let parsed;
  try { parsed = JSON.parse(extractJson(stripModel(text))); } catch (e) { r.errorCode = 'JSON_PARSE_ERROR'; r.errorMsg = String(e.message).slice(0, 160); return r; }
  let compiled;
  try { compiled = compileSceneScript({ brief: b.brief, script: parsed }); r.compileOk = true; r.compiled = compiled; } catch (e) { r.errorCode = e instanceof CompileError ? e.code : 'COMPILE_ERROR'; r.errorMsg = String(e.message).slice(0, 160); return r; }
  r.sceneTypes = compiled.scenes.map((s) => s.type);
  const unsup = r.sceneTypes.includes('unsupported');
  r.rightScene = b.expectedUnsupported ? unsup : !unsup && r.sceneTypes.some((t) => (b.expectedSceneTypes ?? []).includes(t));
  const lay = verifyCompiledLayout(compiled);
  r.layout = { ok: lay.ok, offscreen: lay.offscreen.length, overlaps: lay.overlaps.length, barErrors: lay.barErrors.length };
  r.layoutClean = lay.ok; r.barPropOk = lay.barErrors.length === 0;
  r.usable = r.compileOk && r.rightScene && r.layoutClean && r.barPropOk;
  return r;
}
const briefById = Object.fromEntries(MOTION_BRIEFS.map((b) => [b.id, b]));
const motionRows = raw.stages.s3Motion.map((m) => ({ ...m, brief: briefById[m.briefId], eval: evalOut(briefById[m.briefId], m.text) }));
const nullRows = raw.stages.s3Null.map((m) => ({ ...m, brief: briefById[m.briefId], eval: evalOut(briefById[m.briefId], m.text) }));

// ---- render 4 diverse compiled Chrome scripts to real 1080p MP4 with the real canvas renderer + ffmpeg
const PREF = ['bars', 'versus', 'stat', 'timeline', 'line', 'flow', 'hook', 'takeaway', 'code_highlight'];
const renderPick = [];
for (const t of PREF) { const r = motionRows.find((x) => x.eval.usable && x.brief.primary === t && !renderPick.includes(x)); if (r) renderPick.push(r); if (renderPick.length === 4) break; }
const framesDir = path.join(OUT_DIR, 'frames'); fs.mkdirSync(framesDir, { recursive: true });
const msrv = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/render_host.html') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(`<!doctype html><html><body style="margin:0;background:#000"><canvas id="c" width="1920" height="1080"></canvas><script type="module">import { renderFrame } from "/src/renderer.mjs"; const ctx = document.getElementById("c").getContext("2d"); window.renderAt = (compiled, t) => { renderFrame(ctx, compiled, t, 1920, 1080, { boxes: [], bars: [] }); return document.getElementById("c").toDataURL("image/png").slice(22); };</script></body></html>`); return; }
  const full = path.join(MOTION, u);
  if (!full.startsWith(MOTION) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': u.endsWith('.mjs') ? 'application/javascript' : 'application/octet-stream' }); fs.createReadStream(full).pipe(res);
});
await new Promise((r) => msrv.listen(0, '127.0.0.1', r));
const rb = await chromium.launch({ executablePath: CHROME, args: ['--headless=new', '--disable-gpu-sandbox'] });
const rp = await rb.newPage({ viewport: { width: 1920, height: 1080 } });
await rp.goto(`http://127.0.0.1:${msrv.address().port}/render_host.html`);
await rp.waitForFunction(() => typeof window.renderAt === 'function');
function encodeMp4(outPath, gen) {
  return new Promise(async (resolve, reject) => {
    const ff = spawn('ffmpeg', ['-y', '-v', 'error', '-f', 'image2pipe', '-vcodec', 'png', '-r', String(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'medium', '-crf', '18', '-movflags', '+faststart', outPath], { stdio: ['pipe', 'inherit', 'pipe'] });
    let err = ''; ff.stderr.on('data', (d) => (err += d)); ff.on('close', (c) => (c === 0 ? resolve() : reject(Error('ffmpeg ' + c + err))));
    try { for await (const b of gen()) if (!ff.stdin.write(b)) await new Promise((r) => ff.stdin.once('drain', r)); ff.stdin.end(); } catch (e) { ff.kill(); reject(e); }
  });
}
const renders = [];
for (const r of renderPick) {
  const name = `chrome_live_${r.brief.primary}_${r.briefId}`;
  const mp4 = path.join(OUT_DIR, name + '.mp4');
  const total = Math.ceil(r.eval.compiled.totalDurationSec * FPS);
  await encodeMp4(mp4, async function* () { for (let f = 0; f < total; f++) yield Buffer.from(await rp.evaluate((a) => window.renderAt(a.c, a.t), { c: r.eval.compiled, t: f / FPS }), 'base64'); });
  const mid = Math.floor(total / 2), png = path.join(framesDir, name + '_mid.png');
  execFileSync('ffmpeg', ['-y', '-v', 'error', '-i', mp4, '-vf', `select=eq(n\\,${mid})`, '-frames:v', '1', png]);
  const probe = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,r_frame_rate,nb_frames,codec_name', '-of', 'json', mp4], { encoding: 'utf8' })).streams[0];
  renders.push({ briefId: r.briefId, primary: r.brief.primary, mp4, midFramePng: png, midFrameIndex: mid, frames: total, durationSec: r.eval.compiled.totalDurationSec, mp4Bytes: fs.statSync(mp4).size, mp4Sha256: sha256File(mp4), probe });
  console.log(`[render] ${name}.mp4 ${total} frames ${probe.width}x${probe.height} ${probe.r_frame_rate}`);
}
await rb.close(); msrv.close();
const contactSheet = path.join(OUT_DIR, 'chrome_live_motion_contact_sheet.png');
execFileSync('ffmpeg', ['-y', '-v', 'error', ...renders.flatMap((r) => ['-i', r.midFramePng]), '-filter_complex', renders.map((_, i) => `[${i}:v]scale=1280:720[v${i}]`).join(';') + ';' + renders.map((_, i) => `[v${i}]`).join('') + `xstack=inputs=${renders.length}:layout=0_0|1280_0|0_720|1280_720[out]`, '-map', '[out]', '-frames:v', '1', contactSheet]);

// ---- assemble and write the raw log (outside the repo)
const motionSum = (rows) => ({ n: rows.length, compileOk: rows.filter((r) => r.eval.compileOk).length, rightScene: rows.filter((r) => r.eval.rightScene).length, usable: rows.filter((r) => r.eval.usable).length, layoutClean: rows.filter((r) => r.eval.compileOk && r.eval.layoutClean).length, barPropOk: rows.filter((r) => r.eval.compileOk && r.eval.barPropOk).length });
const tokStat = (rows) => { const t = rows.map((r) => r.decodeToks).filter((v) => v > 0).sort((a, b) => a - b); return { medianToks: t[Math.floor(t.length / 2)], meanToks: t.reduce((p, c) => p + c, 0) / t.length, totalNewTokens: rows.reduce((p, r) => p + r.newTokens, 0) }; };
const allDecode = [...raw.stages.s1General, ...raw.stages.s1ApplyNull, ...raw.stages.s2Apply, ...raw.stages.s3Motion, ...raw.stages.s3Null, ...raw.stages.s4General];
const sha = { gguf: sha256File(GGUF), adapters: Object.fromEntries(Object.entries(ADAPTERS).map(([k, d]) => [k, { dir: d, configSha256: sha256File(path.join(d, 'adapter_config.json')), sha256: sha256File(path.join(d, 'adapter_model.safetensors')), bytes: fs.statSync(path.join(d, 'adapter_model.safetensors')).size }])) };
const log = {
  when: new Date().toISOString(), tierName: 'fast-sg32-f16', contention, env, gguf: { path: GGUF, bytes: fs.statSync(GGUF).size, sha256: sha.gguf }, adapters: sha.adapters,
  method: 'one loadGguf, two real PEFT adapters loaded from disk via loadLoraAdapter, greedy decode, chat template via engine.encodePrompt (thinking off), Apply graded by locked score_bench.grade, Motion compiled by real youxai-motion compiler.mjs and verifier.mjs',
  load: { loadMs: raw.loadMs, loadGgufCalls: raw.loadGgufCalls, loadMsByAdapter: raw.loadMsByAdapter, loaded: raw.loaded, tier: raw.info.tier },
  swap: { s1ToNull: raw.stages.s1Swap, s2ToApply: raw.stages.s2Swap, s3ToMotion: raw.stages.s3Swap, s3ToNull: raw.stages.s3NullSwap, s4ToNull: raw.stages.s4Swap, firstUse: raw.firstUse, steady: raw.swapStat },
  vram: { afterAdapterLoads: raw.vramLoaded, s1: raw.stages.vramS1, s2: raw.stages.vramS2, s3: raw.stages.vramS3, end: raw.vramEnd, peakLiveBytes: raw.vramEnd.peakLiveBytes },
  decode: { general: tokStat(raw.stages.s1General), applyNull: tokStat(raw.stages.s1ApplyNull), applyTuned: tokStat(raw.stages.s2Apply), motion: tokStat(raw.stages.s3Motion), overall: tokStat(allDecode), ttftMedianMs: allDecode.map((r) => r.ttftMs).sort((a, b) => a - b)[Math.floor(allDecode.length / 2)] },
  stage1: { general: raw.stages.s1General.map((r, i) => ({ ...r, passed: generalS1G[i].passed, reasons: generalS1G[i].reasons })), generalHits: hits(generalS1G) },
  stage2: { applyNull: raw.stages.s1ApplyNull.map((r, i) => ({ ...r, passed: applyNullG[i].passed, reasons: applyNullG[i].reasons })), applyTuned: raw.stages.s2Apply.map((r, i) => ({ ...r, passed: applyTunedG[i].passed, reasons: applyTunedG[i].reasons })), nullHits: hits(applyNullG), tunedHits: hits(applyTunedG), total: APPLY.length },
  stage3: { motion: motionRows.map((r) => ({ ...r, eval: { ...r.eval, compiled: undefined, compiledScript: r.eval.compiled } })), nullRuns: nullRows.map((r) => ({ ...r, eval: { ...r.eval, compiled: undefined } })), motionSummary: motionSum(motionRows), nullSummary: motionSum(nullRows) },
  stage4: { general: raw.stages.s4General.map((r, i) => ({ ...r, passed: generalS4G[i].passed })), parity: raw.stages.parity, allTokensBitExact: raw.stages.parity.every((p) => p.tokensBitExact), allLogitsBitExact: raw.stages.parity.every((p) => p.logitsBitExact), maxAbsLogitDiff: Math.max(...raw.stages.parity.map((p) => p.maxAbsLogitDiff)), generalHitsS4: hits(generalS4G) },
  errors: { failedRequests, wasmCalls: raw.wasm, dawnValidation: raw.dawn, deviceErrors: raw.errs, console: consoleErrors, page: pageErrors }, activeAtEnd: raw.activeAtEnd,
  render: { renders, contactSheet, pixelVerifierAllCompiled: motionRows.filter((r) => r.eval.compileOk).map((r) => ({ briefId: r.briefId, layoutClean: r.eval.layoutClean, barPropOk: r.eval.barPropOk, layout: r.eval.layout })) },
};
fs.writeFileSync(path.join(OUT_DIR, 'dual_adapter_chrome_run.json'), JSON.stringify(log, null, 2));
console.log('\nSUMMARY');
console.log(`load ${raw.loadMs.toFixed(0)}ms x${raw.loadGgufCalls} | adapters ${JSON.stringify(Object.fromEntries(Object.entries(raw.loaded).map(([k, v]) => [k, v.gpuBytes])))}`);
console.log(`swap ms: null ${raw.stages.s1Swap.toFixed(3)} apply ${raw.stages.s2Swap.toFixed(3)} motion ${raw.stages.s3Swap.toFixed(3)} null ${raw.stages.s4Swap.toFixed(3)} | steady median ${raw.swapStat.median.toFixed(4)} max ${raw.swapStat.max.toFixed(4)} batched mean ${raw.swapStat.batched3000.meanMsPerSwap.toFixed(5)}`);
console.log(`Apply null ${hits(applyNullG)}/4 -> tuned ${hits(applyTunedG)}/4 | General S1 ${hits(generalS1G)}/4 S4 ${hits(generalS4G)}/4`);
console.log('Motion', JSON.stringify(log.stage3.motionSummary), 'null', JSON.stringify(log.stage3.nullSummary));
console.log('zero forgetting tokens', log.stage4.allTokensBitExact, 'logits', log.stage4.allLogitsBitExact, 'maxAbs', log.stage4.maxAbsLogitDiff);
console.log(`peak GPU ${raw.vramEnd.peakLiveBytes} | wasm ${raw.wasm} dawn ${raw.dawn.length} console ${consoleErrors.length} page ${pageErrors.length} failed ${failedRequests.length}`);
console.log('contact sheet', contactSheet);
