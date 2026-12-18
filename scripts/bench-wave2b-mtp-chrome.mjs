// SPDX-License-Identifier: Apache-2.0
// Wave 2B: native GGUF MTP drafting on Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf, live in Chrome (Apple M1). Everything runs in ONE page, so outside GPU / CPU
// load lands on both arms of every comparison alike.
//   1. trunk: the 12 prompt suite, greedy, MTP OFF, on the MTP file and on the plain PQ2_0 file (and PTQ1_0 when given): token SHA-256 must match.
//   2. MTP exactness and acceptance: every prompt at draft K = 1, 2, 3, 4 and the default (drafter 'mtp', no draft): SHA-256 against MTP OFF,
//      accepted drafts per verify pass, tokens per pass (1 + E[acc]).
//   3. in-page interleaved A/B: per prompt, ROUNDS rounds of MTP OFF and MTP ON (default K), the order flipped every round; tok/s medians, the
//      median of the paired ratios, per category.
//   4. component costs: the recorded GPU-resident ops replayed back to back (plain step, the K + 1 column verify pass, the MTP sync pass, the whole
//      K step chain), interleaved per rep, for K = 1..4.
//   5. deviceLimits 'floor' (WebGPU 1.0 defaults): a second engine, JS heap of loadGguf (gc first, polled every 2 ms), interleaved MTP OFF / ON
//      rounds on 4 prompts, SHA-256 against the adapter-limits engine.
//   6. LoRA: a real PEFT adapter (bonsai2_4b_apply_10mod_r32) mounted on the MTP engine: MTP OFF and ON SHA-256 equal, acceptance, interleaved tok/s.
//   7. the portable tiers (portable-wg-f16, portable-wg-f32): MTP OFF and drafter 'mtp' on 2 prompts each; drafter 'mtp' must decode plain there
//      (lastMtpGated) with the same tokens.
//   Phase 'gate' (run after LoRA): the acceptance gate live, ggufMtpMinAcc forced to 0.99 on one prompt: draft, 8 plain (exact), re-probe.
// Counts WASM calls, Dawn / validation errors (engine deviceErrors), console and page errors.
//   node scripts/bench-wave2b-mtp-chrome.mjs <MTP.gguf> <PQ2_0.gguf> <adapter-dir|-> <out.json> [PTQ1_0.gguf]
// Env: ROUNDS (default 3), NTOK (default 128), PHASES (default all: trunk,mtp,ab,cost,floor,lora,portable), PLAYWRIGHT_PATH, CHROME_PATH.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execSync } from 'node:child_process';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const [MTP, PQ2, ADAPTER, OUT, PTQ1] = process.argv.slice(2);
if (!MTP || !fs.existsSync(MTP) || !PQ2 || !fs.existsSync(PQ2) || !ADAPTER || !OUT) { console.error('usage: node scripts/bench-wave2b-mtp-chrome.mjs <MTP.gguf> <PQ2_0.gguf> <adapter-dir|-> <out.json> [PTQ1_0.gguf]'); process.exit(2); }
const ROUNDS = Number(process.env.ROUNDS ?? 3), NTOK = Number(process.env.NTOK ?? 128);
const PHASES = new Set((process.env.PHASES ?? 'trunk,mtp,ab,cost,floor,lora,gate,portable').split(','));
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const host = () => ({ when: new Date().toISOString(), loadavg: os.loadavg().map((v) => Math.round(v * 100) / 100), llamaServer: sh('pgrep -fl "llama-server|llama-completion"').split('\n').filter(Boolean),
  otherGpuJobs: sh('ps aux | grep -E "run_p2_dev|run_dev|run_locked|run_phase" | grep -v grep').split('\n').filter(Boolean).map((l) => l.split(/\s+/).slice(1, 4).join(' ') + ' ' + l.split(/\s+/).slice(10, 13).join(' ')) });
const sha256File = (f) => { const h = crypto.createHash('sha256'); const fd = fs.openSync(f, 'r'); const b = Buffer.alloc(16 << 20); let n; while ((n = fs.readSync(fd, b, 0, b.length)) > 0) h.update(b.subarray(0, n)); fs.closeSync(fd); return h.digest('hex'); };
const hostStart = host();
console.log('host', JSON.stringify(hostStart));
if (hostStart.llamaServer.length) { console.error('llama-server is running: stop it before Chrome timing'); process.exit(2); }

const RESUME = `Priya Raman is a senior data engineer with nine years of experience. She worked at Northwind Logistics from March 2019 to June 2024 as Lead Data Engineer, where she built a streaming pipeline on Apache Kafka and Apache Flink that processed 2.4 billion events per day. Before that she was a Data Engineer at Contoso Retail from July 2015 to February 2019. She holds a Master of Science in Computer Science from the University of Illinois Urbana-Champaign, awarded in 2015. Her email is priya.raman@example.com and her phone number is 312-555-0147. She is authorized to work in the United States and does not require visa sponsorship. Skills: Python, Scala, SQL, Apache Spark, Apache Kafka, Apache Flink, Airflow, dbt, Snowflake, Kubernetes, Terraform.`;
const JOB = `Acme Robotics is hiring a Senior Backend Engineer in Austin, Texas (hybrid, three days in office). You will design and run the services behind our warehouse robot fleet: a Go and PostgreSQL control plane, a Kafka event bus and a gRPC API used by 4,000 robots. Requirements: 6+ years of backend experience, strong Go or Rust, production PostgreSQL, Kubernetes on AWS. Nice to have: robotics or IoT telemetry, Terraform. Salary range $165,000 to $195,000 plus equity. Visa sponsorship is available for this role.`;
const SUITE = [
  { cat: 'code', name: 'code-py', messages: [{ role: 'user', content: 'Write a Python function `merge_intervals(intervals)` that merges overlapping intervals, with a docstring and three doctest examples.' }] },
  { cat: 'code', name: 'code-ts', messages: [{ role: 'user', content: 'Write a TypeScript function that debounces another function, with full type annotations and a short usage example.' }] },
  { cat: 'json', name: 'json-resume', messages: [{ role: 'system', content: 'You extract structured data. Reply with one JSON object and nothing else.' }, { role: 'user', content: `Resume:\n${RESUME}\n\nReturn JSON with keys: full_name, email, phone, current_title, current_company, start_date, end_date, previous_company, degree, university, graduation_year, work_authorization, needs_sponsorship, skills (array).` }] },
  { cat: 'json', name: 'json-job', messages: [{ role: 'system', content: 'You extract structured data. Reply with one JSON object and nothing else.' }, { role: 'user', content: `Job post:\n${JOB}\n\nReturn JSON with keys: company, title, city, state, work_mode, min_years, languages (array), salary_min, salary_max, sponsorship.` }] },
  { cat: 'apply', name: 'apply-form', messages: [{ role: 'system', content: 'You fill job application forms for the candidate. Answer each field on its own line as "Field: value", using only the resume.' }, { role: 'user', content: `Resume:\n${RESUME}\n\nForm fields: First name, Last name, Email, Phone, Current employer, Years of experience, Highest degree, School, Are you authorized to work in the US?, Will you require sponsorship?, LinkedIn URL.` }] },
  { cat: 'apply', name: 'apply-cover', messages: [{ role: 'user', content: `Resume:\n${RESUME}\n\nJob:\n${JOB}\n\nWrite a four sentence cover letter opening for this candidate and this job.` }] },
  { cat: 'rag', name: 'rag-quote', messages: [{ role: 'user', content: `Passage:\n${RESUME}\n\nQuestion: Where did Priya work, in which roles and when, and what did she build? Answer in three sentences, quoting the passage wording as closely as you can.` }] },
  { cat: 'rag', name: 'rag-job', messages: [{ role: 'user', content: `Passage:\n${JOB}\n\nQuestion: What are the requirements and the pay for this role? Answer using the passage wording.` }] },
  { cat: 'prose', name: 'prose-tech', messages: [{ role: 'user', content: 'Explain how a hash map handles collisions, in one paragraph for a junior engineer.' }] },
  { cat: 'prose', name: 'prose-story', messages: [{ role: 'user', content: 'Write a short story of about 120 words about a lighthouse keeper who finds a message in a bottle.' }] },
  { cat: 'math', name: 'math-word', messages: [{ role: 'user', content: 'A train leaves at 9:40 and travels 210 km at 84 km/h. Then it waits 12 minutes and travels another 96 km at 64 km/h. When does it arrive? Show the steps.' }] },
  { cat: 'math', name: 'math-algebra', messages: [{ role: 'user', content: 'Solve 3x^2 - 12x + 9 = 0 step by step and check both roots.' }] },
];

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'wave2b-mtp-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'eng.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as d from '/eng.mjs'; window.__d = d; window.__ready = true;</script></body></html>`;
const FILES = { '/eng.mjs': path.join(tmp, 'eng.mjs'), '/mtp.gguf': MTP, '/pq2.gguf': PQ2, ...(PTQ1 ? { '/ptq1.gguf': PTQ1 } : {}) };
if (ADAPTER !== '-') for (const f of ['adapter_config.json', 'adapter_model.safetensors']) FILES[`/lora/${f}`] = path.join(ADAPTER, f);
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  const f = FILES[u];
  if (!f) { res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end(); return; }
  const st = fs.statSync(f), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? ''), ct = f.endsWith('.mjs') ? 'application/javascript' : f.endsWith('.json') ? 'application/json' : 'application/octet-stream';
  if (m) {
    const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 });
    fs.createReadStream(f, { start: a, end: b }).pipe(res);
  } else { res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size }); fs.createReadStream(f).pipe(res); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480', '--enable-precise-memory-info', '--js-flags=--expose-gc'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [], pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) consoleErrors.push(m.text()); if (m.type() === 'log' && /^\[w2b\]/.test(m.text())) console.log(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
await page.addInitScript(() => {
  window.__wasm = 0;
  for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) { const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); }; }
  for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
});
await page.goto(`http://127.0.0.1:${server.address().port}/`);
await page.waitForFunction(() => window.__ready === true);

const r = await page.evaluate(async ({ SUITE, ROUNDS, NTOK, PHASES, hasPtq1, hasLora }) => {
  const P = new Set(PHASES), log = (...a) => console.log('[w2b]', ...a);
  const sha = async (ids) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new Uint32Array(ids)))].map((b) => b.toString(16).padStart(2, '0')).join('');
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : null; };
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const MB = (x) => +(x / 1e6).toFixed(1);
  const load = async (url, opts) => {
    if (window.gc) window.gc();
    const heapBase = performance.memory.usedJSHeapSize; let heapPeak = heapBase;
    const iv = setInterval(() => { heapPeak = Math.max(heapPeak, performance.memory.usedJSHeapSize); }, 2);
    const t0 = performance.now();
    let E;
    try { E = await window.__d.loadGguf(url, opts); } finally { clearInterval(iv); }
    const heapAfter = performance.memory.usedJSHeapSize; heapPeak = Math.max(heapPeak, heapAfter);
    return { E, loadMs: performance.now() - t0, heap: { baseMB: MB(heapBase), peakMB: MB(heapPeak), afterMB: MB(heapAfter), peakAboveBaseMB: MB(heapPeak - heapBase), gcAvailable: !!window.gc } };
  };
  const gen = async (E, ids, o = {}) => {
    E.lastEagleStats = null; // a plain request leaves the previous drafting request's statistics in place
    if (!o.keepGate && E.mtpAccGate) E.mtpAccGate.clear(); // every measured request starts with a clear acceptance gate (phase 6 tests the gate)
    const { keepGate, ...go } = o; o = go;
    const s0 = performance.now(); let tf = 0; const toks = [];
    for await (const c of E.generateIds(ids, { maxNewTokens: NTOK, ...o })) { if (!toks.length) tf = performance.now(); toks.push(c.token); }
    const te = performance.now();
    const st = o.drafter === 'mtp' ? E.lastEagleStats : null;
    if (o.drafter === 'mtp' && !st && !E.lastMtpGated) throw Error('drafter mtp ran without drafting statistics (it decoded plain)');
    return { toks, ttftMs: tf - s0, tokPerSec: toks.length > 1 ? ((toks.length - 1) * 1000) / (te - tf) : 0,
      mtp: st ? { passes: st.eaglePasses, drafted: st.eagleDrafted, accepted: st.eagleAccepted, accPerPass: st.eagleAccepted / Math.max(1, st.eaglePasses), tokensPerPass: st.tokens / Math.max(1, st.passes), kHist: st.kHist, batches: st.batches, noopRounds: st.noopRounds } : null,
      mtpInfo: o.drafter === 'mtp' ? E.lastMtpInfo : null, mtpGated: o.drafter === 'mtp' ? E.lastMtpGated : null };
  };
  const ids = (E, p) => E.tok.encodeChat(p.messages, { enableThinking: false });
  const out = { suite: SUITE.map((p) => ({ name: p.name, cat: p.cat })) };
  const errs = {};

  // 1. trunk exactness
  const plainSha = {};
  if (P.has('trunk')) {
    out.trunk = { files: {} };
    for (const [key, url] of [['pq2', '/pq2.gguf'], ...(hasPtq1 ? [['ptq1', '/ptq1.gguf']] : [])]) {
      const L = await load(url, { maxContext: 2048 });
      const rows = {};
      for (const p of SUITE) { L.E.reset(); const g = await gen(L.E, ids(L.E, p)); rows[p.name] = { sha: await sha(g.toks), n: g.toks.length }; }
      out.trunk.files[key] = { rows, loadMs: L.loadMs, tier: L.E.adapterInfo.tier, errors: L.E.deviceErrors() };
      errs[key] = L.E.deviceErrors();
      L.E.device.destroy();
      log('trunk', key, 'done');
    }
  }
  const M = await load('/mtp.gguf', { maxContext: 2048 });
  const E = M.E;
  out.mtpEngine = { loadMs: M.loadMs, heap: M.heap, tier: E.adapterInfo.tier, mtpHead: E.mtpHead, layers: E.cfg.layers, nextnLayers: E.ggufInfo?.nextnLayers ?? null, vram: E.vramReport ? E.vramReport() : null, defaultK: E.mtpDefaultDraft ?? null };
  for (const p of SUITE) {
    E.reset(); const g = await gen(E, ids(E, p));
    plainSha[p.name] = { sha: await sha(g.toks), n: g.toks.length, text: E.tok.decode(g.toks).slice(0, 240) };
  }
  out.mtpOff = plainSha;
  if (out.trunk) for (const [k, f] of Object.entries(out.trunk.files)) out.trunk[`${k}EqualsMtpOff`] = SUITE.every((p) => f.rows[p.name].sha === plainSha[p.name].sha);
  log('mtp off done');

  // 2. MTP exactness and acceptance
  if (P.has('mtp')) {
    out.mtp = [];
    for (const p of SUITE) {
      const row = { name: p.name, cat: p.cat, K: {} };
      for (const K of [1, 2, 3, 4, 'default']) {
        E.reset();
        const g = await gen(E, ids(E, p), K === 'default' ? { drafter: 'mtp' } : { drafter: 'mtp', draft: K });
        row.K[K] = { exact: (await sha(g.toks)) === plainSha[p.name].sha, n: g.toks.length, ...g.mtp, fallback: g.mtpInfo?.fallback ?? null };
      }
      out.mtp.push(row);
    }
    out.mtpAllExact = out.mtp.every((r) => Object.values(r.K).every((v) => v.exact));
    out.mtpMeans = Object.fromEntries([1, 2, 3, 4, 'default'].map((K) => [K, { accPerPass: mean(out.mtp.map((r) => r.K[K].accPerPass)), tokensPerPass: mean(out.mtp.map((r) => r.K[K].tokensPerPass)) }]));
    log('mtp exactness', out.mtpAllExact, JSON.stringify(out.mtpMeans));
  }

  // 3. interleaved A/B, MTP OFF vs MTP ON (default K)
  const ab = async (Eng, prompts, onOpts, rounds) => {
    const rows = [];
    for (const p of prompts) {
      const pid = ids(Eng, p), row = { name: p.name, cat: p.cat, off: [], on: [], onTokensPerPass: [], exact: true };
      Eng.reset(); await gen(Eng, pid, { maxNewTokens: 8 });
      for (let i = 0; i < rounds; i++) {
        for (const arm of i % 2 ? ['on', 'off'] : ['off', 'on']) {
          Eng.reset();
          const g = await gen(Eng, pid, arm === 'on' ? onOpts : {});
          row[arm].push(g.tokPerSec);
          if (arm === 'on') { if (g.mtp) { row.onTokensPerPass.push(g.mtp.tokensPerPass); row.onAccPerPass = g.mtp.accPerPass; } else row.gated = true; }
          const h = await sha(g.toks); row.sha ??= h; if (h !== row.sha) row.exact = false;
        }
      }
      row.offMedian = med(row.off); row.onMedian = med(row.on); row.paired = row.on.map((v, i) => v / row.off[i]); row.pairedMedian = med(row.paired);
      rows.push(row);
    }
    const cats = {};
    for (const r of rows) (cats[r.cat] ??= []).push(r);
    const byCat = Object.fromEntries(Object.entries(cats).map(([c, rs]) => [c, { offMedian: mean(rs.map((r) => r.offMedian)), onMedian: mean(rs.map((r) => r.onMedian)), speedupMedianOfPaired: med(rs.flatMap((r) => r.paired)), tokensPerPass: mean(rs.flatMap((r) => r.onTokensPerPass)) }]));
    return { rows, byCat, overall: { offMean: mean(rows.map((r) => r.offMedian)), onMean: mean(rows.map((r) => r.onMedian)), speedupMedianOfPaired: med(rows.flatMap((r) => r.paired)), speedupGeoMean: Math.exp(mean(rows.map((r) => Math.log(r.pairedMedian)))), allExact: rows.every((r) => r.exact) } };
  };
  if (P.has('ab')) { out.ab = await ab(E, SUITE, { drafter: 'mtp' }, ROUNDS); log('ab', JSON.stringify(out.ab.overall)); }

  // 4. component costs (recorded ops replayed back to back, interleaved per rep)
  if (P.has('cost')) {
    const d = E.device;
    const run = (ops, reps) => { const e = d.createCommandEncoder(); const p = e.beginComputePass(); for (let r = 0; r < reps; r++) for (const o of ops) { p.setPipeline(o.p); p.setBindGroup(0, o.bg); p.dispatchWorkgroups(...o.grid); } p.end(); d.queue.submit([e.finish()]); return d.queue.onSubmittedWorkDone(); };
    const time = async (ops, reps = 16) => { await run(ops, 2); const t0 = performance.now(); await run(ops, reps); return (performance.now() - t0) / reps; };
    const pid = ids(E, SUITE[0]);
    out.cost = {};
    for (const K of [1, 2, 3, 4]) {
      E.reset(); for await (const c of E.generateIds(pid, { maxNewTokens: 8 })) {} // records the plain step
      const stepOps = E.decodeOps;
      E.reset(); for await (const c of E.generateIds(pid, { maxNewTokens: 16, drafter: 'mtp', draft: K })) {}
      const g = E.gres, ch = E.mtpChain;
      const rec = { step: [], verify: [], sync: [], chain: [] };
      for (let rep = 0; rep < 6; rep++) { rec.step.push(await time(stepOps)); rec.verify.push(await time(g.verify[0])); rec.sync.push(await time(ch.ops.slice(0, ch.syncOps))); rec.chain.push(await time(ch.ops)); }
      const c = Object.fromEntries(Object.entries(rec).map(([k, v]) => [k, med(v)]));
      out.cost[K] = { stepMs: c.step, verifyMs: c.verify, syncMs: c.sync, draftChainMs: c.chain, draftMsPerStep: c.chain / K, verifySteps: c.verify / c.step, draftSteps: c.chain / c.step, raw: rec };
      E.reset();
    }
    log('cost', JSON.stringify(Object.fromEntries(Object.entries(out.cost).map(([k, v]) => [k, { step: +v.stepMs.toFixed(2), verify: +v.verifyMs.toFixed(2), chain: +v.draftChainMs.toFixed(2) }]))));
  }

  // 6. LoRA on the MTP engine
  if (P.has('lora') && hasLora) {
    const id = 'apply_10mod_r32';
    const info = await E.loadLoraAdapter(id, { adapterConfigUrl: '/lora/adapter_config.json', safetensorsUrl: '/lora/adapter_model.safetensors' });
    E.setActiveLora(id);
    const LP = SUITE.filter((p) => ['apply-form', 'apply-cover', 'json-resume', 'json-job'].includes(p.name));
    const rows = [];
    for (const p of LP) {
      E.reset(); const off = await gen(E, ids(E, p));
      const offSha = await sha(off.toks);
      const ks = {};
      for (const K of [1, 2, 'default']) { E.reset(); const g = await gen(E, ids(E, p), K === 'default' ? { drafter: 'mtp' } : { drafter: 'mtp', draft: K }); ks[K] = { exact: (await sha(g.toks)) === offSha, ...g.mtp }; }
      rows.push({ name: p.name, loraOffSha: offSha, differsFromBase: offSha !== plainSha[p.name].sha, K: ks });
    }
    const abL = await ab(E, LP, { drafter: 'mtp' }, ROUNDS);
    out.lora = { adapter: id, info: { r: info?.r ?? null, modules: info?.modules ?? null, params: info?.params ?? null, gpuBytes: info?.gpuBytes ?? null }, rows, ab: abL, allExact: rows.every((r) => Object.values(r.K).every((v) => v.exact)) && abL.overall.allExact };
    E.setActiveLora(null);
    E.reset(); const back = await gen(E, ids(E, SUITE[0]));
    out.lora.offAfterUnmountExact = (await sha(back.toks)) === plainSha[SUITE[0].name].sha;
    log('lora', out.lora.allExact, JSON.stringify(abL.overall));
  }
  // 6. acceptance gate (live): with ggufMtpMinAcc forced to 0.99 the first request drafts and records its accepted share, the next 8 decode plain
  // (lastMtpGated, tokens equal to MTP OFF), the 10th drafts again (re-probe). The gate state is cleared before and after.
  if (P.has('gate')) {
    const p = SUITE.find((x) => x.name === 'prose-story'), pid = ids(E, p), seq = [];
    E.mtpAccGate.clear(); E.opts.ggufMtpMinAcc = 0.99;
    try {
      for (let i = 0; i < 10; i++) {
        E.reset(); const g = await gen(E, pid, { drafter: 'mtp', keepGate: true, ...(i === 1 ? {} : { maxNewTokens: 48 }) });
        seq.push({ i, gated: E.lastMtpGated, accPerPass: g.mtp ? g.mtp.accPerPass : null, drafted: g.mtp ? g.mtp.drafted : 0, n: g.toks.length, sha: i === 1 ? await sha(g.toks) : null });
      }
    } finally { delete E.opts.ggufMtpMinAcc; E.mtpAccGate.clear(); }
    out.gate = { prompt: p.name, minAcc: 0.99, seq, works: !seq[0].gated && seq.slice(1, 9).every((x) => x.gated) && !seq[9].gated, gatedExact: seq[1].sha === plainSha[p.name].sha };
    log('gate', out.gate.works, out.gate.gatedExact);
  }
  errs.mtp = E.deviceErrors();
  out.mtpEngine.errorsEnd = E.deviceErrors();
  out.mtpEngine.verifyCalibration = E.verifyCalibration;
  out.mtpEngine.verifyCols = E.verifyCols;
  E.device.destroy();

  // 5. floor
  if (P.has('floor')) {
    const F = await load('/mtp.gguf', { maxContext: 2048, deviceLimits: 'floor' });
    const FP = SUITE.filter((p) => ['code-py', 'json-resume', 'rag-quote', 'prose-tech'].includes(p.name));
    // interleaved OFF / ON rounds on the floor engine, as in phase 3; every token stream must equal the fast tier's MTP OFF stream
    const abF = await ab(F.E, FP, { drafter: 'mtp' }, ROUNDS);
    const rows = abF.rows.map((r) => ({ ...r, offSha: r.sha, onSha: r.exact ? r.sha : null }));
    const lim = {}; for (const [k, v] of Object.entries(F.E.adapterInfo)) if (k.startsWith('limit.') || k === 'deviceLimits' || k === 'tier') lim[k] = v;
    out.floor = { loadMs: F.loadMs, heap: F.heap, limits: lim, mtpHead: F.E.mtpHead, verifyCols: F.E.verifyCols, verifyCalibration: F.E.verifyCalibration, rows, overall: abF.overall, exact: rows.every((r) => r.offSha === plainSha[r.name].sha && r.onSha === plainSha[r.name].sha), errors: F.E.deviceErrors() };
    errs.floor = F.E.deviceErrors();
    F.E.device.destroy();
    log('floor', out.floor.exact, JSON.stringify(out.floor.heap));
  }

  // 7. portable tiers
  if (P.has('portable')) {
    out.portable = {};
    for (const [tier, opts] of [['portable-wg-f16', { reduce: 'workgroup' }], ['portable-wg-f32', { reduce: 'workgroup', precision: 'f32' }]]) {
      const T = await load('/mtp.gguf', { maxContext: 2048, ...opts });
      const rows = [];
      for (const p of SUITE.filter((x) => ['code-py', 'json-job'].includes(x.name))) {
        T.E.reset(); const off = await gen(T.E, ids(T.E, p));
        T.E.reset(); const on = await gen(T.E, ids(T.E, p), { drafter: 'mtp' });
        rows.push({ name: p.name, offSha: await sha(off.toks), onSha: await sha(on.toks), equalsFastTier: (await sha(off.toks)) === plainSha[p.name].sha, offTokPerSec: off.tokPerSec, onTokPerSec: on.tokPerSec, mtpGated: on.mtpGated, ...(on.mtp ?? {}) });
      }
      out.portable[tier] = { tier: T.E.adapterInfo.tier, verifyCalibration: T.E.verifyCalibration, rows, mtpExact: rows.every((r) => r.offSha === r.onSha), errors: T.E.deviceErrors() };
      errs[tier] = T.E.deviceErrors();
      T.E.device.destroy();
      log('portable', tier, out.portable[tier].mtpExact);
    }
  }
  out.deviceErrors = errs;
  out.wasm = window.__wasm;
  return out;
}, { SUITE, ROUNDS, NTOK, PHASES: [...PHASES], hasPtq1: !!PTQ1, hasLora: ADAPTER !== '-' });

const files = { mtp: { name: path.basename(MTP), bytes: fs.statSync(MTP).size, sha256: sha256File(MTP) }, pq2: { name: path.basename(PQ2), bytes: fs.statSync(PQ2).size, sha256: sha256File(PQ2) } };
if (PTQ1) files.ptq1 = { name: path.basename(PTQ1), bytes: fs.statSync(PTQ1).size, sha256: sha256File(PTQ1) };
if (ADAPTER !== '-') files.adapter = { dir: path.basename(ADAPTER), sha256: sha256File(path.join(ADAPTER, 'adapter_model.safetensors')), bytes: fs.statSync(path.join(ADAPTER, 'adapter_model.safetensors')).size };
const devErr = Object.values(r.deviceErrors).reduce((a, e) => a + (e?.errors?.length ?? 0) + (e?.lostReason ? 1 : 0), 0);
const gates = {
  trunkExactVsPq2: r.trunk ? r.trunk.pq2EqualsMtpOff === true : null,
  trunkExactVsPtq1: r.trunk && r.trunk.files.ptq1 ? r.trunk.ptq1EqualsMtpOff === true : null,
  mtpExactAllRuns: (r.mtp ? r.mtpAllExact : true) && (r.ab ? r.ab.overall.allExact : true),
  floorExact: r.floor ? r.floor.exact : null,
  loraExact: r.lora ? r.lora.allExact && r.lora.offAfterUnmountExact : null,
  portableExact: r.portable ? Object.values(r.portable).every((t) => t.mtpExact) : null,
  fastTierDrafts: r.ab ? r.ab.rows.every((x) => !x.gated) : null,
  floorDrafts: r.floor ? r.floor.rows.every((x) => !x.gated) : null,
  acceptanceGate: r.gate ? r.gate.works && r.gate.gatedExact : null,
  portablePlain: r.portable ? Object.values(r.portable).every((t) => t.rows.every((x) => x.mtpGated)) : null,
  deviceErrors: devErr, consoleErrors: consoleErrors.length, pageErrors: pageErrors.length, wasmCalls: r.wasm,
};
const res = { when: hostStart.when, script: 'scripts/bench-wave2b-mtp-chrome.mjs', files, rounds: ROUNDS, maxNewTokens: NTOK, hostStart, hostEnd: host(), gates, ...r, consoleErrors, pageErrors };
fs.writeFileSync(OUT, JSON.stringify(res, null, 1) + '\n');
console.log('gates', JSON.stringify(gates));
if (r.ab) { for (const row of r.ab.rows) console.log(`ab ${row.name.padEnd(13)} off ${row.offMedian.toFixed(2)} on ${row.onMedian.toFixed(2)} paired ${row.pairedMedian.toFixed(3)} tok/pass ${(row.onTokensPerPass.reduce((a, b) => a + b, 0) / row.onTokensPerPass.length).toFixed(2)}${row.exact ? '' : ' DIFF'}`); console.log('ab overall', JSON.stringify(r.ab.overall)); console.log('ab byCat', JSON.stringify(r.ab.byCat)); }
if (r.mtpMeans) console.log('acceptance means', JSON.stringify(r.mtpMeans));
await browser.close();
server.close();
