// SPDX-License-Identifier: Apache-2.0
// Wave 2A in-page A/B on a real GGUF (Apple M1, Chrome, fast-sg32-f16): one engine built from a BEFORE source tree (a `git archive` of the commit before the
// change, unpacked) and one from this repo, loaded in ONE page, so background GPU / CPU load lands on both sides alike.
//   1. plain decode: ROUNDS rounds, each decodes NTOK greedy tokens on both engines (side order flipped every round); tok/s medians and the paired ratio.
//   2. verify cost: the same procedure on both engines (verifyDraftTokens at C = 2, 4, 8 and, where the engine allows it, 16, each timed pass right after a
//      burst of 6 pipelined plain steps), interleaved per round; a pass's cost in plain steps = the median of its pass / step ratios. The after engine's own calibrateVerify() is recorded too.
//   3. prompt lookup: the 4 prompts of the Fable audit (JSON extraction, typo fix, quote answer, free prose) at draft 0, 1, 3, 7 on both engines,
//      MAXTOK new tokens; tok/s, pass statistics, and the SHA-256 of the generated ids against the same engine's draft 0 run (plain greedy).
//   4. the 12 llama.cpp prompts (refs.json from scripts/make-llama-refs.mjs) at draft 0, 1, 3, 7, 15 on the after engine, its C = 2 gate forced open so every
//      draft count runs the multi-column verify: ids against llama.cpp and the SHA-256 against plain greedy.
// Counts WASM calls, Dawn / validation (engine deviceErrors), console and page errors.
//   node scripts/bench-wave2a-ab-chrome.mjs <model.gguf> <before-repo-dir> <refs.json|-> <out.json>
// Env: ROUNDS (default 6), NTOK (default 128), CAL_ROUNDS (default 4), MAXTOK (default 200), LOOKUP_REPS (default 3), SKIP_LOOKUP=1, SKIP_REFS=1, PLAYWRIGHT_PATH, CHROME_PATH.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execSync } from 'node:child_process';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const [MODEL, BEFORE, REFS, OUT] = process.argv.slice(2);
if (!MODEL || !fs.existsSync(MODEL) || !BEFORE || !fs.existsSync(path.join(BEFORE, 'src/decoder/index.ts')) || !OUT) { console.error('usage: node scripts/bench-wave2a-ab-chrome.mjs <model.gguf> <before-repo-dir> <refs.json|-> <out.json>'); process.exit(2); }
const REF = REFS && REFS !== '-' && process.env.SKIP_REFS !== '1' ? JSON.parse(fs.readFileSync(REFS, 'utf8')) : null;
const ROUNDS = Number(process.env.ROUNDS ?? 6), NTOK = Number(process.env.NTOK ?? 128), CAL_ROUNDS = Number(process.env.CAL_ROUNDS ?? 4), MAXTOK = Number(process.env.MAXTOK ?? 200), LOOKUP_REPS = Number(process.env.LOOKUP_REPS ?? 3);
const SIDES = ['before', 'after'];
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const host = () => ({ when: new Date().toISOString(), loadavg: os.loadavg().map((v) => Math.round(v * 100) / 100), llamaServer: sh('pgrep -fl "llama-server|llama-completion"').split('\n').filter(Boolean), runDev: sh('ps aux | grep run_dev | grep -v grep').split('\n').filter(Boolean).map((l) => l.split(/\s+/).slice(1, 4).join(' ')) });
const hostStart = host();
console.log('host', JSON.stringify(hostStart));
if (hostStart.llamaServer.length) { console.error('llama-server is running: stop it before Chrome timing'); process.exit(2); }

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'wave2a-ab-'));
for (const s of SIDES) await build({ entryPoints: [path.join(s === 'before' ? BEFORE : REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, s + '.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as before from '/before.mjs'; import * as after from '/after.mjs'; window.__d = { before, after }; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  const f = u === '/model.gguf' ? MODEL : u === '/before.mjs' || u === '/after.mjs' ? path.join(tmp, u.slice(1)) : null;
  if (!f) { res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end(); return; }
  const st = fs.statSync(f), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? ''), ct = f.endsWith('.mjs') ? 'application/javascript' : 'application/octet-stream';
  if (m) {
    const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 });
    fs.createReadStream(f, { start: a, end: b }).pipe(res);
  } else { res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size }); fs.createReadStream(f).pipe(res); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [], pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) consoleErrors.push(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
await page.addInitScript(() => {
  window.__wasm = 0;
  for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) { const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); }; }
  for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
});
await page.goto(`http://127.0.0.1:${server.address().port}/`);
await page.waitForFunction(() => window.__ready === true);

const RESUME = `Priya Raman is a senior data engineer with nine years of experience. She worked at Northwind Logistics from March 2019 to June 2024 as Lead Data Engineer, where she built a streaming pipeline on Apache Kafka and Apache Flink that processed 2.4 billion events per day. Before that she was a Data Engineer at Contoso Retail from July 2015 to February 2019. She holds a Master of Science in Computer Science from the University of Illinois Urbana-Champaign, awarded in 2015. Her email is priya.raman@example.com and her phone number is 312-555-0147. She is authorized to work in the United States and does not require visa sponsorship. Skills: Python, Scala, SQL, Apache Spark, Apache Kafka, Apache Flink, Airflow, dbt, Snowflake, Kubernetes, Terraform.`;
const TYPO = `Our team has shiped three major relases this quater. The first relase improved the checkout flow and reduced cart abandonment by twelve percent. The second relase added support for recuring payments, wich our enterprise customers had been requesting for more then a year. The third relase focused on performence: median page load time droped from 2.8 seconds to 1.1 seconds on mobile devices. We also migrated the billing service to the new event driven architecture, and the migration completed with out any customer facing downtime. Next quater we plan to expand in to two new markets and to hire four additional engineers for the platform team.`;
const LOOKUP = [
  { name: 'json', messages: [{ role: 'system', content: 'You extract structured data. Reply with one JSON object and nothing else.' }, { role: 'user', content: `Resume:\n${RESUME}\n\nReturn JSON with keys: full_name, email, phone, current_title, current_company, start_date, end_date, previous_company, degree, university, graduation_year, work_authorization, needs_sponsorship, skills (array).` }] },
  { name: 'typo-fix', messages: [{ role: 'user', content: `Fix the spelling and grammar mistakes in the text below. Return only the corrected text, with no other changes.\n\n${TYPO}` }] },
  { name: 'rag', messages: [{ role: 'user', content: `Passage:\n${RESUME}\n\nQuestion: Where did Priya work, in which roles and when, and what did she build? Answer in three sentences, quoting the passage wording as closely as you can.` }] },
  { name: 'prose', messages: [{ role: 'user', content: 'Write a short story of about 120 words about a lighthouse keeper who finds a message in a bottle.' }] },
];

const r = await page.evaluate(async ({ SIDES, ROUNDS, NTOK, CAL_ROUNDS, MAXTOK, LOOKUP_REPS, LOOKUP, REF, skipLookup }) => {
  const sha = async (ids) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new Uint32Array(ids)))].map((b) => b.toString(16).padStart(2, '0')).join('');
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : null; };
  const E = {}, load = {};
  for (const s of SIDES) { const t0 = performance.now(); E[s] = await window.__d[s].loadGguf('/model.gguf', { maxContext: 2048 }); load[s] = performance.now() - t0; }
  const out = { load, info: E.after.deviceInfo ? { tier: E.after.deviceInfo().tier ?? null } : null };
  const gen = async (eng, ids, n, o = {}) => {
    const s0 = performance.now(); let tf = 0; const toks = [];
    for await (const c of eng.generateIds(ids, { maxNewTokens: n, ...o })) { if (!toks.length) tf = performance.now(); toks.push(c.token); }
    const te = performance.now();
    return { toks, ttftMs: tf - s0, tokPerSec: toks.length > 1 ? ((toks.length - 1) * 1000) / (te - tf) : 0, stats: eng.lastStats ? JSON.parse(JSON.stringify(eng.lastStats)) : null };
  };
  const chatIds = (eng, messages) => { try { return eng.tok.encodeChat(messages, { enableThinking: false }); } catch { return eng.encodePrompt(messages); } };
  for (const s of SIDES) { E[s].reset(); await gen(E[s], E[s].tok.encodeRawPrompt('Say hi.'), 4); }
  // 1. plain decode
  const plainIds = chatIds(E.after, [{ role: 'user', content: 'Write a long story about a lighthouse keeper and a storm at sea.' }]);
  const dec = { before: [], after: [] }, same = {};
  for (let i = 0; i < ROUNDS; i++) for (const s of (i % 2 ? [...SIDES].reverse() : SIDES)) { E[s].reset(); const g = await gen(E[s], plainIds, NTOK); dec[s].push(g.tokPerSec); if (i === 0) same[s] = await sha(g.toks); }
  out.plain = { ntok: NTOK, rounds: ROUNDS, raw: dec, medianBefore: med(dec.before), medianAfter: med(dec.after), pairedRatios: dec.after.map((a, i) => a / dec.before[i]), pairedRatioMedian: med(dec.after.map((a, i) => a / dec.before[i])), sameTokensSha: same.before === same.after, sha: same };
  // 2. verify cost, the same procedure on both engines (calibrateVerify's, spelled out so the before engine runs it too)
  const calIds = E.after.tok.encodeRawPrompt('The quick brown fox jumps over the lazy dog, and the five boxing wizards jump quickly.');
  const maxC = { before: 8, after: E.after.verifyCols ?? 8 };
  const Cs = [2, 4, 8, 16];
  const cal = { before: { step: [], pass: {}, ratio: {} }, after: { step: [], pass: {}, ratio: {} } };
  // the engine's calibrateVerify procedure (Wave 2A): every timed pass paired with a burst of 6 pipelined plain steps just before it; cost = pass / step
  const calRound = async (eng, rec, cmax) => {
    eng.reset();
    const stepFrom = (id) => { const e = eng.device.createCommandEncoder(); if (id !== undefined) eng.device.queue.writeBuffer(eng.bufs.ids, 0, new Uint32Array([id])); eng.encodeStep(e); return eng.submitWithRead(e); };
    let last = calIds[0], k = 1;
    const burst = async () => {
      if (eng.pos + 8 + cmax >= eng.maxContext) { eng.reset(); last = calIds[0]; }
      let inflight = stepFrom(last); const reads = [];
      for (let i = 0; i < 6; i++) { const next = i < 5 ? stepFrom(undefined) : null; last = await inflight; reads.push(performance.now()); inflight = next; }
      return (reads[5] - reads[1]) / 4;
    };
    for (const C of Cs.filter((c) => c <= cmax)) {
      (rec.pass[C] ??= []); (rec.ratio[C] ??= []);
      for (let rep = 0; rep < 5; rep++) {
        const st = rep ? await burst() : 0;
        const d = Array.from({ length: C - 1 }, () => calIds[k++ % calIds.length]);
        const s0 = performance.now(); const v = await eng.verifyDraftTokens(last, d); const ms = performance.now() - s0;
        if (rep) { rec.pass[C].push(ms); rec.ratio[C].push(ms / st); rec.step.push(st); }
        last = v.tokens[v.tokens.length - 1];
      }
    }
    eng.reset();
  };
  for (let i = 0; i < CAL_ROUNDS; i++) for (const s of (i % 2 ? [...SIDES].reverse() : SIDES)) await calRound(E[s], cal[s], maxC[s]);
  out.verifyCost = {};
  for (const s of SIDES) { const st = med(cal[s].step); out.verifyCost[s] = { stepMs: st, passMs: Object.fromEntries(Object.entries(cal[s].pass).map(([C, a]) => [C, med(a)])), costSteps: Object.fromEntries(Object.entries(cal[s].ratio).map(([C, a]) => [C, med(a)])), raw: cal[s] }; }
  out.afterCalibration = E.after.calibrateVerify ? await E.after.calibrateVerify(true) : null;
  // 3. prompt lookup
  if (!skipLookup) {
    out.lookup = [];
    for (const p of LOOKUP) {
      const ids = chatIds(E.after, p.messages);
      const row = { name: p.name, promptTokens: ids.length, sides: {} };
      for (const s of SIDES) row.sides[s] = { variants: [] };
      for (const s of SIDES) row.sides[s].variants = [0, 1, 3, 7].map((draft) => ({ draft, runs: [], shas: [], stats: [] }));
      // LOOKUP_REPS rounds; inside a round every draft count runs on both engines, the side order flipping per draft and per round
      for (let rep = 0; rep < LOOKUP_REPS; rep++) for (const [di, draft] of [0, 1, 3, 7].entries()) for (const s of ((di + rep) % 2 ? [...SIDES].reverse() : SIDES)) {
        E[s].reset();
        const g = await gen(E[s], ids, MAXTOK, { draft });
        const v = row.sides[s].variants[di];
        v.runs.push(g.tokPerSec); v.shas.push(await sha(g.toks)); v.stats.push(g.stats); v.newTokens = g.toks.length;
        if (draft === 0 && rep === 0) v.text = E[s].tok.decode(g.toks).slice(0, 400);
      }
      for (const s of SIDES) {
        const v = row.sides[s].variants, p0 = v[0];
        for (const x of v) { x.tokPerSec = med(x.runs); x.sha = x.shas[0]; x.shaStableAcrossReps = x.shas.every((h) => h === x.sha); }
        for (const x of v) { x.equalToPlain = x.shas.every((h) => h === p0.sha); x.speedupVsPlain = x.tokPerSec / p0.tokPerSec; x.pairedSpeedups = x.runs.map((t, i) => t / p0.runs[i]); x.pairedSpeedupMedian = med(x.pairedSpeedups); }
      }
      row.plainShaBeforeEqualsAfter = row.sides.before.variants[0].sha === row.sides.after.variants[0].sha;
      // the after engine with its C = 2 gate forced open (what drafting costs or buys where the gate turns it off), draft 3 and 7
      if (E.after.verifyCalibration?.gated) {
        const keep = E.after.verifyCalibration;
        E.after.verifyCalibration = { ...keep, gated: false };
        row.afterUngated = [];
        for (const draft of [3, 7]) { E.after.reset(); const g = await gen(E.after, ids, MAXTOK, { draft }); row.afterUngated.push({ draft, newTokens: g.toks.length, tokPerSec: g.tokPerSec, sha: await sha(g.toks), equalToPlain: (await sha(g.toks)) === row.sides.after.variants[0].sha, speedupVsPlain: g.tokPerSec / row.sides.after.variants[0].tokPerSec, stats: g.stats }); }
        E.after.verifyCalibration = keep;
      }
      out.lookup.push(row);
    }
  }
  // 4. llama.cpp prompts on the after engine
  if (REF) {
    // the exactness run: the C = 2 gate is forced open so every draft count really runs the multi-column verify (up to 16 columns at draft 15)
    const keepCal = E.after.verifyCalibration;
    if (keepCal) E.after.verifyCalibration = { ...keepCal, gated: false };
    out.refsGateForcedOpen = !!keepCal;
    out.refs = [];
    for (const ref of REF) {
      const ids = E.after.tok.encode(ref.prompt);
      const row = { kind: ref.kind, promptIdsEqual: ids.length === ref.promptIds.length && ids.every((v, i) => v === ref.promptIds[i]), variants: [] };
      for (const draft of [0, 1, 3, 7, 15]) {
        E.after.reset();
        const g = await gen(E.after, ids, 64, { draft });
        let k = 0; while (k < ref.ids.length && k < g.toks.length && ref.ids[k] === g.toks[k]) k++;
        row.variants.push({ draft, exactVsLlama: k === ref.ids.length && g.toks.length === ref.ids.length, firstDiff: k, sha: await sha(g.toks), stats: g.stats });
      }
      for (const v of row.variants) v.equalToPlain = v.sha === row.variants[0].sha;
      out.refs.push(row);
    }
    E.after.verifyCalibration = keepCal;
  }
  out.deviceErrors = Object.fromEntries(SIDES.map((s) => [s, E[s].deviceErrors()]));
  out.wasm = window.__wasm;
  return out;
}, { SIDES, ROUNDS, NTOK, CAL_ROUNDS, MAXTOK, LOOKUP_REPS, LOOKUP, REF, skipLookup: process.env.SKIP_LOOKUP === '1' });
const res = { when: hostStart.when, model: path.basename(MODEL), modelBytes: fs.statSync(MODEL).size, before: path.resolve(BEFORE), hostStart, hostEnd: host(), ...r, consoleErrors, pageErrors };
fs.writeFileSync(OUT, JSON.stringify(res, null, 1) + '\n');
console.log('plain tok/s before', r.plain.medianBefore?.toFixed(2), 'after', r.plain.medianAfter?.toFixed(2), 'paired ratio', r.plain.pairedRatioMedian?.toFixed(3), 'same tokens', r.plain.sameTokensSha);
for (const s of SIDES) console.log('verify cost', s, 'step', r.verifyCost[s].stepMs?.toFixed(2), 'ms', JSON.stringify(Object.fromEntries(Object.entries(r.verifyCost[s].costSteps).map(([k, v]) => [k, +v.toFixed(2)]))));
if (r.afterCalibration) console.log('after calibrateVerify', JSON.stringify({ stepMs: r.afterCalibration.stepMs, cost: r.afterCalibration.cost.map((v) => +v.toFixed(2)), gated: r.afterCalibration.gated }));
for (const row of r.lookup ?? []) if (row.afterUngated) console.log(`lookup ${row.name.padEnd(8)} ungated ` + row.afterUngated.map((v) => `d${v.draft} ${v.tokPerSec.toFixed(1)} (${v.speedupVsPlain.toFixed(2)}x${v.equalToPlain ? '' : ' DIFF'}) acc ${v.stats ? v.stats.accepted + '/' + v.stats.drafted : '-'}`).join('  '));
for (const row of r.lookup ?? []) for (const s of SIDES) console.log(`lookup ${row.name.padEnd(8)} ${s.padEnd(6)} ` + row.sides[s].variants.map((v) => `d${v.draft} ${v.tokPerSec.toFixed(1)} (${v.speedupVsPlain.toFixed(2)}x${v.equalToPlain ? '' : ' DIFF'})`).join('  '));
if (r.refs) console.log('llama refs: exact at draft 0', r.refs.filter((x) => x.variants[0].exactVsLlama).length, '/', r.refs.length, '| all drafts equal plain', r.refs.every((x) => x.variants.every((v) => v.equalToPlain)));
console.log('errors: device', JSON.stringify(r.deviceErrors), 'wasm', r.wasm, 'console', consoleErrors.length, 'page', pageErrors.length);
await browser.close();
server.close();
