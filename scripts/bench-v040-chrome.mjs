// SPDX-License-Identifier: Apache-2.0
// v0.4 live gates in Chrome (Apple M1): persistent prefix state (warm / exportPrefix / OPFS / importPrefix) and generateMany (N streams, one batched
// trunk pass a step, per-column LoRA) on Ternary-Bonsai-2 GGUFs. Each phase runs in its own browser page and writes its own JSON receipt; every
// timing comparison is interleaved inside one page (order flipped every round), so outside GPU / CPU load lands on both arms alike.
//   smoke   2B: generateMany N = 2, 4 against solo runs (fast sanity before the long phases).
//   prefix  4B PTQ1_0, ~1,400-token Apply resume prefix: cold prefill vs export, OPFS write / read, import (interleaved rounds); 12 prompts: 64-token SHA-256 of
//           the reply after exportPrefix -> OPFS -> importPrefix into a second, freshly loaded engine vs the live prefill; tamper / wrong tier (a floor
//           engine's blob) / wrong adapter / wrong model (a 2B engine) refusals.
//   floor   4B PTQ1_0 with deviceLimits 'floor': the same export / OPFS / import round trip and 12 / 12 parity, generateMany N = 4 exactness, 0 errors.
//   many2b, many4b  interleaved A/B: N sequential solo runs (each reusing the warm prefix slot) vs generateMany(N), N = 2, 4, 8; every stream's SHA-256 vs its solo run.
//   lora    4B: one batch of Base + Apply + DOM-PI streams (per-column adapters) vs the three solo runs, SHA-256 bit-exact; timing.
//   e2e     4B + Apply adapter: importPrefix (from OPFS) + generateFields (6 fields) vs the old cold sequential paths, wall clock, interleaved.
// Counts WASM calls, device (Dawn / validation) errors, console and page errors; records os.loadavg() and that llama-server is not running.
//   node scripts/bench-v040-chrome.mjs <M2B.gguf> <B4_PTQ1.gguf> <apply-adapter-dir> <dompi-adapter-dir> <out-dir>
// Env: PHASES (default smoke,prefix,floor,many2b,many4b,lora,e2e), ROUNDS (default 3), NTOK (default 64), PLAYWRIGHT_PATH, CHROME_PATH.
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
const [M2B, B4, APPLY, DOMPI, OUTDIR] = process.argv.slice(2);
if (![M2B, B4].every((f) => f && fs.existsSync(f)) || ![APPLY, DOMPI].every((d) => d && fs.existsSync(path.join(d, 'adapter_model.safetensors'))) || !OUTDIR) {
  console.error('usage: node scripts/bench-v040-chrome.mjs <M2B.gguf> <B4_PTQ1.gguf> <apply-adapter-dir> <dompi-adapter-dir> <out-dir>'); process.exit(2);
}
fs.mkdirSync(OUTDIR, { recursive: true });
const ROUNDS = Number(process.env.ROUNDS ?? 3), NTOK = Number(process.env.NTOK ?? 64);
const PHASES = (process.env.PHASES ?? 'smoke,prefix,floor,many2b,many4b,lora,e2e').split(',').filter(Boolean);
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const host = () => ({ when: new Date().toISOString(), loadavg: os.loadavg().map((v) => Math.round(v * 100) / 100), swap: sh('sysctl -n vm.swapusage'), memFreePct: sh('memory_pressure | tail -1'), llamaServer: sh('pgrep -fl "llama-server|llama-completion"').split('\n').filter(Boolean),
  otherGpuJobs: sh('ps aux | grep -E "run_p[0-9]|run_dev|run_locked|run_phase|zero.backprop|mps" | grep -v grep').split('\n').filter(Boolean).map((l) => l.split(/\s+/).slice(1, 4).join(' ') + ' ' + l.split(/\s+/).slice(10, 14).join(' ')) });
const sha256File = (f) => { const h = crypto.createHash('sha256'); const fd = fs.openSync(f, 'r'); const b = Buffer.alloc(16 << 20); let n; while ((n = fs.readSync(fd, b, 0, b.length)) > 0) h.update(b.subarray(0, n)); fs.closeSync(fd); return h.digest('hex'); };

// ------------------------------------------------------------------------------------------------ prompts (fictional candidate)
const RESUME = [
  'Priya Raman',
  'Senior Data Engineer | Chicago, Illinois | priya.raman@example.com | 312-555-0147 | linkedin.com/in/priya-raman-data',
  'Authorized to work in the United States. Does not require visa sponsorship now or in the future. Open to hybrid or remote roles.',
  'SUMMARY',
  'Data engineer with nine years of experience building streaming and batch pipelines for logistics and retail. Led teams of up to six engineers. Known for turning slow nightly batch jobs into real time services, for careful cost control on cloud warehouses, and for clear runbooks that let on-call engineers fix problems without paging the author. Comfortable presenting results to executives, writing design documents and reviewing code in Python, Scala and Go.',
  'EXPERIENCE',
  'Northwind Logistics, Chicago, Illinois. Lead Data Engineer, March 2019 to June 2024.',
  '- Designed and built a streaming pipeline on Apache Kafka and Apache Flink that processed 2.4 billion shipment events per day with an end to end latency under four seconds at the 99th percentile.',
  '- Replaced a nightly Hadoop batch with incremental dbt models on Snowflake, cutting warehouse spend by 38 percent (about $410,000 a year) while making the delivery ETA dashboard refresh every five minutes instead of once a day.',
  '- Led a team of six engineers across two time zones; ran weekly design reviews, wrote the on-call handbook and reduced pages per week from 23 to 4 over two quarters.',
  '- Built a feature store for the route optimization models (Python, Redis, Feast) serving 18,000 requests per second; partnered with data scientists to cut model training data preparation from three days to four hours.',
  '- Migrated 140 Airflow DAGs from a self managed cluster to Kubernetes with Terraform, with zero missed service level agreements during the cutover.',
  '- Introduced data contracts and schema checks at ingestion, which caught 312 breaking upstream changes before they reached production tables in the first year.',
  'Contoso Retail, Evanston, Illinois. Data Engineer, July 2015 to February 2019.',
  '- Owned the point of sale ingestion for 1,100 stores: Python and Scala Spark jobs on AWS EMR that loaded 600 million transactions a month into Redshift.',
  '- Built the inventory anomaly alerts used by regional managers; the alerts found $2.1 million of shrinkage in the first year.',
  '- Wrote the company SQL style guide and taught a ten week internal SQL course to 85 analysts.',
  '- Automated the monthly finance close extracts, saving the finance team about 60 hours each month.',
  'Tailspin Health, Chicago, Illinois. Contract Data Engineer (part time, alongside Northwind), January 2022 to December 2022.',
  '- Built a HIPAA compliant ingestion path for clinic scheduling data with Debezium change data capture from PostgreSQL into Kafka, encrypted at rest and in transit.',
  '- Wrote the dbt models and Great Expectations suites behind the no-show prediction dashboard used by 40 clinics; the dashboard cut missed appointments by 11 percent.',
  '- Set up cost alerts and query tagging on BigQuery, bringing the monthly bill from $9,800 to $5,100 without removing any report.',
  'Woodgrove Bank, Chicago, Illinois. Data Engineering Consultant (through Fabrikam Analytics), September 2014 to June 2015.',
  '- Rebuilt the fraud team daily feature extracts in Spark; jobs that ran for seven hours finished in 50 minutes.',
  '- Documented 220 source tables and their owners in the first data catalog the bank used.',
  '- Paired with the risk analysts to move eleven spreadsheet reports into scheduled SQL views with tests, so the weekly credit exposure pack no longer depended on one analyst being in the office.',
  'Fabrikam Analytics, Champaign, Illinois. Data Engineering Intern, May 2014 to August 2014.',
  '- Built a Python tool that cleaned and deduplicated customer records for three retail clients; reduced duplicate rate from 9 percent to under 1 percent.',
  'EDUCATION',
  'University of Illinois Urbana-Champaign. Master of Science in Computer Science, May 2015. Thesis: incremental view maintenance for streaming joins. GPA 3.9.',
  'University of Illinois Urbana-Champaign. Bachelor of Science in Statistics, May 2013. Minor in Computer Science.',
  'CERTIFICATIONS',
  'AWS Certified Data Analytics Specialty (2021). Snowflake SnowPro Core (2022). Certified Kubernetes Application Developer (2023).',
  'SKILLS',
  'Languages: Python, Scala, SQL, Go (working knowledge), Bash. Streaming: Apache Kafka, Apache Flink, Kafka Streams, Debezium. Batch and warehouse: Apache Spark, dbt, Snowflake, Redshift, BigQuery, Airflow, Dagster. Infrastructure: Kubernetes, Terraform, Docker, AWS (EMR, MSK, S3, Glue, Lambda), GCP basics. Practices: data contracts, data quality testing with Great Expectations, cost monitoring, incident reviews, mentoring.',
  'PROJECTS AND SPEAKING',
  '- Speaker, Flink Forward 2023: "Exactly once at 2 billion events a day without losing sleep."',
  '- Maintainer of an open source dbt package for shipment event modeling, 1,400 GitHub stars.',
  '- Volunteer data mentor for Chicago Women in Tech, 2020 to present, mentoring eleven early career engineers.',
  'REFERENCES',
  'Available on request. Former manager: Dana Whitfield, VP Data, Northwind Logistics.',
].join('\n');
const JOB = `Acme Robotics is hiring a Senior Backend Engineer in Austin, Texas (hybrid, three days in office). You will design and run the services behind our warehouse robot fleet: a Go and PostgreSQL control plane, a Kafka event bus and a gRPC API used by 4,000 robots. Requirements: 6+ years of backend experience, strong Go or Rust, production PostgreSQL, Kubernetes on AWS. Nice to have: robotics or IoT telemetry, Terraform. Salary range $165,000 to $195,000 plus equity. Visa sponsorship is available for this role.`;
const SYS = 'You are YouxAI Apply, an assistant that helps a job seeker fill out applications. Use only facts from the resume and the job post. Write in the first person as the candidate, plainly and specifically.';
const CONTEXT = `Resume:\n${RESUME}\n\nJob post:\n${JOB}`;
const QUESTIONS = [
  'Why are you interested in this role at Acme Robotics? Answer in about 80 words.',
  'Describe your most relevant experience for this position.',
  'Tell us about a time you led a team through a difficult migration.',
  'What is your experience with Kafka and event driven systems?',
  'Describe a project where you reduced cloud costs. What did you do?',
  'How would you approach on-call and incident response for a robot fleet?',
  'What salary are you expecting, and why? Keep it short and polite.',
  'Write a three sentence cover letter opening for this application.',
  'What is a weakness you are working on, and how?',
  'Summarize your education and certifications for the application form.',
  'Explain a data quality problem you solved and its impact.',
  'Why should we hire you over other candidates? Answer in five bullet points.',
];
const FIELDS = [
  { key: 'full_name', prompt: "the candidate's full name" },
  { key: 'email', prompt: "the candidate's email address" },
  { key: 'phone', prompt: "the candidate's phone number" },
  { key: 'years_experience', prompt: 'total years of professional experience', type: 'integer' },
  { key: 'requires_sponsorship', prompt: 'whether the candidate requires visa sponsorship', type: 'boolean' },
  { key: 'current_title', prompt: "the candidate's most recent job title" },
];
const FILES = { m2b: M2B, b4: B4 };

const hostStart = host();
console.log('host', JSON.stringify(hostStart));
if (hostStart.llamaServer.length) { console.error('llama-server is running: stop it before Chrome timing'); process.exit(2); }
const fileInfo = {
  m2b: { name: path.basename(M2B), bytes: fs.statSync(M2B).size, sha256: sha256File(M2B) },
  b4: { name: path.basename(B4), bytes: fs.statSync(B4).size, sha256: sha256File(B4) },
  apply: { dir: path.basename(APPLY), bytes: fs.statSync(path.join(APPLY, 'adapter_model.safetensors')).size, sha256: sha256File(path.join(APPLY, 'adapter_model.safetensors')) },
  dompi: { dir: path.basename(DOMPI), bytes: fs.statSync(path.join(DOMPI, 'adapter_model.safetensors')).size, sha256: sha256File(path.join(DOMPI, 'adapter_model.safetensors')) },
};
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'v040-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'eng.mjs'), logLevel: 'warning' });
const gitHead = sh(`git -C "${REPO}" rev-parse HEAD`), gitDirty = sh(`git -C "${REPO}" status --porcelain`).split('\n').filter(Boolean).length;
const html = `<!doctype html><html><body><script type="module">import * as d from '/eng.mjs'; window.__d = d; window.__ready = true;</script></body></html>`;
const SERVE = { '/eng.mjs': path.join(tmp, 'eng.mjs'), '/m2b.gguf': M2B, '/b4.gguf': B4 };
for (const [k, d] of [['apply', APPLY], ['dompi', DOMPI]]) for (const f of ['adapter_config.json', 'adapter_model.safetensors']) SERVE[`/${k}/${f}`] = path.join(d, f);
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  const f = SERVE[u];
  if (!f) { res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end(); return; }
  const st = fs.statSync(f), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? ''), ct = f.endsWith('.mjs') ? 'application/javascript' : f.endsWith('.json') ? 'application/json' : 'application/octet-stream';
  if (m) {
    const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 });
    fs.createReadStream(f, { start: a, end: b }).pipe(res);
  } else { res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size }); fs.createReadStream(f).pipe(res); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

// ------------------------------------------------------------------------------------------------ the page side (one function, dispatched by phase)
async function pagePhase({ phase, ROUNDS, NTOK, QUESTIONS, FIELDS, SYS, CONTEXT }) {
  const D = window.__d, log = (...a) => console.log('[v040]', ...a);
  const sha = async (ids) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new Uint32Array(ids)))].map((b) => b.toString(16).padStart(2, '0')).join('');
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : null; };
  const r3 = (x) => (x === null || x === undefined ? x : Math.round(x * 1000) / 1000);
  const now = () => performance.now();
  const errs = {};
  const loaded = [];
  const load = async (key, opts = {}) => {
    const t0 = now();
    const E = await D.loadGguf(`/${key}.gguf`, { maxContext: 2048, prefixCache: { maxSlots: 4, maxBytes: (phase === 'prefix' || phase === 'floor' ? 768 : 384) * 1024 * 1024 }, ...opts });
    loaded.push([`${key}${opts.deviceLimits ? '-' + opts.deviceLimits : ''}${opts.reduce ? '-' + opts.reduce : ''}#${loaded.length}`, E]);
    return { E, loadMs: now() - t0 };
  };
  const done = (E) => { for (const [k, e] of loaded) if (e === E) errs[k] = E.deviceErrors(); E.device.destroy(); };
  const msgs = (q) => [{ role: 'system', content: SYS }, { role: 'user', content: `${CONTEXT}\n\nQuestion: ${q}` }];
  const prompts = (E) => { const full = QUESTIONS.map((q) => E.tok.encodeChat(msgs(q))); const { prefix, suffixes } = D.splitSharedPrefix(full); return { full, prefix, suffixes }; };
  const solo = async (E, ids, n = NTOK) => {
    const t0 = now(); let tf = 0; const toks = [];
    for await (const c of E.generateIds(ids, { maxNewTokens: n, savePrefix: false })) { if (!toks.length) tf = now(); toks.push(c.token); }
    const t1 = now();
    return { toks, ms: t1 - t0, ttftMs: tf - t0, reused: E.lastReusedTokens, stop: E.lastStopReason };
  };
  const expectErr = async (fn, code) => { try { await fn(); return { code: null, ok: false }; } catch (e) { return { code: e?.code ?? null, name: e?.name, message: String(e?.message ?? e).slice(0, 200), ok: e?.code === code }; } };
  const tierOf = (E) => ({ tier: E.adapterInfo.tier, tierName: E.tierName, deviceLimits: E.adapterInfo.deviceLimits, maxBinding: E.adapterInfo['limit.maxStorageBufferBindingSize'] });
  const out = { phase };

  /** generateMany vs N sequential solo runs on one engine (prefix warm in a slot first), interleaved rounds. */
  const manyAB = async (E, P, Ns) => {
    const warm = await E.warm(P.prefix, { pinPrefix: true });
    out.warm = { tokens: warm.tokens, source: warm.source, ms: r3(warm.ms), slotId: warm.slotId };
    // compile warm-up: one solo and one batch of every N (not timed)
    await solo(E, P.full[0], 8);
    for (const N of Ns) await E.generateMany(P.prefix, P.suffixes.slice(0, N).map((s) => ({ suffix: s })), { maxNewTokens: 8 });
    const soloSha = {}, rows = [];
    for (let round = 0; round < ROUNDS; round++) {
      for (const N of Ns) {
        const order = (round + N) % 2 === 0 ? ['seq', 'batch'] : ['batch', 'seq'];
        const row = { round, N, order: order.join(',') };
        for (const arm of order) {
          if (arm === 'seq') {
            const t0 = now(); let tokens = 0; const shas = [];
            for (let i = 0; i < N; i++) { const g = await solo(E, P.full[i]); tokens += g.toks.length; const h = await sha(g.toks); shas.push(h); soloSha[i] = soloSha[i] ?? h; if (soloSha[i] !== h) row.soloUnstable = true; if (g.reused !== P.prefix.length) row.soloReuseMiss = (row.soloReuseMiss ?? 0) + 1; }
            const ms = now() - t0;
            Object.assign(row, { seqMs: r3(ms), seqTokens: tokens, seqTokPerSec: r3(tokens / ms * 1000) });
          } else {
            const r = await E.generateMany(P.prefix, P.suffixes.slice(0, N).map((s) => ({ suffix: s })), { maxNewTokens: NTOK });
            const shas = await Promise.all(r.streams.map((s) => sha(s.tokens)));
            Object.assign(row, { batchMs: r3(r.metrics.totalMs), batchTokens: r.metrics.totalTokens, batchTokPerSec: r3(r.metrics.aggregateTokPerSec), batchDecodeTokPerSec: r3(r.metrics.decodeTokPerSec),
              prefixMs: r3(r.metrics.prefixMs), forkMs: r3(r.metrics.forkMs), decodeMs: r3(r.metrics.decodeMs), steps: r.metrics.steps, columnSteps: r.metrics.columnSteps, compactions: r.metrics.compactions,
              prefixSource: r.metrics.prefixSource, streamMiB: r3(r.metrics.streamBytes / 2 ** 20), batchShas: shas, finish: r.streams.map((s) => s.finishReason) });
          }
        }
        row.speedup = r3(row.batchTokPerSec / row.seqTokPerSec);
        rows.push(row);
        log(`round ${round} N=${N} seq ${row.seqTokPerSec} tok/s batch ${row.batchTokPerSec} tok/s x${row.speedup}`);
      }
    }
    const byN = {};
    for (const N of Ns) {
      const rs = rows.filter((x) => x.N === N);
      const exact = rs.every((x) => x.batchShas.every((h, i) => h === soloSha[i]));
      byN[N] = { seqTokPerSecMedian: r3(med(rs.map((x) => x.seqTokPerSec))), batchTokPerSecMedian: r3(med(rs.map((x) => x.batchTokPerSec))), speedupMedian: r3(med(rs.map((x) => x.speedup))),
        speedups: rs.map((x) => x.speedup), exactStreams: `${rs[0].batchShas.filter((h, i) => h === soloSha[i]).length}/${N}`, exactAllRounds: exact, soloStable: rs.every((x) => !x.soloUnstable), soloReusedPrefixEveryRun: rs.every((x) => !x.soloReuseMiss) };
    }
    // colGroup A/B at N = 8 (batch only, interleaved): one C = 8 GEMV per matmul against two C = 4; both must give the solo ids
    const cg = [];
    for (let round = 0; round < ROUNDS; round++) {
      for (const g of round % 2 ? [4, 8] : [8, 4]) {
        const r = await E.generateMany(P.prefix, P.suffixes.slice(0, 8).map((s) => ({ suffix: s })), { maxNewTokens: NTOK, colGroup: g });
        const shas = await Promise.all(r.streams.map((s) => sha(s.tokens)));
        cg.push({ round, colGroup: g, stepMs: r3(r.metrics.decodeMs / r.metrics.steps), decodeTokPerSec: r3(r.metrics.decodeTokPerSec), aggregateTokPerSec: r3(r.metrics.aggregateTokPerSec), exact: shas.every((h, i) => h === soloSha[i]) });
      }
    }
    const colGroup = Object.fromEntries([4, 8].map((g) => [g, { stepMsMedian: r3(med(cg.filter((x) => x.colGroup === g).map((x) => x.stepMs))), exactAll: cg.filter((x) => x.colGroup === g).every((x) => x.exact) }]));
    log('colGroup', JSON.stringify(colGroup));
    return { prefixTokens: P.prefix.length, suffixTokens: P.suffixes.map((s) => s.length), soloSha, rows, byN, colGroupRows: cg, colGroup };
  };

  if (phase === 'smoke') {
    const { E, loadMs } = await load('m2b');
    const P = prompts(E);
    out.tier = tierOf(E); out.loadMs = r3(loadMs); out.prefixTokens = P.prefix.length;
    await E.warm(P.prefix);
    const rows = [];
    for (const N of [1, 2, 4]) {
      const r = await E.generateMany(P.prefix, P.suffixes.slice(0, N).map((s) => ({ suffix: s })), { maxNewTokens: 24 });
      for (let i = 0; i < N; i++) {
        const g = await solo(E, P.full[i], 24);
        rows.push({ N, i, solo: await sha(g.toks), batch: await sha(r.streams[i].tokens), equal: (await sha(g.toks)) === (await sha(r.streams[i].tokens)), soloText: E.tok.decode(g.toks).slice(0, 80), batchText: r.streams[i].text.slice(0, 80), soloN: g.toks.length, batchN: r.streams[i].tokens.length, reused: g.reused });
      }
      log('smoke N', N, rows.filter((x) => x.N === N).map((x) => x.equal).join(','), JSON.stringify(r.metrics));
    }
    out.rows = rows; out.exact = rows.every((x) => x.equal);
    done(E);
  }

  if (phase === 'prefix') {
    const A = await load('b4');
    const P = prompts(A.E);
    out.tier = tierOf(A.E); out.loadMs = r3(A.loadMs); out.prefixTokens = P.prefix.length; out.suffixTokens = P.suffixes.map((s) => s.length);
    out.modelFingerprint = await A.E.modelFingerprint(); out.kernelBuildHash = await A.E.kernelBuildHash();
    // compile warm-up (not timed): a short prefill and decode, an export and an import of a short prefix
    await solo(A.E, P.full[0].slice(0, 64), 4);
    { const b = await A.E.exportPrefix(P.prefix.slice(0, 80)); A.E.reset(); await A.E.importPrefix(b, { savePrefix: false }); }
    A.E.reset(); A.E.clearPrefixCache();
    const w0 = await A.E.warm(P.prefix, { savePrefix: false });
    let blob = await A.E.exportPrefix();
    out.blobBytes = blob.length; out.blobMB = r3(blob.length / 1e6);
    const hdr = D.decodePrefixState(blob).header;
    out.header = { tokens: hdr.tokens, fingerprint: hdr.fingerprint, payloadBytes: hdr.payloadBytes, payloadSha256: hdr.payloadSha256, tier: hdr.tier, loraId: hdr.loraId };
    out.opfs = { available: D.hasOpfs() };
    // interleaved timing rounds: cold prefill (warm, no slot) vs export, OPFS write, OPFS read, import (no slot) and import (with the slot save)
    const rounds = [];
    for (let round = 0; round < ROUNDS + 2; round++) {
      const row = { round };
      const arms = round % 2 ? ['import', 'cold'] : ['cold', 'import'];
      for (const arm of arms) {
        if (arm === 'cold') {
          A.E.reset(); A.E.clearPrefixCache();
          const w = await A.E.warm(P.prefix, { savePrefix: false });
          row.coldPrefillMs = r3(w.ms); row.coldSource = w.source;
          const t0 = now(); blob = await A.E.exportPrefix(); row.exportMs = r3(now() - t0);
          const t1 = now(); await D.savePrefixToOpfs('v040-apply-resume', blob); row.opfsWriteMs = r3(now() - t1);
        } else {
          const t1 = now(); const b = await D.loadPrefixFromOpfs('v040-apply-resume'); row.opfsReadMs = r3(now() - t1);
          if (!b) throw Error('OPFS read returned nothing');
          A.E.reset(); A.E.clearPrefixCache();
          const i1 = await A.E.importPrefix(b, { savePrefix: false }); row.importMs = r3(i1.ms);
          A.E.reset(); A.E.clearPrefixCache();
          const i2 = await A.E.importPrefix(b); row.importWithSlotMs = r3(i2.ms); row.importSlot = i2.slotId;
          A.E.reset(); A.E.clearPrefixCache();
          const i3 = await A.E.importPrefix(b, { savePrefix: false, verifyPayload: false }); row.importNoPayloadHashMs = r3(i3.ms);
          row.opfsPlusImportMs = r3(row.opfsReadMs + row.importMs);
        }
      }
      rounds.push(row);
      log('prefix round', JSON.stringify(row));
    }
    const timed = rounds.slice(2); // the first two rounds warm OPFS and the allocator
    out.rounds = rounds;
    out.medians = Object.fromEntries(['coldPrefillMs', 'exportMs', 'opfsWriteMs', 'opfsReadMs', 'importMs', 'importWithSlotMs', 'importNoPayloadHashMs', 'opfsPlusImportMs'].map((k) => [k, r3(med(timed.map((x) => x[k])))]));
    out.importSpeedupVsColdPrefill = r3(out.medians.coldPrefillMs / out.medians.importMs);
    // parity: 12 prompts, 64 tokens. Live: the prefix prefilled live then the prompt (its suffix prefilled after the live prefix). Imported: a second,
    // freshly loaded engine that only importPrefix'ed the OPFS blob. Cold: the whole prompt prefilled from position 0 (informative).
    const blobOpfs = await D.loadPrefixFromOpfs('v040-apply-resume');
    const B = await load('b4');
    out.engineBLoadMs = r3(B.loadMs);
    const parity = [];
    for (let i = 0; i < QUESTIONS.length; i++) {
      A.E.reset(); A.E.clearPrefixCache(); await A.E.warm(P.prefix, { savePrefix: false });
      const live = await solo(A.E, P.full[i]);
      B.E.reset(); B.E.clearPrefixCache(); await B.E.importPrefix(blobOpfs, { savePrefix: false });
      const imp = await solo(B.E, P.full[i]);
      A.E.reset(); A.E.clearPrefixCache();
      const cold = await solo(A.E, P.full[i]);
      const [hl, hi, hc] = [await sha(live.toks), await sha(imp.toks), await sha(cold.toks)];
      parity.push({ i, live: hl, imported: hi, cold: hc, equal: hl === hi, coldEqual: hc === hl, n: live.toks.length, liveReused: live.reused, importedReused: imp.reused, text: B.E.tok.decode(imp.toks).slice(0, 100) });
      log('parity', i, hl === hi, hc === hl);
    }
    out.parity = parity; out.parityCount = `${parity.filter((x) => x.equal).length}/${parity.length}`; out.coldParityCount = `${parity.filter((x) => x.coldEqual).length}/${parity.length}`;
    // the imported state is byte-identical: re-export from B equals A's payload
    B.E.reset(); B.E.clearPrefixCache(); await B.E.importPrefix(blobOpfs, { savePrefix: false });
    const re = D.decodePrefixState(await B.E.exportPrefix()).header;
    out.reexportPayloadIdentical = re.payloadSha256 === D.decodePrefixState(blobOpfs).header.payloadSha256 && re.fingerprint === D.decodePrefixState(blobOpfs).header.fingerprint;
    // refusals
    const guards = {};
    const flip = blobOpfs.slice(); flip[flip.length - 1000] ^= 0x10;
    guards.tamperedPayload = await expectErr(() => B.E.importPrefix(flip), 'TAMPERED');
    const idEdit = blobOpfs.slice(); const d0 = D.decodePrefixState(blobOpfs); new DataView(idEdit.buffer).setUint32(d0.payload.byteOffset - 4, (d0.ids[d0.ids.length - 1] + 1) % 248320, true);
    guards.tamperedTokenId = await expectErr(() => B.E.importPrefix(idEdit), 'FINGERPRINT_MISMATCH');
    guards.truncated = await expectErr(() => B.E.importPrefix(blobOpfs.subarray(0, blobOpfs.length - 4)), 'BOUNDS');
    await B.E.loadLoraAdapter('apply', { adapterConfigUrl: '/apply/adapter_config.json', safetensorsUrl: '/apply/adapter_model.safetensors' });
    B.E.setActiveLora('apply');
    guards.baseBlobIntoAdapter = await expectErr(() => B.E.importPrefix(blobOpfs), 'ADAPTER_MISMATCH');
    const applyBlob = await B.E.exportPrefix(P.prefix.slice(0, 200));
    B.E.setActiveLora(null);
    guards.adapterBlobIntoBase = await expectErr(() => B.E.importPrefix(applyBlob), 'ADAPTER_MISMATCH');
    done(B.E);
    const F = await load('b4', { deviceLimits: 'floor' });
    const floorBlob = await F.E.exportPrefix(P.prefix.slice(0, 200));
    out.floorTierName = F.E.tierName;
    guards.floorBlobIntoAdapterEngine = await expectErr(() => A.E.importPrefix(floorBlob), 'TIER_MISMATCH');
    const aShort = await A.E.exportPrefix(P.prefix.slice(0, 200));
    guards.adapterBlobIntoFloorEngine = await expectErr(() => F.E.importPrefix(aShort), 'TIER_MISMATCH');
    done(F.E);
    const W = await load('b4', { reduce: 'workgroup' });
    const wgBlob = await W.E.exportPrefix(P.prefix.slice(0, 200));
    out.portableTierName = W.E.tierName;
    guards.portableBlobIntoFastEngine = await expectErr(() => A.E.importPrefix(wgBlob), 'TIER_MISMATCH');
    done(W.E);
    const M = await load('m2b');
    guards.fourBBlobIntoTwoB = await expectErr(() => M.E.importPrefix(aShort), 'MODEL_MISMATCH');
    done(M.E);
    out.guards = guards; out.guardsAllRefused = Object.values(guards).every((g) => g.ok);
    await D.deletePrefixFromOpfs('v040-apply-resume');
    done(A.E);
  }

  if (phase === 'floor') {
    const F = await load('b4', { deviceLimits: 'floor' });
    const P = prompts(F.E);
    out.tier = tierOf(F.E); out.loadMs = r3(F.loadMs); out.prefixTokens = P.prefix.length;
    await solo(F.E, P.full[0].slice(0, 64), 4);
    F.E.reset(); F.E.clearPrefixCache();
    const w = await F.E.warm(P.prefix, { savePrefix: false });
    const t0 = now(); const blob = await F.E.exportPrefix(); out.exportMs = r3(now() - t0);
    const t1 = now(); await D.savePrefixToOpfs('v040-floor', blob); out.opfsWriteMs = r3(now() - t1);
    const t2 = now(); const b = await D.loadPrefixFromOpfs('v040-floor'); out.opfsReadMs = r3(now() - t2);
    F.E.reset(); F.E.clearPrefixCache();
    const i1 = await F.E.importPrefix(b, { savePrefix: false });
    out.coldPrefillMs = r3(w.ms); out.importMs = r3(i1.ms); out.blobMB = r3(blob.length / 1e6);
    const parity = [];
    for (let i = 0; i < QUESTIONS.length; i++) {
      F.E.reset(); F.E.clearPrefixCache(); await F.E.warm(P.prefix, { savePrefix: false });
      const live = await solo(F.E, P.full[i]);
      F.E.reset(); F.E.clearPrefixCache(); await F.E.importPrefix(b, { savePrefix: false });
      const imp = await solo(F.E, P.full[i]);
      parity.push({ i, live: await sha(live.toks), imported: await sha(imp.toks), equal: (await sha(live.toks)) === (await sha(imp.toks)), n: live.toks.length });
      log('floor parity', i, parity[i].equal);
    }
    out.parity = parity; out.parityCount = `${parity.filter((x) => x.equal).length}/${parity.length}`;
    // generateMany at the floor: N = 4 from the imported prefix, every stream against its solo run
    F.E.reset(); F.E.clearPrefixCache(); await F.E.importPrefix(b);
    const r = await F.E.generateMany(P.prefix, P.suffixes.slice(0, 4).map((s) => ({ suffix: s })), { maxNewTokens: NTOK });
    const many = [];
    for (let i = 0; i < 4; i++) { const g = await solo(F.E, P.full[i]); many.push({ i, solo: await sha(g.toks), batch: await sha(r.streams[i].tokens), equal: (await sha(g.toks)) === (await sha(r.streams[i].tokens)) }); }
    out.generateMany = { metrics: r.metrics, rows: many, exactCount: `${many.filter((x) => x.equal).length}/4` };
    await D.deletePrefixFromOpfs('v040-floor');
    done(F.E);
  }

  if (phase === 'many2b' || phase === 'many4b') {
    const { E, loadMs } = await load(phase === 'many2b' ? 'm2b' : 'b4');
    const P = prompts(E);
    out.tier = tierOf(E); out.loadMs = r3(loadMs);
    Object.assign(out, await manyAB(E, P, [2, 4, 8]));
    done(E);
  }

  if (phase === 'lora') {
    const { E, loadMs } = await load('b4');
    const P = prompts(E);
    out.tier = tierOf(E); out.loadMs = r3(loadMs); out.prefixTokens = P.prefix.length;
    const ap = await E.loadLoraAdapter('bonsai2_4b_apply_10mod_r32', { adapterConfigUrl: '/apply/adapter_config.json', safetensorsUrl: '/apply/adapter_model.safetensors' });
    const dp = await E.loadLoraAdapter('bonsai2_4b_dom_pi_10mod_r32', { adapterConfigUrl: '/dompi/adapter_config.json', safetensorsUrl: '/dompi/adapter_model.safetensors' });
    out.adapters = [ap, dp];
    const ids = [null, 'bonsai2_4b_apply_10mod_r32', 'bonsai2_4b_dom_pi_10mod_r32'];
    // every adapter's prefix warm in its own slot (prefix states never cross adapters)
    for (const a of ids) { E.setActiveLora(a); await E.warm(P.prefix, { pinPrefix: true }); }
    E.setActiveLora(null);
    const streams = ids.map((a, i) => ({ suffix: P.suffixes[i], loraId: a }));
    await E.generateMany(P.prefix, streams, { maxNewTokens: 8 }); // compile
    const soloOf = async (i) => { E.setActiveLora(ids[i]); const g = await solo(E, P.full[i]); E.setActiveLora(null); return g; };
    const soloSha = [], rows = [];
    for (let i = 0; i < 3; i++) await soloOf(i); // compile
    for (let round = 0; round < ROUNDS; round++) {
      const row = { round };
      for (const arm of round % 2 ? ['batch', 'seq'] : ['seq', 'batch']) {
        if (arm === 'seq') {
          const t0 = now(); let tokens = 0;
          for (let i = 0; i < 3; i++) { const g = await soloOf(i); tokens += g.toks.length; const h = await sha(g.toks); soloSha[i] = soloSha[i] ?? h; if (h !== soloSha[i]) row.soloUnstable = true; }
          row.seqMs = r3(now() - t0); row.seqTokPerSec = r3(tokens / (now() - t0) * 1000);
        } else {
          const r = await E.generateMany(P.prefix, streams, { maxNewTokens: NTOK });
          row.batchShas = await Promise.all(r.streams.map((s) => sha(s.tokens)));
          Object.assign(row, { batchMs: r3(r.metrics.totalMs), batchTokPerSec: r3(r.metrics.aggregateTokPerSec), steps: r.metrics.steps, prefixSource: r.metrics.prefixSource, texts: r.streams.map((s) => s.text.slice(0, 80)) });
        }
      }
      row.speedup = r3(row.batchTokPerSec / row.seqTokPerSec);
      rows.push(row);
      log('lora round', round, JSON.stringify({ seq: row.seqTokPerSec, batch: row.batchTokPerSec }));
    }
    // the adapters change the output: Base, Apply and DOM-PI solo replies on the same suffix differ from each other
    const sameSuffix = [];
    for (const a of ids) { E.setActiveLora(a); sameSuffix.push(await sha((await solo(E, P.full[0])).toks)); }
    E.setActiveLora(null);
    out.soloSha = soloSha; out.rows = rows;
    out.exactStreams = `${rows[0].batchShas.filter((h, i) => h === soloSha[i]).length}/3`;
    out.exactAllRounds = rows.every((x) => x.batchShas.every((h, i) => h === soloSha[i]));
    out.adaptersDiffer = new Set(sameSuffix).size === 3; out.sameSuffixShas = sameSuffix;
    out.speedupMedian = r3(med(rows.map((x) => x.speedup)));
    done(E);
  }

  if (phase === 'e2e') {
    const { E, loadMs } = await load('b4');
    out.tier = tierOf(E); out.loadMs = r3(loadMs);
    const AP = 'bonsai2_4b_apply_10mod_r32';
    await E.loadLoraAdapter(AP, { adapterConfigUrl: '/apply/adapter_config.json', safetensorsUrl: '/apply/adapter_model.safetensors' });
    E.setActiveLora(AP);
    const ctx = { system: SYS, user: CONTEXT };
    const plan = E.planFields(ctx, FIELDS);
    out.prefixTokens = plan.prefix.length; out.fieldSuffixTokens = plan.suffixes.map((s) => s.length);
    // the resume prefix, prefilled under the Apply adapter once, exported to OPFS (what the extension does when the resume is saved)
    const blob = await E.exportPrefix(plan.prefix);
    await D.savePrefixToOpfs('v040-e2e-apply', blob);
    out.blobMB = r3(blob.length / 1e6);
    // old path 1: one cold prompt per field, prefilled from position 0 and decoded alone, one after another (no prefix reuse)
    const oldPerField = async () => {
      const t0 = now(); const vals = [];
      for (let i = 0; i < FIELDS.length; i++) {
        E.reset(); E.clearPrefixCache();
        const toks = []; for await (const c of E.generateIds(plan.prompts[i], { maxNewTokens: 24, savePrefix: false })) { toks.push(c.token); if (/\n/.test(E.tok.decode(toks))) break; }
        vals.push(E.tok.decode(toks).split('\n')[0].trim());
      }
      return { ms: now() - t0, vals };
    };
    // old path 2: one cold prompt that asks for the whole form as one JSON object
    const formIds = E.tok.encodeChat([{ role: 'system', content: SYS }, { role: 'user', content: `${CONTEXT}\n\nFill the application form. Reply with one JSON object with keys ${FIELDS.map((f) => f.key).join(', ')} and nothing else.` }]);
    const oldOneJson = async () => {
      E.reset(); E.clearPrefixCache();
      const t0 = now(); const toks = [];
      for await (const c of E.generateIds(formIds, { maxNewTokens: 160, savePrefix: false, stopOnJsonComplete: true })) toks.push(c.token);
      return { ms: now() - t0, text: E.tok.decode(toks), tokens: toks.length };
    };
    // new path: OPFS read + importPrefix into a reset engine + generateFields (6 streams, one batched pass a step)
    const fresh = async () => {
      E.reset(); E.clearPrefixCache();
      const t0 = now();
      const b = await D.loadPrefixFromOpfs('v040-e2e-apply');
      const t1 = now();
      const imp = await E.importPrefix(b, { savePrefix: false });
      const t2 = now();
      const r = await E.generateFields(ctx, FIELDS, { loraId: AP });
      const t3 = now();
      return { ms: t3 - t0, opfsReadMs: t1 - t0, importMs: imp.ms, fieldsMs: t3 - t2, object: r.object, valid: r.valid, json: r.json, metrics: r.metrics };
    };
    await oldOneJson(); await fresh(); // compile
    const rounds = [];
    for (let round = 0; round < ROUNDS; round++) {
      const row = { round };
      for (const arm of round % 2 ? ['new', 'perField', 'oneJson'] : ['perField', 'oneJson', 'new']) {
        if (arm === 'perField') { const o = await oldPerField(); row.oldPerFieldMs = r3(o.ms); row.oldPerFieldValues = o.vals; }
        else if (arm === 'oneJson') { const o = await oldOneJson(); row.oldOneJsonMs = r3(o.ms); row.oldOneJsonText = o.text.slice(0, 300); row.oldOneJsonTokens = o.tokens; }
        else { const o = await fresh(); Object.assign(row, { newMs: r3(o.ms), newOpfsReadMs: r3(o.opfsReadMs), newImportMs: r3(o.importMs), newFieldsMs: r3(o.fieldsMs), object: o.object, valid: o.valid, prefixSource: o.metrics.prefixSource, steps: o.metrics.steps, totalTokens: o.metrics.totalTokens }); }
      }
      rounds.push(row);
      log('e2e round', JSON.stringify({ perField: row.oldPerFieldMs, oneJson: row.oldOneJsonMs, new: row.newMs, import: row.newImportMs }));
    }
    out.rounds = rounds;
    out.medians = Object.fromEntries(['oldPerFieldMs', 'oldOneJsonMs', 'newMs', 'newOpfsReadMs', 'newImportMs', 'newFieldsMs'].map((k) => [k, r3(med(rounds.map((x) => x[k])))]));
    out.speedupVsPerField = r3(out.medians.oldPerFieldMs / out.medians.newMs); out.speedupVsOneJson = r3(out.medians.oldOneJsonMs / out.medians.newMs);
    // exactness of the field streams: each field stream's ids equal the first ids of its solo run (adapter active, the imported prefix live)
    const r = await E.generateFields(ctx, FIELDS, { loraId: AP });
    E.reset(); E.clearPrefixCache(); await E.importPrefix(blob, { savePrefix: false });
    const gm = await E.generateMany(plan.prefix, FIELDS.map((f, i) => ({ suffix: plan.suffixes[i], loraId: AP, maxNewTokens: f.maxTokens ?? 24, stop: D.fieldStops(f) })));
    const ex = [];
    for (let i = 0; i < FIELDS.length; i++) {
      E.reset(); E.clearPrefixCache(); await E.importPrefix(blob, { savePrefix: false });
      const toks = []; for await (const c of E.generateIds(plan.prompts[i], { maxNewTokens: FIELDS[i].maxTokens ?? 24, savePrefix: false })) toks.push(c.token);
      const st = gm.streams[i].tokens;
      ex.push({ key: FIELDS[i].key, streamTokens: st.length, equal: st.length > 0 && st.every((t, k) => t === toks[k]), text: gm.streams[i].text, fieldsText: r.fields[i].raw });
    }
    out.fieldStreamExact = ex; out.fieldStreamExactCount = `${ex.filter((x) => x.equal).length}/${ex.length}`;
    out.fieldsObject = r.object; out.fieldsValid = r.valid;
    await D.deletePrefixFromOpfs('v040-e2e-apply');
    done(E);
  }

  out.deviceErrors = errs;
  out.wasm = window.__wasm;
  return out;
}

const results = {};
for (const phase of PHASES) {
  const hs = host();
  if (hs.llamaServer.length) { console.error('llama-server started during the run: stopping'); process.exit(2); }
  const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480', '--enable-precise-memory-info', '--js-flags=--expose-gc'] });
  const page = await (await browser.newContext()).newPage();
  const consoleErrors = [], pageErrors = [];
  page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) consoleErrors.push(m.text()); if (m.type() === 'log' && /^\[v040\]/.test(m.text())) console.log(m.text()); });
  page.on('pageerror', (e) => pageErrors.push(String(e)));
  await page.addInitScript(() => {
    window.__wasm = 0;
    for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) { const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); }; }
    for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
  });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => window.__ready === true);
  const t0 = Date.now();
  let r, failure = null;
  try { r = await page.evaluate(pagePhase, { phase, ROUNDS, NTOK, QUESTIONS, FIELDS, SYS, CONTEXT }); } catch (e) { failure = String(e?.stack ?? e); r = { phase }; }
  const devErr = Object.values(r.deviceErrors ?? {}).reduce((a, e) => a + (e?.errors?.length ?? 0) + (e?.lostReason ? 1 : 0), 0);
  const res = { when: hs.when, script: 'scripts/bench-v040-chrome.mjs', git: { head: gitHead, dirtyFiles: gitDirty }, files: fileInfo, rounds: ROUNDS, maxNewTokens: NTOK, hostStart: hs, hostEnd: host(), wallSeconds: Math.round((Date.now() - t0) / 100) / 10,
    errorsTotal: { device: devErr, console: consoleErrors.length, page: pageErrors.length, wasmCalls: r.wasm ?? null }, failure, ...r, consoleErrors, pageErrors };
  const name = { smoke: 'v040_smoke_2b_m1', prefix: 'v040_prefix_state_4b_m1', floor: 'v040_floor_4b_m1', many2b: 'v040_generatemany_2b_m1', many4b: 'v040_generatemany_4b_m1', lora: 'v040_lora_mixed_4b_m1', e2e: 'v040_e2e_apply_4b_m1' }[phase] ?? `v040_${phase}`;
  fs.writeFileSync(path.join(OUTDIR, `${name}.json`), JSON.stringify(res, null, 1) + '\n');
  console.log(phase, failure ? `FAILED ${failure.slice(0, 400)}` : 'ok', JSON.stringify(res.errorsTotal), `${res.wallSeconds}s`);
  results[phase] = res;
  await browser.close();
}
server.close();
