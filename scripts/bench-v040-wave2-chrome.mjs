// SPDX-License-Identifier: Apache-2.0
// v0.4 Wave 2 live gates in Chrome (Apple M1). Each phase runs in its own browser page and writes its own JSON receipt; every timing comparison is
// interleaved inside one page (arm order rotated every round), so outside GPU / CPU load lands on every arm alike.
//   fork2b, fork4b  generateMany with the batched fork (one prefill pass over the suffixes of all streams of an adapter) against the Wave 1 per-stream
//                   fork (batchFork false) and N sequential solo runs, N = 2, 4, 8, interleaved; every stream's SHA-256 against its solo run.
//   forkmix         4B: 6 streams, Base / Apply / DOM-PI two each (one fork pack per adapter), and the Wave 1 mixed batch (one stream each), against solo runs.
//   forkfloor       deviceLimits 'floor': 4B N = 4 and 2B N = 8 batched fork, every stream against its solo run.
//   e2e             4B + Apply: OPFS read + importPrefix + generateFields (6 fields) with the batched fork vs the Wave 1 fork, interleaved; field streams vs solo.
//   mtpside         4B PTQ1_0 trunk: plain file (MTP OFF reference), then the trunk + a side-loaded Q8_0 MTP GGUF and the trunk + a side-loaded Q4_0 MTP GGUF
//                   in one page: per prompt of the 12 prompt suite, interleaved rounds of OFF, Q8_0 ON and Q4_0 ON; K = 1 acceptance, SHA-256 against the
//                   plain trunk, tok/s, JS heap of each load; the Apply LoRA prompts with the adapter mounted on both engines; then 'floor' engines.
//   mtpportable     4B PTQ1_0 trunk + each side-load on portable-wg-f16 and portable-wg-f32 (2 prompts): drafter 'mtp' decodes plain there (Wave 2B
//                   gate), every stream SHA-256 equal to the fast tier's plain trunk. Not in the default PHASES.
// Counts WASM calls, device (Dawn / validation) errors, console and page errors; records os.loadavg() and that llama-server is not running.
//   node scripts/bench-v040-wave2-chrome.mjs <M2B.gguf> <B4_PTQ1.gguf> <MTP_Q8.gguf> <MTP_Q4.gguf> <apply-adapter-dir> <dompi-adapter-dir> <out-dir>
// Env: PHASES (default fork2b,fork4b,forkmix,forkfloor,e2e,mtpside), ROUNDS (default 3), NTOK (default 64; mtpside uses MTP_NTOK, default 128), PLAYWRIGHT_PATH, CHROME_PATH.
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
const [M2B, B4, MQ8, MQ4, APPLY, DOMPI, OUTDIR] = process.argv.slice(2);
if (![M2B, B4, MQ8, MQ4].every((f) => f && fs.existsSync(f)) || ![APPLY, DOMPI].every((d) => d && fs.existsSync(path.join(d, 'adapter_model.safetensors'))) || !OUTDIR) {
  console.error('usage: node scripts/bench-v040-wave2-chrome.mjs <M2B.gguf> <B4_PTQ1.gguf> <MTP_Q8.gguf> <MTP_Q4.gguf> <apply-adapter-dir> <dompi-adapter-dir> <out-dir>'); process.exit(2);
}
fs.mkdirSync(OUTDIR, { recursive: true });
const ROUNDS = Number(process.env.ROUNDS ?? 3), NTOK = Number(process.env.NTOK ?? 64), MTP_NTOK = Number(process.env.MTP_NTOK ?? 128);
const PHASES = (process.env.PHASES ?? 'fork2b,fork4b,forkmix,forkfloor,e2e,mtpside').split(',').filter(Boolean);
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const host = () => ({ when: new Date().toISOString(), loadavg: os.loadavg().map((v) => Math.round(v * 100) / 100), swap: sh('sysctl -n vm.swapusage'), memFreePct: sh('memory_pressure | tail -1'), llamaServer: sh("pgrep -lx 'llama-server|llama-completion'").split('\n').filter(Boolean),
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
const MTP_RESUME = `Priya Raman is a senior data engineer with nine years of experience. She worked at Northwind Logistics from March 2019 to June 2024 as Lead Data Engineer, where she built a streaming pipeline on Apache Kafka and Apache Flink that processed 2.4 billion events per day. Before that she was a Data Engineer at Contoso Retail from July 2015 to February 2019. She holds a Master of Science in Computer Science from the University of Illinois Urbana-Champaign, awarded in 2015. Her email is priya.raman@example.com and her phone number is 312-555-0147. She is authorized to work in the United States and does not require visa sponsorship. Skills: Python, Scala, SQL, Apache Spark, Apache Kafka, Apache Flink, Airflow, dbt, Snowflake, Kubernetes, Terraform.`;
const MTP_JOB = `Acme Robotics is hiring a Senior Backend Engineer in Austin, Texas (hybrid, three days in office). You will design and run the services behind our warehouse robot fleet: a Go and PostgreSQL control plane, a Kafka event bus and a gRPC API used by 4,000 robots. Requirements: 6+ years of backend experience, strong Go or Rust, production PostgreSQL, Kubernetes on AWS. Nice to have: robotics or IoT telemetry, Terraform. Salary range $165,000 to $195,000 plus equity. Visa sponsorship is available for this role.`;
const SUITE = [
  { cat: 'code', name: 'code-py', messages: [{ role: 'user', content: 'Write a Python function `merge_intervals(intervals)` that merges overlapping intervals, with a docstring and three doctest examples.' }] },
  { cat: 'code', name: 'code-ts', messages: [{ role: 'user', content: 'Write a TypeScript function that debounces another function, with full type annotations and a short usage example.' }] },
  { cat: 'json', name: 'json-resume', messages: [{ role: 'system', content: 'You extract structured data. Reply with one JSON object and nothing else.' }, { role: 'user', content: `Resume:\n${MTP_RESUME}\n\nReturn JSON with keys: full_name, email, phone, current_title, current_company, start_date, end_date, previous_company, degree, university, graduation_year, work_authorization, needs_sponsorship, skills (array).` }] },
  { cat: 'json', name: 'json-job', messages: [{ role: 'system', content: 'You extract structured data. Reply with one JSON object and nothing else.' }, { role: 'user', content: `Job post:\n${MTP_JOB}\n\nReturn JSON with keys: company, title, city, state, work_mode, min_years, languages (array), salary_min, salary_max, sponsorship.` }] },
  { cat: 'apply', name: 'apply-form', messages: [{ role: 'system', content: 'You fill job application forms for the candidate. Answer each field on its own line as "Field: value", using only the resume.' }, { role: 'user', content: `Resume:\n${MTP_RESUME}\n\nForm fields: First name, Last name, Email, Phone, Current employer, Years of experience, Highest degree, School, Are you authorized to work in the US?, Will you require sponsorship?, LinkedIn URL.` }] },
  { cat: 'apply', name: 'apply-cover', messages: [{ role: 'user', content: `Resume:\n${MTP_RESUME}\n\nJob:\n${MTP_JOB}\n\nWrite a four sentence cover letter opening for this candidate and this job.` }] },
  { cat: 'rag', name: 'rag-quote', messages: [{ role: 'user', content: `Passage:\n${MTP_RESUME}\n\nQuestion: Where did Priya work, in which roles and when, and what did she build? Answer in three sentences, quoting the passage wording as closely as you can.` }] },
  { cat: 'rag', name: 'rag-job', messages: [{ role: 'user', content: `Passage:\n${MTP_JOB}\n\nQuestion: What are the requirements and the pay for this role? Answer using the passage wording.` }] },
  { cat: 'prose', name: 'prose-tech', messages: [{ role: 'user', content: 'Explain how a hash map handles collisions, in one paragraph for a junior engineer.' }] },
  { cat: 'prose', name: 'prose-story', messages: [{ role: 'user', content: 'Write a short story of about 120 words about a lighthouse keeper who finds a message in a bottle.' }] },
  { cat: 'math', name: 'math-word', messages: [{ role: 'user', content: 'A train leaves at 9:40 and travels 210 km at 84 km/h. Then it waits 12 minutes and travels another 96 km at 64 km/h. When does it arrive? Show the steps.' }] },
  { cat: 'math', name: 'math-algebra', messages: [{ role: 'user', content: 'Solve 3x^2 - 12x + 9 = 0 step by step and check both roots.' }] },
];

const hostStart = host();
console.log('host', JSON.stringify(hostStart));
if (hostStart.llamaServer.length) { console.error('llama-server is running: stop it before Chrome timing'); process.exit(2); }
const fileInfo = {
  m2b: { name: path.basename(M2B), bytes: fs.statSync(M2B).size, sha256: sha256File(M2B) },
  b4: { name: path.basename(B4), bytes: fs.statSync(B4).size, sha256: sha256File(B4) },
  mtpQ8: { name: path.basename(MQ8), bytes: fs.statSync(MQ8).size, sha256: sha256File(MQ8) },
  mtpQ4: { name: path.basename(MQ4), bytes: fs.statSync(MQ4).size, sha256: sha256File(MQ4) },
  apply: { dir: path.basename(APPLY), bytes: fs.statSync(path.join(APPLY, 'adapter_model.safetensors')).size, sha256: sha256File(path.join(APPLY, 'adapter_model.safetensors')) },
  dompi: { dir: path.basename(DOMPI), bytes: fs.statSync(path.join(DOMPI, 'adapter_model.safetensors')).size, sha256: sha256File(path.join(DOMPI, 'adapter_model.safetensors')) },
};
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'v040w2-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'eng.mjs'), logLevel: 'warning' });
const gitHead = sh(`git -C "${REPO}" rev-parse HEAD`), gitDirty = sh(`git -C "${REPO}" status --porcelain`).split('\n').filter(Boolean).length;
const html = `<!doctype html><html><body><script type="module">import * as d from '/eng.mjs'; window.__d = d; window.__ready = true;</script></body></html>`;
const SERVE = { '/eng.mjs': path.join(tmp, 'eng.mjs'), '/m2b.gguf': M2B, '/b4.gguf': B4, '/mtp-q8.gguf': MQ8, '/mtp-q4.gguf': MQ4 };
for (const [k, d] of [['apply', APPLY], ['dompi', DOMPI]]) for (const f of ['adapter_config.json', 'adapter_model.safetensors']) SERVE[`/${k}/${f}`] = path.join(d, f);
const served = {};
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  const f = SERVE[u];
  if (!f) { res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end(); return; }
  const st = fs.statSync(f), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? ''), ct = f.endsWith('.mjs') ? 'application/javascript' : f.endsWith('.json') ? 'application/json' : 'application/octet-stream';
  if (m) {
    const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
    served[u] = (served[u] ?? 0) + (b - a + 1);
    res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 });
    fs.createReadStream(f, { start: a, end: b }).pipe(res);
  } else { served[u] = (served[u] ?? 0) + st.size; res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size }); fs.createReadStream(f).pipe(res); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

// ------------------------------------------------------------------------------------------------ the page side (one function, dispatched by phase)
async function pagePhase({ phase, ROUNDS, NTOK, MTP_NTOK, QUESTIONS, FIELDS, SYS, CONTEXT, SUITE }) {
  const D = window.__d, log = (...a) => console.log('[w2]', ...a);
  const sha = async (ids) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new Uint32Array(ids)))].map((b) => b.toString(16).padStart(2, '0')).join('');
  const med = (a) => { const s = [...a].filter((x) => x !== null && x !== undefined).sort((x, y) => x - y); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : null; };
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const r3 = (x) => (x === null || x === undefined ? x : Math.round(x * 1000) / 1000);
  const MB = (x) => Math.round(x / 1e4) / 100;
  const now = () => performance.now();
  const errs = {};
  const loaded = [];
  const load = async (key, opts = {}) => {
    if (window.gc) window.gc();
    const heapBase = performance.memory.usedJSHeapSize; let heapPeak = heapBase;
    const iv = setInterval(() => { heapPeak = Math.max(heapPeak, performance.memory.usedJSHeapSize); }, 2);
    const t0 = now();
    let E;
    try { E = await D.loadGguf(`/${key}.gguf`, { maxContext: 2048, prefixCache: { maxSlots: 4, maxBytes: 384 * 1024 * 1024 }, ...opts }); } finally { clearInterval(iv); }
    const heapAfter = performance.memory.usedJSHeapSize; heapPeak = Math.max(heapPeak, heapAfter);
    loaded.push([`${key}${opts.ggufMtpSource ? '+' + opts.ggufMtpSource.replace(/^\/|\.gguf$/g, '') : ''}${opts.deviceLimits ? '-' + opts.deviceLimits : ''}#${loaded.length}`, E]);
    return { E, loadMs: now() - t0, heap: { baseMB: MB(heapBase), peakMB: MB(heapPeak), afterMB: MB(heapAfter), peakAboveBaseMB: MB(heapPeak - heapBase), gcAvailable: !!window.gc } };
  };
  const done = (E) => { for (const [k, e] of loaded) if (e === E) errs[k] = E.deviceErrors(); E.device.destroy(); };
  const msgs = (q) => [{ role: 'system', content: SYS }, { role: 'user', content: `${CONTEXT}\n\nQuestion: ${q}` }];
  const prompts = (E) => { const full = QUESTIONS.map((q) => E.tok.encodeChat(msgs(q))); const { prefix, suffixes } = D.splitSharedPrefix(full); return { full, prefix, suffixes }; };
  const solo = async (E, ids, n = NTOK) => {
    const t0 = now(); let tf = 0; const toks = [];
    for await (const c of E.generateIds(ids, { maxNewTokens: n, savePrefix: false })) { if (!toks.length) tf = now(); toks.push(c.token); }
    return { toks, ms: now() - t0, ttftMs: tf - t0, reused: E.lastReusedTokens };
  };
  const tierOf = (E) => ({ tier: E.adapterInfo.tier, tierName: E.tierName, deviceLimits: E.adapterInfo.deviceLimits, maxBinding: E.adapterInfo['limit.maxStorageBufferBindingSize'] });
  const mOf = (r) => ({ totalMs: r3(r.metrics.totalMs), forkMs: r3(r.metrics.forkMs), prefixMs: r3(r.metrics.prefixMs), decodeMs: r3(r.metrics.decodeMs), aggregateTokPerSec: r3(r.metrics.aggregateTokPerSec),
    tokens: r.metrics.totalTokens, steps: r.metrics.steps, forkPacks: r.metrics.forkPacks, forkPackedStreams: r.metrics.forkPackedStreams, forkSoloStreams: r.metrics.forkSoloStreams, prefixSource: r.metrics.prefixSource });
  const out = { phase };

  /** Three arms per round and N: N sequential solo runs, generateMany with the Wave 1 fork, generateMany with the batched fork. */
  const forkAB = async (E, P, Ns, rounds) => {
    const warm = await E.warm(P.prefix, { pinPrefix: true });
    out.warm = { tokens: warm.tokens, source: warm.source, ms: r3(warm.ms) };
    await solo(E, P.full[0], 8);
    for (const N of Ns) for (const bf of [false, true]) await E.generateMany(P.prefix, P.suffixes.slice(0, N).map((s) => ({ suffix: s })), { maxNewTokens: 8, batchFork: bf });
    const soloSha = {}, rows = [];
    const arms = ['seq', 'old', 'new'];
    for (let round = 0; round < rounds; round++) {
      for (const N of Ns) {
        const k = (round + N) % 3, order = [...arms.slice(k), ...arms.slice(0, k)];
        const row = { round, N, order: order.join(',') };
        for (const arm of order) {
          if (arm === 'seq') {
            const t0 = now(); let tokens = 0;
            for (let i = 0; i < N; i++) { const g = await solo(E, P.full[i]); tokens += g.toks.length; const h = await sha(g.toks); soloSha[i] = soloSha[i] ?? h; if (soloSha[i] !== h) row.soloUnstable = true; if (g.reused !== P.prefix.length) row.soloReuseMiss = (row.soloReuseMiss ?? 0) + 1; }
            const ms = now() - t0;
            Object.assign(row, { seqMs: r3(ms), seqTokens: tokens, seqTokPerSec: r3(tokens / ms * 1000) });
          } else {
            const r = await E.generateMany(P.prefix, P.suffixes.slice(0, N).map((s) => ({ suffix: s })), { maxNewTokens: NTOK, batchFork: arm === 'new' });
            row[arm] = { ...mOf(r), shas: await Promise.all(r.streams.map((s) => sha(s.tokens))) };
          }
        }
        row.speedupNew = r3(row.new.aggregateTokPerSec / row.seqTokPerSec); row.speedupOld = r3(row.old.aggregateTokPerSec / row.seqTokPerSec);
        row.forkRatio = r3(row.old.forkMs / row.new.forkMs);
        rows.push(row);
        log(`round ${round} N=${N} seq ${row.seqTokPerSec} old ${row.old.aggregateTokPerSec} (fork ${row.old.forkMs}) new ${row.new.aggregateTokPerSec} (fork ${row.new.forkMs}) x${row.speedupNew} vs x${row.speedupOld}`);
      }
    }
    const byN = {};
    for (const N of Ns) {
      const rs = rows.filter((x) => x.N === N);
      const ex = (arm) => rs.every((x) => x[arm].shas.every((h, i) => h === soloSha[i]));
      byN[N] = { seqTokPerSecMedian: r3(med(rs.map((x) => x.seqTokPerSec))), oldTokPerSecMedian: r3(med(rs.map((x) => x.old.aggregateTokPerSec))), newTokPerSecMedian: r3(med(rs.map((x) => x.new.aggregateTokPerSec))),
        speedupNewMedian: r3(med(rs.map((x) => x.speedupNew))), speedupOldMedian: r3(med(rs.map((x) => x.speedupOld))), speedupsNew: rs.map((x) => x.speedupNew), speedupsOld: rs.map((x) => x.speedupOld),
        forkMsOldMedian: r3(med(rs.map((x) => x.old.forkMs))), forkMsNewMedian: r3(med(rs.map((x) => x.new.forkMs))), forkRatioMedian: r3(med(rs.map((x) => x.forkRatio))),
        totalMsOldMedian: r3(med(rs.map((x) => x.old.totalMs))), totalMsNewMedian: r3(med(rs.map((x) => x.new.totalMs))), forkPacks: rs[0].new.forkPacks, forkPackedStreams: rs[0].new.forkPackedStreams, forkSoloStreams: rs[0].new.forkSoloStreams,
        exactNew: `${rs[0].new.shas.filter((h, i) => h === soloSha[i]).length}/${N}`, exactOld: `${rs[0].old.shas.filter((h, i) => h === soloSha[i]).length}/${N}`,
        exactNewAllRounds: ex('new'), exactOldAllRounds: ex('old'), soloStable: rs.every((x) => !x.soloUnstable), soloReusedPrefixEveryRun: rs.every((x) => !x.soloReuseMiss) };
    }
    return { prefixTokens: P.prefix.length, suffixTokens: P.suffixes.map((s) => s.length), soloSha, rows, byN };
  };

  if (phase === 'fork2b' || phase === 'fork4b') {
    const { E, loadMs } = await load(phase === 'fork2b' ? 'm2b' : 'b4');
    const P = prompts(E);
    out.tier = tierOf(E); out.loadMs = r3(loadMs);
    Object.assign(out, await forkAB(E, P, [2, 4, 8], ROUNDS));
    // ragged lengths: 8 streams whose suffixes are cut to 2..29 tokens (the shared prefix is the same), batched fork vs solo
    const cut = P.suffixes.slice(0, 8).map((s, i) => s.slice(0, Math.max(2, s.length - 3 * i)));
    const full = cut.map((s) => [...P.prefix, ...s]);
    const rg = await E.generateMany(P.prefix, cut.map((s) => ({ suffix: s })), { maxNewTokens: 24 });
    const rag = [];
    for (let i = 0; i < 8; i++) { const g = await solo(E, full[i], 24); rag.push({ i, suffixTokens: cut[i].length, equal: (await sha(g.toks)) === (await sha(rg.streams[i].tokens)) }); }
    out.ragged = { rows: rag, exactCount: `${rag.filter((x) => x.equal).length}/8`, metrics: mOf(rg) };
    // one-token and mixed short suffixes: the last prefix token moved into the suffix (2 tokens) and a 1-token suffix (forks alone)
    log('ragged', out.ragged.exactCount, JSON.stringify(out.ragged.metrics));
    done(E);
  }

  if (phase === 'forkmix') {
    const { E, loadMs } = await load('b4');
    const P = prompts(E);
    out.tier = tierOf(E); out.loadMs = r3(loadMs); out.prefixTokens = P.prefix.length;
    await E.loadLoraAdapter('apply', { adapterConfigUrl: '/apply/adapter_config.json', safetensorsUrl: '/apply/adapter_model.safetensors' });
    await E.loadLoraAdapter('dompi', { adapterConfigUrl: '/dompi/adapter_config.json', safetensorsUrl: '/dompi/adapter_model.safetensors' });
    const ids = [null, 'apply', 'dompi'];
    for (const a of ids) { E.setActiveLora(a); await E.warm(P.prefix, { pinPrefix: true }); }
    E.setActiveLora(null);
    const soloOf = async (i, a) => { E.setActiveLora(a); const g = await solo(E, P.full[i]); E.setActiveLora(null); return sha(g.toks); };
    const sets = {
      three: ids.map((a, i) => ({ i, a })),
      six: [0, 1, 2, 3, 4, 5].map((i) => ({ i, a: ids[i % 3] })),
    };
    const res = {};
    for (const [name, set] of Object.entries(sets)) {
      const want = [];
      for (const s of set) want.push(await soloOf(s.i, s.a));
      const rows = [];
      for (let round = 0; round < ROUNDS; round++) {
        const row = { round };
        for (const bf of round % 2 ? [true, false] : [false, true]) {
          const r = await E.generateMany(P.prefix, set.map((s) => ({ suffix: P.suffixes[s.i], loraId: s.a })), { maxNewTokens: NTOK, batchFork: bf });
          const shas = await Promise.all(r.streams.map((s) => sha(s.tokens)));
          row[bf ? 'new' : 'old'] = { ...mOf(r), exact: shas.filter((h, k) => h === want[k]).length };
        }
        rows.push(row);
        log('forkmix', name, round, JSON.stringify({ old: row.old.forkMs, new: row.new.forkMs, exactNew: row.new.exact, exactOld: row.old.exact }));
      }
      res[name] = { streams: set.map((s) => ({ question: s.i, adapter: s.a })), soloShas: want, rows, exactNewAllRounds: rows.every((x) => x.new.exact === set.length), exactOldAllRounds: rows.every((x) => x.old.exact === set.length),
        exactNew: `${rows[0].new.exact}/${set.length}`, forkMsOldMedian: r3(med(rows.map((x) => x.old.forkMs))), forkMsNewMedian: r3(med(rows.map((x) => x.new.forkMs))), forkPacks: rows[0].new.forkPacks, forkPackedStreams: rows[0].new.forkPackedStreams };
    }
    out.sets = res;
    done(E);
  }

  if (phase === 'forkfloor') {
    for (const [key, N] of [['b4', 4], ['m2b', 8]]) {
      const F = await load(key, { deviceLimits: 'floor' });
      const P = prompts(F.E);
      await F.E.warm(P.prefix, { pinPrefix: true });
      const rows = [];
      for (const mode of ['natural', 'solo', 'off']) {
        const r = await F.E.generateMany(P.prefix, P.suffixes.slice(0, N).map((s) => ({ suffix: s })), { maxNewTokens: NTOK, batchFork: mode !== 'off', forkTile: mode === 'solo' ? 'solo' : 'natural' });
        rows.push({ mode, ...mOf(r), shas: await Promise.all(r.streams.map((s) => sha(s.tokens))) });
      }
      const want = [];
      for (let i = 0; i < N; i++) want.push(await sha((await solo(F.E, P.full[i])).toks));
      const ex = (x) => x.shas.every((h, i) => h === want[i]);
      out[key] = { tier: tierOf(F.E), N, rows: rows.map(({ shas, ...x }) => ({ ...x, exact: `${shas.filter((h, i) => h === want[i]).length}/${N}` })), exactNatural: ex(rows[0]), exactSoloTiles: ex(rows[1]), exactOff: ex(rows[2]) };
      log('forkfloor', key, JSON.stringify(out[key].rows.map((x) => [x.mode, x.forkMs, x.forkPacks, x.exact])));
      done(F.E);
    }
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
    const blob = await E.exportPrefix(plan.prefix);
    await D.savePrefixToOpfs('v040w2-e2e-apply', blob);
    out.blobMB = r3(blob.length / 1e6);
    const fresh = async (bf) => {
      E.reset(); E.clearPrefixCache();
      const t0 = now();
      const b = await D.loadPrefixFromOpfs('v040w2-e2e-apply');
      const t1 = now();
      const imp = await E.importPrefix(b, { savePrefix: false });
      const t2 = now();
      const r = await E.generateFields(ctx, FIELDS, { loraId: AP, batchFork: bf });
      const t3 = now();
      return { ms: t3 - t0, opfsReadMs: t1 - t0, importMs: imp.ms, fieldsMs: t3 - t2, object: r.object, valid: r.valid, metrics: r.metrics };
    };
    await fresh(true); await fresh(false); // compile
    const rounds = [];
    for (let round = 0; round < ROUNDS; round++) {
      const row = { round };
      for (const bf of round % 2 ? [true, false] : [false, true]) {
        const o = await fresh(bf);
        row[bf ? 'new' : 'old'] = { ms: r3(o.ms), opfsReadMs: r3(o.opfsReadMs), importMs: r3(o.importMs), fieldsMs: r3(o.fieldsMs), forkMs: r3(o.metrics.forkMs), decodeMs: r3(o.metrics.decodeMs), valid: o.valid, json: JSON.stringify(o.object), forkPacks: o.metrics.forkPacks };
      }
      rounds.push(row);
      log('e2e round', JSON.stringify({ old: row.old.ms, new: row.new.ms, forkOld: row.old.forkMs, forkNew: row.new.forkMs }));
    }
    out.rounds = rounds;
    out.medians = Object.fromEntries(['old', 'new'].map((a) => [a, Object.fromEntries(['ms', 'opfsReadMs', 'importMs', 'fieldsMs', 'forkMs', 'decodeMs'].map((k) => [k, r3(med(rounds.map((x) => x[a][k])))]))]));
    out.wallDropMs = r3(out.medians.old.ms - out.medians.new.ms); out.wallRatio = r3(out.medians.old.ms / out.medians.new.ms);
    out.sameObject = rounds.every((x) => x.new.json === x.old.json && x.new.json === rounds[0].new.json);
    // field streams vs solo (adapter active, the imported prefix live)
    E.reset(); E.clearPrefixCache(); await E.importPrefix(blob, { savePrefix: false });
    const gm = await E.generateMany(plan.prefix, FIELDS.map((f, i) => ({ suffix: plan.suffixes[i], loraId: AP, maxNewTokens: f.maxTokens ?? 24, stop: D.fieldStops(f) })), { batchFork: true });
    const ex = [];
    for (let i = 0; i < FIELDS.length; i++) {
      E.reset(); E.clearPrefixCache(); await E.importPrefix(blob, { savePrefix: false });
      const toks = []; for await (const c of E.generateIds(plan.prompts[i], { maxNewTokens: FIELDS[i].maxTokens ?? 24, savePrefix: false })) toks.push(c.token);
      const st = gm.streams[i].tokens;
      ex.push({ key: FIELDS[i].key, streamTokens: st.length, equal: st.length > 0 && st.every((t, k) => t === toks[k]), text: gm.streams[i].text });
    }
    out.fieldStreamExact = ex; out.fieldStreamExactCount = `${ex.filter((x) => x.equal).length}/${ex.length}`; out.fieldForkPacks = gm.metrics.forkPacks;
    await D.deletePrefixFromOpfs('v040w2-e2e-apply');
    done(E);
  }

  if (phase === 'mtpside' || phase === 'mtpportable') {
    const ids = (E, p) => E.tok.encodeChat(p.messages, { enableThinking: false });
    const gen = async (E, pid, o = {}) => {
      E.lastEagleStats = null;
      if (E.mtpAccGate) E.mtpAccGate.clear();
      const s0 = now(); let tf = 0; const toks = [];
      for await (const c of E.generateIds(pid, { maxNewTokens: MTP_NTOK, ...o })) { if (!toks.length) tf = now(); toks.push(c.token); }
      const te = now();
      const st = o.drafter === 'mtp' ? E.lastEagleStats : null;
      if (o.drafter === 'mtp' && !st && !E.lastMtpGated) throw Error('drafter mtp ran without drafting statistics');
      return { toks, tokPerSec: toks.length > 1 ? ((toks.length - 1) * 1000) / (te - tf) : 0, gated: o.drafter === 'mtp' ? !!E.lastMtpGated : null,
        mtp: st ? { passes: st.eaglePasses, drafted: st.eagleDrafted, accepted: st.eagleAccepted, accPerPass: st.eagleAccepted / Math.max(1, st.eaglePasses), accRate: st.eagleAccepted / Math.max(1, st.eagleDrafted), tokensPerPass: st.tokens / Math.max(1, st.passes) } : null };
    };
    if (phase === 'mtpportable') {
      // the portable tiers: the side-load loads (its Q4_0 / Q8_0 matrices upload in the portable layout) and drafter 'mtp' decodes plain there (the
      // Wave 2B gate: verifyCols 8 has no word-fold verify), every stream equal to the fast tier's plain trunk
      const PP = SUITE.filter((x) => ['code-py', 'json-job'].includes(x.name));
      const R = await load('b4');
      const ref = {};
      for (const p of PP) { R.E.reset(); ref[p.name] = await sha((await gen(R.E, ids(R.E, p))).toks); }
      out.plainRef = ref; out.plainTier = tierOf(R.E);
      done(R.E);
      out.portable = {};
      for (const [tier, topts] of [['portable-wg-f16', { reduce: 'workgroup' }], ['portable-wg-f32', { reduce: 'workgroup', precision: 'f32' }]]) {
        for (const [k, url] of [['q8', '/mtp-q8.gguf'], ['q4', '/mtp-q4.gguf']]) {
          const T = await load('b4', { ggufMtpSource: url, ...topts });
          const rows = [];
          for (const p of PP) {
            const pid = ids(T.E, p);
            T.E.reset(); const off = await gen(T.E, pid);
            T.E.reset(); const on = await gen(T.E, pid, { drafter: 'mtp' });
            rows.push({ name: p.name, offEqualsFastTier: (await sha(off.toks)) === ref[p.name], onEqualsFastTier: (await sha(on.toks)) === ref[p.name], gated: on.gated, offTokPerSec: off.tokPerSec, onTokPerSec: on.tokPerSec });
          }
          out.portable[`${tier}/${k}`] = { loadMs: r3(T.loadMs), heap: T.heap, tier: tierOf(T.E), verifyCols: T.E.verifyCols, mtpHead: T.E.mtpHead, side: T.E.ggufMtpSideInfo, rows,
            exact: rows.every((r) => r.offEqualsFastTier && r.onEqualsFastTier), plain: rows.every((r) => r.gated) };
          log('portable', tier, k, JSON.stringify({ exact: out.portable[`${tier}/${k}`].exact, plain: out.portable[`${tier}/${k}`].plain, tier: T.E.adapterInfo.tier }));
          done(T.E);
        }
      }
      out.portableAllExact = Object.values(out.portable).every((x) => x.exact); out.portableAllPlain = Object.values(out.portable).every((x) => x.plain);
    } else {
    // 1. plain trunk reference (no MTP layer anywhere)
    const R = await load('b4');
    out.plain = { loadMs: r3(R.loadMs), heap: R.heap, tier: tierOf(R.E), mtpHead: R.E.mtpHead };
    const ref = {};
    for (const p of SUITE) { R.E.reset(); const g = await gen(R.E, ids(R.E, p)); ref[p.name] = { sha: await sha(g.toks), n: g.toks.length }; }
    out.plainRef = ref;
    done(R.E);
    log('plain reference done');
    // 2. trunk + Q8_0 side-load and trunk + Q4_0 side-load, both live in this page
    const A = await load('b4', { ggufMtpSource: '/mtp-q8.gguf' });
    const B = await load('b4', { ggufMtpSource: '/mtp-q4.gguf' });
    out.engines = Object.fromEntries([['q8', A], ['q4', B]].map(([k, L]) => [k, { loadMs: r3(L.loadMs), heap: L.heap, tier: tierOf(L.E), mtpHead: L.E.mtpHead, side: L.E.ggufMtpSideInfo, defaultK: L.E.mtpDefaultDraft ?? null, verifyCols: L.E.verifyCols }]));
    const EQ8 = A.E, EQ4 = B.E;
    const armsOf = (lora) => [['off', EQ8, {}], ['q8', EQ8, { drafter: 'mtp' }], ['q4', EQ4, { drafter: 'mtp' }]];
    const ab = async (prompts, refOf, rounds, label) => {
      const rows = [];
      for (const p of prompts) {
        const pid = ids(EQ8, p), row = { name: p.name, cat: p.cat, off: [], q8: [], q4: [], acc: {}, rate: {}, tpp: {}, exact: { off: true, q8: true, q4: true, offQ4Engine: null }, gated: { q8: false, q4: false } };
        for (const E of [EQ8, EQ4]) { E.reset(); await gen(E, pid, { maxNewTokens: 8 }); }
        // the Q4_0 engine's own MTP OFF run: its trunk is the same file
        EQ4.reset(); row.exact.offQ4Engine = (await sha((await gen(EQ4, pid)).toks)) === refOf(p);
        for (let i = 0; i < rounds; i++) {
          const arms = armsOf(), k = i % 3, order = [...arms.slice(k), ...arms.slice(0, k)];
          for (const [arm, E, o] of order) {
            E.reset();
            const g = await gen(E, pid, o);
            row[arm].push(g.tokPerSec);
            if (g.mtp) { row.acc[arm] = g.mtp.accPerPass; row.rate[arm] = g.mtp.accRate; row.tpp[arm] = g.mtp.tokensPerPass; }
            if (g.gated) row.gated[arm] = true;
            if ((await sha(g.toks)) !== refOf(p)) row.exact[arm] = false;
          }
        }
        for (const a of ['off', 'q8', 'q4']) row[`${a}Median`] = med(row[a]);
        row.q8Paired = row.q8.map((v, i) => v / row.off[i]); row.q4Paired = row.q4.map((v, i) => v / row.off[i]); row.q4VsQ8Paired = row.q4.map((v, i) => v / row.q8[i]);
        row.q8PairedMedian = med(row.q8Paired); row.q4PairedMedian = med(row.q4Paired); row.q4VsQ8PairedMedian = med(row.q4VsQ8Paired);
        rows.push(row);
        log(label, p.name, JSON.stringify({ off: r3(row.offMedian), q8: r3(row.q8Median), q4: r3(row.q4Median), accQ8: r3(row.acc.q8), accQ4: r3(row.acc.q4), exact: row.exact }));
      }
      return { rows, overall: { offMean: mean(rows.map((r) => r.offMedian)), q8Mean: mean(rows.map((r) => r.q8Median)), q4Mean: mean(rows.map((r) => r.q4Median)),
        q8SpeedupMedianOfPaired: med(rows.flatMap((r) => r.q8Paired)), q4SpeedupMedianOfPaired: med(rows.flatMap((r) => r.q4Paired)), q4VsQ8MedianOfPaired: med(rows.flatMap((r) => r.q4VsQ8Paired)),
        q8GeoMean: Math.exp(mean(rows.map((r) => Math.log(r.q8PairedMedian)))), q4GeoMean: Math.exp(mean(rows.map((r) => Math.log(r.q4PairedMedian)))),
        accPerPassQ8: mean(rows.map((r) => r.acc.q8)), accPerPassQ4: mean(rows.map((r) => r.acc.q4)), tokensPerPassQ8: mean(rows.map((r) => r.tpp.q8)), tokensPerPassQ4: mean(rows.map((r) => r.tpp.q4)),
        allExact: rows.every((r) => r.exact.off && r.exact.q8 && r.exact.q4 && r.exact.offQ4Engine), anyGated: rows.some((r) => r.gated.q8 || r.gated.q4) } };
    };
    out.ab = await ab(SUITE, (p) => ref[p.name].sha, ROUNDS, 'ab');
    log('ab overall', JSON.stringify(out.ab.overall));
    // 3. the Apply LoRA (10 modules, r 32) mounted on both engines: its own MTP OFF reference, then the same three arms
    const AP = 'bonsai2_4b_apply_10mod_r32';
    for (const E of [EQ8, EQ4]) { await E.loadLoraAdapter(AP, { adapterConfigUrl: '/apply/adapter_config.json', safetensorsUrl: '/apply/adapter_model.safetensors' }); E.setActiveLora(AP); }
    const LP = SUITE.filter((p) => ['apply-form', 'apply-cover'].includes(p.name));
    const loraRef = {};
    for (const p of LP) { EQ4.reset(); loraRef[p.name] = await sha((await gen(EQ4, ids(EQ4, p))).toks); }
    out.lora = { adapter: AP, ref: loraRef, differsFromBase: LP.map((p) => loraRef[p.name] !== ref[p.name].sha), ...(await ab(LP, (p) => loraRef[p.name], ROUNDS, 'lora')) };
    for (const E of [EQ8, EQ4]) E.setActiveLora(null);
    done(EQ8); done(EQ4);
    // 4. floor: the trunk + each side-load at the WebGPU 1.0 limits, OFF / ON on 4 prompts, every stream against the plain reference
    out.floor = {};
    for (const [k, url] of [['q8', '/mtp-q8.gguf'], ['q4', '/mtp-q4.gguf']]) {
      const F = await load('b4', { ggufMtpSource: url, deviceLimits: 'floor' });
      const rows = [];
      for (const p of SUITE.filter((x) => ['code-py', 'json-resume', 'rag-quote', 'prose-tech'].includes(x.name))) {
        const pid = ids(F.E, p); F.E.reset(); await gen(F.E, pid, { maxNewTokens: 8 });
        const row = { name: p.name, off: [], on: [], exact: true };
        for (let i = 0; i < ROUNDS; i++) for (const arm of i % 2 ? ['on', 'off'] : ['off', 'on']) {
          F.E.reset(); const g = await gen(F.E, pid, arm === 'on' ? { drafter: 'mtp' } : {});
          row[arm].push(g.tokPerSec); if (g.mtp) { row.accPerPass = g.mtp.accPerPass; row.accRate = g.mtp.accRate; } if (g.gated) row.gated = true;
          if ((await sha(g.toks)) !== ref[p.name].sha) row.exact = false;
        }
        row.offMedian = med(row.off); row.onMedian = med(row.on); row.pairedMedian = med(row.on.map((v, i) => v / row.off[i]));
        rows.push(row);
      }
      out.floor[k] = { loadMs: r3(F.loadMs), heap: F.heap, tier: tierOf(F.E), verifyCols: F.E.verifyCols, rows, exact: rows.every((r) => r.exact), drafted: rows.every((r) => !r.gated), speedupMedianOfPaired: med(rows.flatMap((r) => r.on.map((v, i) => v / r.off[i]))), accPerPass: mean(rows.map((r) => r.accPerPass)) };
      log('floor', k, JSON.stringify({ exact: out.floor[k].exact, speedup: out.floor[k].speedupMedianOfPaired, acc: out.floor[k].accPerPass }));
      done(F.E);
    }
    }
  }

  out.deviceErrors = errs;
  out.wasm = window.__wasm;
  return out;
}

const results = {};
for (const phase of PHASES) {
  const hs = host();
  if (hs.llamaServer.length) { console.error('llama-server started during the run: stopping'); process.exit(2); }
  for (const k of Object.keys(served)) delete served[k];
  const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480', '--enable-precise-memory-info', '--js-flags=--expose-gc'] });
  const page = await (await browser.newContext()).newPage();
  const consoleErrors = [], pageErrors = [];
  page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) consoleErrors.push(m.text()); if (m.type() === 'log' && /^\[w2\]/.test(m.text())) console.log(m.text()); });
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
  try { r = await page.evaluate(pagePhase, { phase, ROUNDS, NTOK, MTP_NTOK, QUESTIONS, FIELDS, SYS, CONTEXT, SUITE }); } catch (e) { failure = String(e?.stack ?? e); r = { phase }; }
  const devErr = Object.values(r.deviceErrors ?? {}).reduce((a, e) => a + (e?.errors?.length ?? 0) + (e?.lostReason ? 1 : 0), 0);
  const res = { when: hs.when, script: 'scripts/bench-v040-wave2-chrome.mjs', git: { head: gitHead, dirtyFiles: gitDirty }, files: fileInfo, rounds: ROUNDS, maxNewTokens: phase.startsWith('mtp') ? MTP_NTOK : NTOK, hostStart: hs, hostEnd: host(), wallSeconds: Math.round((Date.now() - t0) / 100) / 10,
    bytesServed: { ...served }, errorsTotal: { device: devErr, console: consoleErrors.length, page: pageErrors.length, wasmCalls: r.wasm ?? null }, failure, ...r, consoleErrors, pageErrors };
  const name = { fork2b: 'v040_wave2_fork_2b_m1', fork4b: 'v040_wave2_fork_4b_m1', forkmix: 'v040_wave2_fork_mixed_lora_4b_m1', forkfloor: 'v040_wave2_fork_floor_m1', e2e: 'v040_wave2_e2e_apply_4b_m1', mtpside: 'v040_wave2_mtp_sideload_4b_m1', mtpportable: 'v040_wave2_mtp_sideload_portable_4b_m1' }[phase] ?? `v040_wave2_${phase}`;
  fs.writeFileSync(path.join(OUTDIR, `${process.env.OUT_PREFIX ?? ''}${name}.json`), JSON.stringify(res, null, 1).replace(/[\u007f-\uffff]/g, (ch) => '\\u' + ch.charCodeAt(0).toString(16).padStart(4, '0')) + '\n');
  console.log(phase, failure ? `FAILED ${failure.slice(0, 600)}` : 'ok', JSON.stringify(res.errorsTotal), `${res.wallSeconds}s`);
  results[phase] = res;
  await browser.close();
}
server.close();
