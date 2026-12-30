// SPDX-License-Identifier: Apache-2.0
// Where a verify pass spends its time, per kernel, at B = K + 1 columns, on a GGUF trunk with an MTP side-load (live Chrome WebGPU, GPU timestamps).
// Two views per B: 'pass' times the whole recorded op list in one compute pass (the real cost), 'each' gives every dispatch its own pass (attribution; the
// per-pass overhead makes its sum larger). The plain step, the MTP sync pass and the draft chain are timed the same way, all interleaved per rep.
//   node scripts/profile-verify-chrome.mjs <trunk.gguf> <mtp-sideload.gguf> <out.json>
// Env: KS (default 1,2,3,4,7), REPS (5), ENGINE_OPTS (JSON merged into the loadGguf options), PLAYWRIGHT_PATH, CHROME_PATH.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execSync } from 'node:child_process';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);
const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const [TRUNK, SIDE, OUT] = process.argv.slice(2);
if (!TRUNK || !SIDE || !OUT) { console.error('usage: node scripts/profile-verify-chrome.mjs <trunk.gguf> <mtp-sideload.gguf> <out.json>'); process.exit(2); }
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
if (sh('pgrep -lx llama-server')) { console.error('llama-server is running: stop it before Chrome timing'); process.exit(2); }
const KS = (process.env.KS ?? '1,2,3,4,7').split(',').map(Number), REPS = Number(process.env.REPS ?? 5), OPTS = JSON.parse(process.env.ENGINE_OPTS ?? '{}');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'prof-verify-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'eng.mjs'), logLevel: 'warning' });
const FILES = { '/eng.mjs': path.join(tmp, 'eng.mjs'), '/trunk.gguf': TRUNK, '/side.gguf': SIDE };
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(`<!doctype html><script type="module">import * as d from '/eng.mjs'; window.__d = d; window.__ready = true;</script>`); return; }
  const f = FILES[u];
  if (!f) { res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end(); return; }
  const st = fs.statSync(f), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? ''), ct = f.endsWith('.mjs') ? 'application/javascript' : 'application/octet-stream';
  if (m) { const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1; res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 }); fs.createReadStream(f, { start: a, end: b }).pipe(res); }
  else { res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size }); fs.createReadStream(f).pipe(res); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480', '--disable-dawn-features=timestamp_quantization'] });
const page = await (await browser.newContext()).newPage();
const errors = [];
page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) errors.push(m.text()); });
page.on('pageerror', (e) => errors.push(String(e)));
await page.goto(`http://127.0.0.1:${server.address().port}/`);
await page.waitForFunction(() => window.__ready === true);
const loadavg = os.loadavg();
const r = await page.evaluate(async ({ KS, REPS, OPTS }) => {
  const E = await window.__d.loadGguf('/trunk.gguf', { maxContext: 2048, ggufMtpSource: '/side.gguf', timestamps: true, ...OPTS });
  const d = E.device, med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
  // sets: [{ key, ops, each }] timed in one submit per set
  const time = async (ops, each) => {
    const n = each ? ops.length : 1, qs = d.createQuerySet({ type: 'timestamp', count: 2 * n });
    const res = d.createBuffer({ size: 16 * n, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }), rd = d.createBuffer({ size: 16 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder(), put = (p, o) => { p.setPipeline(o.p); p.setBindGroup(0, o.bg); p.dispatchWorkgroups(...o.grid); };
    const ts = (i) => ({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
    if (!each) { const w = enc.beginComputePass(); ops.forEach((o) => put(w, o)); w.end(); const p = enc.beginComputePass(ts(0)); for (const o of ops) put(p, o); p.end(); } // one untimed warm pass first
    else ops.forEach((o, i) => { const p = enc.beginComputePass(ts(i)); put(p, o); p.end(); });
    enc.resolveQuerySet(qs, 0, 2 * n, res, 0); enc.copyBufferToBuffer(res, 0, rd, 0, 16 * n); d.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ); const t = new BigUint64Array(rd.getMappedRange().slice(0)); rd.unmap(); rd.destroy(); res.destroy(); qs.destroy();
    return Array.from({ length: n }, (_, i) => Number(t[2 * i + 1] - t[2 * i]) / 1e6);
  };
  const ids = E.tok.encodeChat([{ role: 'user', content: 'Write a Python function `merge_intervals(intervals)` that merges overlapping intervals, with a docstring and three doctest examples.' }], { enableThinking: false });
  const out = { tier: E.adapterInfo.tier, maxWg: d.limits.maxComputeWorkgroupStorageSize, B: {} };
  for (const K of KS) {
    E.reset(); for await (const c of E.generateIds(ids, { maxNewTokens: 8 })) {}
    const step = E.decodeOps;
    E.reset(); for await (const c of E.generateIds(ids, { maxNewTokens: 24, drafter: 'mtp', draft: K })) {}
    const g = E.gres, ch = E.mtpChain;
    const sets = { step, verify: g.verify[0], sync: ch.ops.slice(0, ch.syncOps), chain: ch.ops, tail: [g.feat, g.accept, ...g.commit, ...g.replay[0]] };
    const pass = Object.fromEntries(Object.keys(sets).map((k) => [k, []])), each = { step: [], verify: [], chain: [] };
    for (let i = 0; i < REPS; i++) for (const k of Object.keys(sets)) pass[k].push((await time(sets[k], false))[0]);
    for (let i = 0; i < REPS; i++) for (const k of Object.keys(each)) each[k].push(await time(sets[k], true));
    const agg = (k) => { const by = {}; sets[k].forEach((o, i) => { const l = o.p.label, e = (by[l] ??= { ms: 0, n: 0 }); e.ms += med(each[k].map((r) => r[i])); e.n++; }); return Object.fromEntries(Object.entries(by).sort((a, b) => b[1].ms - a[1].ms).map(([l, e]) => [l, { ms: +e.ms.toFixed(3), n: e.n }])); };
    out.B[K + 1] = { K, passMs: Object.fromEntries(Object.entries(pass).map(([k, v]) => [k, +med(v).toFixed(3)])), raw: pass, dispatches: Object.fromEntries(Object.entries(sets).map(([k, v]) => [k, v.length])), byKernel: { step: agg('step'), verify: agg('verify'), chain: agg('chain') } };
    E.reset();
  }
  out.deviceErrors = E.deviceErrors(); out.vram = E.vramReport?.() ?? null;
  return out;
}, { KS, REPS, OPTS });
fs.writeFileSync(OUT, JSON.stringify({ when: new Date().toISOString(), loadavg, chrome: browser.version(), ...r, errors }, null, 1) + '\n');
for (const [B, v] of Object.entries(r.B)) {
  console.log(`B=${B} pass ms ${JSON.stringify(v.passMs)} verify/step ${(v.passMs.verify / v.passMs.step).toFixed(2)} round/step ${((v.passMs.verify + v.passMs.chain + v.passMs.tail) / v.passMs.step).toFixed(2)}`);
  for (const [l, e] of Object.entries(v.byKernel.verify).slice(0, 14)) console.log(`    ${l.padEnd(52)} n ${String(e.n).padStart(3)}  ${e.ms.toFixed(2)}`);
}
const s = Object.values(r.B)[0].byKernel; console.log('plain step'); for (const [l, e] of Object.entries(s.step).slice(0, 14)) console.log(`    ${l.padEnd(52)} n ${String(e.n).padStart(3)}  ${e.ms.toFixed(2)}`);
const lc = Object.values(r.B).find((v) => v.K === 3) ?? Object.values(r.B)[0]; console.log('draft chain K', lc.K); for (const [l, e] of Object.entries(lc.byKernel.chain).slice(0, 14)) console.log(`    ${l.padEnd(52)} n ${String(e.n).padStart(3)}  ${e.ms.toFixed(2)}`);
console.log('errors', errors.length, JSON.stringify(r.deviceErrors), 'maxWg', r.maxWg);
await browser.close(); server.close();
