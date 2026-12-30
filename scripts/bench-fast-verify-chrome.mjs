// SPDX-License-Identifier: Apache-2.0
// Row-first word-fold verify kernels (gguf/wgsl.ts ggmlQ2McWgsl) and K = 1..4 MTP drafting on Ternary-Bonsai-2-4B-PTQ1_0 + the Q4_0 MTP side-load, live in Chrome.
// Every arm runs in one page, interleaved: per prompt, ROUNDS rounds, the arm order rotated every round; speedups are paired within a round.
// Arms: old0 / old1 .. old4 = the engine at git revision OLD_REV (built from git archive), plain and MTP K; new0 .. new4 = this working tree; newd = MTP with no draft count (automatic);
// oldl / newl = prompt lookup, up to 7 drafts.
// Every token stream is hashed (SHA-256) and compared with new0's and old0's.
//   node scripts/bench-fast-verify-chrome.mjs <trunk.gguf> <mtp-sideload.gguf> <out.json>
// Env: PROMPTS (comma list of suite names, default all), ROUNDS (3), NTOK (128), ARMS (old0,old1,new0,new1,new2,new3,new4), OLD_REV (e9d56d4, the merge this work started from), LIMITS=floor.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os'; import crypto from 'node:crypto';
import { execSync } from 'node:child_process'; import { build } from 'esbuild'; import { pathToFileURL, fileURLToPath } from 'node:url';
import { SUITE } from './lib/suite12.mjs';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);
const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const [TRUNK, SIDE, OUT] = process.argv.slice(2);
if (!TRUNK || !SIDE || !OUT) { console.error('usage: node scripts/bench-fast-verify-chrome.mjs <trunk.gguf> <mtp-sideload.gguf> <out.json>'); process.exit(2); }
const sh = (c) => { try { return execSync(c, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const host = () => ({ when: new Date().toISOString(), loadavg: os.loadavg().map((v) => +v.toFixed(2)), llamaServer: sh('pgrep -lx llama-server') });
const hostStart = host();
if (hostStart.llamaServer) { console.error('llama-server is running: stop it before Chrome timing'); process.exit(2); }
const names = process.env.PROMPTS ? process.env.PROMPTS.split(',') : SUITE.map((p) => p.name), prompts = SUITE.filter((p) => names.includes(p.name));
const ROUNDS = Number(process.env.ROUNDS ?? 3), NTOK = Number(process.env.NTOK ?? 128), ARMS = (process.env.ARMS ?? 'old0,old1,new0,new1,new2,new3,new4').split(',');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'fast-verify-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'eng.mjs'), logLevel: 'warning' });
const OLD_REV = process.env.OLD_REV ?? 'e9d56d4', hasOld = ARMS.some((a) => a.startsWith('old'));
if (hasOld) {
  execSync(`mkdir -p "${tmp}/old" && git -C "${REPO}" archive ${OLD_REV} src | tar -x -C "${tmp}/old"`);
  await build({ entryPoints: [path.join(tmp, 'old/src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'old.mjs'), logLevel: 'warning' });
}
const FILES = { '/old.mjs': path.join(tmp, 'old.mjs'), '/eng.mjs': path.join(tmp, 'eng.mjs'), '/trunk.gguf': TRUNK, '/side.gguf': SIDE };
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(`<!doctype html><script type="module">import * as d from '/eng.mjs'; window.__d = d; window.__ready = true;</script>`); return; }
  const f = FILES[u]; if (!f) { res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end(); return; }
  const st = fs.statSync(f), m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? ''), ct = f.endsWith('.mjs') ? 'application/javascript' : 'application/octet-stream';
  if (m) { const a = Number(m[1]), b = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1; res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 }); fs.createReadStream(f, { start: a, end: b }).pipe(res); }
  else { res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size }); fs.createReadStream(f).pipe(res); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage(), consoleErrors = [], pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) consoleErrors.push(m.text()); if (/^\[fv\]/.test(m.text())) console.log(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));
await page.addInitScript(() => {
  window.__wasm = 0;
  for (const k of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) { const o = WebAssembly[k]; if (o) WebAssembly[k] = function (...a) { window.__wasm++; return o.apply(this, a); }; }
  for (const k of ['Module', 'Instance']) { const O = WebAssembly[k]; WebAssembly[k] = new Proxy(O, { construct(t, a) { window.__wasm++; return Reflect.construct(t, a); } }); }
});
await page.goto(`http://127.0.0.1:${server.address().port}/`); await page.waitForFunction(() => window.__ready === true);
const r = await page.evaluate(async ({ prompts, ROUNDS, NTOK, ARMS, LIMITS }) => {
  const sha = async (ids) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new Uint32Array(ids)))].map((b) => b.toString(16).padStart(2, '0')).join('');
  const med = (a) => { const s = [...a].sort((x, y) => x - y), n = s.length; return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  const engines = {}, load = {};
  for (const k of ['old', 'new']) if (ARMS.some((a) => a.startsWith(k))) {
    const t0 = performance.now();
    engines[k] = await (k === 'old' ? await import('/old.mjs') : window.__d).loadGguf('/trunk.gguf', { maxContext: 2048, ggufMtpSource: '/side.gguf', ...(LIMITS ? { deviceLimits: LIMITS } : {}) });
    const v = engines[k].vramReport?.() ?? null; load[k] = { ms: performance.now() - t0, tier: engines[k].adapterInfo.tier, vram: v, limits: { wg: engines[k].device.limits.maxComputeWorkgroupStorageSize, binding: engines[k].device.limits.maxStorageBufferBindingSize } };
  }
  const gen = async (arm, ids, n) => {
    const E = engines[arm.slice(0, 3)], dflt = arm === 'newd', look = arm.endsWith('l'), K = look ? 0 : dflt ? 1 : Number(arm.slice(3)); E.mtpAccGate.clear(); E.lastEagleStats = null; E.reset();
    let tf = 0; const toks = []; for await (const c of E.generateIds(ids, { maxNewTokens: n, ...(K ? { drafter: 'mtp', ...(dflt ? {} : { draft: K }) } : look ? { draft: 7 } : {}) })) { if (!toks.length) tf = performance.now(); toks.push(c.token); }
    const dt = performance.now() - tf, st = K ? E.lastEagleStats : null; if (K && !st) throw Error('MTP arm decoded plain');
    return { toks, tps: ((toks.length - 1) * 1000) / dt, tau: st ? st.tokens / Math.max(1, st.passes) : 1, acc: st ? st.eagleAccepted / Math.max(1, st.eaglePasses) : 0, autoK: st?.autoK ?? null };
  };
  const rows = [];
  for (const p of prompts) {
    const ids = Object.values(engines)[0].tok.encodeChat(p.messages, { enableThinking: false }), row = { name: p.name, cat: p.cat, promptTokens: ids.length, arms: {} };
    for (const a of ARMS) { row.arms[a] = { tps: [], tau: 0, acc: 0, sha: null, n: 0, stable: true }; await gen(a, ids, 12); }
    for (let i = 0; i < ROUNDS; i++) for (let q = 0; q < ARMS.length; q++) {
      const a = ARMS[(q + i * 2) % ARMS.length], g = await gen(a, ids, NTOK), h = await sha(g.toks), x = row.arms[a];
      x.tps.push(g.tps); x.tau = g.tau; x.acc = g.acc; x.n = g.toks.length; if (g.autoK) x.autoK = g.autoK; if (x.sha && x.sha !== h) x.stable = false; x.sha ??= h;
    }
    rows.push(row); console.log('[fv]', p.name.padEnd(12), ARMS.map((a) => `${a} ${med(row.arms[a].tps).toFixed(1)}`).join('  '), 'exact', new Set(ARMS.map((a) => row.arms[a].sha)).size === 1);
  }
  return { load, rows, wasm: window.__wasm, deviceErrors: Object.fromEntries(Object.entries(engines).map(([k, E]) => [k, E.deviceErrors()])) };
}, { prompts, ROUNDS, NTOK, ARMS, LIMITS: process.env.LIMITS ?? null });
const sha256File = (f) => { const h = crypto.createHash('sha256'), fd = fs.openSync(f, 'r'), b = Buffer.alloc(16 << 20); let n; while ((n = fs.readSync(fd, b, 0, b.length)) > 0) h.update(b.subarray(0, n)); fs.closeSync(fd); return h.digest('hex'); };
const out = { script: 'scripts/bench-fast-verify-chrome.mjs', headSha: sh(`git -C "${REPO}" rev-parse --short HEAD`), worktreeClean: sh(`git -C "${REPO}" status --porcelain -- src package.json`) === '', chrome: browser.version(), files: Object.fromEntries([['trunk', TRUNK], ['side', SIDE]].map(([k, f]) => [k, { name: path.basename(f), bytes: fs.statSync(f).size, sha256: sha256File(f) }])), rounds: ROUNDS, maxNewTokens: NTOK, arms: ARMS, oldRev: hasOld ? sh(`git -C "${REPO}" rev-parse ${OLD_REV}`) : null, deviceLimits: process.env.LIMITS ?? 'adapter', hostStart, hostEnd: host(), ...r, consoleErrors, pageErrors };
fs.writeFileSync(OUT, JSON.stringify(out, null, 1) + '\n');
const bad = out.rows.filter((row) => new Set(ARMS.map((a) => row.arms[a].sha)).size !== 1 || ARMS.some((a) => !row.arms[a].stable));
console.log(`exact ${out.rows.length - bad.length}/${out.rows.length}; console ${consoleErrors.length} page ${pageErrors.length} wasm ${r.wasm} device ${JSON.stringify(r.deviceErrors)}; load ${JSON.stringify(Object.fromEntries(Object.entries(r.load).map(([k, v]) => [k, Math.round(v.ms)])))}`);
for (const b of bad) console.log('DIFF', b.name, JSON.stringify(Object.fromEntries(ARMS.map((a) => [a, b.arms[a].sha.slice(0, 8)]))));
await browser.close(); server.close(); fs.rmSync(tmp, { recursive: true, force: true });
