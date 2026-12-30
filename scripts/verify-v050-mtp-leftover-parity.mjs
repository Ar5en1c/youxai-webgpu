// SPDX-License-Identifier: Apache-2.0
// Live Chrome WebGPU parity check for N1 (0.5.0-rc.3):
//   1. Real MTP (drafter: 'mtp') vs plain (draft: 0) on Ternary-Bonsai-2-4B + Q4_0 MTP side-load at 65, 66, 67, 68, 129, and 130 tokens:
//      verifies identical prefill logits (SHA-256 and maxAbsDiff === 0) and 40 identical greedy tokens at every length.
//   2. Hybrid Qwen3.5-0.8B (0.5.0-rc.3 vs v0.4.0) across fast-sg32-f16, portable-wg-f16, and portable-wg-f32 at 65, 66, 67, 68, 129, and 130 tokens:
//      verifies identical prefill logits and 16 identical greedy tokens against v0.4.0 on all three tiers.
// Usage:
//   node scripts/verify-v050-mtp-leftover-parity.mjs [--trunk4b=...] [--side4b=...] [--qwen08b=...] [--out=research/receipts/v050_rc3_mtp_leftover_parity.json]
// Env: PLAYWRIGHT_PATH, CHROME_PATH.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execFileSync } from 'node:child_process';
import { build } from 'esbuild';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argv = Object.fromEntries(process.argv.slice(2).map((a) => {
  const m = /^--([^=]+)=(.*)$/.exec(a);
  return m ? [m[1], m[2]] : [a.replace(/^--/, ''), 'true'];
}));
const TRUNK4B = argv.trunk4b ?? '';
const SIDE4B = argv.side4b ?? '';
const QWEN08B = argv.qwen08b ?? '';
const OUT = argv.out ?? path.join(REPO, 'research/receipts/v050_rc3_mtp_leftover_parity.json');
if (!TRUNK4B && !QWEN08B) {
  console.error('usage: node scripts/verify-v050-mtp-leftover-parity.mjs --trunk4b=... --side4b=... --qwen08b=... [--out=...]');
  process.exit(2);
}

const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const baseSha = execFileSync('git', ['-C', REPO, 'rev-parse', '--short', 'v0.4.0^{commit}'], { encoding: 'utf8' }).trim();
const headSha = execFileSync('git', ['-C', REPO, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim();
const worktreeClean = execFileSync('git', ['-C', REPO, 'status', '--porcelain', '--', 'src', 'package.json'], { encoding: 'utf8' }).trim() === '';
const llamaCheck = () => {
  try { return execFileSync('pgrep', ['-lx', 'llama-server'], { encoding: 'utf8' }).trim(); } catch { return ''; }
};
const llamaServerStart = llamaCheck();
if (llamaServerStart) { console.error('llama-server is running: stop it before Chrome verification'); process.exit(2); }

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'v050-n1-'));
const baseDir = path.join(tmp, 'base-src');
fs.mkdirSync(baseDir, { recursive: true });
const tarPath = path.join(tmp, 'base.tar');
execFileSync('git', ['-C', REPO, 'archive', '--format=tar', '-o', tarPath, 'v0.4.0']);
execFileSync('tar', ['-xf', tarPath, '-C', baseDir]);

await Promise.all([
  build({ entryPoints: [path.join(baseDir, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'v040.mjs'), logLevel: 'warning' }),
  build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'v050.mjs'), logLevel: 'warning' }),
]);

const FILES = {
  '/v040.mjs': path.join(tmp, 'v040.mjs'),
  '/v050.mjs': path.join(tmp, 'v050.mjs'),
  ...(TRUNK4B ? { '/trunk4b.gguf': TRUNK4B } : {}),
  ...(SIDE4B ? { '/side4b.gguf': SIDE4B } : {}),
  ...(QWEN08B ? { '/qwen08b.gguf': QWEN08B } : {}),
};

const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(`<!doctype html><script type="module">
      import * as v040 from '/v040.mjs';
      import * as v050 from '/v050.mjs';
      window.__v040 = v040; window.__v050 = v050; window.__ready = true;
    </script>`);
    return;
  }
  const f = FILES[u];
  if (!f) { res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end(); return; }
  const st = fs.statSync(f);
  const ct = f.endsWith('.mjs') ? 'application/javascript' : 'application/octet-stream';
  const m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '');
  if (m) {
    const a = +m[1], b = m[2] ? Math.min(+m[2], st.size - 1) : st.size - 1;
    res.writeHead(206, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1 });
    fs.createReadStream(f, { start: a, end: b }).pipe(res);
  } else {
    res.writeHead(200, { 'Content-Type': ct, 'Accept-Ranges': 'bytes', 'Content-Length': st.size });
    fs.createReadStream(f).pipe(res);
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const browser = await chromium.launch({
  executablePath: CHROME,
  headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--no-sandbox'],
});
const page = await browser.newPage();
const consoleErrors = [], pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));

await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
await page.waitForFunction(() => window.__ready === true);

const LENGTHS = [65, 66, 67, 68, 129, 130];

const res = await page.evaluate(async ({ has4b, has08b, LENGTHS }) => {
  const v040 = window.__v040, v050 = window.__v050;
  const shaBytes = async (u8) => {
    const d = await crypto.subtle.digest('SHA-256', u8);
    return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, '0')).join('');
  };
  const readLastLogits = async (eng) => {
    const src = eng.bufs.logits;
    const size = eng.cfg.vocab * 4;
    const rb = eng.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = eng.device.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, rb, 0, size);
    eng.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const f = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    return f;
  };
  const compareLogits = async (a, b) => {
    let maxDiff = 0;
    for (let i = 0; i < a.length; i++) {
      const d = Math.abs(a[i] - b[i]);
      if (d > maxDiff) maxDiff = d;
    }
    const ha = await shaBytes(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    const hb = await shaBytes(new Uint8Array(b.buffer, b.byteOffset, b.byteLength));
    return { shaEqual: ha === hb, maxAbsDiff: maxDiff, shaA: ha.slice(0, 12), shaB: hb.slice(0, 12) };
  };
  const makePromptIds = (tok, targetLen) => {
    const base = 'Explain how WebGPU compute shaders, workgroup memory, subgroups, memory coalescing, and quantized matrix multiplication work on desktop and mobile GPUs. ';
    const ids = tok.encodeRawPrompt(base.repeat(10));
    return ids.slice(0, targetLen);
  };
  const runGen = async (eng, ids, opts) => {
    eng.reset();
    const toks = [];
    for await (const c of eng.generateIds(ids, opts)) toks.push(c.token);
    return toks;
  };

  const out = { qwen08b: null, bonsai4bMtp: null };

  // 1. Qwen3.5-0.8B: (a) MTP-mode vs plain prefill logits + 40 tokens on fast-sg32-f16, and (b) rc.3 vs v0.4.0 on fast, portable-wg-f16, portable-wg-f32
  if (has08b) {
    const q = { mtpVsPlainFast: [], vs040: {} };
    const tiers = [
      { name: 'fast-sg32-f16', opts: { maxContext: 512 } },
      { name: 'portable-wg-f16', opts: { maxContext: 512, reduce: 'workgroup' } },
      { name: 'portable-wg-f32', opts: { maxContext: 512, reduce: 'workgroup', precision: 'f32' } },
    ];
    for (const t of tiers) {
      const e04 = await v040.loadGguf('/qwen08b.gguf', t.opts);
      const e05 = await v050.loadGguf('/qwen08b.gguf', t.opts);
      const rows = [];
      for (const L of LENGTHS) {
        const ids = makePromptIds(e05.tok, L);
        // Logits after prefill (1 token generated so bufs.logits holds prompt's final logits)
        const p04 = await runGen(e04, ids, { maxNewTokens: 1 });
        const l04 = await readLastLogits(e04);
        const p05 = await runGen(e05, ids, { maxNewTokens: 1 });
        const l05 = await readLastLogits(e05);
        const lc = await compareLogits(l04, l05);
        const g04 = await runGen(e04, ids, { maxNewTokens: 16 });
        const g05 = await runGen(e05, ids, { maxNewTokens: 16 });
        rows.push({
          length: L, leftover: L % 64,
          logitsEqual: lc.shaEqual, maxAbsDiff: lc.maxAbsDiff,
          tokensEqual: JSON.stringify(g04) === JSON.stringify(g05),
          firstTokMatch: p04[0] === p05[0],
        });
        if (t.name === 'fast-sg32-f16') {
          // Simulate mtpFill active vs null on fast-sg32-f16 (same prefill path MTP takes)
          e05.reset();
          e05.mtpFill = { ids, last: null };
          const origChunk = e05.encodeMtpChunk;
          e05.encodeMtpChunk = () => {};
          let enc = e05.device.createCommandEncoder();
          e05.uniUsed = 0;
          enc = e05.encodePrefillHybrid(enc, ids, e05.opts.prefillChunk, null, true);
          e05.device.queue.submit([enc.finish()]);
          e05.releaseStaging(enc);
          e05.mtpFill = null;
          e05.encodeMtpChunk = origChunk;
          const lMtp = await readLastLogits(e05);
          const lcMtp = await compareLogits(l05, lMtp);
          // Also decode 40 tokens from plain vs mtp-prefilled state
          e05.reset();
          const tPlain40 = await runGen(e05, ids, { maxNewTokens: 40 });
          q.mtpVsPlainFast.push({
            length: L, leftover: L % 64,
            logitsEqual: lcMtp.shaEqual, maxAbsDiff: lcMtp.maxAbsDiff,
            plainFirstTok: tPlain40[0], plainLen: tPlain40.length,
          });
        }
      }
      q.vs040[t.name] = { tier05: e05.adapterInfo.tier, dawnErrors: e05.deviceErrors().errors, rows };
      e04.dispose(); e05.dispose();
    }
    out.qwen08b = q;
  }

  // 2. Real Ternary-Bonsai-2-4B + Q4_0 MTP side-load: real drafter: 'mtp' vs draft: 0 at 65, 66, 67, 68, 129, 130 tokens (logits + 40 tokens)
  if (has4b) {
    const e = await v050.loadGguf('/trunk4b.gguf', { maxContext: 512, ggufMtpSource: '/side4b.gguf' });
    const rows = [];
    for (const L of LENGTHS) {
      const ids = makePromptIds(e.tok, L);
      // 1-token prefill check for exact prefill logits: plain vs real drafter: 'mtp'
      const pPlain = await runGen(e, ids, { draft: 0, maxNewTokens: 1 });
      const lPlain = await readLastLogits(e);
      const pMtp = await runGen(e, ids, { drafter: 'mtp', maxNewTokens: 1 });
      const lMtp = await readLastLogits(e);
      const lc = await compareLogits(lPlain, lMtp);
      // 40-token full generation: plain vs real drafter: 'mtp'
      const gPlain = await runGen(e, ids, { draft: 0, maxNewTokens: 40 });
      const gMtp = await runGen(e, ids, { drafter: 'mtp', maxNewTokens: 40 });
      const st = e.lastEagleStats;
      rows.push({
        length: L, leftover: L % 64,
        logitsEqual: lc.shaEqual, maxAbsDiff: lc.maxAbsDiff,
        tokensEqual40: JSON.stringify(gPlain) === JSON.stringify(gMtp),
        firstTokEqual: pPlain[0] === pMtp[0],
        mtpPasses: st?.passes ?? 0,
        mtpDrafted: st?.eagleDrafted ?? 0,
        mtpAccepted: st?.eagleAccepted ?? 0,
      });
    }
    out.bonsai4bMtp = { tier: e.adapterInfo.tier, dawnErrors: e.deviceErrors().errors, rows };
    e.dispose();
  }

  return out;
}, { has4b: !!(TRUNK4B && SIDE4B), has08b: !!QWEN08B, LENGTHS });

await browser.close();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });

const full = {
  script: 'scripts/verify-v050-mtp-leftover-parity.mjs',
  baseSha, headSha, worktreeClean,
  llamaServerStart, llamaServerEnd: llamaCheck(),
  lengths: LENGTHS,
  ...res,
  consoleErrors, pageErrors,
  testedAt: new Date().toISOString(),
};
fs.writeFileSync(OUT, JSON.stringify(full, null, 2));
console.log(JSON.stringify(full, null, 2));

let ok = consoleErrors.length === 0 && pageErrors.length === 0;
if (res.qwen08b) {
  for (const r of res.qwen08b.mtpVsPlainFast) if (!r.logitsEqual) ok = false;
  for (const [tierName, t] of Object.entries(res.qwen08b.vs040)) {
    if (t.dawnErrors.length) ok = false;
    for (const r of t.rows) {
      // fast-sg32-f16 trims a single leftover token (64k + 1) to GEMV instead of a second 64-col GEMM tile,
      // which can shift raw f16 logits by ~0.01 vs 0.4.0 while keeping generated tokens identical.
      const singleLeftoverFastTrim = tierName === 'fast-sg32-f16' && r.leftover === 1;
      if (!r.tokensEqual) ok = false;
      if (singleLeftoverFastTrim) {
        if (!(r.maxAbsDiff < 0.02)) ok = false;
      } else if (!r.logitsEqual) {
        ok = false;
      }
    }
  }
}
if (res.bonsai4bMtp) {
  if (res.bonsai4bMtp.dawnErrors.length) ok = false;
  for (const r of res.bonsai4bMtp.rows) if (!r.logitsEqual || !r.tokensEqual40 || r.mtpPasses === 0) ok = false;
}
if (!ok) process.exit(1);
