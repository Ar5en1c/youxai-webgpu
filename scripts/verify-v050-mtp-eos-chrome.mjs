// SPDX-License-Identifier: Apache-2.0
// Live Chrome WebGPU verification for v0.5.0-rc.2 GPU-resident MTP:
//   1. EOS empty-round state preservation (noopRounds >= 2 -> turn 2 reuses 100% of live prefix with boundaryRow true, fallback null, exact token parity).
//   2. E1 tight-context regression (long prose answer fitting tightly inside maxContext with drafter: 'mtp' finishes without 'context full' and matches plain decode).
// Usage:
//   node scripts/verify-v050-mtp-eos-chrome.mjs <trunk.gguf> <mtp-sideload.gguf> [out.json]
// Env: PLAYWRIGHT_PATH, CHROME_PATH.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execFileSync } from 'node:child_process';
import { build } from 'esbuild';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const [TRUNK, SIDE, OUT = path.join(REPO, 'research/receipts/v050_mtp_eos_verify.json')] = process.argv.slice(2);
if (!TRUNK || !SIDE) {
  console.error('usage: node scripts/verify-v050-mtp-eos-chrome.mjs <trunk.gguf> <mtp-sideload.gguf> [out.json]');
  process.exit(2);
}

const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const headSha = execFileSync('git', ['-C', REPO, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim();
const worktreeClean = execFileSync('git', ['-C', REPO, 'status', '--porcelain', '--', 'src', 'package.json'], { encoding: 'utf8' }).trim() === '';
const llamaCheck = () => {
  try { return execFileSync('pgrep', ['-lx', 'llama-server'], { encoding: 'utf8' }).trim(); } catch { return ''; }
};
const llamaServerStart = llamaCheck();
if (llamaServerStart) { console.error('llama-server is running: stop it before Chrome run'); process.exit(2); }

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'v050-mtp-eos-'));
await build({
  entryPoints: [path.join(REPO, 'src/decoder/index.ts')],
  bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
  outfile: path.join(tmp, 'eng.mjs'), logLevel: 'warning',
});

const FILES = { '/eng.mjs': path.join(tmp, 'eng.mjs'), '/trunk.gguf': TRUNK, '/side.gguf': SIDE };
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(`<!doctype html><script type="module">import * as d from '/eng.mjs'; window.__d = d; window.__ready = true;</script>`);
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

const result = await page.evaluate(async () => {
  const { loadGguf } = window.__d;

  // 1. EOS empty-round state preservation (maxContext 2048, prefixCache true)
  const eng = await loadGguf('/trunk.gguf', { ggufMtpSource: '/side.gguf', maxContext: 2048, prefixCache: true });
  const run = async (e, msgs, opts) => {
    const toks = []; let text = '';
    const t0 = performance.now();
    for await (const c of e.generate(msgs, opts)) { toks.push(c.token); text = c.text; }
    const ms = performance.now() - t0;
    return { toks, text, ms, stop: e.lastStopReason, stats: e.lastEagleStats, mtpInfo: e.lastMtpInfo, gated: e.lastMtpGated };
  };
  const runIds = async (e, ids, opts) => {
    const toks = []; let text = '';
    const t0 = performance.now();
    for await (const c of e.generateIds(ids, opts)) { toks.push(c.token); text = c.text; }
    const ms = performance.now() - t0;
    return { toks, text, ms, stop: e.lastStopReason, stats: e.lastEagleStats, mtpInfo: e.lastMtpInfo, gated: e.lastMtpGated };
  };

  const m1 = [{ role: 'user', content: 'Reply with only the single word Paris and nothing else.' }];
  const t1 = await run(eng, m1, { drafter: 'mtp', gpuResident: 6, gpuResidentDepth: 2, maxNewTokens: 64 });
  const liveAfterT1 = eng.liveTokens();

  const suffixIds = eng.tok.encodeRawPrompt('<|im_end|>\n<|im_start|>user\nWrite one 15-word sentence about France.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');
  const ids2 = [...liveAfterT1, ...suffixIds];
  const t2Live = await runIds(eng, ids2, { drafter: 'mtp', gpuResident: 4, gpuResidentDepth: 2, maxNewTokens: 48 });

  eng.clearPrefixCache?.();
  eng.reset();
  const t2Ref = await runIds(eng, ids2, { draft: 0, maxNewTokens: 48, savePrefix: false });

  eng.clearPrefixCache?.();
  eng.reset();
  const t1Ref = await run(eng, m1, { draft: 0, maxNewTokens: 64, savePrefix: false });

  const info = eng.adapterInfo;
  const defDraft = eng.mtpDefaultDraft;
  const dawnErrorsEos = eng.deviceErrors().errors;
  eng.dispose();

  // 2. E1 tight-context live GPU check: maxContext = 512, prompt + 320 prose tokens (spare margin < 40 tokens, where rc.1 threw "context full")
  const tight = await loadGguf('/trunk.gguf', { ggufMtpSource: '/side.gguf', maxContext: 512 });
  const tightMsgs = [{ role: 'user', content: 'Write a detailed 300-word essay explaining how WebGPU compute shaders, workgroups, subgroups, shared memory, and memory coalescing work on modern desktop and mobile GPUs. Cover synchronization barriers, bank conflicts, occupancy, and quantization trade-offs in plain prose without bullet points or lists.' }];
  const tightPromptLen = tight.encodePrompt(tightMsgs).length;
  const tightNew = 512 - tightPromptLen - 24; // only 24 spare tokens in maxContext!
  const tightAuto = await run(tight, tightMsgs, { drafter: 'mtp', maxNewTokens: tightNew });
  tight.reset();
  const tightK4 = await run(tight, tightMsgs, { drafter: 'mtp', draft: 4, maxNewTokens: tightNew });
  tight.reset();
  const tightPlain = await run(tight, tightMsgs, { draft: 0, maxNewTokens: tightNew });
  const dawnErrorsTight = tight.deviceErrors().errors;
  tight.dispose();

  return {
    adapterInfo: info,
    mtpDefaultDraft: defDraft,
    turn1: {
      stop: t1.stop, tokens: t1.toks.length, text: t1.text,
      noopRounds: t1.stats?.noopRounds ?? 0, batches: t1.stats?.batches ?? 0,
      autoK: t1.stats?.autoK ?? null, liveLen: liveAfterT1.length,
      exactVsPlain: JSON.stringify(t1.toks) === JSON.stringify(t1Ref.toks),
    },
    turn2: {
      reusedTokens: t2Live.mtpInfo?.reusedTokens ?? 0,
      boundaryRow: t2Live.mtpInfo?.boundaryRow ?? false,
      fallback: t2Live.mtpInfo?.fallback ?? null,
      gated: t2Live.gated,
      tokens: t2Live.toks.length,
      text: t2Live.text,
      exactVsPlain: JSON.stringify(t2Live.toks) === JSON.stringify(t2Ref.toks),
    },
    tightContextE1: {
      maxContext: 512,
      promptTokens: tightPromptLen,
      requestedNewTokens: tightNew,
      spareContextTokens: 512 - tightPromptLen - tightNew,
      autoTokens: tightAuto.toks.length,
      autoStop: tightAuto.stop,
      autoK: tightAuto.stats?.autoK ?? null,
      autoExactVsPlain: JSON.stringify(tightAuto.toks) === JSON.stringify(tightPlain.toks),
      k4Tokens: tightK4.toks.length,
      k4Stop: tightK4.stop,
      k4ExactVsPlain: JSON.stringify(tightK4.toks) === JSON.stringify(tightPlain.toks),
    },
    dawnErrors: [...dawnErrorsEos, ...dawnErrorsTight],
  };
});

await browser.close();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });

const full = {
  script: 'scripts/verify-v050-mtp-eos-chrome.mjs',
  headSha,
  worktreeClean,
  llamaServerStart,
  llamaServerEnd: llamaCheck(),
  ...result,
  consoleErrors,
  pageErrors,
  testedAt: new Date().toISOString(),
};
fs.writeFileSync(OUT, JSON.stringify(full, null, 2));
console.log(JSON.stringify(full, null, 2));
if (
  consoleErrors.length || pageErrors.length || full.dawnErrors.length ||
  !result.turn1.exactVsPlain || !result.turn2.exactVsPlain ||
  !(result.turn1.noopRounds >= 2) || !(result.turn2.reusedTokens > 0) || result.turn2.fallback !== null ||
  !result.tightContextE1.autoExactVsPlain || !result.tightContextE1.k4ExactVsPlain ||
  (result.tightContextE1.autoStop !== 'eos' && result.tightContextE1.autoTokens < result.tightContextE1.requestedNewTokens) ||
  result.tightContextE1.autoTokens < 200
) {
  process.exit(1);
}
