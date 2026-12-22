// SPDX-License-Identifier: Apache-2.0
// One Chrome page with the decoder bundle and a local GGUF file, for the scripts that check or time kernels on a real model.
// Throwaway profile, a Range server on 127.0.0.1, and the machine's GPU lock (/tmp/m1-gpu.lock) held while Chrome is open.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os';
import { build } from 'esbuild'; import { pathToFileURL, fileURLToPath } from 'node:url';
const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), LOCK = '/tmp/m1-gpu.lock';

const send = (req, res, file, ct) => {
  if (!fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
  const n = fs.statSync(file).size, m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '');
  if (m) { const s = +m[1], e = m[2] ? Math.min(+m[2], n - 1) : n - 1; res.writeHead(206, { 'Content-Type': ct, 'Content-Range': `bytes ${s}-${e}/${n}`, 'Content-Length': e - s + 1 }); fs.createReadStream(file, { start: s, end: e }).pipe(res); }
  else { res.writeHead(200, { 'Content-Type': ct, 'Content-Length': n, 'Accept-Ranges': 'bytes' }); fs.createReadStream(file).pipe(res); }
};

/**
 * Runs `fn(page, out)` with window.d = the decoder module, /m.gguf = `model` and /ref/... = files under `ref`. Writes `out` (with the Chrome version, console
 * lines and time) to `outFile`. `profile` turns off Chrome's rounding of GPU timestamps.
 */
export async function withGgufPage({ model, ref, outFile, profile = false }, fn) {
  const { chromium } = await import(process.env.PLAYWRIGHT_PATH ? pathToFileURL(process.env.PLAYWRIGHT_PATH).href : 'playwright');
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'gguf-page-')), out = { model: path.basename(model), when: new Date().toISOString(), runs: [] }, log = [];
  await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'd.mjs'), logLevel: 'warning' });
  const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]);
    if (u === '/') { r.writeHead(200, { 'Content-Type': 'text/html' }); r.end('<link rel="icon" href="data:,"><script type="module">import * as d from "/d.mjs"; window.d = d; window.ready = 1</script>'); }
    else if (u === '/d.mjs') send(q, r, path.join(tmp, 'd.mjs'), 'text/javascript'); else if (u === '/m.gguf') send(q, r, model, 'application/octet-stream');
    else if (ref && u.startsWith('/ref/') && !u.includes('..')) send(q, r, path.join(ref, u.slice(5)), 'application/octet-stream'); else { r.writeHead(404); r.end(); } });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  let mine = false; for (let i = 0; i < 300 && !mine; i++) { try { fs.mkdirSync(LOCK); fs.writeFileSync(LOCK + '/owner', `gguf-page ${process.pid}\n`); mine = true; } catch { await new Promise((r) => setTimeout(r, 1000)); } }
  let br;
  const cleanup = async () => { await br?.close().catch(() => {}); srv.close(); if (mine) fs.rmSync(LOCK, { recursive: true, force: true }); fs.rmSync(tmp, { recursive: true, force: true }); };
  for (const s of ['SIGINT', 'SIGTERM', 'SIGALRM']) process.once(s, () => cleanup().finally(() => process.exit(142))); // a time limit must not leave Chrome or the lock behind
  try {
    if (!mine) throw Error('the GPU lock is busy');
    br = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: process.env.HEADED !== '1', args: ['--enable-unsafe-webgpu', '--use-angle=metal', ...(profile ? ['--enable-webgpu-developer-features'] : [])] });
    const page = await br.newPage(); page.on('console', (m) => log.push(m.text())); page.on('pageerror', (e) => log.push('PAGEERROR ' + e));
    await page.goto(`http://127.0.0.1:${srv.address().port}/`); await page.waitForFunction(() => window.ready); out.chrome = br.version();
    await fn(page, out);
  } finally { await cleanup(); }
  out.console = log.slice(0, 20); if (log.length) console.log('console:', log.slice(0, 6).join('\n').slice(0, 1500));
  fs.writeFileSync(outFile, JSON.stringify(out, null, 1));
}
