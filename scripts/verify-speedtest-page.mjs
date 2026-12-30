// SPDX-License-Identifier: Apache-2.0
// Live Chrome verification + screenshots of demo/speedtest.html (built dist-demo/).
// Captures:
//   1. research/receipts/speedtest_measured.png   (real SmolLM2-360M Q4_0 run + model fit + share card + leaderboard)
//   2. research/receipts/speedtest_shared_url.png (opening #r=... shared link banner)
//   3. research/receipts/speedtest_error.png      (polite EngineError box + GitHub failure report button)
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST = path.join(REPO, 'dist-demo');
const OUT_DIR = path.join(REPO, 'research/receipts');
const LOCAL_GGUF = '/tmp/youxai-anygpu-models/SmolLM2-360M-Instruct-Q4_0.gguf';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
};

const server = http.createServer((req, res) => {
  const rel = (req.url || '/').split('?')[0].replace(/^\/+/, '') || 'index.html';
  const f = path.join(DIST, rel);
  if (!f.startsWith(DIST) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) {
    res.writeHead(404); res.end('not found'); return;
  }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(f)] ?? 'application/octet-stream' });
  fs.createReadStream(f).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({
  executablePath: CHROME,
  headless: false,
  args: ['--enable-unsafe-webgpu', '--window-size=1200,960'],
});
const page = await browser.newPage({ viewport: { width: 1200, height: 960 } });
const consoleErrors = [];
const pageErrors = [];
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => pageErrors.push(String(e)));

await page.goto(`${base}/speedtest.html`, { waitUntil: 'networkidle' });
await page.waitForFunction(() => document.getElementById('hwGpu')?.textContent !== 'Checking WebGPU...');

if (fs.existsSync(LOCAL_GGUF)) {
  await page.locator('#localGguf').setInputFiles(LOCAL_GGUF);
}
await page.click('#startBtn');
await page.waitForFunction(() => !document.getElementById('shareSection')?.hidden, null, { timeout: 120000 });
await page.waitForTimeout(400);

const payload = await page.evaluate(() => window.__speedtest?.getLastPayload?.() ?? null);
await page.screenshot({ path: path.join(OUT_DIR, 'speedtest_measured.png'), fullPage: true });

// Open shared link (#r=...) in a fresh page
const shareHash = await page.evaluate(() => {
  const p = window.__speedtest.getLastPayload();
  const slim = { g: p.gpu, o: p.os, b: p.browser, t: p.tier, m: p.modelName, d: p.decodeToks, f: p.ttftMs, p: p.prefillToks, s: p.status, dt: p.date };
  const bytes = new TextEncoder().encode(JSON.stringify(slim));
  let bin = ''; for (const b of bytes) bin += String.fromCharCode(b);
  return '#r=' + btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
});
const page2 = await browser.newPage({ viewport: { width: 1200, height: 900 } });
await page2.goto(`${base}/speedtest.html${shareHash}`, { waitUntil: 'networkidle' });
await page2.waitForFunction(() => !document.getElementById('sharedBanner')?.hidden);
await page2.waitForTimeout(300);
await page2.screenshot({ path: path.join(OUT_DIR, 'speedtest_shared_url.png'), fullPage: false });
await page2.close();

// Trigger polite failure UI screenshot
await page.evaluate(() => window.__speedtest.showSimulatedError('OUT_OF_MEMORY'));
await page.waitForFunction(() => !document.getElementById('errorBox')?.hidden);
await page.evaluate(() => document.getElementById('errorBox')?.scrollIntoView({ block: 'center' }));
await page.waitForTimeout(200);
await page.screenshot({ path: path.join(OUT_DIR, 'speedtest_error.png'), fullPage: false });

fs.writeFileSync(path.join(OUT_DIR, 'speedtest_live_verify.json'), JSON.stringify({ payload, consoleErrors, pageErrors }, null, 2));
console.log(JSON.stringify({ ok: payload?.status === 'pass' && consoleErrors.length === 0 && pageErrors.length === 0, decodeToks: payload?.decodeToks, ttftMs: payload?.ttftMs, tier: payload?.tier, longestSubmitMs: payload?.longestSubmitMs, consoleErrors, pageErrors }, null, 2));

await browser.close();
server.close();
