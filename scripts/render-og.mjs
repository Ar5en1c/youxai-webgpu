#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Deterministically renders demo/public/og.png (1200x630) from demo/card.ts and the live receipts in
// demo/scoreboard.json + demo/public/receipts/. Zero hardcoded speed or latency numbers.
//
// Usage: node scripts/render-og.mjs [--chrome /path/to/chrome] [--playwright /path/to/playwright/index.mjs]

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');

function argOf(flag, env, fallback) {
  const i = process.argv.indexOf(flag);
  if (i >= 0 && process.argv[i + 1]) return process.argv[i + 1];
  return process.env[env] || fallback;
}

const CHROME = argOf('--chrome', 'MTP_CHROME', process.platform === 'win32'
  ? 'C:/Program Files/Google/Chrome/Application/chrome.exe'
  : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
const PLAYWRIGHT = argOf('--playwright', 'MTP_PLAYWRIGHT', '');

const bundle = await build({
  stdin: {
    contents: `
      import { drawCard } from './demo/card.ts';
      import { num } from './demo/facts.ts';
      import board from './demo/scoreboard.json';
      import rtxReceipt from './demo/public/receipts/lane50b-rtx5070-native-mtp-16k.summary.json';
      window.renderOg = async () => {
        const rtx = board.rows.find((r) => r.id === 'nvidia-rtx-5070-chrome158-windows');
        const m1 = board.rows.find((r) => r.id === 'apple-m1-chrome158-macos');
        const plainTtftMs = rtxReceipt.summary.engines['youxai/d0'].meanTtftMs;
        const m1Label = m1 ? ' (M1: ' + num(m1.turboToks, 1) + ' tok/s)' : '';
        const cv = await drawCard({
          kind: 'recorded',
          gpu: rtx.gpu,
          browser: rtx.browser,
          os: rtx.os,
          prompt: 'mean of 4 prompts' + m1Label,
          tokens: 200,
          plainTps: rtx.plainToks,
          turboTps: rtx.turboToks,
          plainTtftMs,
          turboTtftMs: rtx.ttftMs,
          date: rtxReceipt.finishedAt.slice(0, 10),
          receipt: 'lane50b-rtx5070-native-mtp-16k.summary.json',
          drafter: rtx.drafter === 'mtp' ? 'native MTP' : (rtx.drafter || 'native MTP'),
        }, 'dark', 1, true);
        return cv.toDataURL('image/png');
      };
    `,
    resolveDir: REPO,
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
});

const js = bundle.outputFiles[0].text;
const html = `<!doctype html><html><head><meta charset="utf-8"><style>
@font-face { font-family: 'Geist'; src: url('/fonts/Geist-Variable.woff2') format('woff2'); font-weight: 100 900; }
@font-face { font-family: 'Geist Mono'; src: url('/fonts/GeistMono-Variable.woff2') format('woff2'); font-weight: 100 900; }
</style></head><body><script type="module" src="/card.js"></script></body></html>`;

const server = http.createServer((req, res) => {
  if (req.url === '/') { res.writeHead(200, { 'content-type': 'text/html' }); res.end(html); return; }
  if (req.url === '/card.js') { res.writeHead(200, { 'content-type': 'application/javascript' }); res.end(js); return; }
  if (req.url?.startsWith('/fonts/')) {
    const f = path.join(REPO, 'demo/public', req.url);
    if (fs.existsSync(f)) { res.writeHead(200, { 'content-type': 'font/woff2' }); res.end(fs.readFileSync(f)); return; }
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

let chromium;
try {
  ({ chromium } = await import(PLAYWRIGHT ? pathToFileURL(PLAYWRIGHT).href : 'playwright'));
} catch (err) {
  server.close();
  console.error('render-og: playwright not found. Install playwright or pass --playwright /path/to/playwright/index.mjs (or set MTP_PLAYWRIGHT).');
  throw err;
}
const browser = await chromium.launch({ executablePath: CHROME, headless: true });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle' });
const dataUrl = await page.evaluate(() => window.renderOg());
await browser.close();
server.close();

const b64 = dataUrl.replace(/^data:image\/png;base64,/, '');
const outPath = path.join(REPO, 'demo/public/og.png');
fs.writeFileSync(outPath, Buffer.from(b64, 'base64'));
console.log('Rendered', outPath, fs.statSync(outPath).size, 'bytes');
