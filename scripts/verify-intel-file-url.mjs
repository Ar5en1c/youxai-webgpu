// SPDX-License-Identifier: Apache-2.0
// Real file:// verification of youxai-gpu-test.html
// Opens the standalone HTML file directly via file:// in a fresh Chrome user-data-dir (no local server).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const pwEntry = process.env.PLAYWRIGHT_PATH
  ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs'))
  : 'playwright';
const { chromium } = await import(pwEntry === 'playwright' ? 'playwright' : pathToFileURL(pwEntry).href);

const OUT_DIR = process.env.INTEL_TEST_DIR ?? path.join(REPO, 'dist-intel-test');
const HTML_PATH = path.join(OUT_DIR, 'youxai-gpu-test.html');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const OUT_JSON = path.join(OUT_DIR, 'm1_file_url_verification.json');
const OUT_PNG = path.join(OUT_DIR, 'm1_file_url_verification.png');

const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'chrome-intel-file-'));
const consoleErrors = [];
const pageErrors = [];

const ctx = await chromium.launchPersistentContext(userDataDir, {
  executablePath: CHROME,
  headless: false,
  viewport: { width: 1120, height: 920 },
  args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--no-first-run', '--no-default-browser-check'],
});

try {
  const page = ctx.pages()[0] ?? await ctx.newPage();
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  page.on('pageerror', (e) => pageErrors.push(String(e)));

  const fileUrl = pathToFileURL(HTML_PATH).href;
  console.log('Opening', fileUrl);
  await page.goto(fileUrl, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => typeof window.__yxRunAll === 'function', null, { timeout: 10000 });

  const pre = await page.evaluate(() => ({ protocol: location.protocol, secure: window.isSecureContext, hasGpu: !!navigator.gpu }));
  console.log('Pre-check:', JSON.stringify(pre));
  if (pre.protocol !== 'file:' || !pre.secure || !pre.hasGpu) {
    throw new Error(`file:// pre-check failed: ${JSON.stringify(pre)}`);
  }

  await page.click('#runBtn');
  // Poll verdict completion (up to 6 minutes for HF downloads + 3 models)
  const t0 = Date.now();
  while (Date.now() - t0 < 360000) {
    const state = await page.evaluate(() => ({
      verdict: window.__yxGetReport?.()?.verdict ?? null,
      title: document.getElementById('verdictTitle')?.textContent ?? '',
      steps: document.querySelectorAll('#steps .step').length,
      lastStep: document.querySelector('#steps .step:last-child .st-title')?.textContent ?? '',
    }));
    console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s] steps=${state.steps} verdict=${state.verdict} last=${state.lastStep}`);
    if (state.verdict) break;
    await new Promise((r) => setTimeout(r, 5000));
  }

  const report = await page.evaluate(() => window.__yxGetReport?.() ?? null);
  await page.screenshot({ path: OUT_PNG, fullPage: true });
  fs.writeFileSync(OUT_JSON, JSON.stringify({ pre, consoleErrors, pageErrors, report }, null, 2));
  console.log('Saved screenshot ->', OUT_PNG);
  console.log('Saved verification JSON ->', OUT_JSON);
  console.log('Console errors:', consoleErrors.length, consoleErrors.slice(0, 5));
  console.log('Page errors:', pageErrors.length, pageErrors.slice(0, 5));
  console.log('Verdict:', report?.verdict, 'longestSubmitMs:', report?.gpuSubmits?.longestSubmitMs, 'stage:', report?.gpuSubmits?.longestSubmitStage);
  if (!report || report.verdict !== 'PASS' || pageErrors.length > 0) {
    process.exitCode = 1;
  }
} finally {
  await ctx.close().catch(() => {});
  fs.rmSync(userDataDir, { recursive: true, force: true });
}
