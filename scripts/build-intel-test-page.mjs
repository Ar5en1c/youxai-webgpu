// SPDX-License-Identifier: Apache-2.0
// Builds the single-file offline-capable file:// Intel GPU test HTML page:
//   $INTEL_TEST_DIR/youxai-gpu-test.html (default dist-intel-test/youxai-gpu-test.html)
// Bundles the engine (from feat/timed-submit worktree commit 2199d60 if present, else current repo) + UI inline as an IIFE
// so it works with zero server and zero ES module imports when double-clicked from file:// in Chrome or Edge.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ENGINE_ROOT = REPO;
const ENGINE_COMMIT = execFileSync('git', ['-C', ENGINE_ROOT, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim();
const OUT_DIR = process.env.INTEL_TEST_DIR ?? path.join(REPO, 'dist-intel-test');
const OUT_HTML = path.join(OUT_DIR, 'youxai-gpu-test.html');
const OUT_HOWTO = path.join(OUT_DIR, 'HOW_TO_RUN.txt');

const SMOL_REFS_PATH = process.env.SMOL_REFS_PATH ?? '/tmp/youxai-anygpu-models/smol_q4_0_refs.json';
const LLAMA_REFS_PATH = '/tmp/youxai-anygpu-models/llama_refs_5p.json';

const smolRefs = JSON.parse(fs.readFileSync(SMOL_REFS_PATH, 'utf8'));
const allRefs = JSON.parse(fs.readFileSync(LLAMA_REFS_PATH, 'utf8'));
const knownRefs = {
  smollm2Q4_0: smolRefs.slice(0, 2),
  qwen35Q4KM: allRefs.qwen35.slice(0, 2),
  engineCommit: `${ENGINE_COMMIT} (feat/any-gpu)`,
  builtAt: new Date().toISOString(),
};

const result = await build({
  entryPoints: [path.join(REPO, 'scripts/intel-gpu-test-app.ts')],
  bundle: true,
  minify: true,
  format: 'iife',
  platform: 'browser',
  target: 'es2022',
  write: false,
  alias: {
    '@engine': path.join(ENGINE_ROOT, 'src/decoder/index.ts'),
    '@engine-core': path.join(ENGINE_ROOT, 'src/decoder/engine.ts'),
  },
  define: {
    __KNOWN_REFS__: JSON.stringify(knownRefs),
  },
  logLevel: 'warning',
});

const jsBundle = result.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>YouxAI WebGPU GPU Test (Local File)</title>
<style>
  :root {
    --bg: #0c0d0f; --panel: #15171b; --raised: #1e2127; --ink: #f4f2ec; --muted: #a6a39a;
    --line: rgba(244,242,236,0.12); --accent: #ff5a1f; --ok: #35c486; --bad: #ff5c57; --warn: #f4b740;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 var(--sans); padding: 20px; }
  .wrap { max-width: 980px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }
  h1 { margin: 0; font-size: 24px; letter-spacing: -0.02em; }
  .meta { font: 12px/1.4 var(--mono); color: var(--muted); }
  .verdict { border: 2px solid var(--line); border-radius: 14px; padding: 18px 20px; background: var(--panel); margin-bottom: 16px; }
  .verdict.v-running { border-color: var(--accent); }
  .verdict.v-pass { border-color: var(--ok); background: rgba(53,196,134,0.09); }
  .verdict.v-partial { border-color: var(--warn); background: rgba(244,183,64,0.10); }
  .verdict.v-fail { border-color: var(--bad); background: rgba(255,92,87,0.11); }
  #verdictTitle { font-size: 32px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15; }
  #verdictSub { margin-top: 6px; color: var(--muted); font-size: 15px; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 16px; }
  button { font: 600 15px/1 var(--sans); padding: 13px 20px; border-radius: 10px; border: 1px solid var(--line); cursor: pointer; background: var(--raised); color: var(--ink); }
  button.primary { background: var(--accent); color: #0c0d0f; border-color: var(--accent); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .chk { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; color: var(--muted); margin-left: auto; }
  #actionNote { font-size: 13px; color: var(--ok); min-height: 18px; margin-bottom: 12px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; }
  .card .k { font: 11px/1.2 var(--mono); text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .card .v { font: 700 18px/1.3 var(--mono); margin-top: 4px; word-break: break-word; }
  .card .v.warn { color: var(--bad); }
  .privacy { font-size: 13px; color: var(--muted); background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; }
  .steps { display: flex; flex-direction: column; gap: 8px; margin-bottom: 18px; }
  .step { display: grid; grid-template-columns: 64px 1fr auto; gap: 10px; align-items: start; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
  .badge { font: 700 11px/1 var(--mono); padding: 5px 7px; border-radius: 6px; text-align: center; background: var(--raised); color: var(--muted); }
  .st-run .badge { background: rgba(255,90,31,0.2); color: #ff8c61; }
  .st-pass .badge { background: rgba(53,196,134,0.2); color: var(--ok); }
  .st-fail .badge { background: rgba(255,92,87,0.22); color: var(--bad); }
  .st-skip .badge { background: rgba(244,183,64,0.18); color: var(--warn); }
  .st-title { font-weight: 600; font-size: 14px; }
  .st-detail { font: 12px/1.4 var(--mono); color: var(--muted); margin-top: 3px; word-break: break-word; }
  .st-time { font: 11px/1 var(--mono); color: var(--muted); white-space: nowrap; }
  details { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px; margin-bottom: 12px; }
  summary { cursor: pointer; font-weight: 600; font-size: 14px; }
  pre { margin: 10px 0 0; padding: 12px; background: #070809; border-radius: 8px; overflow: auto; max-height: 360px; font: 12px/1.45 var(--mono); color: #d8d5cc; }
  .local-row { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 10px; font-size: 13px; color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>YouxAI WebGPU Hardware Test</h1>
    <div class="meta">engine ${knownRefs.engineCommit} | standalone file:// build</div>
  </header>

  <div id="verdict" class="verdict v-idle">
    <div id="verdictTitle">Ready to test this GPU</div>
    <div id="verdictSub">Press Start Test below. Takes about 3 to 5 minutes after downloads (SmolLM2-360M Q4_0 230 MB, Qwen3.5-0.8B 533 MB, optional fit-0.8b 267 MB).</div>
  </div>

  <div class="controls">
    <button id="runBtn" class="primary" type="button">Start Test</button>
    <button id="copyBtn" type="button" disabled>Copy report</button>
    <button id="saveBtn" type="button" disabled>Save report (.json)</button>
    <label class="chk"><input id="runFitChk" type="checkbox" checked> Include fit-0.8b scorer check (267 MB)</label>
  </div>
  <div id="actionNote" role="status"></div>

  <div class="grid">
    <div class="card"><div class="k">GPU Adapter</div><div id="mGpu" class="v">-</div></div>
    <div class="card"><div class="k">Auto Tier</div><div id="mTier" class="v">-</div></div>
    <div class="card"><div class="k">Self-Test</div><div id="mSelf" class="v">-</div></div>
    <div class="card"><div class="k">SmolLM2 360M</div><div id="mSmol" class="v">-</div></div>
    <div class="card"><div class="k">Qwen3.5 0.8B</div><div id="mQwen35" class="v">-</div></div>
    <div class="card"><div class="k">fit-0.8b Scorer</div><div id="mFit" class="v">-</div></div>
    <div class="card"><div class="k">Longest GPU Submit</div><div id="mSubmit" class="v">-</div></div>
  </div>

  <div class="privacy">
    Nothing is sent anywhere. This file downloads public model weights from Hugging Face directly to this browser tab and keeps all test results on this device until you copy or save the JSON report. Progress updates after every step, so a photo of this screen still helps if a driver resets.
  </div>

  <details>
    <summary>Optional: load local .gguf files from disk instead of Hugging Face</summary>
    <div class="local-row">
      <label>SmolLM2-360M-Instruct-Q4_0.gguf: <input id="localSmol" type="file" accept=".gguf"></label>
      <label>Qwen3.5-0.8B-Q4_K_M.gguf: <input id="localQwen35" type="file" accept=".gguf"></label>
    </div>
  </details>

  <div id="steps" class="steps" aria-live="polite"></div>

  <details>
    <summary>Raw JSON report</summary>
    <pre id="jsonPreview">{}</pre>
  </details>
</div>
<script>
${jsBundle}
</script>
</body>
</html>
`;

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.writeFileSync(OUT_HTML, html, 'utf8');

const howto = [
  '1. Copy youxai-gpu-test.html onto the Intel laptop (no other files or server needed).',
  '2. Double-click youxai-gpu-test.html to open it in Chrome or Edge (confirm the address bar starts with file://).',
  '3. Keep the tab in front and press Start Test (downloads SmolLM2-360M Q4_0 230 MB, Qwen3.5-0.8B 533 MB, and fit-0.8b 267 MB from Hugging Face).',
  '4. Wait about 3 to 5 minutes while each step prints PASS or FAIL live on the page (if the driver resets, take a photo of the screen).',
  '5. When finished, press Save report (.json) or Copy report and send the JSON back; nothing is uploaded automatically.',
].join('\n') + '\n';
fs.writeFileSync(OUT_HOWTO, howto, 'utf8');

console.log(`Built ${OUT_HTML} (${(Buffer.byteLength(html) / 1024).toFixed(1)} KB) from engine ${knownRefs.engineCommit}`);
console.log(`Wrote ${OUT_HOWTO}`);
