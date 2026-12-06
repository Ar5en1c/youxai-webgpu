#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Anti-drift check for the demo. Fails when:
//   1. a fact in demo/facts.ts disagrees with the committed receipt it names,
//   2. demo/index.html or a demo .ts template carries a typed number next to tok/s, GB, MB, KB, ms or x,
//   3. index.html names a fact that doesn't exist.
// Run: node scripts/check-demo-facts.mjs
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { loadFacts } from './demo-facts-lib.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const demo = join(root, 'demo');
const fail = [];
const FACTS_MODULE = await loadFacts();
const { FACTS, REST_ROW } = FACTS_MODULE;

// ------------------------------------------------------------------ 1. facts against receipts
const shoot = JSON.parse(readFileSync(join(demo, 'public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json'), 'utf8')).summary;
const shootCfg = JSON.parse(readFileSync(join(demo, 'public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json'), 'utf8')).config;
// The drafter and weights the page downloads must be the ones the headline receipt measured.
if (FACTS['drafter.sha'].value !== shootCfg.youxaiEagleSha256) fail.push(`model.ts drafter ${FACTS['drafter.sha'].value} is not the receipt's drafter ${shootCfg.youxaiEagleSha256}`);
if (FACTS['weights.sha'].value !== shootCfg.youxaiWeightsSha256) fail.push(`model.ts weights ${FACTS['weights.sha'].value} are not the receipt's weights ${shootCfg.youxaiWeightsSha256}`);
const board = JSON.parse(readFileSync(join(demo, 'scoreboard.json'), 'utf8'));
const E = shoot.engines;
const same = (key, want, tol = 1e-9) => {
  const got = FACTS[key]?.value;
  if (typeof want === 'number' ? !(Math.abs(Number(got) - want) <= tol) : got !== want) fail.push(`fact ${key} = ${got}, receipt says ${want}`);
};
same('m1.turbo.mean', E['youxai/eagle2g2d2'].meanTokPerSec);
same('m1.plain.mean', E['youxai/d0'].meanTokPerSec);
same('tjs.mean', E.tjs.meanTokPerSec);
same('webllm.mean', E.webllm.meanTokPerSec);
same('m1.ttft', E['youxai/eagle2g2d2'].meanTtftMs);
same('ratio.plain.tjs', shoot.ratios.plainVsPlain.youxaiD0_vs_tjs);
same('ratio.plain.webllm', shoot.ratios.plainVsPlain.youxaiD0_vs_webllm);
same('ratio.turbo.tjs', shoot.ratios.turboVsPlain.youxaiEagle_vs_tjs);
same('ratio.turbo.webllm', shoot.ratios.turboVsPlain.youxaiEagle_vs_webllm);
same('m1.speedup', shoot.ratios.turboVsPlain.youxaiEagle_vs_youxaiD0);
same('m1.exact', shoot.exactness.youxaiEagleVsD0.sha256Matches);
if (shoot.exactness.youxaiEagleVsD0.sha256Matches !== shoot.exactness.youxaiEagleVsD0.pairs) fail.push('receipt exactness is not all pairs; the page claims every pair matched');
same('m1.ram.peak', Math.max(...shoot.memory.youxai.map((m) => m.physFootprintPeakMB)));
same('runtime.kb', shoot.network.youxai.pageJs);
same('quality.json', shoot.quality.youxai?.json?.first?.exactPeople ?? FACTS['quality.json'].value);
same('quality.code', shoot.quality.youxai?.codeTsStripped?.first?.behaviourMatches ?? FACTS['quality.code'].value);
const current = board.rows.filter((r) => r.modelId === REST_ROW.modelId).sort((a, b) => b.turboToks - a.turboToks)[0];
same('rest.turbo', current.turboToks);
if (current.id === 'apple-m1-chrome158-macos') same('rest.turbo', E['youxai/eagle2g2d2'].meanTokPerSec);

// ------------------------------------------------------------------ 1a. Qwen drift dots against their receipts
// The drift panel's Qwen dots must equal the same-session public-prompt receipts, rounded the way the panel prints them.
{
  const dr = (n) => JSON.parse(readFileSync(join(root, 'research/quant-drift/receipts', n), 'utf8')).splits.all;
  const ship = dr('qwen35-2b-v140k-broad-drift-public-prompts.json'), old = dr('qwen35-2b-v64k-w8e-drift-public-prompts.json');
  const want = [[ship.bf16_vs_fp32, 'bf16'], [ship.sim4_vs_fp32, '4-bit'], [old.sim4_vs_fp32, '4-bit + LoRA']];
  const dots = FACTS_MODULE.DRIFT?.qwen?.dots ?? [];
  for (const [pair, label] of want) {
    const d = dots.find((x) => x.label === label);
    if (!d) { fail.push(`drift: no Qwen dot labelled ${label}`); continue; }
    if (d.cos.toFixed(4) !== pair.mean_cosine.toFixed(4) || d.argmax.toFixed(2) !== (pair.argmax_agreement * 100).toFixed(2)) fail.push(`drift ${label}: page ${d.cos}/${d.argmax}, receipt ${pair.mean_cosine}/${pair.argmax_agreement}`);
  }
}

// ------------------------------------------------------------------ 1b. multi-model matrix against its receipt
// Counts are recomputed here from the raw rows (not from the receipt's own tally or fastest fields), then the receipt's
// tally, the page facts and the page's bundled subset (demo/multimodel.ts) all have to agree with them.
const mx = JSON.parse(readFileSync(join(demo, 'public/receipts/nov18-multi-model-72cell.summary.json'), 'utf8'));
const mxRaw = readFileSync(join(demo, 'public/receipts/nov18-multi-model-72cell.summary.json'), 'utf8');
const subset = (a, b, path = 'MATRIX') => {
  if (a === null || typeof a !== 'object') { if (a !== b) fail.push(`${path}: page has ${a}, receipt has ${b}`); return; }
  if (b === null || typeof b !== 'object') { fail.push(`${path}: missing in receipt`); return; }
  if (Array.isArray(a) && (!Array.isArray(b) || a.length !== b.length)) { fail.push(`${path}: array length differs`); return; }
  for (const k of Object.keys(a)) subset(a[k], b[k], `${path}.${k}`);
};
subset(FACTS_MODULE.MATRIX, mx);
const mxCells = mx.cells;
const best = (c, k, better) => c.rows.filter((r) => r.status !== 'fail').reduce((x, y) => (better(y[k], x[k]) ? y : x)).engine;
const recount = {};
for (const dev of Object.keys(mx.devices)) {
  const cs = mxCells.filter((c) => c.device === dev);
  recount[dev] = {
    cells: cs.length,
    decode: cs.filter((c) => best(c, 'decodeTps', (a, b) => a > b) === 'ours').length,
    ttft: cs.filter((c) => best(c, 'ttftMs', (a, b) => a < b) === 'ours').length,
  };
  for (const c of cs) {
    if (best(c, 'decodeTps', (a, b) => a > b) !== c.fastestDecode) fail.push(`receipt ${c.model} ${dev} ${c.length}: fastestDecode disagrees with its rows`);
    if (best(c, 'ttftMs', (a, b) => a < b) !== c.fastestTtft) fail.push(`receipt ${c.model} ${dev} ${c.length}: fastestTtft disagrees with its rows`);
  }
  if (mx.tally[dev].youxaiFastestDecode !== recount[dev].decode || mx.tally[dev].youxaiFastestTtft !== recount[dev].ttft) fail.push(`receipt tally for ${dev} disagrees with its rows`);
}
const allRows = mxCells.flatMap((c) => c.rows);
const ours = allRows.filter((r) => r.engine === 'ours');
same('matrix.models', mx.models.length);
same('matrix.families', new Set(mx.models.map((m) => m.family)).size);
same('matrix.cells', mxCells.length);
same('matrix.gpus', Object.keys(mx.devices).length);
same('matrix.m1.decode', recount.m1.decode);
same('matrix.m1.ttft', recount.m1.ttft);
same('matrix.rtx.decode', recount.rtx5070.decode);
same('matrix.rtx.ttft', recount.rtx5070.ttft);
same('matrix.ours.fail', ours.filter((r) => r.status !== 'ok').length);
same('matrix.rival.fail', allRows.filter((r) => r.engine !== 'ours' && r.status === 'fail').length);
same('matrix.rival.wins', mxCells.reduce((n, c) => n + (c.fastestTtft !== 'ours') + (c.fastestDecode !== 'ours'), 0));
const expectedRivalWins = mxCells.flatMap((c) => {
  const out = [];
  const oursRow = c.rows.find((r) => r.engine === 'ours');
  const of = (e) => c.rows.find((r) => r.engine === e);
  if (c.fastestTtft !== 'ours') out.push({ model: c.model, device: c.device, length: c.length, metric: 'ttft', rival: c.fastestTtft, rivalValue: of(c.fastestTtft).ttftMs, youxaiValue: oursRow.ttftMs });
  if (c.fastestDecode !== 'ours') out.push({ model: c.model, device: c.device, length: c.length, metric: 'decode', rival: c.fastestDecode, rivalValue: of(c.fastestDecode).decodeTps, youxaiValue: oursRow.decodeTps });
  return out;
});
if (JSON.stringify(mx.rivalWins) !== JSON.stringify(expectedRivalWins)) fail.push('receipt rivalWins disagrees with its cell rows');
if (FACTS['matrix.m1.decode'].display !== `${recount.m1.decode} of ${recount.m1.cells}`) fail.push('matrix.m1.decode display disagrees with the receipt');
if (FACTS['matrix.rtx.decode'].display !== `${recount.rtx5070.decode} of ${recount.rtx5070.cells}`) fail.push('matrix.rtx.decode display disagrees with the receipt');
// The fact metadata says 6 YouxAI sessions, 3 per rival and 0 cross-session token mismatches in every cell; hold the receipt to that.
if (ours.some((r) => r.sessions !== 6 || r.oracleMismatches !== 0)) fail.push('receipt: a YouxAI row is not 6 sessions with 0 cross-session mismatches');
if (allRows.some((r) => r.engine !== 'ours' && r.status === 'ok' && r.sessions !== 3)) fail.push('receipt: a clean rival row is not 3 sessions');
for (const [name, re] of [['home path', /\/Users\/|\/home\/|[A-Z]:\\\\/], ['lab path', /lab-results|purrview|scratchpad|worktree/i], ['build path', /\/mnt\//],
  ['local URL', /127\.0\.0\.1|localhost|https?:\/\//], ['email', /[\w.+-]+@[\w-]+\.[\w.]+/], ['em or en dash', /[\u2013\u2014]/]]) {
  if (re.test(mxRaw)) fail.push(`multi-model receipt leaks ${name}`);
}

// ------------------------------------------------------------------ 2. typed numbers
const NUM = /(?<![\w#.\-/])\d[\d,]*(?:\.\d+)?(?:\s?(?:tok\/s|GB|MB|KB|ms)\b|x(?![\w]))/g;
function scan(file, text) {
  text.split('\n').forEach((line, i) => {
    if (line.includes('fact-ok')) return;
    for (const m of line.matchAll(NUM)) fail.push(`${file}:${i + 1} typed number "${m[0]}" (use a fact): ${line.trim().slice(0, 120)}`);
  });
}

let html = readFileSync(join(demo, 'index.html'), 'utf8');
for (const m of html.matchAll(/\{\{([a-z0-9.]+)(?:\|v)?\}\}|data-fact(?:-v)?="([^"]+)"/gi)) {
  const k = m[1] ?? m[2];
  if (!FACTS[k]) fail.push(`index.html names an unknown fact: ${k}`);
}
const htmlText = html
  .replace(/\{\{[^}]+\}\}/g, '')
  .replace(/<script[\s\S]*?<\/script>/g, (s) => s.replace(/[^\n]/g, ' '))
  .replace(/<svg[\s\S]*?<\/svg>/g, (s) => s.replace(/[^\n]/g, ' '))
  .replace(/\s(?:d|viewBox|href|width|height|points|rx|cx|cy|r|x|y|x1|x2|y1|y2|stroke-width)="[^"]*"/g, (s) => s.replace(/[^\n]/g, ' '));
scan('demo/index.html', htmlText);

const GENERATED = new Set(['facts.ts', 'model.ts', 'shootout.ts', 'receipts.ts', 'multimodel.ts']);
for (const name of readdirSync(demo).filter((n) => n.endsWith('.ts') && !GENERATED.has(n))) {
  const src = readFileSync(join(demo, name), 'utf8');
  // Comments out, then keep only string literal bodies with their ${} expressions removed, line positions intact.
  const noComments = src.replace(/\/\*[\s\S]*?\*\//g, (s) => s.replace(/[^\n]/g, ' ')).replace(/(^|[^:'"`\\])\/\/.*$/gm, '$1');
  let strings = noComments.replace(/[^\n]/g, ' ');
  for (const m of noComments.matchAll(/'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*"|`(?:[^`\\]|\\.)*`/g)) {
    const body = m[0].replace(/\$\{(?:[^{}]|\{[^{}]*\})*\}/g, (s) => s.replace(/[^\n]/g, ' '));
    strings = strings.slice(0, m.index) + body + strings.slice(m.index + body.length);
  }
  const lines = src.split('\n');
  strings.split('\n').forEach((line, i) => {
    if (lines[i]?.includes('fact-ok')) return;
    for (const m of line.matchAll(NUM)) fail.push(`demo/${name}:${i + 1} typed number "${m[0]}" (use a fact): ${lines[i].trim().slice(0, 120)}`);
  });
}

if (fail.length) {
  console.error(`check-demo-facts: ${fail.length} problem(s)\n  ${fail.join('\n  ')}`);
  process.exit(1);
}
console.log(`check-demo-facts: ok (${Object.keys(FACTS).length} facts, receipts agree, no typed numbers)`);
