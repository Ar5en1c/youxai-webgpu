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
const { FACTS, REST_ROW } = await loadFacts();

// ------------------------------------------------------------------ 1. facts against receipts
const shoot = JSON.parse(readFileSync(join(demo, 'public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json'), 'utf8')).summary;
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

const GENERATED = new Set(['facts.ts', 'model.ts', 'shootout.ts', 'receipts.ts']);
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
