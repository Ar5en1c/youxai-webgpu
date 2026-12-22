// SPDX-License-Identifier: Apache-2.0
// The d1 decision model in Chrome against llama.cpp's /v1/systemone: same pick, same probability, and how long one answer takes.
//   node scripts/verify-lfm3-decide-chrome.mjs <d1.gguf> <questions.json> <out.json> [tier[,tier]]
//   questions.json: [{ id, state, instructions, options: [{ key, description }], want, p, right: [], nativeMs }]
import fs from 'node:fs';
import { withGgufPage } from './lib/gguf-page.mjs';
const [MODEL, REFQ, OUT, TIERS = 'fast'] = process.argv.slice(2);
await withGgufPage({ model: MODEL, outFile: OUT }, async (pg, out) => {
  const Q = JSON.parse(fs.readFileSync(REFQ, 'utf8'));
  for (const tier of TIERS.split(',')) {
    const r = await pg.evaluate(async ({ tier, Q }) => {
      const T = { fast: {}, wg: { reduce: 'workgroup' }, f32: { reduce: 'workgroup', precision: 'f32' } }[tier];
      const e = await window.d.Lfm3Engine.loadGguf(location.origin + '/m.gguf', { ...T, maxContext: 4096 }), rows = [];
      await e.decide(Q[0]);
      for (const q of Q) { const a = await e.decide(q); rows.push({ id: q.id, choice: a.choice, p: a.probabilities[a.choice], want: q.want, wantP: q.p, right: q.right.includes(a.choice), ms: a.ms, nativeMs: q.nativeMs, tokens: a.promptTokens, options: q.options.length }); }
      const x = { tier, adapter: e.adapterInfo, loadMs: e.loadMs, bufferMB: e.bufferBytes / 1e6, rows, errors: e.errors.slice(0, 5), lost: e.lost }; e.dispose(); return x;
    }, { tier, Q }).catch((e) => ({ tier, error: String(e).slice(0, 1500) }));
    out.runs.push(r); if (r.error) { console.log(tier, 'ERROR', r.error); continue; }
    const med = (v) => [...v].sort((a, b) => a - b)[v.length >> 1], same = r.rows.filter((x) => x.choice === x.want), dp = same.map((x) => Math.abs(x.p - x.wantP));
    console.log(`${tier}: same answer as native ${same.length}/${r.rows.length}, right ${r.rows.filter((x) => x.right).length}, probability off by at most ${Math.max(...dp).toFixed(3)} (median ${med(dp).toFixed(4)}); median ${med(r.rows.map((x) => x.ms)).toFixed(0)} ms, native ${med(r.rows.map((x) => x.nativeMs))} ms, ${med(r.rows.map((x) => x.tokens))} tokens; buffers ${r.bufferMB.toFixed(0)} MB, errors ${JSON.stringify(r.errors)}`);
    for (const x of r.rows) if (x.choice !== x.want) console.log('  differs', x.id, x.choice, x.p.toFixed(3), 'native', x.want, x.wantP.toFixed(3));
  }
});
