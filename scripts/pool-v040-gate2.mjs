#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// v0.4 Gate 2 pooling: reads every kept generateMany A/B receipt (research/receipts/v040_generatemany_{2b,4b}_m1*.json) and writes
// research/receipts/v040_gate2_pooled.json with, per model and N, each run's median and the median of every paired round across runs.
// Each paired round is one in-page seq vs batch pair (order alternated), so pooling rounds keeps the pairing.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const dir = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'research', 'receipts');
const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };
const r3 = (x) => Math.round(x * 1000) / 1000;
const out = { when: new Date().toISOString(), script: 'scripts/pool-v040-gate2.mjs', gate: 'N = 8 aggregate tok/s >= 1.8x sequential', models: {} };
for (const m of ['2b', '4b']) {
  const files = fs.readdirSync(dir).filter((f) => f.startsWith(`v040_generatemany_${m}_m1`) && f.endsWith('.json')).sort();
  const runs = files.map((f) => {
    const d = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
    return { file: f, when: d.when, rounds: d.rounds, loadavgStart: d.hostStart.loadavg, loadavgEnd: d.hostEnd.loadavg, errorsTotal: d.errorsTotal,
      byN: Object.fromEntries(Object.entries(d.byN).map(([n, v]) => [n, { speedupMedian: v.speedupMedian, speedups: v.speedups, exactStreams: v.exactStreams, exactAllRounds: v.exactAllRounds }])) };
  });
  const pooled = {};
  for (const n of ['2', '4', '8']) {
    const all = runs.flatMap((r) => r.byN[n].speedups);
    pooled[n] = { roundsPooled: all.length, pooledMedian: r3(med(all)), min: Math.min(...all), max: Math.max(...all), roundsAtOrAbove18: all.filter((x) => x >= 1.8).length,
      runMedians: runs.map((r) => r.byN[n].speedupMedian), exactAllRoundsEveryRun: runs.every((r) => r.byN[n].exactAllRounds) };
  }
  out.models[m] = { runs, pooled, gate2PooledN8: pooled['8'].pooledMedian >= 1.8 ? 'PASS' : 'MISS' };
}
fs.writeFileSync(path.join(dir, 'v040_gate2_pooled.json'), JSON.stringify(out, null, 1) + '\n');
for (const [m, v] of Object.entries(out.models)) console.log(m, JSON.stringify(v.pooled), v.gate2PooledN8);
