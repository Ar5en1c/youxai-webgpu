// SPDX-License-Identifier: Apache-2.0
// LFM3 against itself in Chrome: a prompt read whole, in chunks and token by token must give the same logits at every awkward length, and a rewind must
// give the same reply as a fresh start.   node scripts/test-lfm3-state-chrome.mjs <omni.gguf> <refRoot> <out.json> [tier[,tier]]
import { withGgufPage } from './lib/gguf-page.mjs';
const [MODEL, REF, OUT, TIERS = 'fast'] = process.argv.slice(2);
await withGgufPage({ model: MODEL, ref: REF, outFile: OUT }, async (pg, out) => {
  for (const tier of TIERS.split(',')) {
    const r = await pg.evaluate(async (tier) => {
      const T = { fast: {}, wg: { reduce: 'workgroup' }, f32: { reduce: 'workgroup', precision: 'f32' }, floor: { deviceLimits: 'floor' } }[tier];
      const e = await window.d.Lfm3Engine.loadGguf(location.origin + '/m.gguf', { ...T, maxContext: 2048, prefillChunk: 256 }), ids = (await (await fetch('/ref/p/page.ids')).text()).trim().split(/[\s,]+/).map(Number);
      const best = (l) => { let b = 0; for (let i = 1; i < l.length; i++) if (l[i] > l[b]) b = i; return b; };
      const cmp = (a, b) => { let d = 0, n = 0; for (let i = 0; i < b.length; i++) { d += (a[i] - b[i]) ** 2; n += b[i] ** 2; } return Math.sqrt(d / n); };
      const N = [1, 2, 3, 6, 7, 8, 9, 14, 31, 32, 33, 38, 39, 40, 63, 64, 65, 70, 71, 96, 97, 98, 128, 129, 200, 255, 256, 257, 258, 262, 263, 264, 288, 289, 300], one = new Map(), rows = [];
      e.reset(); for (let i = 0; i < 300; i++) { await e.prefill([ids[i]]); if (N.includes(i + 1)) one.set(i + 1, await e.readLogits()); }
      for (const n of N) { e.reset(); await e.prefill(ids.slice(0, n)); const w = await e.readLogits(); let s = null; if (n > 5) { e.reset(); const k = Math.floor(n * 0.4); await e.prefill(ids.slice(0, k)); await e.prefill(ids.slice(k, n)); s = await e.readLogits(); } rows.push({ n, whole: cmp(w, one.get(n)), split: s && cmp(s, one.get(n)), same: best(w) === best(one.get(n)) && (!s || best(s) === best(one.get(n))) }); }
      const gen = async (x, k) => { const g = []; for await (const t of e.generateIds(x, { maxNewTokens: k, stopIds: [] })) g.push(t.token); return g.join(); };
      const A = ids.slice(0, 301), X = ids.slice(301, 340), Y = ids.slice(340, 420), rew = {};
      e.reset(); await e.prefill(A); const cp = e.checkpoint(); const x1 = await gen(X, 24); e.rewind(cp); const y1 = await gen(Y, 24); e.rewind(cp); const x2 = await gen(X, 24);
      e.reset(); await e.prefill(A); const y0 = await gen(Y, 24); rew.sameAfterRewind = x1 === x2; rew.sameAsFresh = y1 === y0; cp.destroy();
      const long = [...ids, ...ids, ...ids].slice(0, 1500); e.reset(); await e.prefill(long); const l1 = await e.readLogits(); e.reset(); for (let i = 0; i < 1500; i += 100) await e.prefill(long.slice(i, i + 100)); rew.long1500 = cmp(await e.readLogits(), l1);
      const bad = []; for (const f of [() => e.prefill([]), () => e.prefill(new Array(2049).fill(5)), async () => e.rewind({ position: 0, destroy() {} })]) await f().then(() => bad.push('no error'), () => {});
      const x = { tier, name: e.adapterInfo.tier, rows, rew, bad, errors: e.errors.slice(0, 5), lost: e.lost }; e.dispose(); return x;
    }, tier).catch((e) => ({ tier, error: String(e).slice(0, 1500) }));
    out.runs.push(r); if (r.error) { console.log(tier, 'ERROR', r.error); process.exitCode = 1; continue; }
    const mx = Math.max(...r.rows.map((x) => Math.max(x.whole, x.split ?? 0))), ok = r.rows.every((x) => x.same) && r.rew.sameAfterRewind && r.rew.sameAsFresh && !r.bad.length && !r.errors.length && mx < 0.02;
    console.log(`${tier} (${r.name}): ${ok ? 'PASS' : 'FAIL'}  ${r.rows.length} lengths, largest difference ${mx.toExponential(1)}, same top token ${r.rows.filter((x) => x.same).length}/${r.rows.length}, rewind ${JSON.stringify(r.rew)}, errors ${JSON.stringify(r.errors)}`);
    if (!ok) { process.exitCode = 1; console.log('  ' + r.rows.map((x) => `${x.n}:${x.whole.toExponential(1)}/${x.split?.toExponential(1) ?? '-'}${x.same ? '' : '!'}`).join(' ')); }
  }
});
