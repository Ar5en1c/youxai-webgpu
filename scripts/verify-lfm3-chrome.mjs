// SPDX-License-Identifier: Apache-2.0
// LFM3 in Chrome against llama.cpp reference values (scripts/lfm3-ref-dump.cpp writes them): the residual after every layer, the last logits, the greedy reply.
//   node scripts/verify-lfm3-chrome.mjs <model.gguf> <refRoot> <out.json> <case[,case]> [tier[,tier]] [layers 0|1]
//   PROFILE=1 also prints GPU time per kernel.  refRoot/p/<case>.ids, refRoot/out/<tag>-<case>/{l_out-N.f32,logits.f32,gen.txt}; TAG=omni|d1
import { withGgufPage } from './lib/gguf-page.mjs';
const [MODEL, REF, OUT, CASES, TIERS = 'fast', LAYERS = '1'] = process.argv.slice(2), TAG = process.env.TAG ?? 'omni';
await withGgufPage({ model: MODEL, ref: REF, outFile: OUT, profile: !!process.env.PROFILE }, async (pg, out) => {
  for (const tier of TIERS.split(',')) {
    const r = await pg.evaluate(async ({ tier, cases, layers, tag, prof }) => {
      const T = { fast: {}, wg: { reduce: 'workgroup' }, f32: { reduce: 'workgroup', precision: 'f32' }, floor: { deviceLimits: 'floor' } }[tier];
      const f32 = async (u) => { const r = await fetch(u); return r.ok ? new Float32Array(await r.arrayBuffer()) : null; }, txt = async (u) => (await fetch(u)).text();
      const e = await window.d.Lfm3Engine.loadGguf(location.origin + '/m.gguf', { ...T, maxContext: 1024, prefillChunk: 1024, timestamps: prof });
      const cmp = (a, b) => { let d = 0, n = 0, mx = 0; for (let i = 0; i < b.length; i++) { const x = a[i] - b[i]; d += x * x; n += b[i] * b[i]; mx = Math.max(mx, Math.abs(x)); } return { rel: Math.sqrt(d / n), max: mx, nan: a.some((v) => !Number.isFinite(v)) }; };
      const res = { tier, adapter: e.adapterInfo, loadMs: Math.round(e.loadMs), weightMB: Math.round(e.weightBytes / 1e6), bufferMB: Math.round(e.bufferBytes / 1e6), cases: [] };
      for (const c of cases) {
        const ids = (await txt(`/ref/p/${c}.ids`)).trim().split(/[\s,]+/).map(Number), dir = `/ref/out/${tag}-${c}/`, k = { case: c, tokens: ids.length, layers: [] };
        if (layers) for (let l = 1; l <= e.cfg.layers.length; l++) { const want = await f32(`${dir}l_out-${l - 1}.f32`); if (want && want.length === ids.length * e.cfg.hidden) k.layers.push({ l: l - 1, kind: e.cfg.layers[l - 1], ...cmp(await e.residualAfter(ids, l), want) }); }
        e.reset(); let t = performance.now(); const first = await e.prefill(ids); k.prefillMs = performance.now() - t; e.reset(); t = performance.now(); await e.prefill(ids); k.prefillMs2 = performance.now() - t;
        const lg = await e.readLogits(), want = await f32(dir + 'logits.f32'); k.logits = cmp(lg, want); let b = 0; want.forEach((v, i) => { if (v > want[b]) b = i; }); k.top = [first, b];
        const gen = (await txt(dir + 'gen.txt')).trim().split(/\s+/).filter(Boolean).map(Number);
        if (gen.length && !e.cfg.decision) { e.reset(); const g = []; t = performance.now(); let t1 = 0; for await (const x of e.generateIds(ids, { maxNewTokens: gen.length, stopIds: [] })) { if (!g.length) t1 = performance.now(); g.push(x.token); } k.decodeTps = (g.length - 1) / ((performance.now() - t1) / 1000); let s = 0; while (s < gen.length && g[s] === gen[s]) s++; k.sameTokens = `${s}/${gen.length}`; k.text = e.tok.decode(g); if (s < gen.length) k.ref = e.tok.decode(gen); }
        if (prof) { await e.profile(ids); k.profile = await e.profile(ids); }
        res.cases.push(k);
      }
      res.errors = e.errors.slice(0, 5); res.lost = e.lost; e.dispose(); return res;
    }, { tier, cases: CASES.split(','), layers: LAYERS === '1', tag: TAG, prof: !!process.env.PROFILE }).catch((e) => ({ tier, error: String(e).slice(0, 1500) }));
    out.runs.push(r);
    if (r.error) { console.log(tier, 'ERROR', r.error); continue; }
    console.log(`${tier}: ${r.adapter.tier} ${r.adapter.architecture}, load ${r.loadMs} ms, weights ${r.weightMB} MB, buffers ${r.bufferMB} MB, errors ${JSON.stringify(r.errors)}`);
    for (const k of r.cases) { console.log(` ${k.case} (${k.tokens} tokens) logits rel ${k.logits.rel.toExponential(2)} max ${k.logits.max.toFixed(3)} top ${k.top} | prefill ${k.prefillMs.toFixed(0)} then ${k.prefillMs2.toFixed(0)} ms | same ${k.sameTokens ?? '-'} | ${k.decodeTps?.toFixed(1) ?? '-'} tok/s`); if (k.layers.length) console.log('  ' + k.layers.map((x) => `${x.l}${x.kind[0]} ${x.nan ? 'NaN' : x.rel.toExponential(1)}`).join('  ')); if (k.profile) { const t = k.profile.reduce((a, x) => a + x.ms, 0); console.log(`  GPU ${t.toFixed(0)} ms\n` + k.profile.slice(0, 16).map((x) => `   ${x.ms.toFixed(1).padStart(7)} ms ${(100 * x.ms / t).toFixed(1).padStart(5)}%  x${x.n}  ${x.name}`).join('\n')); } if (k.text) console.log('  ' + JSON.stringify(k.text.slice(0, 160)) + (k.ref ? '\n  ref ' + JSON.stringify(k.ref.slice(0, 160)) : '')); }
  }
});
