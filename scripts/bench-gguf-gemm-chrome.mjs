// SPDX-License-Identifier: Apache-2.0
// Prefill GEMM variants on the real matrices of an LFM3 file: median GPU time per dispatch and the difference from gemm.ts.
//   node scripts/bench-gguf-gemm-chrome.mjs <model.gguf> <variants.json> <out.json>     T=512 REPS=7
//   variants.json: [{ "name": "base", "base": true }, { "name": "...", "swiglu": geom, "store": geom }]  (geom: GgmlBlkGeom of src/decoder/gguf/gemmBlk.ts)
import fs from 'node:fs';
import { withGgufPage } from './lib/gguf-page.mjs';
const [MODEL, VARS, OUT] = process.argv.slice(2);
await withGgufPage({ model: MODEL, outFile: OUT, profile: true }, async (pg, out) => {
  const V = JSON.parse(fs.readFileSync(VARS, 'utf8'));
  const r = await pg.evaluate(async ({ V, T, REPS }) => {
    const d = window.d, e = await d.Lfm3Engine.loadGguf(location.origin + '/m.gguf', { maxContext: 1024, prefillChunk: 1024, timestamps: true }), g = e.device, S = GPUBufferUsage, L = e.layers.find((l) => l.kind === 'conv'), H = e.cfg.hidden, F = e.cfg.intermediate;
    const mk = (n, u) => g.createBuffer({ size: n, usage: u }), xb = mk(T * F * 2, S.STORAGE | S.COPY_DST), dst = mk(T * F * 4, S.STORAGE | S.COPY_SRC | S.COPY_DST), rd = mk(T * F * 4, S.MAP_READ | S.COPY_DST);
    const u16 = new Uint16Array(T * F); let sd = 7; for (let i = 0; i < u16.length; i++) { sd = (Math.imul(sd, 1103515245) + 12345) >>> 0; u16[i] = ((sd >>> 16) & 0x8000) | (((sd >>> 20) % 5 + 11) << 10) | (sd & 1023); } g.queue.writeBuffer(xb, 0, u16);
    const qs = g.createQuerySet({ type: 'timestamp', count: 2 }), qb = mk(16, S.QUERY_RESOLVE | S.COPY_SRC), qr = mk(16, S.MAP_READ | S.COPY_DST);
    const shapes = { ffn: { w: [L.gate, L.up], mode: 'swiglu', o16: true, n: 24 }, in: { w: [L.proj[0]], mode: 'store', n: 13 }, out: { w: [L.out], mode: 'store', n: 47 }, down: { w: [L.down], mode: 'store', n: 12 } }, res = [], base = {};
    const names = V.map((v) => v.name); const ready = [];
    for (const [sn, sh] of Object.entries(shapes)) for (const v of V) {
      const m = sh.w[0], geo = v.base ? null : (v[sn] ?? v[sh.mode] ?? v.all); if (!v.base && !geo) continue;
      const o = { type: m.type, type2: sh.w[1] && sh.w[1].type !== m.type ? sh.w[1].type : undefined, mode: sh.mode, xf16: true, out16: !!sh.o16, ...(v.base ? { short: d.ggmlGemmShort(true, T) } : geo) }, code = v.base ? d.ggmlGemmWgsl(o) : d.ggmlBlkWgsl(o);
      g.pushErrorScope('validation'); const t0 = performance.now(); const p = await g.createComputePipelineAsync({ layout: 'auto', compute: { module: g.createShaderModule({ code }), entryPoint: 'main' } }).catch((x) => String(x)); const ce = await g.popErrorScope();
      if (typeof p === 'string' || ce) { res.push({ sn, v: v.name, err: String(ce?.message ?? p).slice(0, 300) }); continue; }
      const un = mk(48, S.UNIFORM | S.COPY_DST); g.queue.writeBuffer(un, 0, d.ggmlGemvParams({ rows: m.rows, K: m.K, type: m.type, type2: o.type2, xStride: m.K, dstStride: m.rows, dstOff: 0, T }));
      ready.push({ sn, sh, v, m, p, o, grid: v.base ? d.ggmlGemmGrid(m.rows, T, true, sh.mode, undefined, o.short) : d.ggmlBlkGrid(o, m.rows, T), ms: [], bg: g.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [...sh.w.map((x) => x.slices[0].buf), xb, dst, un].map((buffer, binding) => ({ binding, resource: { buffer } })) }), compileMs: performance.now() - t0 });
    }
    for (let rep = 0; rep < REPS; rep++) for (const j of ready) {
      const enc = g.createCommandEncoder(); if (!rep) enc.clearBuffer(dst); const p = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } }); p.setPipeline(j.p); p.setBindGroup(0, j.bg); p.dispatchWorkgroups(...j.grid); p.end();
      enc.resolveQuerySet(qs, 0, 2, qb, 0); enc.copyBufferToBuffer(qb, 0, qr, 0, 16); const nb = T * j.m.rows * (j.o.out16 ? 2 : 4); if (!rep) enc.copyBufferToBuffer(dst, 0, rd, 0, nb); g.queue.submit([enc.finish()]);
      await qr.mapAsync(1); const t = new BigInt64Array(qr.getMappedRange()); j.ms.push(Number(t[1] - t[0]) / 1e6); qr.unmap();
      if (!rep) { await rd.mapAsync(1, 0, nb); const raw = rd.getMappedRange(0, nb).slice(0); rd.unmap(); const f = j.o.out16 ? new Float16Array(raw) : new Float32Array(raw); if (j.v.base) base[j.sn] = f; else { let dd = 0, n = 0, ne = 0; const w = base[j.sn]; for (let i = 0; i < f.length; i++) { const x = f[i] - w[i]; if (x !== 0) ne++; dd += x * x; n += w[i] * w[i]; } j.rel = Math.sqrt(dd / n); j.differ = ne / f.length; } }
    }
    for (const j of ready) { const s = [...j.ms].sort((a, b) => a - b), md = s[s.length >> 1], fl = 2 * T * j.m.rows * j.m.K * (j.o.mode === 'swiglu' ? 2 : 1); res.push({ sn: j.sn, v: j.v.name, ms: md, min: s[0], tflops: fl / md / 1e9, rel: j.rel, differ: j.differ, n: j.sh.n, compileMs: j.compileMs }); }
    const x = { names, res, errors: e.errors.slice(0, 4), lost: e.lost }; e.dispose(); return x;
  }, { V, T: +(process.env.T ?? 512), REPS: +(process.env.REPS ?? 7) });
  out.runs.push(r); console.log('errors', JSON.stringify(r.errors), r.lost ?? '');
  for (const sn of ['ffn', 'in', 'out', 'down']) { const rows = r.res.filter((x) => x.sn === sn), b = rows.find((x) => x.v === 'base'); console.log(sn); for (const x of rows) console.log(x.err ? `   ${x.v.padEnd(26)} ERROR ${x.err}` : `   ${x.v.padEnd(26)} ${x.ms.toFixed(2).padStart(7)} ms  ${(100 * (x.ms / b.ms - 1)).toFixed(1).padStart(6)}%  ${x.tflops.toFixed(2)} TFLOPS  min ${x.min.toFixed(2)}  ${x.rel === undefined ? '' : `rel ${x.rel.toExponential(1)} differ ${(100 * x.differ).toFixed(1)}%`}  compile ${x.compileMs.toFixed(0)} ms`); }
});
