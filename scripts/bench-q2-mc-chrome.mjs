// SPDX-License-Identifier: Apache-2.0
// Live Chrome WebGPU micro benchmark and bit-exactness check of the Q2 word-fold multi-column GEMV family (gguf/wgsl.ts ggmlQ2McWgsl, Lane 47C
// `hmagic` decode) on the fast-sg32-f16 tier, on Ternary-Bonsai-2 2B (Q2_0) and 4B (PQ2_0, the PTQ1_0 GPU block) decode shapes.
//   * exactness: for every geometry and C, every output of column c is compared BIT FOR BIT with the C = 1 kernel run on column c alone,
//     and with the default geometry at the same C; the shipped kernels (Q2 fast path at C = 1, generic at C > 1) must agree within 2e-3 relative.
//   * timing: several weight copies cycled per timing so the working set is far over the GPU caches; all kernels of a shape and C interleaved per
//     trial, median of TRIALS. Reported per dispatch and as a cost against the shipped C = 1 kernel of the same shape.
//   node scripts/bench-q2-mc-chrome.mjs [out.json]
// Env: GEOMS='[{"R":4,"KL":32,"wg":128}]' adds geometries (each runs at every C), CS=1,2,4,8,16, SETS=2b,4b, TRIALS=7.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';
const pwEntry = process.env.PLAYWRIGHT_PATH ? (process.env.PLAYWRIGHT_PATH.endsWith('.mjs') ? process.env.PLAYWRIGHT_PATH : path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')) : '/Users/kuldeepsingh/MyProjects/localqa/node_modules/playwright/index.mjs';
const { chromium } = await import(pathToFileURL(pwEntry).href);
const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const OUT = process.argv[2] ?? null;
const GEOMS = process.env.GEOMS ? JSON.parse(process.env.GEOMS) : [];
const CS = (process.env.CS ?? '1,2,4,8,16').split(',').map(Number);
const SETS = (process.env.SETS ?? '2b,4b').split(',');
const TRIALS = Number(process.env.TRIALS ?? 7);
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'q2mc-bench-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/decoder.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); res.end(fs.readFileSync(path.join(tmp, 'decoder.mjs'))); return; }
  res.writeHead(u === '/favicon.ico' ? 204 : 404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
const consoleErrors = [];
page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) consoleErrors.push(m.text()); });
page.on('pageerror', (e) => consoleErrors.push(String(e)));
await page.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__ready === true);
// [set, label, mode, rows, K, GGML type]: Q2_0 = 4, PQ2_0 = 42 (dequant.ts GPU_QUANTS ids are read in the page)
const SHAPES = [
  ['2b', 'attn_qkv store 6144x2048', 'store', 6144, 2048, 'Q2_0'], ['2b', 'gate|up swiglu 6144x2048', 'swiglu', 6144, 2048, 'Q2_0'], ['2b', 'ffn_down add 2048x6144', 'add', 2048, 6144, 'Q2_0'],
  ['2b', 'head store 248320x2048', 'store', 248320, 2048, 'Q2_0'],
  ['4b', 'attn_qkv store 8192x2560', 'store', 8192, 2560, 'PQ2_0'], ['4b', 'gate|up swiglu 9216x2560', 'swiglu', 9216, 2560, 'PQ2_0'], ['4b', 'ffn_down add 2560x9216', 'add', 2560, 9216, 'PQ2_0'],
].filter((s) => SETS.includes(s[0]));
const loadavg = os.loadavg();
const r = await page.evaluate(async ({ shapes, geoms, cs, trials }) => {
  const dec = window.__dec;
  const T = Object.fromEntries(Object.values(dec.GPU_QUANTS).map((q) => [q.name, q]));
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const dev = await adapter.requestDevice({ requiredFeatures: ['shader-f16', 'subgroups'].filter((f) => adapter.features.has(f)), requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  const errs = []; dev.addEventListener('uncapturederror', (e) => errs.push(String(e.error?.message ?? e)));
  const f16 = (v) => { const f = new Float32Array([v]), u = new Uint32Array(f.buffer)[0]; const s = (u >> 16) & 0x8000, e = ((u >> 23) & 255) - 112, m = (u >> 13) & 1023; return e <= 0 ? s : s | (e << 10) | m; };
  let seed = 2463534242; const rnd = () => { seed ^= seed << 13; seed >>>= 0; seed ^= seed >>> 17; seed ^= seed << 5; seed >>>= 0; return seed; };
  const rows = [], exact = [];
  const Cmax = Math.max(...cs);
  for (const [, label, mode, R, K, tname] of shapes) {
    const q = T[tname], type = q.id, rowWords = (K / q.blockElems) * q.gpuWords, wBytes = R * rowWords * 4;
    const nBuf = Math.max(1, Math.min(6, Math.ceil(160e6 / wBytes)));
    const mkw = () => {
      const a = new Uint32Array(R * rowWords);
      for (let i = 0; i < a.length; i++) {
        if (i % q.gpuWords === 0) a[i] = f16(0.002 + (rnd() / 4294967296) * 0.02);
        else { let v = 0; for (let k = 0; k < 16; k++) { const c = (rnd() >>> (k & 15)) % 3; v |= c << (2 * k); } a[i] = v >>> 0; }
      }
      const b = dev.createBuffer({ size: a.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, a); return b;
    };
    const ws = Array.from({ length: nBuf }, mkw), ws2 = mode === 'swiglu' ? Array.from({ length: nBuf }, mkw) : null;
    const xs = new Uint16Array(Cmax * K); for (let i = 0; i < xs.length; i++) xs[i] = f16(((rnd() / 4294967296) - 0.5) * 2);
    const xb = dev.createBuffer({ size: xs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(xb, 0, xs);
    const out16 = mode === 'swiglu', el = out16 ? 2 : 4, dBytes = Math.ceil((Cmax * R * el + 16) / 4) * 4;
    const db = dev.createBuffer({ size: dBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const pu = dev.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(pu, 0, dec.ggmlGemvParams({ rows: R, K, type, xStride: K, dstStride: R }));
    const pipes = new Map();
    const pipeOf = (code) => { let p = pipes.get(code); if (!p) { p = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } }); pipes.set(code, p); } return p; };
    const kern = (name, code, nwg) => { const p = pipeOf(code); return { name, p, grid: dec.ggmlGemvGrid(nwg), bgs: ws.map((w, i) => dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: (ws2 ? [w, ws2[i], xb, db, pu] : [w, xb, db, pu]).map((b, k) => ({ binding: k, resource: { buffer: b } })) })) }; };
    const runOnce = async (k) => { // one dispatch on weight copy 0, read dst
      dev.queue.writeBuffer(db, 0, new Uint8Array(dBytes));
      const enc = dev.createCommandEncoder(); const pass = enc.beginComputePass(); pass.setPipeline(k.p); pass.setBindGroup(0, k.bgs[0]); pass.dispatchWorkgroups(...k.grid); pass.end();
      const rb = dev.createBuffer({ size: dBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); enc.copyBufferToBuffer(db, 0, rb, 0, dBytes); dev.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ); const u = new Uint32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy(); return u;
    };
    const colBits = (u, c) => (out16 ? new Uint16Array(u.buffer, c * R * 2, R) : u.subarray(c * R, c * R + R));
    const colF = (u, c) => (out16 ? Array.from(new Uint16Array(u.buffer, c * R * 2, R), (h) => dec.ggufF16ToF32(h)) : Array.from(new Float32Array(u.buffer, c * R * 4, R)));
    const mcOpts = (C) => ({ type, C, mode, xf16: true, out16, reduce: 'subgroup' });
    const allGeoms = (C) => { const d = dec.q2McGeom(mode, C); const list = [d, ...geoms.filter((g) => !(g.R === d.R && g.KL === d.KL && g.wg === d.wg))]; return list.filter((g) => !g.mode || g.mode === mode); };
    // C = 1 reference bits per column: the default geometry at C = 1 on column c (x offset through xStride trick: rebind x with an offset)
    const ref1 = [];
    { const g1 = dec.q2McGeom(mode, 1), code = dec.ggmlQ2McWgsl(mcOpts(1), g1), p = pipeOf(code);
      for (let c = 0; c < Cmax; c++) {
        const bg = dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: (ws2 ? [ws[0], ws2[0], { buffer: xb, offset: c * K * 2, size: K * 2 }, db, pu] : [ws[0], { buffer: xb, offset: c * K * 2, size: K * 2 }, db, pu]).map((b, k) => ({ binding: k, resource: b.buffer ? b : { buffer: b } })) });
        const u = await runOnce({ p, grid: dec.ggmlGemvGrid(Math.ceil(R / ((g1.wg / g1.KL) * g1.R))), bgs: [bg] });
        ref1.push(Uint32Array.from(colBits(u, 0)));
      }
    }
    for (const C of cs) {
      const so = { type, C, mode, xf16: true, out16, reduce: 'subgroup' };
      const shipped = C === 1 ? kern('shipped q2f', dec.ggmlQ2GemvWgsl(so, dec.Q2_FAST[mode === 'swiglu' ? 'swiglu' : 'rw']), Math.ceil(R / dec.Q2_FAST[mode === 'swiglu' ? 'swiglu' : 'rw'].R)) : C <= 8 ? kern('shipped generic', dec.ggmlGemvGenericWgsl(so), R) : null;
      const ks = allGeoms(C).map((g) => ({ g, k: kern(`mc R${g.R} KL${g.KL} wg${g.wg}`, dec.ggmlQ2McWgsl(mcOpts(C), g), Math.ceil(R / ((g.wg / g.KL) * g.R))) }));
      // exactness
      const shipOut = shipped ? await runOnce(shipped) : null;
      for (const { g, k } of ks) {
        const u = await runOnce(k);
        let bitDiff = 0, maxRel = 0, ref = 0;
        for (let c = 0; c < C; c++) {
          const a = colBits(u, c), b = ref1[c];
          for (let i = 0; i < R; i++) if (a[i] !== b[i]) bitDiff++;
          if (shipOut) { const x = colF(u, c), y = colF(shipOut, c); for (let i = 0; i < R; i++) { maxRel = Math.max(maxRel, Math.abs(x[i] - y[i])); ref = Math.max(ref, Math.abs(y[i])); } }
        }
        exact.push({ shape: label, C, geom: g, bitDiffVsC1: bitDiff, outputs: C * R, maxRelVsShipped: shipOut ? maxRel / Math.max(ref, 1e-9) : null });
      }
      // timing, interleaved
      const all = [...(shipped ? [shipped] : []), ...ks.map((x) => x.k)];
      const N = Math.max(nBuf * 2, Math.ceil(24 / (wBytes * (ws2 ? 2 : 1) / 1e7 + 0.2)) * nBuf, 12);
      const once = async (k) => { const enc = dev.createCommandEncoder(); const pass = enc.beginComputePass(); pass.setPipeline(k.p); for (let i = 0; i < N; i++) { pass.setBindGroup(0, k.bgs[i % nBuf]); pass.dispatchWorkgroups(...k.grid); } pass.end(); const t = performance.now(); dev.queue.submit([enc.finish()]); await dev.queue.onSubmittedWorkDone(); return (performance.now() - t) / N; };
      for (const k of all) { await once(k); }
      const ts = all.map(() => []);
      for (let t = 0; t < trials; t++) { const order = t % 2 ? [...all.keys()].reverse() : [...all.keys()]; for (const i of order) ts[i].push(await once(all[i])); }
      all.forEach((k, i) => { const s = [...ts[i]].sort((a, b) => a - b); rows.push({ shape: label, C, kernel: k.name, msMedian: s[Math.floor(s.length / 2)], msMin: s[0], msMax: s[s.length - 1] }); });
    }
    for (const b of [...ws, ...(ws2 ?? []), xb, db, pu]) b.destroy();
  }
  dev.destroy();
  return { rows, exact, errs };
}, { shapes: SHAPES, geoms: GEOMS, cs: CS, trials: TRIALS });
// cost against the shipped C = 1 kernel of the same shape
const base1 = Object.fromEntries(r.rows.filter((x) => x.C === 1 && x.kernel.startsWith('shipped')).map((x) => [x.shape, x.msMedian]));
for (const x of r.rows) x.costVsShippedC1 = base1[x.shape] ? x.msMedian / base1[x.shape] : null;
let last = '';
for (const x of r.rows) { const k = `${x.shape} C${x.C}`; if (k !== last) { console.log('  ' + k); last = k; } console.log(`    ${x.kernel.padEnd(24)} ${x.msMedian.toFixed(4)} ms  cost ${x.costVsShippedC1?.toFixed(2)}`); }
const bad = r.exact.filter((e) => e.bitDiffVsC1 !== 0 || (e.maxRelVsShipped !== null && e.maxRelVsShipped > 2e-3));
console.log(`exactness: ${r.exact.length - bad.length}/${r.exact.length} cases bit-identical to C = 1 and within 2e-3 of the shipped kernel; device errors ${r.errs.length}; console ${consoleErrors.length}`);
for (const b of bad.slice(0, 10)) console.log('  BAD', JSON.stringify(b));
if (OUT) fs.writeFileSync(OUT, JSON.stringify({ when: new Date().toISOString(), loadavg, ...r, consoleErrors }, null, 1) + '\n');
await browser.close(); server.close();
process.exit(bad.length || r.errs.length || consoleErrors.length ? 1 : 0);
