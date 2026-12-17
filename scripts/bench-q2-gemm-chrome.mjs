// SPDX-License-Identifier: Apache-2.0
// Live Chrome WebGPU micro benchmark of the Q2_0 prefill GEMM (T tokens) on Ternary-Bonsai-2-4B shapes: the generic tiled GEMM against the register-blocked Q2_0 kernel.
// Random weights, several weight buffers cycled per timing so the working set is far over the GPU caches; GB/s counts weight bytes only.
//   node scripts/bench-q2-gemm-chrome.mjs [out.json]       TIERS=fast-sg32-f16,portable-wg-f16 TOKENS=64,256 override the sweep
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
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'q2-gemm-bench-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const html = `<!doctype html><html><body><script type="module">import * as dec from '/decoder.mjs'; window.__dec = dec; window.__ready = true;</script></body></html>`;
const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(html); return; }
  if (u === '/decoder.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); res.end(fs.readFileSync(path.join(tmp, 'decoder.mjs'))); return; }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({ executablePath: CHROME, headless: false, args: ['--enable-unsafe-webgpu', '--disable-gpu-sandbox', '--window-size=640,480'] });
const page = await (await browser.newContext()).newPage();
await page.goto(base, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__ready === true);
const ALL_TIERS = [
  { name: 'fast-sg32-f16', xf16: true, feats: ['shader-f16', 'subgroups'] },
  { name: 'portable-wg-f16', xf16: true, feats: ['shader-f16'] },
  { name: 'portable-wg-f32', xf16: false, feats: [] },
];
const TILES = (process.env.TILES ?? '').split(',').filter(Boolean).map((t) => { const [BM, BN] = t.split('x').map(Number); return { BM, BN }; });
for (const t of ALL_TIERS) t.tiles = TILES;
const want = process.env.TIERS ? process.env.TIERS.split(',') : ALL_TIERS.map((t) => t.name);
const TOKENS = (process.env.TOKENS ?? '64').split(',').map(Number);
// Ternary-Bonsai-2-4B prefill shapes: [label, mode, rows, K]
const SHAPES = [['attn_qkv store 8192x2560', 'store', 8192, 2560], ['gate|up swiglu 9216x2560', 'swiglu', 9216, 2560], ['ffn_down add 2560x9216', 'add', 2560, 9216]];
const out = [];
for (const tier of ALL_TIERS.filter((t) => want.includes(t.name))) {
  const r = await page.evaluate(async ({ tier, shapes, tokens }) => {
    const dec = window.__dec;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const dev = await adapter.requestDevice({ requiredFeatures: tier.feats.filter((f) => adapter.features.has(f)), requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
    const errs = []; dev.addEventListener('uncapturederror', (e) => errs.push(String(e.error?.message ?? e)));
    const rows = [];
    for (const T of tokens) for (const [label, mode, R, K] of shapes) {
      const rowWords = (K / 64) * 5, wBytes = R * rowWords * 4;
      const mkw = () => { const n = Math.ceil(wBytes / 4); const a = new Uint32Array(n); let s = 12345; for (let i = 0; i < n; i++) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; a[i] = s; } for (let i = 0; i < n; i++) { if (i % 5 === 0) a[i] = 0x3c00 | 0; } const b = dev.createBuffer({ size: wBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, a); return b; };
      const w = mkw(), w2 = mode === 'swiglu' ? mkw() : null;
      const xel = tier.xf16 ? 2 : 4;
      const xb = dev.createBuffer({ size: T * K * xel, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(xb, 0, tier.xf16 ? new Uint16Array(T * K).fill(0x3800) : new Float32Array(T * K).fill(0.5));
      const db = dev.createBuffer({ size: (T * R + 8) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const pu = dev.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(pu, 0, dec.ggmlGemvParams({ rows: R, K, type: 42, xStride: K, dstStride: R, T }));
      const mk = (code) => dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
      const mkbg = (p, bufs) => dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((b, k) => ({ binding: k, resource: { buffer: b } })) });
      // each kernel is a list of [pipeline, bindGroup, grid] dispatched back to back (the split SwiGLU is two store GEMMs and a silu-mul)
      const kernels = [];
      if (mode === 'swiglu') {
        const fp = mk(dec.ggmlGemmWgsl({ type: 42, mode, xf16: tier.xf16, out16: tier.xf16 }));
        kernels.push(['fused-swiglu', [[fp, mkbg(fp, [w, w2, xb, db, pu]), dec.ggmlGemmGrid(R, T, tier.xf16, 'swiglu')]]]);
        const sp = mk(dec.ggmlGemmWgsl({ type: 42, mode: 'store', xf16: tier.xf16 }));
        const gb = dev.createBuffer({ size: T * R * 4, usage: GPUBufferUsage.STORAGE }), ub = dev.createBuffer({ size: T * R * 4, usage: GPUBufferUsage.STORAGE });
        const ob = dev.createBuffer({ size: T * R * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const su = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(su, 0, new Uint32Array([T * R, 0, 0, 0]));
        const smp = mk(dec.loraSiluMulWgsl(tier.xf16));
        kernels.push(['split-2store+silumul', [[sp, mkbg(sp, [w, xb, gb, pu]), dec.ggmlGemmGrid(R, T, tier.xf16, 'store')], [sp, mkbg(sp, [w2, xb, ub, pu]), dec.ggmlGemmGrid(R, T, tier.xf16, 'store')], [smp, mkbg(smp, [gb, ub, ob, su]), [Math.ceil((T * R) / 256), 1, 1]]]]);
      } else {
        const gp = mk(dec.ggmlGemmWgsl({ type: 42, mode, xf16: tier.xf16 }));
        kernels.push(['generic-tiled', [[gp, mkbg(gp, [w, xb, db, pu]), dec.ggmlGemmGrid(R, T, tier.xf16, mode)]]]);
      }
      // BM x BN tile variants (benchmark only): the register tile shrinks with the tile, the workgroup count grows
      for (const tile of (tier.tiles ?? [])) {
        const gp = mk(dec.ggmlGemmWgsl({ type: 42, mode, xf16: tier.xf16, out16: mode === 'swiglu' && tier.xf16, tile }));
        kernels.push([`tile-${tile.BM}x${tile.BN}`, [[gp, mkbg(gp, w2 ? [w, w2, xb, db, pu] : [w, xb, db, pu]), dec.ggmlGemmGrid(R, T, tier.xf16, mode, tile)]]]);
      }
      for (const [name, ds] of kernels) {
        const N = Math.max(4, Math.ceil(400 / (R * K * T / 1e8 + 1)));
        const once = async () => { const enc = dev.createCommandEncoder(); const pass = enc.beginComputePass(); for (let i = 0; i < N; i++) for (const [p, bg, grid] of ds) { pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(...grid); } pass.end(); const t = performance.now(); dev.queue.submit([enc.finish()]); await dev.queue.onSubmittedWorkDone(); return (performance.now() - t) / N; };
        await once(); await once();
        const ts = []; for (let i = 0; i < 5; i++) ts.push(await once());
        ts.sort((a, b) => a - b); const med = ts[2];
        rows.push({ shape: label, T, kernel: name, msPerDispatch: med, tflops: (2 * R * K * T * (w2 ? 2 : 1)) / med / 1e9 });
      }
      for (const b of [w, ...(w2 ? [w2] : []), xb, db, pu]) b.destroy();
    }
    dev.destroy();
    return { rows, errs };
  }, { tier, shapes: SHAPES, tokens: TOKENS });
  console.log(`== ${tier.name} (errors: ${r.errs.length}${r.errs.length ? ' ' + r.errs[0].slice(0, 300) : ''})`);
  for (const x of r.rows) console.log(`  T=${String(x.T).padEnd(4)} ${x.shape.padEnd(28)} ${x.kernel.padEnd(14)} ${x.msPerDispatch.toFixed(3)} ms  ${x.tflops.toFixed(2)} TFLOPS`);
  out.push({ tier: tier.name, ...r });
}
if (OUT) fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
await browser.close(); server.close();
