// SPDX-License-Identifier: Apache-2.0
// Live Chrome WebGPU micro benchmark of the Q2_0 decode GEMV (C = 1) on Ternary-Bonsai-2-4B shapes: the generic kernel against Q2_0 fast-path variants.
// Random weights, several weight buffers cycled per timing so the working set is far over the GPU caches; GB/s counts weight bytes only.
//   node scripts/bench-q2-gemv-chrome.mjs [out.json]       VARIANTS='[{"R":8}]' TIERS=fast-sg32-f16,portable-wg-f16 override the sweep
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
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'q2-bench-'));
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
  { name: 'fast-sg32-f16', xf16: true, reduce: 'subgroup', feats: ['shader-f16', 'subgroups'] },
  { name: 'portable-wg-f16', xf16: true, reduce: 'workgroup', feats: ['shader-f16'] },
  { name: 'portable-wg-f32', xf16: false, reduce: 'workgroup', feats: [] },
];
const want = process.env.TIERS ? process.env.TIERS.split(',') : ALL_TIERS.map((t) => t.name);
const VARIANTS = process.env.VARIANTS ? JSON.parse(process.env.VARIANTS) : [
  { R: 4 }, { R: 8 },
];
// Ternary-Bonsai-2-4B decode shapes: [label, mode, rows, K]
const SHAPES = [['attn_qkv store 8192x2560', 'store', 8192, 2560], ['gate|up swiglu 9216x2560', 'swiglu', 9216, 2560], ['ffn_down add 2560x9216', 'add', 2560, 9216], ['head store 248320x2560', 'store', 248320, 2560]];
const out = [];
for (const tier of ALL_TIERS.filter((t) => want.includes(t.name))) {
  const r = await page.evaluate(async ({ tier, variants, shapes }) => {
    const dec = window.__dec;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const dev = await adapter.requestDevice({ requiredFeatures: tier.feats.filter((f) => adapter.features.has(f)), requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
    const errs = []; dev.addEventListener('uncapturederror', (e) => errs.push(String(e.error?.message ?? e)));
    const rows = [];
    for (const [label, mode, R, K] of shapes) {
      const rowWords = (K / 64) * 5, wBytes = R * rowWords * 4;
      const nBuf = Math.max(1, Math.min(8, Math.ceil(192e6 / wBytes)));
      if (wBytes > 4e8) continue;
      const mkw = () => { const n = Math.ceil(wBytes / 4); const a = new Uint32Array(n); let s = 12345; for (let i = 0; i < n; i++) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; a[i] = s; } for (let i = 0; i < n; i++) { if (i % 5 === 0) a[i] = 0x3c00 | 0; } const b = dev.createBuffer({ size: wBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, a); return b; };
      const ws = Array.from({ length: nBuf }, mkw), ws2 = mode === 'swiglu' ? Array.from({ length: nBuf }, mkw) : null;
      const xel = tier.xf16 ? 2 : 4;
      const xb = dev.createBuffer({ size: K * xel, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(xb, 0, tier.xf16 ? new Uint16Array(K).fill(0x3800) : new Float32Array(K).fill(0.5));
      const db = dev.createBuffer({ size: (R + 8) * 4 * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const pu = dev.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(pu, 0, dec.ggmlGemvParams({ rows: R, K, type: 42, xStride: K, dstStride: R }));
      const go = { type: 42, C: 1, mode, xf16: tier.xf16, out16: mode === 'swiglu' && tier.xf16, reduce: tier.reduce };
      const wgsls = [['generic', dec.ggmlGemvGenericWgsl(go), R], ...variants.map((v) => [JSON.stringify(v), dec.ggmlQ2GemvWgsl(go, v), Math.ceil(R / v.R)])];
      // bandwidth ceiling: every u32 of the weights read once, coalesced, summed (no decode); 256-thread groups of 4 u32 (vec4 words) per thread
      const nW = wBytes / 4, roof = (wgSize) => `@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read_write> o: array<u32>;
@compute @workgroup_size(${wgSize}) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  var s = 0u; let stride = ${wgSize}u * n.x;
  for (var i = g.x; i < ${nW}u; i = i + stride) { s = s + w[i]; }
  if (s == 0x7fffffffu) { o[0] = s; } }`;
      if (mode === 'store') for (const wgSize of [32, 256]) {
        const p = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code: roof(wgSize) }), entryPoint: 'main' } });
        const nwgR = Math.min(4096, Math.ceil(nW / wgSize / 8));
        const bgs = ws.map((w) => dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [w, db].map((b, k) => ({ binding: k, resource: { buffer: b } })) }));
        const N = Math.max(nBuf * 2, Math.ceil(24 / (wBytes / 1e7 + 0.2)) * nBuf, 16);
        const once = async () => { const enc = dev.createCommandEncoder(); const pass = enc.beginComputePass(); pass.setPipeline(p); for (let i = 0; i < N; i++) { pass.setBindGroup(0, bgs[i % nBuf]); pass.dispatchWorkgroups(nwgR); } pass.end(); const t = performance.now(); dev.queue.submit([enc.finish()]); await dev.queue.onSubmittedWorkDone(); return (performance.now() - t) / N; };
        await once(); await once();
        const ts = []; for (let i = 0; i < 7; i++) ts.push(await once());
        ts.sort((a, b) => a - b); rows.push({ shape: label, kernel: 'roofline-read-u32-wg' + wgSize, msPerDispatch: ts[3], gbps: wBytes / ts[3] / 1e6 });
      }
      for (const [name, code, nwg] of wgsls) {
        const mod = dev.createShaderModule({ code });
        const p = dev.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
        const grid = dec.ggmlGemvGrid(nwg);
        const bgs = ws.map((w, i) => dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: (ws2 ? [w, ws2[i], xb, db, pu] : [w, xb, db, pu]).map((b, k) => ({ binding: k, resource: { buffer: b } })) }));
        const N = Math.max(nBuf * 2, Math.ceil(24 / (wBytes / 1e7 + 0.2)) * nBuf, 16);
        const once = async () => { const enc = dev.createCommandEncoder(); const pass = enc.beginComputePass(); pass.setPipeline(p); for (let i = 0; i < N; i++) { pass.setBindGroup(0, bgs[i % nBuf]); pass.dispatchWorkgroups(...grid); } pass.end(); const t = performance.now(); dev.queue.submit([enc.finish()]); await dev.queue.onSubmittedWorkDone(); return (performance.now() - t) / N; };
        await once(); await once();
        const ts = []; for (let i = 0; i < 7; i++) ts.push(await once());
        ts.sort((a, b) => a - b); const med = ts[3];
        rows.push({ shape: label, kernel: name, msPerDispatch: med, gbps: (wBytes * (ws2 ? 2 : 1)) / med / 1e6 });
      }
      for (const b of [...ws, ...(ws2 ?? []), xb, db, pu]) b.destroy();
    }
    dev.destroy();
    return { rows, errs };
  }, { tier, variants: VARIANTS, shapes: SHAPES });
  console.log(`== ${tier.name} (errors: ${r.errs.length}${r.errs.length ? ' ' + r.errs[0].slice(0, 200) : ''})`);
  let last = '';
  for (const x of r.rows) { if (x.shape !== last) { console.log('  ' + x.shape); last = x.shape; } console.log(`    ${x.kernel.padEnd(42)} ${x.msPerDispatch.toFixed(4)} ms  ${x.gbps.toFixed(1)} GB/s`); }
  out.push({ tier: tier.name, ...r });
}
if (OUT) fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
await browser.close(); server.close();
