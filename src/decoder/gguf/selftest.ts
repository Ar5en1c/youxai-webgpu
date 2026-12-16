// SPDX-License-Identifier: Apache-2.0
// GPU known-answer test for the GGML kernels (browser or any WebGPU host): random blocks of every supported type are uploaded in their
// GPU layout, run through the GEMV (store / add / swiglu) and embedding kernels, and compared with the CPU reference dequantizer
// (dequant.ts, ggml loop order) accumulated in f64. Used by the live Chrome verification on all three tiers.
import { GGML } from './reader';
import { dequantTensor, f32ToF16, f16ToF32, repackForGpu, GPU_QUANTS } from './dequant';
import { ggmlGemvWgsl, ggmlGemvGrid, ggmlGemvParams, ggmlEmbedWgsl, ggmlEmbedParams, type GgmlMode } from './wgsl';

export interface SelfTestRow { type: string; mode: string; C: number; maxRel: number; ok: boolean }

/** xorshift32 so a run is reproducible. */
function rng(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

/** Random valid blocks (random codes, sane f16 scales) of `type` as the file stores them. */
export function randomBlocks(type: number, nElems: number, seed: number): Uint8Array {
  const q = GPU_QUANTS[type], r = rng(seed);
  const fileUnit = type === GGML.F32 ? 4 : type === GGML.F16 ? 2 : q.fileBytes;
  const n = type === GGML.F32 || type === GGML.F16 ? nElems : nElems / q.blockElems;
  const out = new Uint8Array(n * fileUnit);
  for (let i = 0; i < out.length; i++) out[i] = Math.floor(r() * 256);
  const put16 = (o: number, v: number) => { const h = f32ToF16(v); out[o] = h & 255; out[o + 1] = h >> 8; };
  if (type === GGML.F32) { const dv = new DataView(out.buffer); for (let i = 0; i < n; i++) dv.setFloat32(4 * i, (r() - 0.5) * 0.2, true); }
  else if (type === GGML.F16) for (let i = 0; i < n; i++) put16(2 * i, (r() - 0.5) * 0.2);
  else for (let b = 0; b < n; b++) {
    const o = b * q.fileBytes;
    if (type === GGML.Q4_0 || type === GGML.Q8_0) put16(o, 0.002 + r() * 0.02);
    else if (type === GGML.Q4_K || type === GGML.Q5_K) { put16(o, 0.0005 + r() * 0.004); put16(o + 2, 0.0005 + r() * 0.004); }
    else put16(o + 208, 0.0005 + r() * 0.004);
  }
  return out;
}

/** Run the known-answer test on `device`; `xf16` and `reduce` pick the tier (portable-wg-f32: false / workgroup). Returns one row per case. */
export async function verifyGgmlKernels(device: GPUDevice, o: { xf16: boolean; reduce: 'subgroup' | 'workgroup'; types?: number[]; tol?: number }): Promise<SelfTestRow[]> {
  const types = o.types ?? [GGML.Q4_0, GGML.Q8_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.F16, GGML.F32];
  const tol = o.tol ?? (o.xf16 ? 2e-3 : 5e-5);
  const rows: SelfTestRow[] = [];
  const rows_ = 37, K = 512, H = 512;
  const mk = (bytes: Uint8Array, usage: number): GPUBuffer => {
    const size = Math.max(16, Math.ceil(bytes.length / 4) * 4);
    const b = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const padded = new Uint8Array(size); padded.set(bytes);
    device.queue.writeBuffer(b, 0, padded);
    return b;
  };
  const read = async (b: GPUBuffer, want: number): Promise<Float32Array> => {
    const bytes = Math.ceil(want / 4) * 4;
    const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, rb, 0, bytes); device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy(); return out;
  };
  const run = (code: string, entries: GPUBuffer[], grid: [number, number, number]) => {
    const p = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    const bg = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: entries.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const enc = device.createCommandEncoder(); const pass = enc.beginComputePass(); pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(...grid); pass.end();
    device.queue.submit([enc.finish()]);
  };
  for (const type of types) {
    const name = GPU_QUANTS[type].name;
    for (const C of [1, 4]) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
      const R = mode === 'swiglu' ? 2 * rows_ : rows_;
      const file = randomBlocks(type, R * K, 1000 + type * 7 + C);
      const w = dequantTensor(type, file, R * K);
      const r = rng(77 + C);
      const x = new Float32Array(C * K).map(() => f16ToF32(f32ToF16((r() - 0.5) * 2)));
      const xin = o.xf16 ? new Uint16Array(Array.from(x, (v) => f32ToF16(v))) : x;
      const wb = mk(repackForGpu(type, file), GPUBufferUsage.STORAGE);
      const xb = mk(new Uint8Array(xin.buffer), GPUBufferUsage.STORAGE);
      const out16 = mode === 'swiglu' && o.xf16;
      const dstElems = C * rows_ + 4;
      const dst = mk(new Uint8Array((out16 ? dstElems * 2 + 8 : dstElems * 4)), GPUBufferUsage.STORAGE);
      const init = new Float32Array(dstElems).fill(0.5);
      if (mode === 'add') device.queue.writeBuffer(dst, 0, init);
      const u = mk(new Uint8Array(ggmlGemvParams({ rows: rows_, K, type, xStride: K, dstStride: rows_, rowOff0: 0, rowOff1: mode === 'swiglu' ? rows_ : 0 })), GPUBufferUsage.UNIFORM);
      const code = ggmlGemvWgsl({ type, C, mode, xf16: o.xf16, out16, reduce: o.reduce });
      run(code, mode === 'swiglu' ? [wb, wb, xb, dst, u] : [wb, xb, dst, u], ggmlGemvGrid(rows_));
      let got: Float32Array;
      if (out16) {
        const raw = await read(dst, dstElems * 2 + 8);
        const u16 = new Uint16Array(raw.buffer, 0, dstElems); got = Float32Array.from(u16, (h) => f16ToF32(h));
      } else got = (await read(dst, dstElems * 4)).subarray(0, C * rows_);
      let maxRel = 0, ref = 0;
      for (let c = 0; c < C; c++) for (let rr = 0; rr < rows_; rr++) {
        const dot = (row: number) => { let a = 0; for (let k = 0; k < K; k++) a += w[row * K + k] * x[c * K + k]; return a; };
        let want: number;
        if (mode === 'swiglu') { const g = dot(rr), uu = dot(rr + rows_); want = (g / (1 + Math.exp(-g))) * uu; }
        else want = dot(rr) + (mode === 'add' ? 0.5 : 0);
        const g = got[c * rows_ + rr];
        ref = Math.max(ref, Math.abs(want));
        maxRel = Math.max(maxRel, Math.abs(g - want));
      }
      maxRel /= Math.max(ref, 1e-9);
      rows.push({ type: name, mode, C, maxRel, ok: Number.isFinite(maxRel) && maxRel <= tol });
      for (const b of [wb, xb, dst, u]) b.destroy();
    }
    // embedding gather of 3 rows
    {
      const V = 16, file = randomBlocks(type, V * H, 5000 + type);
      const w = dequantTensor(type, file, V * H);
      const ids = new Uint32Array([3, 11, 0]);
      const wb = mk(repackForGpu(type, file), GPUBufferUsage.STORAGE), ib = mk(new Uint8Array(ids.buffer), GPUBufferUsage.STORAGE);
      const ob = mk(new Uint8Array(3 * H * 4), GPUBufferUsage.STORAGE), ub = mk(new Uint8Array(ggmlEmbedParams(H, 3, H, type)), GPUBufferUsage.UNIFORM);
      run(ggmlEmbedWgsl(type), [wb, ib, ob, ub], [Math.ceil((3 * H) / 4 / 64), 1, 1]);
      const got = await read(ob, 3 * H * 4);
      let m = 0;
      ids.forEach((id, c) => { for (let k = 0; k < H; k++) m = Math.max(m, Math.abs(got[c * H + k] - w[id * H + k])); });
      rows.push({ type: name, mode: 'embed', C: 3, maxRel: m, ok: m <= 1e-6 });
      for (const b of [wb, ib, ob, ub]) b.destroy();
    }
  }
  return rows;
}
