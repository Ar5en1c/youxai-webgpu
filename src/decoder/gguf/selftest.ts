// SPDX-License-Identifier: Apache-2.0
// GPU known-answer test for the GGML kernels (browser or any WebGPU host): random blocks of every supported type are uploaded in their
// GPU layout (types: the Q1_0 / Q2_0 / PQ2_0 ternary family, PTQ1_0 / TQ1_0 / TQ2_0, Q4_0 .. Q8_0, IQ4_NL, Q2_K .. Q6_K, IQ4_XS, F16, F32), run through the GEMV (store / add / swiglu), the prefill GEMM (store / add / swiglu, a token count that is not a tile multiple),
// mixed-type gate | up swiglu pairs and the embedding kernels, and compared with the CPU reference dequantizer
// (dequant.ts, ggml loop order) accumulated in f64. Used by the live Chrome verification on all three tiers.
import { GGML } from './reader';
import { dequantTensor, f32ToF16, f16ToF32, repackForGpu, GPU_QUANTS } from './dequant';
import { ggmlGemvWgsl, ggmlGemvGrid, ggmlGemvRowTile, ggmlGemvParams, ggmlEmbedWgsl, ggmlEmbedParams, type GgmlMode } from './wgsl';
import { ggmlGemmWgsl, ggmlGemmGrid } from './gemm';
import { hadamardWgsl, hadamardParams, hadamardGrid, hadamardStages, hadamardForwardRef, hadamardInverseRef, type GdnPerm } from './hadamard';

export interface SelfTestRow { type: string; mode: string; C: number; maxRel: number; ok: boolean; /** up matrix type when it differs from `type` (mixed gate / up). */ type2?: string;
  /** 'gemv' | 'gemm' | 'embed' | 'wht' | 'gemv-family' (column c of a C-column GEMV == the 1-column GEMV of column c, bit for bit) | 'gemm-short' (32 x 64 tile == 64 x 64 tile, bit for bit) */
  kernel?: string;
  /** gemv-family / gemm-short: outputs whose f32 bits differ (0 required). */
  bitDiff?: number }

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
    if (type === GGML.Q1_0 || type === GGML.Q2_0 || type === GGML.PQ2_0 || type === GGML.Q4_0 || type === GGML.Q5_0 || type === GGML.Q8_0) put16(o, 0.002 + r() * 0.02);
    else if (type === GGML.Q4_K || type === GGML.Q5_K) { put16(o, 0.0005 + r() * 0.004); put16(o + 2, 0.0005 + r() * 0.004); }
    else if (type === GGML.Q4_1 || type === GGML.Q5_1) { put16(o, 0.002 + r() * 0.02); put16(o + 2, (r() - 0.5) * 0.2); }
    else if (type === GGML.Q2_K) { put16(o + 80, 0.0005 + r() * 0.004); put16(o + 82, 0.0005 + r() * 0.004); }
    else if (type === GGML.Q3_K) put16(o + 108, 0.0005 + r() * 0.004);
    else if (type === GGML.IQ4_XS) put16(o, 0.0002 + r() * 0.002);
    else if (type === GGML.IQ4_NL) put16(o, 0.0002 + r() * 0.002);
    else if (type === GGML.PTQ1_0) put16(o + 26, 0.002 + r() * 0.02);
    else if (type === GGML.TQ1_0) put16(o + 52, 0.002 + r() * 0.02);
    else if (type === GGML.TQ2_0) put16(o + 64, 0.002 + r() * 0.02);
    else put16(o + 208, 0.0005 + r() * 0.004);
  }
  return out;
}

/** Run the known-answer test on `device`; `xf16` and `reduce` pick the tier (portable-wg-f32: false / workgroup). Returns one row per case. */
export async function verifyGgmlKernels(device: GPUDevice, o: { xf16: boolean; reduce: 'subgroup' | 'workgroup'; types?: number[]; tol?: number; mixed?: [number, number][] }): Promise<SelfTestRow[]> {
  const types = o.types ?? [GGML.Q1_0, GGML.Q2_0, GGML.PQ2_0, GGML.PTQ1_0, GGML.TQ1_0, GGML.TQ2_0, GGML.Q4_0, GGML.Q4_1, GGML.Q5_0, GGML.Q5_1, GGML.Q8_0, GGML.IQ4_NL, GGML.Q2_K, GGML.Q3_K, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.IQ4_XS, GGML.F16, GGML.F32];
  // gate | up pairs of different types (covers 256+32, 256+256, 32+32, 32+256 and the 128-weight Q1_0 mixes)
  const mixed = o.mixed ?? [[GGML.Q4_K, GGML.F16], [GGML.Q4_K, GGML.Q6_K], [GGML.Q5_0, GGML.Q8_0], [GGML.IQ4_XS, GGML.Q4_K], [GGML.F16, GGML.Q4_0], [GGML.Q5_0, GGML.Q6_K], [GGML.F16, GGML.Q4_K], [GGML.Q1_0, GGML.Q4_K], [GGML.Q4_0, GGML.Q1_0], [GGML.Q1_0, GGML.F16], [GGML.Q1_0, GGML.Q5_0], [GGML.Q4_K, GGML.Q1_0], [GGML.Q2_0, GGML.Q4_K], [GGML.Q2_0, GGML.F16], [GGML.Q1_0, GGML.Q2_0], [GGML.Q2_0, GGML.PQ2_0],
    // the new types: 256-weight K-quants with 32-weight legacy blocks and the ternary repacks (PTQ1_0 and PQ2_0 share a GPU block but not a type, so they take the generic kernel)
    [GGML.Q3_K, GGML.Q4_K], [GGML.Q4_K, GGML.Q3_K], [GGML.Q2_K, GGML.Q3_K], [GGML.Q3_K, GGML.Q6_K], [GGML.IQ4_NL, GGML.Q4_1], [GGML.Q5_1, GGML.Q4_1], [GGML.Q4_1, GGML.Q2_K], [GGML.PTQ1_0, GGML.PQ2_0], [GGML.TQ1_0, GGML.TQ2_0], [GGML.TQ2_0, GGML.PTQ1_0], [GGML.TQ1_0, GGML.Q4_K]];
  const tol = o.tol ?? (o.xf16 ? 2e-3 : 5e-5);
  let colBase: number | undefined;
  const rows: SelfTestRow[] = [];
  const rows_ = 37, K = 512, H = 512, Tg = 70;
  const live: GPUBuffer[] = [];
  const mk = (bytes: Uint8Array, usage: number): GPUBuffer => {
    const size = Math.max(16, Math.ceil(bytes.length / 4) * 4);
    const b = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    live.push(b);
    const padded = new Uint8Array(size); padded.set(bytes);
    device.queue.writeBuffer(b, 0, padded);
    return b;
  };
  const release = () => { for (const b of live.splice(0)) b.destroy(); };
  const read = async (b: GPUBuffer, want: number): Promise<Float32Array> => {
    const bytes = Math.ceil(want / 4) * 4;
    const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, rb, 0, bytes); device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); return out;
    } finally { rb.destroy(); }
  };
  const run = (code: string, entries: GPUBuffer[], grid: [number, number, number]) => {
    const p = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    const bg = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: entries.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const enc = device.createCommandEncoder(); const pass = enc.beginComputePass(); pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(...grid); pass.end();
    device.queue.submit([enc.finish()]);
  };
  // One GEMV / GEMM case: `type` gate (and `type2` up when mixed), C columns / T tokens, compared with the CPU dequantizer in f64.
  const matmulCase = async (kernel: 'gemv' | 'gemm', type: number, type2: number, C: number, mode: GgmlMode, short = false, keep?: Uint32Array[]): Promise<void> => {
    try {
      const sw = mode === 'swiglu', R = rows_;
      const ws = keep ? 0 : C; // the family check keeps the weights of every C the same
      const fileA = randomBlocks(type, (sw ? R : R) * K, 1000 + type * 7 + ws), fileB = sw ? randomBlocks(type2, R * K, 2000 + type2 * 5 + ws) : null;
      const wA = dequantTensor(type, fileA, R * K), wB = fileB ? dequantTensor(type2, fileB, R * K) : null;
      const x = new Float32Array(C * K);
      if (keep) for (let c = 0; c < C; c++) { const rc = rng(4242 + (colBase ?? 0) + c); for (let k = 0; k < K; k++) x[c * K + k] = f16ToF32(f32ToF16((rc() - 0.5) * 2)); }
      else { const r = rng(77 + C); x.forEach((_, i) => { x[i] = f16ToF32(f32ToF16((r() - 0.5) * 2)); }); }
      const xin = o.xf16 ? new Uint16Array(Array.from(x, (v) => f32ToF16(v))) : x;
      const wb = mk(repackForGpu(type, fileA), GPUBufferUsage.STORAGE);
      const wb2 = fileB ? mk(repackForGpu(type2, fileB), GPUBufferUsage.STORAGE) : null;
      const xb = mk(new Uint8Array(xin.buffer, xin.byteOffset, xin.byteLength), GPUBufferUsage.STORAGE);
      const out16 = sw && o.xf16;
      const dstElems = C * R + 4;
      const dst = mk(new Uint8Array(out16 ? dstElems * 2 + 8 : dstElems * 4), GPUBufferUsage.STORAGE);
      if (mode === 'add') device.queue.writeBuffer(dst, 0, new Float32Array(dstElems).fill(0.5));
      const mixedPair = sw && type2 !== type;
      const u = mk(new Uint8Array(ggmlGemvParams({ rows: R, K, type, type2: mixedPair ? type2 : undefined, xStride: K, dstStride: R, rowOff0: 0, rowOff1: 0, T: C })), GPUBufferUsage.UNIFORM);
      const entries = sw ? [wb, wb2!, xb, dst, u] : [wb, xb, dst, u];
      if (kernel === 'gemv') { const go = { type, type2: mixedPair ? type2 : undefined, C, mode, xf16: o.xf16, out16, reduce: o.reduce }; run(ggmlGemvWgsl(go), entries, ggmlGemvGrid(Math.ceil(R / ggmlGemvRowTile(go)))); }
      else run(ggmlGemmWgsl({ type, type2: mixedPair ? type2 : undefined, mode, xf16: o.xf16, out16, ...(short ? { short } : {}) }), entries, ggmlGemmGrid(R, C, o.xf16, mode, undefined, short));
      let got: Float32Array;
      if (out16) {
        const raw = await read(dst, dstElems * 2 + 8);
        const u16 = new Uint16Array(raw.buffer, 0, dstElems); got = Float32Array.from(u16, (h) => f16ToF32(h));
      } else got = (await read(dst, dstElems * 4)).subarray(0, C * R);
      if (keep) keep.push(new Uint32Array(Float32Array.from(got).buffer));
      let maxRel = 0, ref = 0;
      for (let c = 0; c < C; c++) for (let rr = 0; rr < R; rr++) {
        const dot = (w: Float32Array, row: number) => { let a = 0; for (let k = 0; k < K; k++) a += w[row * K + k] * x[c * K + k]; return a; };
        let want: number;
        if (sw) { const g = dot(wA, rr), uu = dot(wB!, rr); want = (g / (1 + Math.exp(-g))) * uu; }
        else want = dot(wA, rr) + (mode === 'add' ? 0.5 : 0);
        const g = got[c * R + rr];
        ref = Math.max(ref, Math.abs(want));
        maxRel = Math.max(maxRel, Math.abs(g - want));
      }
      maxRel /= Math.max(ref, 1e-9);
      rows.push({ type: GPU_QUANTS[type].name, type2: mixedPair ? GPU_QUANTS[type2].name : undefined, kernel: kernel === 'gemm' && short ? 'gemm-t32' : kernel, mode, C, maxRel, ok: Number.isFinite(maxRel) && maxRel <= tol });
    } finally { release(); }
  };
  for (const type of types) {
    for (const C of [1, 4]) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) await matmulCase('gemv', type, type, C, mode);
    for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) await matmulCase('gemm', type, type, Tg, mode);
    // embedding gather of 3 rows
    try {
      const name = GPU_QUANTS[type].name;
      const V = 16, file = randomBlocks(type, V * H, 5000 + type);
      const w = dequantTensor(type, file, V * H);
      const ids = new Uint32Array([3, 11, 0]);
      const wb = mk(repackForGpu(type, file), GPUBufferUsage.STORAGE), ib = mk(new Uint8Array(ids.buffer), GPUBufferUsage.STORAGE);
      const ob = mk(new Uint8Array(3 * H * 4), GPUBufferUsage.STORAGE), ub = mk(new Uint8Array(ggmlEmbedParams(H, 3, H, type)), GPUBufferUsage.UNIFORM);
      run(ggmlEmbedWgsl(type), [wb, ib, ob, ub], [Math.ceil((3 * H) / 4 / 64), 1, 1]);
      const got = await read(ob, 3 * H * 4);
      let m = 0;
      ids.forEach((id, c) => { for (let k = 0; k < H; k++) m = Math.max(m, Math.abs(got[c * H + k] - w[id * H + k])); });
      rows.push({ type: name, kernel: 'embed', mode: 'embed', C: 3, maxRel: m, ok: m <= 1e-6 });
    } finally { release(); }
  }
  for (const [a, b] of mixed) {
    await matmulCase('gemv', a, b, 1, 'swiglu'); await matmulCase('gemv', a, b, 4, 'swiglu');
    await matmulCase('gemm', a, b, Tg, 'swiglu');
  }
  // Wave 2A: verify-width GEMVs of the ternary types (the Q2 word-fold family on fast-sg32-f16), and the bit-exact family: column c of a 16-column pass
  // equals the 1-column pass of column c, bit for bit, so a verify column equals a plain decode step.
  // (The bit check is the fast tier's: the portable tiers run the Q2 table kernel at C = 1 and the generic kernel above it, and verify at most 8 columns.)
  const two = [GGML.Q2_0, GGML.PQ2_0, GGML.PTQ1_0].filter((t) => types.includes(t));
  for (const type of two) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
    for (const C of [8, 16]) await matmulCase('gemv', type, type, C, mode);
    if (o.reduce !== 'subgroup' || !o.xf16) continue;
    const wide: Uint32Array[] = [], one: Uint32Array[] = [];
    colBase = 0; await matmulCase('gemv', type, type, 16, mode, false, wide);
    for (let c = 0; c < 16; c++) { colBase = c; await matmulCase('gemv', type, type, 1, mode, false, one); }
    colBase = undefined;
    const n = rows.length; rows.splice(n - 17, 17); // the 17 runs above are inputs of the bit check, not rows of their own
    // an f16 swiglu output was widened to f32 exactly, so equal f32 bits are equal f16 bits
    let bitDiff = 0;
    for (let c = 0; c < 16; c++) for (let r = 0; r < rows_; r++) if (wide[0][c * rows_ + r] !== one[c][r]) bitDiff++;
    rows.push({ type: GPU_QUANTS[type].name, kernel: 'gemv-family', mode, C: 16, maxRel: bitDiff, bitDiff, ok: wide.length === 1 && one.length === 16 && bitDiff === 0 });
  }
  // Wave 2A: the short prefill tile (32 x 64 on the f16 tiers, chunks of <= 32 tokens) against f64, and against the 64 x 64 tile bit for bit
  for (const type of [GGML.Q2_0, GGML.PQ2_0, GGML.Q4_K, GGML.Q1_0].filter((t) => types.includes(t))) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
    const a: Uint32Array[] = [], b: Uint32Array[] = [];
    colBase = 0; await matmulCase('gemm', type, type, 20, mode, true, a); await matmulCase('gemm', type, type, 20, mode, false, b); colBase = undefined;
    rows.splice(rows.length - 1, 1); // keep the short tile's f64 row, drop the 64 x 64 one
    let bitDiff = 0; for (let i = 0; i < a[0].length; i++) if (a[0][i] !== b[0][i]) bitDiff++;
    rows.push({ type: GPU_QUANTS[type].name, kernel: 'gemm-short', mode, C: 20, maxRel: bitDiff, bitDiff, ok: bitDiff === 0 && a[0].length > 0 });
  }
  // Hadamard (blockwise Walsh-Hadamard) kernels: forward with signs, forward with the GDN permutation, inverse (embedding rows); vs the CPU reference.
  const whtCase = async (name: string, block: number, inverse: boolean, perm?: GdnPerm, f32io = false): Promise<void> => {
    try {
      const Kw = perm ? perm.hd * perm.nk * perm.rep : 2 * block, T = 3, r = rng(900 + block + (inverse ? 1 : 0) + (perm ? 7 : 0));
      const signs = Float32Array.from({ length: Kw }, () => (r() < 0.5 ? -1 : 1));
      const x = new Float32Array(T * Kw).map(() => f16ToF32(f32ToF16((r() - 0.5) * 2)));
      const inF32 = inverse || f32io; // the inverse kernel reads the f32 gathered rows and writes f32
      const xin = o.xf16 && !inF32 ? new Uint16Array(Array.from(x, (v) => f32ToF16(v))) : x;
      const out16 = o.xf16 && !inF32;
      const xb = mk(new Uint8Array(xin.buffer, xin.byteOffset, xin.byteLength), GPUBufferUsage.STORAGE);
      const sb = mk(new Uint8Array(signs.buffer), GPUBufferUsage.STORAGE);
      const db = mk(new Uint8Array(T * Kw * (out16 ? 2 : 4) + 8), GPUBufferUsage.STORAGE);
      const ub = mk(new Uint8Array(hadamardParams({ K: Kw, T, xStride: Kw, dstStride: Kw, signOff: 0, perm })), GPUBufferUsage.UNIFORM);
      const ho = { block, xf16: o.xf16, inverse, perm: !!perm, inF32: inverse || f32io, outF32: inverse || f32io };
      if (hadamardStages(block) === 1) run(hadamardWgsl(ho), [xb, sb, db, ub], hadamardGrid(Kw, T, block));
      else {
        const scratch = mk(new Uint8Array(T * Kw * 4), GPUBufferUsage.STORAGE);
        run(hadamardWgsl({ ...ho, stage: 'a' }), [xb, sb, scratch, ub], hadamardGrid(Kw, T, block, 'a'));
        run(hadamardWgsl({ ...ho, stage: 'b' }), [scratch, sb, db, ub], hadamardGrid(Kw, T, block, 'b'));
      }
      let got: Float32Array;
      if (out16) { const raw = await read(db, T * Kw * 2 + 8); got = Float32Array.from(new Uint16Array(raw.buffer, 0, T * Kw), (h) => f16ToF32(h)); }
      else got = (await read(db, T * Kw * 4)).subarray(0, T * Kw);
      let m = 0, ref = 0;
      for (let t = 0; t < T; t++) {
        const row = x.subarray(t * Kw, (t + 1) * Kw);
        const want = inverse ? hadamardInverseRef(row, block, signs) : hadamardForwardRef(row, block, signs, perm);
        for (let i = 0; i < Kw; i++) { m = Math.max(m, Math.abs(got[t * Kw + i] - want[i])); ref = Math.max(ref, Math.abs(want[i])); }
      }
      m /= Math.max(ref, 1e-9);
      // f32 in and out: the GPU runs the reference's additions in the reference's order (both stages of a block over 512 too), so 1e-5 (0 measured) is the bound
      rows.push({ type: name, kernel: 'wht', mode: (inverse ? 'inverse' : perm ? 'forward-perm' : 'forward') + (f32io && !inverse ? '-f32io' : ''), C: T, maxRel: m, ok: Number.isFinite(m) && m <= (out16 ? 2e-3 : 1e-5) });
    } finally { release(); }
  };
  for (const block of [128, 512]) { await whtCase(`WHT${block}`, block, false); await whtCase(`WHT${block}`, block, true); }
  await whtCase('WHT128', 128, false, { hd: 16, nk: 4, rep: 2 });
  // Wave 2A: blocks over 512 (stage 'a' + stage 'b'); 4096 is Ternary-Bonsai-2-9B's block. f32 io forward and the inverse must be within 1e-5 of the CPU reference.
  for (const block of [1024, 2048, 4096]) { await whtCase(`WHT${block}`, block, false); await whtCase(`WHT${block}`, block, true); await whtCase(`WHT${block}`, block, false, undefined, true); }
  await whtCase('WHT4096', 4096, false, { hd: 128, nk: 16, rep: 2 });
  await whtCase('WHT4096', 4096, false, { hd: 128, nk: 16, rep: 2 }, true);
  return rows;
}
