// SPDX-License-Identifier: Apache-2.0
// GPU known-answer test for the GGML kernels (browser or any WebGPU host): random blocks of every supported type are uploaded in their
// GPU layout (types: the Q1_0 / Q2_0 / PQ2_0 ternary family, PTQ1_0 / TQ1_0 / TQ2_0, Q4_0 .. Q8_0, IQ4_NL, Q2_K .. Q6_K, IQ4_XS, F16, F32), run through the GEMV (store / add / swiglu), the prefill GEMM (store / add / swiglu, a token count that is not a tile multiple),
// mixed-type gate | up swiglu pairs and the embedding kernels, and compared with the CPU reference dequantizer
// (dequant.ts, ggml loop order) accumulated in f64. Used by the live Chrome verification on all three tiers.
import { GGML } from './reader';
import { dequantTensor, f32ToF16, f16ToF32, gpuQuant, repackForGpu, GPU_QUANTS } from './dequant';
import { q2McEligible, q2McGroups, q2SplitKEligible, f32FastEligible, q4FastEligible, k1Eligible, kMcEligible, isKMcGpuType, isTwoBitGpuType, ggmlGemvWgsl, ggmlGemvName, ggmlQ4McWgsl, Q4_MC, ggmlGemvGrid, ggmlGemvRowTile, ggmlGemvParams, ggmlEmbedWgsl, ggmlEmbedParams, type GgmlGemvOpts, type GgmlMode } from './wgsl';
import { ggmlGemmWgsl, ggmlGemmGrid } from './gemm';
import { ggmlBlkWgsl, ggmlBlkName, ggmlBlkGrid, ggmlBlkPlan, ggmlBlkSharedBytes, GGML_BLK_FULL, GGML_BLK_SHORT, type GgmlBlkOpts } from './gemmBlk';
import { hadamardWgsl, hadamardName, hadamardParams, hadamardGrid, hadamardStages, hadamardForwardRef, hadamardInverseRef, type GdnPerm, type HadamardKernelOpts } from './hadamard';
import { CAST_F16_WGSL } from '../kernels/gemm';
import { draftRowsChunks, draftRowsCutWgsl, draftRowsHistWgsl, draftRowsReference, draftRowsScratch, draftRowsWriteWgsl, type DraftRowsConfig } from '../kernels/draftRows';

export interface SelfTestRow { type: string; mode: string; C: number; maxRel: number; ok: boolean; /** up matrix type when it differs from `type` (mixed gate / up). */ type2?: string;
  /** 'gemv' | 'gemm' | 'embed' | 'wht' | 'gemv-family' (column c of a C-column GEMV == the 1-column GEMV of column c, bit for bit) | 'gemm-short' (32 x 64 tile == 64 x 64 tile, bit for bit) */
  kernel?: string;
  /** gemv-family / gemm-short / gemv-map: outputs whose f32 bits differ; draft-rows: wrong ids (0 required). */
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
  let colBase: number | undefined, grouped = false;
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
  const matmulCase = async (kernel: 'gemv' | 'gemm' | 'q4mc', type: number, type2: number, C: number, mode: GgmlMode, short = false, keep?: Uint32Array[]): Promise<void> => {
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
      if (kernel === 'q4mc') run(ggmlQ4McWgsl({ C, mode: mode as 'store' | 'add' }), entries, ggmlGemvGrid(Math.ceil(R / ((Q4_MC.wg / Q4_MC.KL) * Q4_MC.R))));
      else if (kernel === 'gemv') { const go = { type, type2: mixedPair ? type2 : undefined, C, mode, xf16: o.xf16, out16, reduce: o.reduce }; if (!grouped || (!q2McEligible(go) && !kMcEligible(go))) run(ggmlGemvWgsl(go), entries, ggmlGemvGrid(Math.ceil(R / ggmlGemvRowTile(go))));
        else for (const [col0, n] of q2McGroups(C)) { // the engine's dispatches of a wide pass
          const gg = { ...go, C: n }, gu = mk(new Uint8Array(ggmlGemvParams({ rows: R, K, type, xStride: K, dstStride: R, col0 })), GPUBufferUsage.UNIFORM);
          run(ggmlGemvWgsl(gg), [...entries.slice(0, -1), gu], ggmlGemvGrid(Math.ceil(R / ggmlGemvRowTile(gg))));
        } }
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
    grouped = true; for (const C of [7, 16]) await matmulCase('gemv', type, type, C, mode); grouped = false;
    if (o.reduce !== 'subgroup' || !o.xf16) continue;
    const wide: Uint32Array[] = [], one: Uint32Array[] = [];
    colBase = 0; await matmulCase('gemv', type, type, 16, mode, false, wide); grouped = true; await matmulCase('gemv', type, type, 16, mode, false, wide); grouped = false;
    for (let c = 0; c < 16; c++) { colBase = c; await matmulCase('gemv', type, type, 1, mode, false, one); }
    colBase = undefined;
    const n = rows.length; rows.splice(n - 18, 18); // the 18 runs above are inputs of the bit check, not rows of their own
    // an f16 swiglu output was widened to f32 exactly, so equal f32 bits are equal f16 bits
    let bitDiff = 0;
    for (let c = 0; c < 16; c++) for (let r = 0; r < rows_; r++) for (const w of wide) if (w[c * rows_ + r] !== one[c][r]) bitDiff++;
    rows.push({ type: GPU_QUANTS[type].name, kernel: 'gemv-family', mode, C: 16, maxRel: bitDiff, bitDiff, ok: wide.length === 2 && one.length === 16 && bitDiff === 0 });
  }
  // the drafter's Q4_0 multi-column GEMV (K + 1 column sync pass)
  if (types.includes(GGML.Q4_0) && o.xf16 && o.reduce === 'subgroup') for (const C of [2, 5, 8]) for (const mode of ['store', 'add'] as GgmlMode[]) await matmulCase('q4mc', GGML.Q4_0, GGML.Q4_0, C, mode);
  // Wave 2A: the short prefill tile (32 x 64 on the f16 tiers, chunks of <= 32 tokens) against f64, and against the 64 x 64 tile bit for bit
  for (const type of [GGML.Q2_0, GGML.PQ2_0, GGML.Q4_K, GGML.Q1_0].filter((t) => types.includes(t))) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
    const a: Uint32Array[] = [], b: Uint32Array[] = [];
    colBase = 0; await matmulCase('gemm', type, type, 20, mode, true, a); await matmulCase('gemm', type, type, 20, mode, false, b); colBase = undefined;
    rows.splice(rows.length - 1, 1); // keep the short tile's f64 row, drop the 64 x 64 one
    let bitDiff = 0; for (let i = 0; i < a[0].length; i++) if (a[0][i] !== b[0][i]) bitDiff++;
    rows.push({ type: GPU_QUANTS[type].name, kernel: 'gemm-short', mode, C: 20, maxRel: bitDiff, bitDiff, ok: bitDiff === 0 && a[0].length > 0 });
  }
  // v0.5.1 + 0.5.5: coalesced K-quant multi-column GEMV (ggmlKMcWgsl) across every decode/verify width C = 2, 3, 5, 6, 7, 8, 16, grouped col0 > 0,
  // and bit-exact family check (column c of C = 16 equals C = 1 bit for bit so verify columns match plain decode identically).
  if (o.reduce === 'subgroup' && o.xf16) {
    const kmcTypes = [GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.IQ4_XS].filter((t) => types.includes(t));
    for (const type of kmcTypes) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
      for (const C of [2, 3, 5, 6, 7, 8, 16]) await matmulCase('gemv', type, type, C, mode);
      grouped = true;
      for (const C of [7, 8, 16]) await matmulCase('gemv', type, type, C, mode);
      grouped = false;
      const wide: Uint32Array[] = [], one: Uint32Array[] = [];
      colBase = 0; await matmulCase('gemv', type, type, 16, mode, false, wide); grouped = true; await matmulCase('gemv', type, type, 16, mode, false, wide); grouped = false;
      for (let c = 0; c < 16; c++) { colBase = c; await matmulCase('gemv', type, type, 1, mode, false, one); }
      colBase = undefined;
      rows.splice(rows.length - 18, 18);
      let bitDiff = 0;
      for (let c = 0; c < 16; c++) for (let r = 0; r < rows_; r++) for (const w of wide) if (w[c * rows_ + r] !== one[c][r]) bitDiff++;
      rows.push({ type: GPU_QUANTS[type].name, kernel: 'gemv-family', mode, C: 16, maxRel: bitDiff, bitDiff, ok: wide.length === 2 && one.length === 16 && bitDiff === 0 });
    }
  }
  // v0.5.1: register-blocked prefill GEMM (ggmlBlkWgsl) on f16 tiers (fast-sg32-f16 and portable-wg-f16): full tile, short tile, tok0 > 0 split plan, and mixed swiglu pairs
  const blkSharedLimit = device.limits?.maxComputeWorkgroupStorageSize ?? 16384;
  if (o.xf16 && ggmlBlkSharedBytes({ ...GGML_BLK_FULL, type: GGML.Q4_K, mode: 'swiglu', xf16: true }) <= blkSharedLimit) {
    const blkCase = async (type: number, type2: number, T: number, mode: GgmlMode, kind: 'blk-full' | 'blk-short' | 'blk-plan', out16Opt?: boolean): Promise<void> => {
      try {
        const sw = mode === 'swiglu', R = rows_;
        const mixedPair = sw && type2 !== type;
        const fileA = randomBlocks(type, R * K, 3100 + type * 11 + T + (mixedPair ? type2 * 3 : 0));
        const fileB = sw ? randomBlocks(type2, R * K, 4100 + type2 * 13 + T) : null;
        const wA = dequantTensor(type, fileA, R * K), wB = fileB ? dequantTensor(type2, fileB, R * K) : null;
        const r = rng(177 + T + type);
        const x = new Float32Array(T * K);
        for (let i = 0; i < x.length; i++) x[i] = f16ToF32(f32ToF16((r() - 0.5) * 2));
        const xin = new Uint16Array(Array.from(x, (v) => f32ToF16(v)));
        const wb = mk(repackForGpu(type, fileA), GPUBufferUsage.STORAGE);
        const wb2 = fileB ? mk(repackForGpu(type2, fileB), GPUBufferUsage.STORAGE) : null;
        const xb = mk(new Uint8Array(xin.buffer, xin.byteOffset, xin.byteLength), GPUBufferUsage.STORAGE);
        const out16 = sw && out16Opt !== false;
        const dstElems = T * R + 4;
        const dst = mk(new Uint8Array(out16 ? dstElems * 2 + 8 : dstElems * 4), GPUBufferUsage.STORAGE);
        if (mode === 'add') device.queue.writeBuffer(dst, 0, new Float32Array(dstElems).fill(0.5));
        const parts = kind === 'blk-plan' ? ggmlBlkPlan(T) : [{ geom: kind === 'blk-short' ? GGML_BLK_SHORT : GGML_BLK_FULL, tok0: 0, T }];
        for (const pt of parts) {
          const bo: GgmlBlkOpts = { ...pt.geom, type, type2: mixedPair ? type2 : undefined, mode, xf16: true, out16 };
          const pbuf = ggmlGemvParams({ rows: R, K, type, type2: mixedPair ? type2 : undefined, xStride: K, dstStride: R, rowOff0: 0, rowOff1: 0, T: pt.tok0 + pt.T });
          new Uint32Array(pbuf)[10] = pt.tok0;
          const u = mk(new Uint8Array(pbuf), GPUBufferUsage.UNIFORM);
          const entries = sw ? [wb, wb2!, xb, dst, u] : [wb, xb, dst, u];
          run(ggmlBlkWgsl(bo), entries, ggmlBlkGrid(bo, R, pt.T));
        }
        let got: Float32Array;
        if (out16) {
          const raw = await read(dst, dstElems * 2 + 8);
          got = Float32Array.from(new Uint16Array(raw.buffer, 0, dstElems), (h) => f16ToF32(h));
        } else got = (await read(dst, dstElems * 4)).subarray(0, T * R);
        let maxRel = 0, ref = 0;
        for (let t = 0; t < T; t++) for (let rr = 0; rr < R; rr++) {
          const dot = (w: Float32Array, row: number) => { let a = 0; for (let k = 0; k < K; k++) a += w[row * K + k] * x[t * K + k]; return a; };
          let want: number;
          if (sw) { const g = dot(wA, rr), uu = dot(wB!, rr); want = (g / (1 + Math.exp(-g))) * uu; }
          else want = dot(wA, rr) + (mode === 'add' ? 0.5 : 0);
          const g = got[t * R + rr];
          ref = Math.max(ref, Math.abs(want));
          maxRel = Math.max(maxRel, Math.abs(g - want));
        }
        maxRel /= Math.max(ref, 1e-9);
        rows.push({ type: GPU_QUANTS[type].name, type2: mixedPair ? GPU_QUANTS[type2].name : undefined, kernel: out16Opt === false ? `${kind}-f32` : kind, mode, C: T, maxRel, ok: Number.isFinite(maxRel) && maxRel <= tol });
      } finally { release(); }
    };
    const blkTypes = [GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.Q2_0, GGML.PQ2_0, GGML.PTQ1_0].filter((t) => types.includes(t));
    for (const type of blkTypes) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
      await blkCase(type, type, Tg, mode, 'blk-full');
      await blkCase(type, type, 20, mode, 'blk-short');
      await blkCase(type, type, 84, mode, 'blk-plan');
      if (mode === 'swiglu') await blkCase(type, type, 84, mode, 'blk-plan', false);
    }
    const blkMixed: [number, number][] = [[GGML.Q4_K, GGML.Q6_K], [GGML.Q4_K, GGML.Q5_K], [GGML.Q2_0, GGML.PQ2_0], [GGML.PTQ1_0, GGML.PQ2_0]];
    for (const [a, b] of blkMixed) {
      if (!types.includes(a) || !types.includes(b)) continue;
      await blkCase(a, b, 20, 'swiglu', 'blk-short');
      await blkCase(a, b, 84, 'swiglu', 'blk-plan');
      await blkCase(a, b, 84, 'swiglu', 'blk-plan', false);
    }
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
      const ho = { block, xf16: o.xf16, inverse, perm: !!perm, inF32: inverse || f32io, outF32: inverse || f32io, sg: o.reduce === 'subgroup' && block === 512 };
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

export interface FastGgmlCase {
  type: number;
  mode: GgmlMode;
  C: number;
  K: number;
  /** When true (or when C > 6 on a K-quant), dispatch via q2McGroups(C) so col0 > 0 is exercised. */
  grouped?: boolean;
  /** Probe the Split-K Q2_0 C = 1 kernel (ggmlQ2SplitKWgsl). */
  q2SplitK?: boolean;
  /** Probe the wg = 32 R = 8 Q2_0 C = 1 kernel (ggmlQ2McWgsl with q2FastC1). */
  q2FastC1?: boolean;
  /** Probe the coalesced vec4<f32> Split-K F32 C = 1 kernel (ggmlF32FastWgsl). */
  fastF32?: boolean;
}

export interface FastGgmlBlkCase {
  type: number;
  type2?: number;
  mode: GgmlMode;
  K: number;
  /** Output precision for swiglu (default true = f16; false checks the f32-output dense non-tiled prefill path). */
  out16?: boolean;
}

export interface FastGgmlSelfTestResult {
  q4Ok: boolean;
  q2Ok: boolean;
  f32Ok: boolean;
  kOk: boolean;
  blkOk: boolean;
  whtSgOk: boolean;
  normSgOk: boolean;
  q4Reason: string | null;
  q2Reason: string | null;
  f32Reason: string | null;
  kReason: string | null;
  blkReason: string | null;
  whtSgReason: string | null;
  normSgReason: string | null;
  checked: number;
  maxRel: number;
  ms: number;
}

type FastFamily = 'q4' | 'q2' | 'f32' | 'k' | 'blk' | 'whtSg' | 'normSg';

/**
 * Load-time known-answer check for the fast GGML kernels: coalesced decode GEMVs (ggmlQ4FastWgsl for Q4_0, ggmlK1Wgsl for Q4_K / Q5_K C = 1,
 * ggmlKMcWgsl for Q6_K C = 1 and K-quants C >= 2 including grouped col0 > 0 on fast-sg32-f16) and register-blocked prefill GEMM (ggmlBlkWgsl
 * full + short + tok0 split, both f16 and f32 swiglu output on f16 tiers). Compiles pipelines in parallel, encodes all cases per active family
 * into one command buffer (1-2 submits total on real models), and reads back one packed staging buffer under a timeout. If any row is off,
 * non-finite, times out, or raises a WebGPU error, marks only the affected kernel family failed so the engine falls back cleanly to 0.5.0 kernels.
 */
export async function runFastGgmlSelfTest(
  device: GPUDevice,
  cases: readonly FastGgmlCase[],
  o: {
    tol?: number;
    pipe?: (name: string, code: () => string) => GPUComputePipeline;
    pipeAsync?: (name: string, code: () => string) => Promise<GPUComputePipeline>;
    blkCases?: readonly FastGgmlBlkCase[];
    checkWhtSg?: boolean;
    checkNormSg?: boolean;
    timeoutMs?: number;
  } = {},
): Promise<FastGgmlSelfTestResult> {
  const t0 = performance.now();
  const blkCases = o.blkCases ?? [];
  const checkWhtSg = !!o.checkWhtSg;
  const checkNormSg = !!o.checkNormSg;
  const makeResult = (okMap: Record<FastFamily, boolean>, reasonMap: Record<FastFamily, string | null>, nChecked: number, worst: number): FastGgmlSelfTestResult => ({
    q4Ok: okMap.q4, q2Ok: okMap.q2, f32Ok: okMap.f32, kOk: okMap.k, blkOk: okMap.blk, whtSgOk: okMap.whtSg, normSgOk: okMap.normSg,
    q4Reason: reasonMap.q4, q2Reason: reasonMap.q2, f32Reason: reasonMap.f32, kReason: reasonMap.k, blkReason: reasonMap.blk, whtSgReason: reasonMap.whtSg, normSgReason: reasonMap.normSg,
    checked: nChecked, maxRel: worst, ms: +(performance.now() - t0).toFixed(2),
  });
  const ok: Record<FastFamily, boolean> = { q4: true, q2: true, f32: true, k: true, blk: true, whtSg: true, normSg: true };
  const reason: Record<FastFamily, string | null> = { q4: null, q2: null, f32: null, k: null, blk: null, whtSg: null, normSg: null };
  if (typeof device.createComputePipeline !== 'function' || (cases.length === 0 && blkCases.length === 0 && !checkWhtSg && !checkNormSg)) {
    return makeResult(ok, reason, 0, 0);
  }
  const tol = o.tol ?? 2e-3;
  const timeoutMs = o.timeoutMs ?? 5000;
  const R = 19; // covers full 8-row and 16-row tiles plus a 3-row partial tail and row bounds guard
  const T_BLK = 68; // exercises GGML_BLK_FULL (0..64) + GGML_BLK_SHORT with tok0 = 64 (64..68)
  const BLK_TOKS = [0, 31, 63, 64, 67] as const;

  const failFam = (fam: FastFamily, why: string) => {
    if (ok[fam]) { ok[fam] = false; reason[fam] = why; }
  };
  let checked = 0, worstRel = 0;

  interface GemvPlan {
    kind: 'gemv';
    fam: 'q4' | 'q2' | 'f32' | 'k';
    tc: FastGgmlCase;
    label: string;
    sw: boolean;
    out16: boolean;
    dstElems: number;
    readBytes: number;
    stagingOff: number;
    dispatches: Array<{ name: string; code: () => string; go: GgmlGemvOpts; col0: number; cols: number }>;
  }
  interface BlkPlan {
    kind: 'blk';
    fam: 'blk';
    bc: FastGgmlBlkCase;
    type2: number | undefined;
    label: string;
    sw: boolean;
    out16: boolean;
    dstElems: number;
    readBytes: number;
    stagingOff: number;
    dispatches: Array<{ name: string; code: () => string; bo: GgmlBlkOpts; tok0: number; T: number }>;
  }
  interface WhtSgPlan {
    kind: 'whtSg';
    fam: 'whtSg';
    label: string;
    ho: HadamardKernelOpts;
    K: number;
    T: number;
    perm?: GdnPerm;
    out16: boolean;
    dstElems: number;
    readBytes: number;
    stagingOff: number;
    x: Float32Array;
    signs: Float32Array;
    dispatches: Array<{ name: string; code: () => string }>;
  }
  interface NormSgPlan {
    kind: 'normSg';
    fam: 'normSg';
    label: string;
    K: number;
    T: number;
    eps: number;
    out16: boolean;
    dstElems: number;
    readBytes: number;
    stagingOff: number;
    x: Float32Array;
    nw: Float32Array;
    dispatches: Array<{ name: string; code: () => string }>;
  }
  type ProbePlan = GemvPlan | BlkPlan | WhtSgPlan | NormSgPlan;

  const plansByFam: Record<FastFamily, ProbePlan[]> = { q4: [], q2: [], f32: [], k: [], blk: [], whtSg: [], normSg: [] };
  const maxColsByK = new Map<number, number>();
  const bumpK = (K: number, cols: number) => { maxColsByK.set(K, Math.max(maxColsByK.get(K) ?? 0, cols)); };

  for (const tc of cases) {
    const go: GgmlGemvOpts = {
      type: tc.type, C: tc.C, mode: tc.mode, xf16: true, out16: tc.mode === 'swiglu', reduce: 'subgroup',
      fastQ4: true, fastK: true, ...(tc.q2SplitK ? { q2SplitK: true } : {}), ...(tc.q2FastC1 ? { q2FastC1: true } : {}), ...(tc.fastF32 ? { fastF32: true } : {}),
    };
    const isQ2 = !!tc.q2SplitK || !!tc.q2FastC1;
    const isF32 = !!tc.fastF32;
    if (isF32 ? !f32FastEligible(go) : isQ2 ? !(q2SplitKEligible(go) || (!!tc.q2FastC1 && q2McEligible(go))) : (!q4FastEligible(go) && !k1Eligible(go) && !kMcEligible(go))) continue;
    const q = GPU_QUANTS[tc.type];
    if (!q || tc.K <= 0 || tc.K % q.blockElems !== 0) continue;
    const fam: 'q4' | 'q2' | 'f32' | 'k' = isF32 ? 'f32' : isQ2 ? 'q2' : tc.type === GGML.Q4_0 ? 'q4' : 'k';
    const sw = tc.mode === 'swiglu';
    const dstElems = tc.C * R + 4;
    const dstBytes = sw ? dstElems * 2 + 8 : dstElems * 4;
    const readBytes = Math.ceil(dstBytes / 4) * 4;
    const useGroups = !isQ2 && !isF32 && (tc.grouped || tc.C > 6) && kMcEligible(go);
    const groups: [number, number][] = useGroups ? q2McGroups(tc.C) : [[0, tc.C]];
    const dispatches = groups.map(([col0, cols]) => {
      const gOpt: GgmlGemvOpts = cols === tc.C ? go : { ...go, C: cols };
      return { name: ggmlGemvName(gOpt), code: () => ggmlGemvWgsl(gOpt), go: gOpt, col0, cols };
    });
    const tag = isF32 ? ' f32f' : tc.q2SplitK ? ' sk' : tc.q2FastC1 ? ' fc1' : '';
    const label = `${q.name} ${tc.mode}${tag} C=${tc.C}${useGroups ? 'g' : ''} K=${tc.K}`;
    plansByFam[fam].push({ kind: 'gemv', fam, tc, label, sw, out16: sw, dstElems, readBytes, stagingOff: 0, dispatches });
    bumpK(tc.K, tc.C);
  }

  for (const bc of blkCases) {
    const type2 = bc.mode === 'swiglu' && bc.type2 !== undefined && bc.type2 !== bc.type ? bc.type2 : undefined;
    const q1 = GPU_QUANTS[bc.type], q2 = type2 !== undefined ? GPU_QUANTS[type2] : q1;
    if (!q1 || !q2 || bc.K <= 0 || bc.K % q1.blockElems !== 0 || bc.K % q2.blockElems !== 0) continue;
    const sw = bc.mode === 'swiglu';
    const out16 = sw && bc.out16 !== false;
    const dstElems = T_BLK * R + 4;
    const dstBytes = out16 ? dstElems * 2 + 8 : dstElems * 4;
    const readBytes = Math.ceil(dstBytes / 4) * 4;
    const dispatches = ggmlBlkPlan(T_BLK).map((pt) => {
      const bo: GgmlBlkOpts = { ...pt.geom, type: bc.type, type2, mode: bc.mode, xf16: true, out16 };
      return { name: ggmlBlkName(bo), code: () => ggmlBlkWgsl(bo), bo, tok0: pt.tok0, T: pt.T };
    });
    const label = `${q1.name}${type2 !== undefined ? '+' + q2.name : ''} ${bc.mode}${sw && !out16 ? '-f32' : ''} K=${bc.K}`;
    plansByFam.blk.push({ kind: 'blk', fam: 'blk', bc, type2, label, sw, out16, dstElems, readBytes, stagingOff: 0, dispatches });
    bumpK(bc.K, T_BLK);
  }

  if (checkWhtSg) {
    const whtSpecs: Array<{ label: string; ho: HadamardKernelOpts; K: number; T: number; perm?: GdnPerm; seed: number }> = [
      { label: 'wht512-sg fwd', ho: { block: 512, xf16: true, sg: true }, K: 1024, T: 2, seed: 1412 },
      { label: 'wht512-sg fwd-perm', ho: { block: 512, xf16: true, perm: true, sg: true }, K: 1024, T: 2, perm: { hd: 128, nk: 4, rep: 2 }, seed: 1419 },
      { label: 'wht512-sg inv', ho: { block: 512, xf16: true, inverse: true, inF32: true, outF32: true, sg: true }, K: 1024, T: 2, seed: 1427 },
    ];
    for (const ws of whtSpecs) {
      const rw = rng(ws.seed);
      const x = Float32Array.from({ length: ws.T * ws.K }, () => f16ToF32(f32ToF16((rw() - 0.5) * 2)));
      const signs = Float32Array.from({ length: ws.K }, () => (rw() < 0.5 ? -1 : 1));
      const out16 = !ws.ho.outF32;
      const dstElems = ws.T * ws.K;
      const readBytes = Math.ceil((out16 ? dstElems * 2 + 8 : dstElems * 4) / 4) * 4;
      plansByFam.whtSg.push({
        kind: 'whtSg', fam: 'whtSg', label: ws.label, ho: ws.ho, K: ws.K, T: ws.T, perm: ws.perm, out16, dstElems, readBytes, stagingOff: 0, x, signs,
        dispatches: [{ name: hadamardName(ws.ho), code: () => hadamardWgsl(ws.ho) }],
      });
    }
  }

  if (checkNormSg) {
    for (const [K, seed] of [[512, 1511], [2560, 1523]] as const) {
      const T = 2, eps = 1e-6, rn = rng(seed);
      const x = Float32Array.from({ length: T * K }, () => (rn() - 0.5) * 2);
      const nw = Float32Array.from({ length: K }, () => 0.5 + rn());
      const dstElems = T * K;
      const readBytes = Math.ceil((dstElems * 2 + 8) / 4) * 4;
      plansByFam.normSg.push({
        kind: 'normSg', fam: 'normSg', label: `cast-f16-norm-sg K=${K}`, K, T, eps, out16: true, dstElems, readBytes, stagingOff: 0, x, nw,
        dispatches: [{ name: 'cast-f16-norm', code: () => CAST_F16_WGSL(true, true, true) }],
      });
    }
  }

  const allFams = (['q4', 'q2', 'f32', 'k', 'blk', 'whtSg', 'normSg'] as FastFamily[]).filter((f) => plansByFam[f].length > 0);
  if (allFams.length === 0) {
    return makeResult(ok, reason, 0, 0);
  }

  const live: GPUBuffer[] = [];
  let staging: GPUBuffer | null = null;
  let stagingPending = false;
  const mk = (bytes: Uint8Array, usage: number): GPUBuffer => {
    const size = Math.max(16, Math.ceil(bytes.length / 4) * 4);
    const b = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    live.push(b);
    const padded = new Uint8Array(size); padded.set(bytes);
    device.queue.writeBuffer(b, 0, padded);
    return b;
  };
  const pushScopes = (): number => {
    if (typeof device.pushErrorScope !== 'function') return 0;
    for (const f of ['out-of-memory', 'validation', 'internal'] as GPUErrorFilter[]) device.pushErrorScope(f);
    return 3;
  };
  const popScopes = (n: number): Promise<GPUError | null>[] => {
    const out: Promise<GPUError | null>[] = [];
    for (let i = 0; i < n; i++) out.push(device.popErrorScope());
    return out;
  };

  try {
    // 1. Kick off async pipeline compilation across every active family in parallel, with per-family error scopes.
    const pipePromises = new Map<string, Promise<GPUComputePipeline>>();
    const famPipeNames: Record<FastFamily, string[]> = { q4: [], q2: [], f32: [], k: [], blk: [], whtSg: [], normSg: [] };
    const famCompileScopes: Record<FastFamily, Promise<GPUError | null>[]> = { q4: [], q2: [], f32: [], k: [], blk: [], whtSg: [], normSg: [] };

    const startPipe = (name: string, code: () => string): Promise<GPUComputePipeline> => {
      let p = pipePromises.get(name);
      if (p) return p;
      if (o.pipeAsync) {
        p = o.pipeAsync(name, code);
      } else if (o.pipe) {
        p = Promise.resolve().then(() => o.pipe!(name, code));
      } else if (typeof device.createComputePipelineAsync === 'function') {
        const mod = device.createShaderModule({ label: name, code: code() });
        p = device.createComputePipelineAsync({ label: name, layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
      } else {
        const mod = device.createShaderModule({ label: name, code: code() });
        p = Promise.resolve(device.createComputePipeline({ label: name, layout: 'auto', compute: { module: mod, entryPoint: 'main' } }));
      }
      pipePromises.set(name, p);
      return p;
    };

    for (const fam of allFams) {
      const nScopes = pushScopes();
      try {
        const seenNames = new Set<string>();
        for (const pl of plansByFam[fam]) {
          for (const d of pl.dispatches) {
            if (seenNames.has(d.name)) continue;
            seenNames.add(d.name);
            famPipeNames[fam].push(d.name);
            startPipe(d.name, d.code);
          }
        }
      } catch (err) {
        failFam(fam, `compile: ${err instanceof Error ? err.message : String(err)}`);
      } finally {
        famCompileScopes[fam] = popScopes(nScopes);
      }
    }

    const compiledPipes = new Map<string, GPUComputePipeline>();
    const pipeErrors = new Map<string, string>();
    await Promise.all(
      [...pipePromises.entries()].map(([name, pr]) =>
        pr.then((p) => { compiledPipes.set(name, p); }, (err) => { pipeErrors.set(name, err instanceof Error ? err.message : String(err)); }),
      ),
    );
    for (const fam of allFams) {
      for (const name of famPipeNames[fam]) {
        const e = pipeErrors.get(name);
        if (e) { failFam(fam, `${name}: ${e}`); break; }
      }
      for (const sp of famCompileScopes[fam]) {
        const ge = await sp.catch((err) => ({ message: String(err) } as GPUError));
        if (ge) failFam(fam, `GPU compile error: ${ge.message}`);
      }
    }

    const readyFams = allFams.filter((f) => ok[f]);
    if (readyFams.length === 0) {
      return makeResult(ok, reason, checked, worstRel);
    }

    // 2. Build shared per-K inputs and per-(type, K, slot) quantized weights once across all cases.
    const xCache = new Map<number, { x: Float32Array; xb: GPUBuffer }>();
    const wCache = new Map<string, { w: Float32Array; wb: GPUBuffer }>();
    const getX = (K: number) => {
      let hit = xCache.get(K);
      if (hit) return hit;
      const cols = maxColsByK.get(K) ?? 1;
      const rx = rng(11242 + (K & 4095));
      const x = new Float32Array(cols * K);
      const xin = new Uint16Array(cols * K);
      for (let i = 0; i < x.length; i++) {
        const h = f32ToF16((rx() - 0.5) * 2);
        xin[i] = h;
        x[i] = f16ToF32(h);
      }
      const xb = mk(new Uint8Array(xin.buffer, xin.byteOffset, xin.byteLength), GPUBufferUsage.STORAGE);
      hit = { x, xb };
      xCache.set(K, hit);
      return hit;
    };
    const getW = (type: number, K: number, isB: boolean) => {
      const key = `${type}:${K}:${isB ? 1 : 0}`;
      let hit = wCache.get(key);
      if (hit) return hit;
      const seed = (isB ? 9997 : 7000) + type * 31 + (K & 4095);
      const file = randomBlocks(type, R * K, seed);
      const w = dequantTensor(type, file, R * K);
      const wb = mk(repackForGpu(type, file), GPUBufferUsage.STORAGE);
      hit = { w, wb };
      wCache.set(key, hit);
      return hit;
    };

    // 3. Lay out one packed MAP_READ staging buffer across all surviving families.
    let totalReadBytes = 0;
    for (const fam of readyFams) {
      for (const pl of plansByFam[fam]) {
        pl.stagingOff = totalReadBytes;
        totalReadBytes += pl.readBytes;
      }
    }
    staging = device.createBuffer({ size: Math.max(16, totalReadBytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    // 4. Encode and submit one command buffer per active family (1-2 submits on real models), isolating GPU errors per family.
    const famRunScopes: Record<FastFamily, Promise<GPUError | null>[]> = { q4: [], q2: [], f32: [], k: [], blk: [], whtSg: [], normSg: [] };
    const submittedFams: FastFamily[] = [];
    for (const fam of readyFams) {
      const nScopes = pushScopes();
      try {
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        const copies: Array<{ dst: GPUBuffer; off: number; len: number }> = [];
        for (const pl of plansByFam[fam]) {
          if (pl.kind === 'gemv') {
            const { tc, sw, dstElems, readBytes, stagingOff } = pl;
            const { wb } = getW(tc.type, tc.K, false);
            const wb2 = sw ? getW(tc.type, tc.K, true).wb : null;
            const { xb } = getX(tc.K);
            const dst = mk(new Uint8Array(readBytes), GPUBufferUsage.STORAGE);
            if (tc.mode === 'add') device.queue.writeBuffer(dst, 0, new Float32Array(dstElems).fill(0.5));
            for (const d of pl.dispatches) {
              const pipe = compiledPipes.get(d.name)!;
              const u = mk(new Uint8Array(ggmlGemvParams({ rows: R, K: tc.K, type: tc.type, xStride: tc.K, dstStride: R, rowOff0: 0, rowOff1: 0, T: d.cols, col0: d.col0 })), GPUBufferUsage.UNIFORM);
              const entries = sw ? [wb, wb2!, xb, dst, u] : [wb, xb, dst, u];
              const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
              pass.setPipeline(pipe); pass.setBindGroup(0, bg);
              pass.dispatchWorkgroups(...ggmlGemvGrid(Math.ceil(R / ggmlGemvRowTile(d.go))));
            }
            copies.push({ dst, off: stagingOff, len: readBytes });
          } else if (pl.kind === 'blk') {
            const { bc, type2, sw, dstElems, readBytes, stagingOff } = pl;
            const { wb } = getW(bc.type, bc.K, false);
            const wb2 = sw ? getW(type2 ?? bc.type, bc.K, true).wb : null;
            const { xb } = getX(bc.K);
            const dst = mk(new Uint8Array(readBytes), GPUBufferUsage.STORAGE);
            if (bc.mode === 'add') device.queue.writeBuffer(dst, 0, new Float32Array(dstElems).fill(0.5));
            for (const d of pl.dispatches) {
              const pipe = compiledPipes.get(d.name)!;
              const pbuf = ggmlGemvParams({ rows: R, K: bc.K, type: bc.type, type2, xStride: bc.K, dstStride: R, rowOff0: 0, rowOff1: 0, T: d.tok0 + d.T });
              new Uint32Array(pbuf)[10] = d.tok0;
              const u = mk(new Uint8Array(pbuf), GPUBufferUsage.UNIFORM);
              const entries = sw ? [wb, wb2!, xb, dst, u] : [wb, xb, dst, u];
              const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
              pass.setPipeline(pipe); pass.setBindGroup(0, bg);
              pass.dispatchWorkgroups(...ggmlBlkGrid(d.bo, R, d.T));
            }
            copies.push({ dst, off: stagingOff, len: readBytes });
          } else if (pl.kind === 'whtSg') {
            const xin = pl.ho.inF32 ? pl.x : Uint16Array.from(pl.x, (v) => f32ToF16(v));
            const xb = mk(new Uint8Array(xin.buffer, xin.byteOffset, xin.byteLength), GPUBufferUsage.STORAGE);
            const sb = mk(new Uint8Array(pl.signs.buffer, pl.signs.byteOffset, pl.signs.byteLength), GPUBufferUsage.STORAGE);
            const dst = mk(new Uint8Array(pl.readBytes), GPUBufferUsage.STORAGE);
            const u = mk(new Uint8Array(hadamardParams({ K: pl.K, T: pl.T, xStride: pl.K, dstStride: pl.K, signOff: 0, perm: pl.perm })), GPUBufferUsage.UNIFORM);
            const pipe = compiledPipes.get(pl.dispatches[0].name)!;
            const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [xb, sb, dst, u].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
            pass.setPipeline(pipe); pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(...hadamardGrid(pl.K, pl.T, 512));
            copies.push({ dst, off: pl.stagingOff, len: pl.readBytes });
          } else {
            const xb = mk(new Uint8Array(pl.x.buffer, pl.x.byteOffset, pl.x.byteLength), GPUBufferUsage.STORAGE);
            const nwb = mk(new Uint8Array(pl.nw.buffer, pl.nw.byteOffset, pl.nw.byteLength), GPUBufferUsage.STORAGE);
            const dst = mk(new Uint8Array(pl.readBytes), GPUBufferUsage.STORAGE);
            const cu = new ArrayBuffer(32); { const uu = new Uint32Array(cu), ff = new Float32Array(cu); uu[0] = pl.K; uu[1] = pl.T; ff[2] = pl.eps; }
            const u = mk(new Uint8Array(cu), GPUBufferUsage.UNIFORM);
            const pipe = compiledPipes.get(pl.dispatches[0].name)!;
            const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [xb, dst, u, nwb].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
            pass.setPipeline(pipe); pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(pl.T, 1, 1);
            copies.push({ dst, off: pl.stagingOff, len: pl.readBytes });
          }
        }
        pass.end();
        for (const cp of copies) enc.copyBufferToBuffer(cp.dst, 0, staging, cp.off, cp.len);
        device.queue.submit([enc.finish()]);
        submittedFams.push(fam);
      } catch (err) {
        failFam(fam, `encode: ${err instanceof Error ? err.message : String(err)}`);
      } finally {
        famRunScopes[fam] = popScopes(nScopes);
      }
    }

    if (submittedFams.length === 0) {
      return makeResult(ok, reason, checked, worstRel);
    }

    // 5. One single readback across all families, guarded by timeoutMs so a hung driver falls back cleanly.
    let rawAll: ArrayBuffer;
    let timer: ReturnType<typeof setTimeout> | null = null;
    stagingPending = true;
    const mapP = staging.mapAsync(GPUMapMode.READ);
    try {
      if (timeoutMs > 0) {
        await Promise.race([
          mapP,
          new Promise<never>((_, rej) => {
            timer = setTimeout(() => rej(new Error(`readback timeout after ${timeoutMs} ms`)), timeoutMs);
          }),
        ]);
      } else {
        await mapP;
      }
      stagingPending = false;
      rawAll = staging.getMappedRange().slice(0);
      staging.unmap();
    } catch (err) {
      mapP.catch(() => { /* suppress late settlement after timeout */ });
      const msg = err instanceof Error ? err.message : String(err);
      for (const fam of submittedFams) failFam(fam, msg);
      return makeResult(ok, reason, checked, worstRel);
    } finally {
      if (timer !== null) clearTimeout(timer);
    }

    // Check per-family GPU error scopes now that the GPU finished all submitted work.
    for (const fam of submittedFams) {
      for (const sp of famRunScopes[fam]) {
        const ge = await sp.catch((err) => ({ message: String(err) } as GPUError));
        if (ge) failFam(fam, `GPU error ${ge.message}`);
      }
    }

    // 6. Verify every row against cached f64 CPU dot products with Cauchy-Schwarz row scaling.
    const dotCache = new Map<string, { dots: Float64Array; rowSq: Float64Array; xSq: number }>();
    const getDots = (type: number, K: number, isB: boolean, col: number) => {
      const key = `${type}:${K}:${isB ? 1 : 0}:${col}`;
      let hit = dotCache.get(key);
      if (hit) return hit;
      const { w } = getW(type, K, isB);
      const { x } = getX(K);
      const dots = new Float64Array(R);
      const rowSq = new Float64Array(R);
      let xSq = 0;
      const xBase = col * K;
      for (let k = 0; k < K; k++) { const xv = x[xBase + k]; xSq += xv * xv; }
      for (let rr = 0; rr < R; rr++) {
        let a = 0, wSq = 0;
        const wBase = rr * K;
        for (let k = 0; k < K; k++) { const wv = w[wBase + k]; a += wv * x[xBase + k]; wSq += wv * wv; }
        dots[rr] = a;
        rowSq[rr] = wSq;
      }
      hit = { dots, rowSq, xSq };
      dotCache.set(key, hit);
      return hit;
    };

    const checkCols = (
      fam: FastFamily,
      label: string,
      typeA: number,
      typeB: number | null,
      K: number,
      mode: GgmlMode,
      got: Float32Array,
      cols: readonly number[],
      colLabel: 'col' | 'tok',
    ) => {
      const sw = mode === 'swiglu';
      for (const c of cols) {
        if (!ok[fam]) return;
        const dA = getDots(typeA, K, false, c);
        const dB = sw ? getDots(typeB ?? typeA, K, true, c) : null;
        const want = new Float64Array(R);
        const rowScale = new Float64Array(R);
        let colMax = 0;
        for (let rr = 0; rr < R; rr++) {
          const a = dA.dots[rr];
          if (sw) {
            const b = dB!.dots[rr];
            want[rr] = (a / (1 + Math.exp(-a))) * b;
            rowScale[rr] = Math.abs(b) * Math.sqrt(dA.rowSq[rr] * dA.xSq) + Math.abs(a) * Math.sqrt(dB!.rowSq[rr] * dB!.xSq);
          } else {
            want[rr] = a + (mode === 'add' ? 0.5 : 0);
            rowScale[rr] = Math.sqrt(dA.rowSq[rr] * dA.xSq);
          }
          colMax = Math.max(colMax, Math.abs(want[rr]));
        }
        for (let rr = 0; rr < R; rr++) {
          const g = got[c * R + rr], w = want[rr];
          if (!Number.isFinite(g)) {
            failFam(fam, `${label} ${colLabel}=${c} row=${rr}: non-finite output`);
            return;
          }
          const diff = Math.abs(g - w);
          const relCol = diff / Math.max(colMax, 1e-6);
          const relRow = diff / Math.max(Math.abs(w), rowScale[rr], 1e-3);
          if (relCol > worstRel) worstRel = relCol;
          if (relCol > tol || relRow > tol) {
            failFam(fam, `${label} ${colLabel}=${c} row=${rr}: got=${g.toPrecision(5)} want=${w.toPrecision(5)} rel=${Math.max(relCol, relRow).toExponential(2)}`);
            return;
          }
        }
      }
    };

    for (const fam of submittedFams) {
      if (!ok[fam]) continue;
      for (const pl of plansByFam[fam]) {
        if (!ok[fam]) break;
        const got = pl.out16
          ? Float32Array.from(new Uint16Array(rawAll, pl.stagingOff, pl.dstElems), (h) => f16ToF32(h))
          : new Float32Array(rawAll, pl.stagingOff, pl.kind === 'gemv' ? pl.tc.C * R : pl.kind === 'blk' ? T_BLK * R : pl.dstElems);
        checked++;
        if (pl.kind === 'gemv') {
          const cols: number[] = [];
          for (let c = 0; c < pl.tc.C; c++) cols.push(c);
          checkCols(fam, pl.label, pl.tc.type, pl.sw ? pl.tc.type : null, pl.tc.K, pl.tc.mode, got, cols, 'col');
        } else if (pl.kind === 'blk') {
          checkCols(fam, `blk ${pl.label}`, pl.bc.type, pl.sw ? (pl.type2 ?? pl.bc.type) : null, pl.bc.K, pl.bc.mode, got, BLK_TOKS, 'tok');
        } else if (pl.kind === 'whtSg') {
          const lim = pl.out16 ? tol : 1e-5;
          for (let t = 0; t < pl.T && ok[fam]; t++) {
            const row = pl.x.subarray(t * pl.K, (t + 1) * pl.K);
            const want = pl.ho.inverse ? hadamardInverseRef(row, 512, pl.signs) : hadamardForwardRef(row, 512, pl.signs, pl.perm);
            let m = 0, ref = 0;
            for (let i = 0; i < pl.K; i++) {
              const g = got[t * pl.K + i];
              if (!Number.isFinite(g)) { failFam(fam, `${pl.label} row=${t} i=${i}: non-finite output`); break; }
              m = Math.max(m, Math.abs(g - want[i]));
              ref = Math.max(ref, Math.abs(want[i]));
            }
            if (!ok[fam]) break;
            const rel = m / Math.max(ref, 1e-6);
            if (rel > worstRel) worstRel = rel;
            if (rel > lim) failFam(fam, `${pl.label} row=${t}: rel=${rel.toExponential(2)} > ${lim}`);
          }
        } else {
          for (let t = 0; t < pl.T && ok[fam]; t++) {
            let ss = 0;
            for (let i = 0; i < pl.K; i++) { const v = pl.x[t * pl.K + i]; ss += v * v; }
            const rn = 1 / Math.sqrt(ss / pl.K + pl.eps);
            let m = 0, ref = 0;
            for (let i = 0; i < pl.K; i++) {
              const g = got[t * pl.K + i];
              if (!Number.isFinite(g)) { failFam(fam, `${pl.label} row=${t} i=${i}: non-finite output`); break; }
              const w = f16ToF32(f32ToF16(pl.x[t * pl.K + i] * rn * pl.nw[i]));
              m = Math.max(m, Math.abs(g - w));
              ref = Math.max(ref, Math.abs(w));
            }
            if (!ok[fam]) break;
            const rel = m / Math.max(ref, 1e-6);
            if (rel > worstRel) worstRel = rel;
            if (rel > tol) failFam(fam, `${pl.label} row=${t}: rel=${rel.toExponential(2)} > ${tol}`);
          }
        }
      }
    }
  } finally {
    if (staging && !stagingPending) { try { staging.destroy(); } catch { /* ignore */ } }
    for (const b of live) { try { b.destroy(); } catch { /* ignore */ } }
  }
  return makeResult(ok, reason, checked, worstRel);
}

/**
 * Guided MTP draft rows (kernels/draftRows.ts) on this device: the three selection kernels against draftRowsReference, id for id, and the row-mapped GEMV against
 * the direct one, bit for bit, over rows in any order and through a row slice's wrapping rowOff0. `bitDiff` counts wrong ids or bits; `ok` needs 0.
 */
export async function verifyDraftRows(device: GPUDevice, o: { xf16: boolean; reduce: 'subgroup' | 'workgroup'; types?: number[] }): Promise<SelfTestRow[]> {
  const out: SelfTestRow[] = [], live: GPUBuffer[] = [], U = GPUBufferUsage;
  const mk = (data: ArrayBufferView | number, usage: number = U.STORAGE): GPUBuffer => {
    const size = Math.max(16, Math.ceil((typeof data === 'number' ? data : data.byteLength) / 16) * 16), b = device.createBuffer({ size, usage: usage | U.COPY_DST | U.COPY_SRC });
    if (typeof data !== 'number') { const p = new Uint8Array(size); p.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)); device.queue.writeBuffer(b, 0, p); }
    live.push(b); return b;
  };
  const read = async (b: GPUBuffer, words: number): Promise<Uint32Array> => {
    const rb = device.createBuffer({ size: words * 4, usage: U.MAP_READ | U.COPY_DST }), e = device.createCommandEncoder();
    e.copyBufferToBuffer(b, 0, rb, 0, words * 4); device.queue.submit([e.finish()]); await rb.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(rb.getMappedRange().slice(0)); rb.destroy(); return u;
  };
  const run = (steps: [string, GPUBuffer[], [number, number, number]][]) => {
    const e = device.createCommandEncoder(), pass = e.beginComputePass();
    for (const [code, bufs, grid] of steps) {
      const p = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
      pass.setPipeline(p); pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) })); pass.dispatchWorkgroups(...grid);
    }
    pass.end(); device.queue.submit([e.finish()]);
  };
  const r = rng(27), gauss = () => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(6.283185 * r());
  const cases: [string, DraftRowsConfig, () => number][] = [
    ['normal', { vocab: 10000, rows: 1024, core: 256, eos: [9000, 9001] }, () => 3 * gauss()],
    ['ties', { vocab: 10000, rows: 3000, core: 100, eos: [5] }, () => -Math.floor(r() * 5) / 4],
    ['flat', { vocab: 8192, rows: 4096, core: 0, eos: [] }, () => 1.5],
    ['far tail', { vocab: 5000, rows: 4996, core: 1000, eos: [1, 2, 3, 4999] }, () => -60 * r()],
    ['248,320 ids', { vocab: 248320, rows: 12288, core: 4096, eos: [248044, 248046] }, () => 2.5 * gauss()],
  ];
  for (const [mode, c, draw] of cases) {
    // three columns: the kernels must read column st[feat] only; the best id is an ordinary token, end ids sit just under it
    const l = Float32Array.from({ length: 3 * c.vocab }, draw), feat = 1, last = c.vocab - 77, col = l.subarray(feat * c.vocab, (feat + 1) * c.vocab);
    let top = -Infinity; for (const v of col) if (v > top) top = v;
    col[last] = top + 0.5; for (const e of c.eos) col[e] = top + 0.25;
    const st = new Uint32Array(8); st[4] = feat; st[2] = last;
    const sz = draftRowsScratch(c), lb = mk(l), sb = mk(st), hb = mk(sz.hist), pb = mk(sz.plan), rb = mk(c.rows * 4 + 16), n = draftRowsChunks(c);
    run([[draftRowsHistWgsl(c, 4, 2), [lb, sb, hb], [n, 1, 1]], [draftRowsCutWgsl(c), [hb, pb], [1, 1, 1]], [draftRowsWriteWgsl(c, 4, 2), [lb, sb, pb, rb], [n, 1, 1]]]);
    const got = await read(rb, c.rows + 4), want = draftRowsReference(col, last, c);
    let bad = 0; for (let i = 0; i < c.rows; i++) if (got[i] !== want[i]) bad++;
    for (let i = c.rows; i < c.rows + 4; i++) if (got[i] !== 0) bad++; // nothing past the table
    out.push({ kernel: 'draft-rows', type: '-', mode, C: 1, maxRel: 0, ok: bad === 0, bitDiff: bad });
  }
  const R = 97, K = 768, slice0 = 64;
  for (const type of o.types ?? [GGML.PQ2_0, GGML.Q4_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.IQ4_XS, GGML.Q8_0, GGML.F16]) for (const wide of isTwoBitGpuType(type) && o.reduce === 'subgroup' ? [false, true] : [false]) {
    const x = Float32Array.from({ length: K }, () => (r() - 0.5) * 2), w = repackForGpu(type, randomBlocks(type, R * K, 500 + type)), rowWords = w.length / R / 4;
    const go: GgmlGemvOpts = { type, C: 1, mode: 'store', xf16: o.xf16, reduce: o.reduce, q2FastC1: wide }, grid = (n: number, m: GgmlGemvOpts) => ggmlGemvGrid(Math.ceil(n / ggmlGemvRowTile(m)));
    const wb = mk(w), xb = mk(o.xf16 ? new Uint16Array(Array.from(x, (v) => f32ToF16(v))) : x), all = mk(R * 4), par = (rows: number, dstOff: number, rowOff0: number) => mk(new Uint8Array(ggmlGemvParams({ rows, K, type, xStride: K, dstStride: rows, dstOff, rowOff0 })), U.UNIFORM);
    run([[ggmlGemvWgsl(go), [wb, xb, all, par(R, 0, 0)], grid(R, go)]]);
    const ids = Uint32Array.from({ length: R }, (_, i) => (i * 41 + 7) % R), full = await read(all, R);
    // the whole map in one dispatch, then the rows >= slice0 again through a buffer that starts at row slice0 (rowOff0 = -slice0)
    const hi = Uint32Array.from({ length: 20 }, (_, i) => slice0 + ((i * 7) % (R - slice0))), mb = mk(Uint32Array.from([...ids, ...hi])), go2 = { ...go, rowMap: true }, ws = mk(w.subarray(slice0 * rowWords * 4));
    const both = mk((R + 24) * 4);
    run([[ggmlGemvWgsl(go2), [wb, xb, both, par(R, 0, 0), mb], grid(R, go2)], [ggmlGemvWgsl(go2), [ws, xb, both, par(20, R, (-slice0) >>> 0), mb], grid(20, go2)]]);
    const got = await read(both, R + 24); let bad = 0;
    for (let i = 0; i < R; i++) if (got[i] !== full[ids[i]]) bad++;
    for (let i = 0; i < 20; i++) if (got[R + i] !== full[hi[i]]) bad++;
    for (let i = R + 20; i < R + 24; i++) if (got[i] !== 0) bad++;
    out.push({ kernel: 'gemv-map', type: gpuQuant(type).name, mode: wide ? 'store wide' : 'store', C: 1, maxRel: 0, ok: bad === 0, bitDiff: bad });
  }
  for (const b of live) b.destroy();
  return out;
}
