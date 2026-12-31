// SPDX-License-Identifier: Apache-2.0
// GPU known-answer test for the LoRA kernels (lora.ts), run live on all three tiers: the stacked A pass and the fused B pass over a TWO module site for T = 1 and T = 13 (a token tail that is not a whole
// tile) and ranks 8 and 30 (not a multiple of the 4 rank tile), the f16 and the f32 weight formats, non-zero dstOff / dstStride (slices written into the middle of a fused row), the two destination
// (gate | up) B pass, and the split SwiGLU silu-mul.
// Reference: f64 CPU math over the same rounded operands (f16-rounded weights and activations on the f16 tiers).
// The fused decode epilogue (GgmlGemvOpts.lora): for Q2_0 / PQ2_0 (the R-row fast kernel), Q1_0 (its fast kernel at C = 1) and Q4_0 / Q4_K (the generic kernel), store / add /
// swiglu, C = 1 and 3, a two module site with non-zero module and GEMV row offsets: the fused GEMV must equal the two-pass path it replaces run on the same GPU (base GEMV
// then the B pass; for swiglu the gate and up store GEMVs, the two destination B pass and silu-mul) to max abs 1e-6 (relative to the output scale), and the f64 reference.
import { loraDownWgsl, loraUpWgsl, loraSiluMulWgsl, loraDownParams, loraUpParams, loraDownGrid, loraUpGrid, loraTm, loraRj, buildLoraSitePack, packLoraWeights, type LoraPair } from '../lora';
import { f16ToF32, f32ToF16, dequantTensor, repackForGpu, GPU_QUANTS } from './dequant';
import { GGML } from './reader';
import { ggmlGemvWgsl, ggmlGemvGrid, ggmlGemvRowTile, ggmlGemvParams, ggmlLoraTable, type GgmlMode, type GgmlReduce } from './wgsl';
import { randomBlocks } from './selftest';

export interface LoraSelfTestRow { kernel: string; T: number; r: number; rows: number; K: number; dstOff: number; f16: boolean; maxRel: number; ok: boolean;
  /** fused epilogue rows: GGML type, GEMV mode, and the max abs difference from the two-pass path on the same GPU, relative to the largest output. */
  type?: string; mode?: string; maxAbsVsTwoPass?: number }

function rng(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

/** `f16`: the tier holds f16 activations and f16 adapter weights (fast-sg32-f16, portable-wg-f16); false is portable-wg-f32. `reduce`: the GEMV reduction of the tier for the fused
 *  epilogue cases ('subgroup' needs a device with the subgroups feature; default 'workgroup'). */
export async function verifyLoraKernels(device: GPUDevice, o: { f16: boolean; tol?: number; reduce?: GgmlReduce }): Promise<LoraSelfTestRow[]> {
  const f16 = o.f16, tol = o.tol ?? (f16 ? 2e-4 : 1e-5), reduce: GgmlReduce = o.reduce ?? 'workgroup';
  const rows: LoraSelfTestRow[] = [];
  const live: GPUBuffer[] = [];
  const mk = (bytes: Uint8Array, usage: number): GPUBuffer => {
    const size = Math.max(16, Math.ceil(bytes.length / 4) * 4);
    const b = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    live.push(b);
    const padded = new Uint8Array(size); padded.set(bytes);
    device.queue.writeBuffer(b, 0, padded);
    return b;
  };
  const read = async (b: GPUBuffer, n: number): Promise<Float32Array> => {
    const rb = device.createBuffer({ size: Math.ceil(n * 4 / 4) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, rb, 0, n * 4); device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy();
    return out;
  };
  const pipe = (code: string) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const bg = (p: GPUComputePipeline, bufs: GPUBuffer[]) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
  const run = (p: GPUComputePipeline, bufs: GPUBuffer[], grid: [number, number, number]) => {
    const enc = device.createCommandEncoder(); const pass = enc.beginComputePass();
    pass.setPipeline(p); pass.setBindGroup(0, bg(p, bufs)); pass.dispatchWorkgroups(...grid); pass.end();
    device.queue.submit([enc.finish()]);
  };
  const rnd = rng(20260101);
  const rf = (n: number, s: number) => Float32Array.from({ length: n }, () => (rnd() - 0.5) * 2 * s);
  const rnd16 = (v: Float32Array) => (f16 ? v.map((x) => f16ToF32(f32ToF16(x))) : v);
  try {
    for (const T of [1, 13]) for (const r of [8, 30]) {
      const tm = loraTm(T), rj = loraRj(T), down = pipe(loraDownWgsl({ f16, tm, rj })), up = pipe(loraUpWgsl({ f16, tm, nd: 1 })), up2 = pipe(loraUpWgsl({ f16, tm, nd: 2 }));
      const K = 300, rowsA = 70, rowsB = 41, offA = 33, offB = 110, dstStride = 200, sA = 0.5, sB = -0.75, R = 2 * r;
      const mkPair = (outDim: number, scale: number): LoraPair => ({ r, inDim: K, outDim, scale, A: rnd16(rf(r * K, 0.3)), B: rnd16(rf(outDim * r, 0.3)) });
      const pA = mkPair(rowsA, sA), pB = mkPair(rowsB, sB), x = rnd16(rf(T * K, 1.5)), y0 = rf(T * dstStride, 1), z0 = rf(T * dstStride, 1);
      const pack = buildLoraSitePack([{ p: pA, dstOff: offA }, { p: pB, dstOff: offB }]), pack2 = buildLoraSitePack([{ p: pA, dstOff: offA, sel: 0 }, { p: pB, dstOff: offB, sel: 1 }]);
      // reference in f64 over the rounded operands: h = [A_A; A_B] x, then each module adds scale * B h_module at its own dstOff
      const hRef = new Float64Array(T * R);
      for (let t = 0; t < T; t++) for (let j = 0; j < R; j++) { let a = 0; for (let k = 0; k < K; k++) a += pack.A[j * K + k] * x[t * K + k]; hRef[t * R + j] = a; }
      const want = new Float64Array(y0), wantY = new Float64Array(y0), wantZ = new Float64Array(z0);
      for (let t = 0; t < T; t++) for (const [pp, off, hO, dstTwo] of [[pA, offA, 0, wantY], [pB, offB, r, wantZ]] as const) for (let oo = 0; oo < pp.outDim; oo++) {
        let a = 0; for (let j = 0; j < r; j++) a += pp.B[oo * r + j] * hRef[t * R + hO + j];
        want[t * dstStride + off + oo] += pp.scale * a;          // one destination: both modules land in y
        dstTwo[t * dstStride + off + oo] += pp.scale * a;        // two destinations: module A into y, module B into y2
      }
      const xBytes = f16 ? (() => { const w = new Uint16Array(Math.ceil(x.length / 2) * 2); for (let i = 0; i < x.length; i++) w[i] = f32ToF16(x[i]); return new Uint8Array(w.buffer); })() : new Uint8Array(x.buffer);
      const bA = mk(packLoraWeights(pack.A, f16), GPUBufferUsage.STORAGE), bB = mk(packLoraWeights(pack.Bt, f16), GPUBufferUsage.STORAGE), bx = mk(xBytes, GPUBufferUsage.STORAGE), btab = mk(new Uint8Array(pack.table.buffer), GPUBufferUsage.STORAGE);
      const bh = mk(new Uint8Array(T * R * 4), GPUBufferUsage.STORAGE), by = mk(new Uint8Array(y0.buffer), GPUBufferUsage.STORAGE);
      const u1 = mk(new Uint8Array(loraDownParams(K, R, T, K)), GPUBufferUsage.UNIFORM), u2 = mk(new Uint8Array(loraUpParams(T, dstStride, 2, R)), GPUBufferUsage.UNIFORM);
      run(down, [bA, bx, bh, u1], loraDownGrid(R, T, tm, rj));
      const gotH = await read(bh, T * R);
      let mH = 0; for (let i = 0; i < gotH.length; i++) mH = Math.max(mH, Math.abs(gotH[i] - hRef[i]) / Math.max(1, Math.abs(hRef[i])));
      rows.push({ kernel: 'lora-A', T, r: R, rows: R, K, dstOff: 0, f16, maxRel: mH, ok: mH <= tol });
      run(up, [bB, bh, by, btab, u2], loraUpGrid(pack.totalRows, T, tm));
      const got = await read(by, T * dstStride);
      let mY = 0;
      for (let i = 0; i < got.length; i++) mY = Math.max(mY, Math.abs(got[i] - want[i]) / Math.max(1, Math.abs(want[i])));
      // outside both slices of every row the output must be untouched
      let untouched = true;
      for (let t = 0; t < T; t++) for (let i = 0; i < dstStride; i++) { const inside = (i >= offA && i < offA + rowsA) || (i >= offB && i < offB + rowsB); if (!inside && got[t * dstStride + i] !== y0[t * dstStride + i]) untouched = false; }
      rows.push({ kernel: 'lora-B', T, r: R, rows: rowsA + rowsB, K, dstOff: offA, f16, maxRel: mY, ok: mY <= tol && untouched });
      // two destination variant (the split gate | up site): module A lands in y, module B in y2
      const bz = mk(new Uint8Array(z0.buffer), GPUBufferUsage.STORAGE), by2 = mk(new Uint8Array(y0.buffer), GPUBufferUsage.STORAGE), btab2 = mk(new Uint8Array(pack2.table.buffer), GPUBufferUsage.STORAGE);
      run(up2, [bB, bh, by2, bz, btab2, u2], loraUpGrid(pack2.totalRows, T, tm));
      const gotY = await read(by2, T * dstStride), gotZ = await read(bz, T * dstStride);
      let mD = 0;
      for (let i = 0; i < gotY.length; i++) mD = Math.max(mD, Math.abs(gotY[i] - wantY[i]) / Math.max(1, Math.abs(wantY[i])), Math.abs(gotZ[i] - wantZ[i]) / Math.max(1, Math.abs(wantZ[i])));
      rows.push({ kernel: 'lora-B-2dst', T, r: R, rows: rowsA + rowsB, K, dstOff: offA, f16, maxRel: mD, ok: mD <= tol });
    }
    // split SwiGLU: h = silu(g) * u (g, u already carry their deltas)
    for (const T of [1, 16]) {
      const I = 333, g = rf(T * I, 3), u = rf(T * I, 2), n = T * I;
      const want = Float64Array.from(g, (a, i) => a / (1 + Math.exp(-a)) * u[i]);
      const sm = pipe(loraSiluMulWgsl(f16));
      const bg_ = mk(new Uint8Array(g.buffer), GPUBufferUsage.STORAGE), bu = mk(new Uint8Array(u.buffer), GPUBufferUsage.STORAGE);
      const bo = mk(new Uint8Array(Math.ceil(n * (f16 ? 2 : 4) / 4) * 4), GPUBufferUsage.STORAGE), un = mk(new Uint8Array(new Uint32Array([n, 0, 0, 0]).buffer), GPUBufferUsage.UNIFORM);
      run(sm, [bg_, bu, bo, un], [Math.ceil(n / 256), 1, 1]);
      let got: Float32Array;
      if (f16) {
        const rb = device.createBuffer({ size: Math.ceil(n * 2 / 4) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(bo, 0, rb, 0, Math.ceil(n * 2 / 4) * 4); device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const w = new Uint16Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy();
        got = Float32Array.from({ length: n }, (_, i) => f16ToF32(w[i]));
      } else got = await read(bo, n);
      let m = 0; for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(got[i] - want[i]) / Math.max(1, Math.abs(want[i])));
      rows.push({ kernel: 'lora-silumul', T, r: 0, rows: I, K: 0, dstOff: 0, f16, maxRel: m, ok: m <= (f16 ? 2e-3 : 1e-5) });
    }
    // fused decode epilogue against the two-pass path and the f64 reference
    const read16 = async (b: GPUBuffer, n: number): Promise<Float32Array> => {
      const bytes = Math.ceil(n * 2 / 4) * 4, rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, rb, 0, bytes); device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const w = new Uint16Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy();
      return Float32Array.from(w.subarray(0, n), (h) => f16ToF32(h));
    };
    const K = 512, NR = 37;
    for (const type of [GGML.Q2_0, GGML.PQ2_0, GGML.Q1_0, GGML.Q4_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.IQ4_XS]) for (const C of [1, 3]) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
      const sw = mode === 'swiglu', DO = sw ? 0 : 6, dstStride = sw ? NR : DO + NR + 3;
      const fileG = randomBlocks(type, NR * K, 31 + type * 3 + C), fileU = randomBlocks(type, NR * K, 57 + type * 5 + C);
      const wG = dequantTensor(type, fileG, NR * K), wU = dequantTensor(type, fileU, NR * K);
      const x = rnd16(rf(C * K, 1));
      // site modules: store / add carry two modules on GEMV rows 2..15 and 20..31 (site rows DO + those); swiglu a gate (sel 0) and an up (sel 1) module over every row
      const mods = sw ? [{ rows: NR, r: 8, off: 0, sel: 0, scale: 0.75 }, { rows: NR, r: 12, off: 0, sel: 1, scale: -0.5 }]
        : [{ rows: 14, r: 8, off: DO + 2, sel: 0, scale: 0.75 }, { rows: 12, r: 30, off: DO + 20, sel: 0, scale: -0.5 }];
      const pairs = mods.map((m) => ({ p: { r: m.r, inDim: K, outDim: m.rows, scale: m.scale, A: rnd16(rf(m.r * K, 0.05)), B: rnd16(rf(m.rows * m.r, 0.05)) } as LoraPair, dstOff: m.off, sel: m.sel }));
      const pack = buildLoraSitePack(pairs), R = pack.R, tm = loraTm(C), rj = loraRj(C);
      const xBytes = f16 ? (() => { const w = new Uint16Array(Math.ceil(x.length / 2) * 2); for (let i = 0; i < x.length; i++) w[i] = f32ToF16(x[i]); return new Uint8Array(w.buffer); })() : new Uint8Array(x.buffer);
      const bG = mk(repackForGpu(type, fileG), GPUBufferUsage.STORAGE), bU = mk(repackForGpu(type, fileU), GPUBufferUsage.STORAGE), bx = mk(xBytes, GPUBufferUsage.STORAGE);
      const bA = mk(packLoraWeights(pack.A, f16), GPUBufferUsage.STORAGE), bB = mk(packLoraWeights(pack.Bt, f16), GPUBufferUsage.STORAGE), btab = mk(new Uint8Array(pack.table.buffer), GPUBufferUsage.STORAGE);
      const bLt = mk(new Uint8Array(ggmlLoraTable(R, pack.nm, pack.table)), GPUBufferUsage.UNIFORM), bh = mk(new Uint8Array(C * R * 4), GPUBufferUsage.STORAGE);
      const out16 = sw && f16, nOut = C * dstStride, y0 = new Float32Array(nOut).fill(0.25);
      const mkDst = () => mk(out16 ? new Uint8Array(Math.ceil(nOut * 2 / 4) * 4) : new Uint8Array(y0.buffer.slice(0)), GPUBufferUsage.STORAGE);
      const base = { type, C, xf16: f16, reduce } as const;
      const uG = mk(new Uint8Array(ggmlGemvParams({ rows: NR, K, type, xStride: K, dstStride, dstOff: DO, rowOff0: 0, rowOff1: 0 })), GPUBufferUsage.UNIFORM);
      run(pipe(loraDownWgsl({ f16, tm, rj })), [bA, bx, bh, mk(new Uint8Array(loraDownParams(K, R, C, K)), GPUBufferUsage.UNIFORM)], loraDownGrid(R, C, tm, rj));
      // fused
      const fo = { ...base, mode, out16, lora: { nd: sw ? 2 : 1 } as const }, dF = mkDst();
      run(pipe(ggmlGemvWgsl(fo)), sw ? [bG, bU, bx, dF, uG, bB, bh, bLt] : [bG, bx, dF, uG, bB, bh, bLt], ggmlGemvGrid(Math.ceil(NR / ggmlGemvRowTile(fo))));
      // two-pass
      const dT = mkDst(), uUp = mk(new Uint8Array(loraUpParams(C, dstStride, pack.nm, R)), GPUBufferUsage.UNIFORM);
      if (!sw) {
        const bo = { ...base, mode };
        run(pipe(ggmlGemvWgsl(bo)), [bG, bx, dT, uG], ggmlGemvGrid(Math.ceil(NR / ggmlGemvRowTile(bo))));
        run(pipe(loraUpWgsl({ f16, tm, nd: 1 })), [bB, bh, dT, btab, uUp], loraUpGrid(pack.totalRows, C, tm));
      } else {
        const so = { ...base, mode: 'store' as GgmlMode }, gb = mk(new Uint8Array(nOut * 4), GPUBufferUsage.STORAGE), ub = mk(new Uint8Array(nOut * 4), GPUBufferUsage.STORAGE);
        run(pipe(ggmlGemvWgsl(so)), [bG, bx, gb, uG], ggmlGemvGrid(Math.ceil(NR / ggmlGemvRowTile(so))));
        run(pipe(ggmlGemvWgsl(so)), [bU, bx, ub, uG], ggmlGemvGrid(Math.ceil(NR / ggmlGemvRowTile(so))));
        run(pipe(loraUpWgsl({ f16, tm, nd: 2 })), [bB, bh, gb, ub, btab, uUp], loraUpGrid(pack.totalRows, C, tm));
        run(pipe(loraSiluMulWgsl(out16)), [gb, ub, dT, mk(new Uint8Array(new Uint32Array([nOut, 0, 0, 0]).buffer), GPUBufferUsage.UNIFORM)], [Math.ceil(nOut / 256), 1, 1]);
      }
      const gF = out16 ? await read16(dF, nOut) : await read(dF, nOut), gT = out16 ? await read16(dT, nOut) : await read(dT, nOut);
      // f64 reference: h = A x per column, base row dots from the CPU dequantizer, deltas added before the activation
      const want = Float64Array.from(y0);
      const dot = (w: Float32Array, row: number, c: number) => { let a = 0; for (let k = 0; k < K; k++) a += w[row * K + k] * x[c * K + k]; return a; };
      for (let c = 0; c < C; c++) {
        const h = new Float64Array(R);
        for (let j = 0; j < R; j++) { let a = 0; for (let k = 0; k < K; k++) a += pack.A[j * K + k] * x[c * K + k]; h[j] = a; }
        let hOff = 0;
        const delta = new Float64Array(2 * NR);   // [sel][GEMV row]
        for (const { p, dstOff, sel } of pairs) {
          for (let oo = 0; oo < p.outDim; oo++) { let a = 0; for (let j = 0; j < p.r; j++) a += p.B[oo * p.r + j] * h[hOff + j]; delta[sel * NR + dstOff - DO + oo] += p.scale * a; }
          hOff += p.r;
        }
        for (let rr = 0; rr < NR; rr++) {
          const at = c * dstStride + DO + rr;
          if (sw) { const g = dot(wG, rr, c) + delta[rr], u = dot(wU, rr, c) + delta[NR + rr]; want[at] = g / (1 + Math.exp(-g)) * u; }
          else want[at] = (mode === 'add' ? want[at] : 0) + dot(wG, rr, c) + delta[rr];
        }
      }
      let scale = 1e-9, mRef = 0, mTwo = 0;
      for (let i = 0; i < nOut; i++) scale = Math.max(scale, Math.abs(want[i]));
      for (let i = 0; i < nOut; i++) { mRef = Math.max(mRef, Math.abs(gF[i] - want[i])); mTwo = Math.max(mTwo, Math.abs(gF[i] - gT[i])); }
      // rows outside the GEMV's [DO, DO + NR) of every column are never written
      let untouched = true;
      if (!out16) for (let c = 0; c < C; c++) for (let i = 0; i < dstStride; i++) if ((i < DO || i >= DO + NR) && gF[c * dstStride + i] !== y0[c * dstStride + i]) untouched = false;
      const relRef = mRef / scale, relTwo = mTwo / scale;
      rows.push({ kernel: 'lora-fused', type: GPU_QUANTS[type].name, mode, T: C, r: R, rows: NR, K, dstOff: DO, f16, maxRel: relRef, maxAbsVsTwoPass: relTwo,
        ok: Number.isFinite(relRef) && relRef <= (f16 ? 2e-3 : 5e-5) && relTwo <= 1e-6 && untouched });
    }
  } finally { for (const b of live.splice(0)) b.destroy(); }
  return rows;
}
