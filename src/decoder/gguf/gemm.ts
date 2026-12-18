// SPDX-License-Identifier: Apache-2.0
// Tiled prefill GEMM over GGML blocks: Y[T, rows] (+)= X[T, K] . W^T with W read straight from the GPU copy of a GGUF tensor
// (Q1_0, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16, F32; layout in dequant.ts). The GEMV kernels in wgsl.ts decode every weight once per
// 8 tokens; this kernel decodes it once per BM tokens and keeps the decoded tile in workgroup memory, which is what a long prompt needs.
//
// Tiling: 256 invocations as a 16 x 16 grid; a workgroup owns BM tokens x BN output rows, each invocation (TM = BM / 16) x (TN = BN / 16)
// outputs (token ty + 16 i, row tx + 16 j). K advances one 32-weight unit per step (one sub-block of a K-quant, one block of Q4_0 / Q5_0 /
// Q8_0, 32 weights of F16 / F32): every invocation decodes BN * 8 / 256 four-weight groups of the weight tile through the same
// uScale / uCodes functions the GEMV uses (so the formulas are shared), stages BM * 8 / 256 activation groups, then all 256 accumulate.
// Accumulation is f32. mode 'swiglu' stages gate rows r and up rows r side by side and writes silu(g) * u.
//
// Tiers (the kernel uses no subgroup operation, so fast-sg32-f16 and portable-wg-f16 run the same text):
//   f16 tiers  (xf16)  64 x 64 tile, tile values staged as f16:   13,824 B workgroup memory at most (swiglu); a chunk of <= 32 tokens (`short`)
//                      takes a 32 x 64 tile instead (11,520 B at most), so a short turn does not pay for 64 token rows
//   f32 tier   (!xf16) 32 x 32 tile (swiglu) or 64 x 32 (store, add), values staged as f32: 13,824 B           (core WebGPU 1.0: no `enable f16`)
// Both are below the 16,384 B the specification guarantees. The weight tile is rounded to f16 on the f16 tiers (the same class of rounding as
// the engine's g32 prefill GEMM); the f32 tier keeps f32 end to end.
import { gpuQuant } from './dequant';
import { typeFns, type GgmlMode } from './wgsl';

export interface GgmlGemmOpts {
  type: number;
  /** swiglu only: GGML type of the up matrix when it differs from `type`. */
  type2?: number;
  mode: GgmlMode;
  /** f16 activations and an f16 tile (fast-sg32-f16, portable-wg-f16) or f32 (portable-wg-f32). */
  xf16: boolean;
  /** swiglu only: write the SwiGLU output as f16 (needs xf16). */
  out16?: boolean;
  /** Benchmark only: override the tokens x rows tile (multiples of 16; the grid must use the same tile). */
  tile?: { BM: number; BN: number };
  /**
   * A chunk of at most GGML_GEMM_SHORT_T tokens on an f16 tier: the 32 x 64 tile (ggmlGemmTile with T). The 64 x 64 tile costs the same for 2 tokens as for 64,
   * so a short follow-up turn or suffix pays for 64 token rows; the 32 x 64 tile measured 1.7x faster at 9 to 32 tokens on Apple M1 (Fable audit, section 1.2).
   */
  short?: boolean;
}

/** Most tokens of a chunk that takes the short (32 x 64) tile on the f16 tiers. */
export const GGML_GEMM_SHORT_T = 32;

/** Tokens x rows per workgroup. The f32 tier uses 64 x 32 for store and add (13,824 B, measured 17% faster than 32 x 32 on Apple M1 at the 64 token prefill chunk) and 32 x 32 for swiglu (64 x 32 would need 18,432 B). */
export function ggmlGemmTile(xf16: boolean, mode: GgmlMode = 'swiglu', short = false): { BM: number; BN: number } { return xf16 ? { BM: short ? 32 : 64, BN: 64 } : mode === 'swiglu' ? { BM: 32, BN: 32 } : { BM: 64, BN: 32 }; }
/** Whether a chunk of T tokens takes the short tile (f16 tiers only; the f32 tier keeps its tiles). */
export const ggmlGemmShort = (xf16: boolean, T: number): boolean => xf16 && T <= GGML_GEMM_SHORT_T;

const WS4 = 9; // staged row stride in vec4 (32 weights + 4 pad)

/** Workgroup memory of the kernel in bytes. */
export function ggmlGemmSharedBytes(o: Pick<GgmlGemmOpts, 'mode' | 'xf16' | 'short'>): number {
  const { BM, BN } = ggmlGemmTile(o.xf16, o.mode, o.short), el = (o.xf16 ? 8 : 16) * WS4;
  return (BN * (o.mode === 'swiglu' ? 2 : 1) + BM) * el;
}

export function ggmlGemmName(o: GgmlGemmOpts): string {
  return `ggml-gemm-${gpuQuant(o.type).name}${o.type2 !== undefined && o.type2 !== o.type ? '+' + gpuQuant(o.type2).name : ''}-${o.mode}${o.xf16 ? '-x16' : '-x32'}${o.out16 ? '-o16' : ''}${o.short && o.xf16 ? '-t32' : ''}`;
}

/** Bindings: 0 w (gate), [1 w2 (up), swiglu only], then x (T rows of K), dst, params (ggmlGemvParams with `T`). */
export function ggmlGemmWgsl(o: GgmlGemmOpts): string {
  if (o.out16 && !o.xf16) throw Error('ggml gemm: an f16 output needs f16 activations (shader-f16)');
  if (o.out16 && o.mode !== 'swiglu') throw Error('ggml gemm: out16 is the swiglu output only');
  const sw = o.mode === 'swiglu';
  const { BM, BN } = o.tile ?? ggmlGemmTile(o.xf16, o.mode, o.short), TM = BM / 16, TN = BN / 16;
  const sT = o.xf16 ? 'f16' : 'f32';
  const WL = (BN * 8) / 256, XL = (BM * 8) / 256, NS = sw ? 2 : 1;
  const L: string[] = [];
  if (o.xf16) L.push('enable f16;');
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, T: u32, p10: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<vec4<${sT}>>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push(`@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(`var<workgroup> ws: array<vec4<${sT}>, ${NS * BN * WS4}>;`);
  L.push(`var<workgroup> xs: array<vec4<${sT}>, ${BM * WS4}>;`);
  L.push(typeFns(o.type, '', 'wq'));
  if (sw) L.push(typeFns(o.type2 ?? o.type, 'U', 'wq2'));
  L.push('@compute @workgroup_size(256)');
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {');
  L.push('  let tx = t & 15u; let ty = t >> 4u;');
  L.push(`  let row0 = wid.x * ${BN}u; let tok0 = wid.y * ${BM}u;`);
  const acc: string[] = [];
  for (let i = 0; i < TM; i++) for (let j = 0; j < TN; j++) { acc.push(`a${i}_${j}`); L.push(`  var a${i}_${j} = 0.0;`); if (sw) { acc.push(`u${i}_${j}`); L.push(`  var u${i}_${j} = 0.0;`); } }
  L.push('  for (var u = 0u; u < params.units; u = u + 1u) {');
  L.push('    let j = unitSub(u);');
  if (sw) L.push('    let jU = unitSubU(u);');
  for (let s = 0; s < WL; s++) {
    L.push(`    { let idx = t + ${256 * s}u; let lr = idx >> 3u; let w = idx & 7u;`);
    L.push('      let rr = min(row0 + lr, params.rows - 1u);');
    L.push('      let ub = (rr + params.rowOff0) * params.rowWords + unitWord(u);');
    L.push('      let sc = uScale(ub, j);');
    L.push(`      ws[lr * ${WS4}u + w] = vec4<${sT}>(uCodes(ub, j, w) * select(sc.x, sc.y, w >= 4u) - sc.z);`);
    if (sw) {
      L.push('      let ubU = (rr + params.rowOff1) * params.rowWords2 + unitWordU(u);');
      L.push('      let scU = uScaleU(ubU, jU);');
      L.push(`      ws[(${BN}u + lr) * ${WS4}u + w] = vec4<${sT}>(uCodesU(ubU, jU, w) * select(scU.x, scU.y, w >= 4u) - scU.z);`);
    }
    L.push('    }');
  }
  for (let s = 0; s < XL; s++) {
    L.push(`    { let idx = t + ${256 * s}u; let lt = idx >> 3u; let tk = tok0 + lt; let c4 = idx & 7u;`);
    L.push(`      var xv = vec4<${sT}>(${o.xf16 ? '0.0h' : '0.0'});`);
    L.push('      if (tk < params.T) { xv = x[tk * params.xStride4 + u * 8u + c4]; }');
    L.push(`      xs[lt * ${WS4}u + c4] = xv; }`);
  }
  L.push('    workgroupBarrier();');
  L.push('    for (var k = 0u; k < 8u; k = k + 1u) {');
  for (let i = 0; i < TM; i++) L.push(`      let x${i} = vec4<f32>(xs[(ty + ${16 * i}u) * ${WS4}u + k]);`);
  for (let j = 0; j < TN; j++) {
    L.push(`      let w${j} = vec4<f32>(ws[(tx + ${16 * j}u) * ${WS4}u + k]);`);
    if (sw) L.push(`      let v${j} = vec4<f32>(ws[(${BN}u + tx + ${16 * j}u) * ${WS4}u + k]);`);
  }
  for (let i = 0; i < TM; i++) for (let j = 0; j < TN; j++) {
    L.push(`      a${i}_${j} = a${i}_${j} + dot(x${i}, w${j});`);
    if (sw) L.push(`      u${i}_${j} = u${i}_${j} + dot(x${i}, v${j});`);
  }
  L.push('    }');
  L.push('    workgroupBarrier();');
  L.push('  }');
  for (let i = 0; i < TM; i++) for (let j = 0; j < TN; j++) {
    L.push(`  { let tk = tok0 + ty + ${16 * i}u; let r = row0 + tx + ${16 * j}u;`);
    L.push(`    if (tk < params.T && r < params.rows) {`);
    const at = 'dst[tk * params.dstStride + params.dstOff + r]';
    if (o.mode === 'store') L.push(`      ${at} = a${i}_${j};`);
    else if (o.mode === 'add') L.push(`      ${at} = ${at} + a${i}_${j};`);
    else { const e = `a${i}_${j} / (1.0 + exp(-a${i}_${j})) * u${i}_${j}`; L.push(`      ${at} = ${o.out16 ? `f16(${e})` : e};`); }
    L.push('    } }');
  }
  L.push('}');
  return L.join('\n');
}

/** Workgroup grid: output-row tiles x token tiles. */
export function ggmlGemmGrid(rows: number, T: number, xf16: boolean, mode: GgmlMode = 'swiglu', tile?: { BM: number; BN: number }, short = false): [number, number, number] {
  const { BM, BN } = tile ?? ggmlGemmTile(xf16, mode, short);
  return [Math.ceil(rows / BN), Math.ceil(T / BM), 1];
}

