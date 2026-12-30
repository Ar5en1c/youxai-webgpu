// SPDX-License-Identifier: Apache-2.0
// Prefill GEMM with f16 activations and group-32 4-bit weights: Y[T, rows] (+)= X16[T, K] . W^T.
// For models without int8-calibrated activations (every non-QAT model): the activations are cast to
// f16 once per matmul input (with the RMSNorm folded into the cast when the input is a norm site),
// and the weights are dequantized group by group into workgroup memory.
//
// Tiling: BM tokens x BN output rows per workgroup, 256 threads as a 16 x 16 grid, each thread owning
// TM x TN outputs (rows tx + 16 j, tokens ty + 16 i, interleaved so neighbouring threads read
// neighbouring shared rows). K advances one 32-wide group per step: the X tile is staged as f16, the
// W tile as dequantized f32 ((code - 8) * scale), and the products accumulate in f32.
// mode 'swiglu' stages gate rows r and up rows r + numRows together and writes silu(g) * u.
import type { GemvMode } from './gemv';
import { blkWgsl, blkName, blkDispatch, type BlkOpts } from './gemmBlk';

// Prefill lane (Nov 15 2026): `blk` routes the GEMM to the register-blocked kernel in gemmBlk.ts (same
// bindings and params), so the engine picks it up through GEMM_DEFAULT with no engine change.
type BlkGeom = Omit<BlkOpts, 'mode' | 'out16'>;
/**
 * Blocked-GEMM presets per mode, M1 picks from kbench (prefill-decoder/kbench/out/r4, r5):
 *  'exact': dot4 chains, bit-identical to the 4x4 f16 tile below on every output (0 mismatches in
 *           kbench at all four Qwen3 shapes, 256 and 1,024 tokens); 8-17% faster per GEMM.
 *  'fast':  one FMA chain per output along k; 16-22% faster, not bit-identical (f32 rounding class).
 */
export const BLK_PRESETS: Record<'exact' | 'fast' | 'hmul', { swiglu: BlkGeom; other: BlkGeom }> = {
  exact: { swiglu: { RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4, d4: true }, other: { RQ: 2, TQ: 2, NX: 8, NY: 8, U: 4, d4: true } },
  fast: { swiglu: { RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4 }, other: { RQ: 1, TQ: 2, NX: 16, NY: 8 } },
  // Wave 10E (opt-in, M1 pick): the exact preset's tiles with f16 products widened into the f32 sums. On the M1 under Chrome 158 its outputs
  // are bit-identical to 'fast' (the compiler contracts the f16 product into an f32 fma), and it is 5% faster than 'exact' and 2% faster than
  // 'fast' on the Qwen3.5-2B L16 prefill (1,520 against 1,596 and 1,555 ms). Not bit-identical to 'exact'.
  hmul: { swiglu: { RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4, hmul: true }, other: { RQ: 2, TQ: 2, NX: 8, NY: 8, U: 4, hmul: true } },
};
/** One blocked-GEMM geometry for the swiglu GEMM and one for every other mode (their register and workgroup memory budgets differ). */
export type BlkPerMode = { swiglu: BlkGeom; other: BlkGeom };
export interface GemmOpts { blk?: 'exact' | 'fast' | 'hmul' | BlkGeom | BlkPerMode | false; TM: number; TN: number; mode: GemvMode; norm: boolean; xs32?: boolean; pf?: boolean; wfmt?: 'f32' | 'f16' | 'code'; hdot?: boolean; diag?: 'nocompute' | 'nostage'; out16?: boolean; w8?: boolean }
// M1 pick from kbench-g32 out/gemm3-out.json (f16 weight tile: qkv 3.59 ms vs 4.08 for the f32 tile at 256 tokens).
// Prefill lane, Nov 15: the blocked kernel (gemmBlk.ts) in its bit-identical preset is the default;
// blk: false restores the 4x4 tile, blk: 'fast' takes the faster non-bit-identical chains.
export const GEMM_DEFAULT: GemmOpts = { TM: 4, TN: 4, mode: 'store', norm: false, wfmt: 'f16', blk: 'exact' };

const asBlk = (o: GemmOpts): BlkOpts => {
  const slot = o.mode === 'swiglu' ? 'swiglu' : 'other';
  const b = typeof o.blk === 'string' ? BLK_PRESETS[o.blk][slot] : (o.blk && 'swiglu' in o.blk ? o.blk[slot] : (o.blk as BlkGeom));
  return { ...b, mode: o.mode, out16: o.out16, w8: o.w8 };
};

export function gemmName(o: GemmOpts): string { if (o.blk) return blkName(asBlk(o)); return `g32-gemm-${o.mode}-m${o.TM}n${o.TN}${o.xs32 ? '-xs32' : ''}${o.pf ? '-pf' : ''}${o.wfmt && o.wfmt !== 'f32' ? '-w' + o.wfmt : ''}${o.hdot ? '-hdot' : ''}${o.diag ? '-' + o.diag : ''}${o.out16 ? '-o16' : ''}`; }

const PAD_W = 4;   // f32 pad per staged weight row (32 + 4)

export function gemmWgsl(o: GemmOpts, f16 = true): string {
  if (o.blk) return blkWgsl(asBlk(o), f16);
  const { TM, TN, mode } = o;
  const xs32 = !!o.xs32, pf = !!o.pf, wfmt = o.wfmt ?? 'f32', hdot = !!o.hdot;
  if (hdot && (xs32 || wfmt === 'f32')) throw Error('gemm: hdot needs f16 x and f16 w');
  const wT = wfmt === 'f32' ? 'vec4<f32>' : 'vec4<f16>';
  const BM = 16 * TM, BN = 16 * TN;
  const SW = mode === 'swiglu' ? 2 : 1;           // weight row sets
  const WR = BN * SW;                               // staged weight rows
  const WS = 32 + PAD_W, XS = xs32 ? 36 : 40;
  const WL = Math.ceil((WR * 4) / 256), XL = Math.ceil((BM * 8) / 256); // loads per thread per stage
  const ii = Array.from({ length: TM }, (_, i) => i), jj = Array.from({ length: TN * SW }, (_, j) => j);
  const L: string[] = [];
  L.push('enable f16;');
  L.push('struct P { numRows: u32, K: u32, T: u32, nGroups: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<vec4<u32>>;');
  L.push('@group(0) @binding(1) var<storage, read> sc: array<u32>;');
  L.push('@group(0) @binding(2) var<storage, read> x: array<vec4<f16>>;');
  if (o.out16 && mode === 'add') throw Error('gemm: add mode accumulates into the f32 residual');
  L.push(`@group(0) @binding(3) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push('@group(0) @binding(4) var<uniform> params: P;');
  L.push(`var<workgroup> ws: array<${wT}, ${(WR * WS) / 4}>;`);
  if (wfmt === 'code') L.push(`var<workgroup> ss: array<f32, ${WR}>;`);
  L.push(`var<workgroup> xs: array<${xs32 ? 'vec4<f32>' : 'vec4<f16>'}, ${(BM * XS) / 4}>;`);
  L.push(`fn scaleAt(i: u32) -> f32 { let p = unpack2x16float(sc[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }`);
  L.push('@compute @workgroup_size(256)');
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {');
  L.push('  let tx = t & 15u; let ty = t >> 4u;');
  L.push(`  let row0 = wid.x * ${BN}u; let tok0 = wid.y * ${BM}u;`);
  for (const i of ii) for (const j of jj) L.push(`  var a${i}_${j} = 0.0;`);
  if (wfmt === 'code') for (const i of ii) for (const j of jj) L.push(`  var p${i}_${j} = 0.0;`);
  // Per-thread staging registers.
  for (let s = 0; s < WL; s++) L.push(`  var rw${s} = 0u; var rs${s} = 0.0;`);
  for (let s = 0; s < XL; s++) L.push(`  var rx${s} = vec4<f16>(0.0h);`);
  const loadStage = (g: string) => {
    const out: string[] = [];
    for (let s = 0; s < WL; s++) {
      out.push(`  { let idx = t + ${256 * s}u; let lr = min(idx >> 2u, ${WR - 1}u);`);
      if (SW === 2) out.push(`    let gr = select(row0 + lr, row0 + lr - ${BN}u + params.numRows, lr >= ${BN}u);`);
      else out.push('    let gr = row0 + lr;');
      out.push(`    let rr = min(gr, ${SW === 2 ? '2u * params.numRows' : 'params.numRows'} - 1u);`);
      out.push(`    rw${s} = wq[rr * params.nGroups + ${g}][idx & 3u]; rs${s} = scaleAt(rr * params.nGroups + ${g}); }`);
    }
    for (let s = 0; s < XL; s++) {
      out.push(`  { let idx = t + ${256 * s}u; let tk = tok0 + (idx >> 3u);`);
      out.push(`    rx${s} = vec4<f16>(0.0h); if (tk < params.T && idx < ${BM * 8}u) { rx${s} = x[(tk * params.K + ${g} * 32u) / 4u + (idx & 7u)]; } }`);
    }
    return out.join('\n');
  };
  const storeStage = () => {
    const out: string[] = [];
    for (let s = 0; s < WL; s++) {
      out.push(`  { let idx = t + ${256 * s}u; if (idx < ${WR * 4}u) { let lr = idx >> 2u; let wd = idx & 3u; let w = rw${s};`);
      const sm = wfmt === 'code' ? '' : ' * rs' + s;
      out.push('    let lo = (vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)) - vec4<f32>(8.0))' + sm + ';');
      out.push('    let hi = (vec4<f32>((vec4<u32>(w) >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(15u)) - vec4<f32>(8.0))' + sm + ';');
      out.push(`    ws[(lr * ${WS}u + wd * 8u) / 4u] = ${wT}(lo); ws[(lr * ${WS}u + wd * 8u) / 4u + 1u] = ${wT}(hi);`);
      if (wfmt === 'code') out.push(`    if (wd == 0u) { ss[lr] = rs${s}; }`);
      out.push('  } }');
    }
    for (let s = 0; s < XL; s++) {
      out.push(`  { let idx = t + ${256 * s}u; if (idx < ${BM * 8}u) { xs[((idx >> 3u) * ${XS}u) / 4u + (idx & 7u)] = ${xs32 ? `vec4<f32>(rx${s})` : `rx${s}`}; } }`);
    }
    return out.join('\n');
  };
  if (pf) L.push(loadStage('0u'));
  L.push('  for (var g = 0u; g < params.nGroups; g = g + 1u) {');
  if (o.diag === 'nostage') L.push('  if (g == 0u) {');
  if (!pf) L.push(loadStage('g'));
  L.push(storeStage());
  if (o.diag === 'nostage') L.push('  }');
  L.push('    workgroupBarrier();');
  if (pf) L.push(`    if (g + 1u < params.nGroups) {\n${loadStage('(g + 1u)')}\n    }`);
  L.push(`    for (var k = 0u; k < ${o.diag === 'nocompute' ? '1u' : '8u'}; k = k + 1u) {`);
  for (const i of ii) L.push(`      let x${i} = ${xs32 || hdot ? '' : 'vec4<f32>('}xs[((ty + ${16 * i}u) * ${XS}u) / 4u + k]${xs32 || hdot ? '' : ')'};`);
  for (const j of jj) {
    const lr = j < TN ? `tx + ${16 * j}u` : `tx + ${16 * (j - TN) + BN}u`;
    const raw = `ws[((${lr}) * ${WS}u) / 4u + k]`;
    L.push(`      let w${j} = ${hdot || wfmt === 'f32' ? raw : `vec4<f32>(${raw})`};`);
  }
  const acc = wfmt === 'code' ? 'p' : 'a';
  for (const i of ii) for (const j of jj) L.push(`      ${acc}${i}_${j} = ${acc}${i}_${j} + ${hdot ? `f32(dot(x${i}, w${j}))` : `dot(x${i}, w${j})`};`);
  L.push('    }');
  if (wfmt === 'code') {
    for (const j of jj) {
      const lr = j < TN ? `tx + ${16 * j}u` : `tx + ${16 * (j - TN) + BN}u`;
      L.push(`    let s${j} = ss[${lr}];`);
    }
    for (const i of ii) for (const j of jj) L.push(`    a${i}_${j} = a${i}_${j} + p${i}_${j} * s${j}; p${i}_${j} = 0.0;`);
  }
  L.push('    workgroupBarrier();');
  L.push('  }');
  for (const i of ii) for (let j = 0; j < TN; j++) {
    L.push(`  { let tk = tok0 + ty + ${16 * i}u; let r = row0 + tx + ${16 * j}u;`);
    L.push('    if (tk < params.T && r < params.numRows) {');
    const at = 'dst[tk * params.numRows + r]';
    const cv = (e: string) => (o.out16 ? `f16(${e})` : e);
    if (mode === 'store') L.push(`      ${at} = ${cv(`a${i}_${j}`)};`);
    else if (mode === 'add') L.push(`      ${at} = ${at} + a${i}_${j};`);
    else L.push(`      let gt = a${i}_${j}; ${at} = ${cv(`gt / (1.0 + exp(-gt)) * a${i}_${j + TN}`)};`);
    L.push('    } }');
  }
  L.push('}');
  return L.join('\n');
}

export function gemmDispatch(o: GemmOpts, rows: number, T: number): [number, number, number] {
  if (o.blk) return blkDispatch(asBlk(o), rows, T);
  return [Math.ceil(rows / (16 * o.TN)), Math.ceil(T / (16 * o.TM)), 1];
}

export function gemmParams(rows: number, K: number, T: number): ArrayBuffer {
  return new Uint32Array([rows, K, T, K / 32, 0, 0, 0, 0]).buffer;
}

/** Cast T rows of K f32 to f16 (default) or f32, optionally through RMSNorm with weight nw. One workgroup per row. */
export function CAST_F16_WGSL(norm: boolean, f16 = true, sg = false): string {
  const useSg = norm && sg;
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}${useSg ? 'enable subgroups;\n' : ''}struct P { K: u32, T: u32, eps: f32, p0: u32 }
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> y: array<${f16 ? 'vec4<f16>' : 'vec4<f32>'}>;
@group(0) @binding(2) var<uniform> params: P;
${norm ? '@group(0) @binding(3) var<storage, read> nw: array<vec4<f32>>;' : ''}
var<workgroup> red: array<f32, ${useSg ? 8 : 256}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = params.K / 4u; let base = wid.x * n;
  var rn = 1.0;
  ${norm ? (useSg ? `var ss = 0.0;
  for (var i = t; i < n; i = i + 256u) { let v = x[base + i]; ss = ss + dot(v, v); }
  let ws = subgroupAdd(ss);
  if ((t & 31u) == 0u) { red[t >> 5u] = ws; }
  workgroupBarrier();
  rn = inverseSqrt(((red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7])) / f32(params.K) + params.eps);` : `var ss = 0.0;
  for (var i = t; i < n; i = i + 256u) { let v = x[base + i]; ss = ss + dot(v, v); }
  red[t] = ss;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) { if (t < s) { red[t] = red[t] + red[t + s]; } workgroupBarrier(); }
  rn = inverseSqrt(red[0] / f32(params.K) + params.eps);`) : ''}
  for (var i = t; i < n; i = i + 256u) { let outv = x[base + i] * rn${norm ? ' * nw[i]' : ''}; y[base + i] = ${f16 ? 'vec4<f16>(outv)' : 'outv'}; }
}
`;
}
