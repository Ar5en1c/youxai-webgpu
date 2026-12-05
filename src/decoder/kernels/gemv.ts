// SPDX-License-Identifier: Apache-2.0
// Group-32 4-bit GEMV (decode) for the purrview-g32 format: W [rows, K] as u32 words of eight codes
// (code j at bits 4j), one f16 scale per 32 inputs, w = (code - 8) * scale. Written for this arm from
// the format in tools/export_g32.py; the lane layout follows the engine's per-row qgemv (32-lane
// virtual subgroups, R rows per subgroup, K dealt across lanes) and the q4f16_1 idea of one scale per
// 32 weights that MLC/WebLLM (Apache-2.0) uses.
//
// One lane owns whole groups: per iteration it loads one vec4<u32> (a group of 32 codes, 16 bytes),
// one scale, and the group's 32 activations, which all R rows of the subgroup share. The zero point is
// folded out per group: sum((c - 8) x) = sum(c x) - 8 sum(x), with sum(x) computed once per group and
// shared across rows and columns.
//
// Options:
//   C      columns (activation vectors) per dispatch: 1 for decode, 2..8 for verify, lanes and short
//          prefill tails. Each weight word is unpacked once and used by every column.
//   norm   fused RMSNorm prologue: every subgroup also accumulates sum(x^2) of its column, and the row
//          result is multiplied by 1/sqrt(mean + eps); the norm weight multiplies the activation on load.
//   mode   'store'  dst[c, row] = y
//          'add'    dst[c, row] += y (residual add; each row has exactly one owner, so this is race free)
//          'swiglu' rows r and r + numRows of W are gate and up; dst[c, r] = silu(gate) * up
// Reductions run in uniform control flow before one guarded store block (ENGINE-PLAN 5.5 rule 1), and
// the K loop bound is a runtime uniform (rule 2). Accumulation is f32 throughout.

import { wgReduce32, wgRedSlots, type ReduceMode } from './misc';

export type GemvMode = 'store' | 'add' | 'swiglu';
export interface GemvOpts { wg: number; R: number; C: number; norm: boolean; mode: GemvMode; xf16?: boolean; out16?: boolean; lowreg?: boolean }
export const GEMV_DEFAULT: Omit<GemvOpts, 'norm' | 'mode'> = { wg: 64, R: 4, C: 1 };

export function gemvName(o: GemvOpts): string {
  return `g32-gemv-${o.mode}${o.norm ? '-norm' : ''}${o.xf16 ? '-x16' : ''}${o.out16 ? '-o16' : ''}${o.lowreg ? '-lr' : ''}-c${o.C}-w${o.wg}r${o.R}`;
}

export function gemvRowsPerWg(o: GemvOpts): number { return (o.wg / 32) * o.R; }

// reduce 'workgroup' (portable fallback): the lane sums go through workgroup memory (misc.ts wgReduce32,
// one tree per value, in batches that fit 8 KiB) instead of subgroupAdd; everything else, including the
// accumulation order inside a lane, is the 'subgroup' text.
export function gemvWgsl(o: GemvOpts, reduce: ReduceMode = 'subgroup'): string {
  const { wg, R, C, norm, mode } = o;
  const xf16 = !!o.xf16;
  if (xf16 && norm) throw Error('gemv: the f16-activation form takes a pre-normed input (cast kernel)');
  if (wg % 32 || wg > 256 || R < 1 || R > 16 || C < 1 || C > 8) throw Error('gemv: bad geometry ' + JSON.stringify(o));
  const NR = mode === 'swiglu' ? 2 * R : R; // weight rows per subgroup
  const rows = Array.from({ length: NR }, (_, i) => i);
  const cols = Array.from({ length: C }, (_, i) => i);
  const rowIdx = (i: number) => (mode === 'swiglu' ? (i < R ? `(rowBase + ${i}u)` : `(rowBase + ${i - R}u + params.numRows)`) : `(rowBase + ${i}u)`);
  const L: string[] = [];
  const out16 = !!o.out16;
  if (out16 && mode === 'add') throw Error('gemv: add mode accumulates into the f32 residual');
  if (xf16 || out16) L.push('enable f16;');
  if (reduce === 'subgroup') L.push('enable subgroups;');
  L.push(`struct P { numRows: u32, nGroups: u32, kVec4: u32, eps: f32, dstStride: u32, xStride: u32, p0: u32, p1: u32 }`);
  L.push('@group(0) @binding(0) var<storage, read> wq: array<vec4<u32>>;');
  L.push('@group(0) @binding(1) var<storage, read> sc: array<u32>;');
  L.push(`@group(0) @binding(2) var<storage, read> x: array<${xf16 ? 'vec4<f16>' : 'vec4<f32>'}>;`);
  L.push(`@group(0) @binding(3) var<storage, read_write> dst: array<${out16 ? 'f16' : 'f32'}>;`);
  L.push('@group(0) @binding(4) var<uniform> params: P;');
  if (norm) L.push('@group(0) @binding(5) var<storage, read> nw: array<vec4<f32>>;');
  const nSlots = NR * C + (norm ? C : 0), slots = wgRedSlots(wg, nSlots);
  if (reduce === 'workgroup') L.push(`var<workgroup> wred: array<f32, ${slots * wg}>;`);
  L.push(`fn scaleAt(i: u32) -> f32 { let p = unpack2x16float(sc[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }`);
  L.push(`fn lo4(w: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)); }`);
  L.push(`fn hi4(w: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w) >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(15u)); }`);
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push('  let lane = lid & 31u;');
  L.push('  let group = wid.x + nwg.x * wid.y;');
  L.push(`  let rowBase = (group * ${wg / 32}u + (lid >> 5u)) * ${R}u;`);
  L.push('  let rLast = params.numRows - 1u;');
  for (const i of rows) L.push(`  let wb${i} = min(${rowIdx(i)}, ${mode === 'swiglu' ? '2u * params.numRows - 1u' : 'rLast'}) * params.nGroups;`);
  for (const i of rows) for (const c of cols) L.push(`  var a${i}_${c} = 0.0;`);
  if (norm) for (const c of cols) L.push(`  var ss${c} = 0.0;`);
  L.push('  for (var g = lane; g < params.nGroups; g = g + 32u) {');
  if (o.lowreg) {
    // Batched form: per word, each column's two activation vec4s are loaded, used by every row and
    // dropped, so registers grow with C only by the accumulators. The zero point folds per column
    // through a running sum of the group's activations.
    if (norm) throw Error('gemv: lowreg takes a pre-normed input');
    for (const i of rows) L.push(`    let w${i} = wq[wb${i} + g]; let s${i} = scaleAt(wb${i} + g);`);
    for (const i of rows) for (const c of cols) L.push(`    var d${i}_${c} = 0.0;`);
    for (const c of cols) L.push(`    var xsum${c} = vec4<f32>(0.0);`);
    for (let k = 0; k < 4; k++) {
      for (const c of cols) {
        const ld = (j: number) => `${xf16 ? 'vec4<f32>(' : ''}x[${c}u * params.xStride + g * 8u + ${2 * k + j}u]${xf16 ? ')' : ''}`;
        L.push(`    { let xa = ${ld(0)}; let xb = ${ld(1)}; xsum${c} = xsum${c} + xa + xb;`);
        for (const i of rows) L.push(`      d${i}_${c} = d${i}_${c} + dot(lo4(w${i}[${k}]), xa) + dot(hi4(w${i}[${k}]), xb);`);
        L.push('    }');
      }
    }
    for (const i of rows) for (const c of cols) L.push(`    a${i}_${c} = a${i}_${c} + s${i} * (d${i}_${c} - 8.0 * dot(xsum${c}, vec4<f32>(1.0)));`);
    L.push('  }');
  } else {
  // Load the group's activations per column.
  for (const c of cols) {
    for (let j = 0; j < 8; j++) {
      L.push(`    var x${c}_${j} = ${xf16 ? 'vec4<f32>(' : ''}x[${c}u * params.xStride + g * 8u + ${j}u]${xf16 ? ')' : ''};`);
    }
    if (norm) {
      L.push(`    ss${c} = ss${c} + ${Array.from({ length: 8 }, (_, j) => `dot(x${c}_${j}, x${c}_${j})`).join(' + ')};`);
      for (let j = 0; j < 8; j++) L.push(`    x${c}_${j} = x${c}_${j} * nw[g * 8u + ${j}u];`);
    }
    L.push(`    let xs${c} = 8.0 * dot(${Array.from({ length: 8 }, (_, j) => `x${c}_${j}`).join(' + ')}, vec4<f32>(1.0));`);
  }
  for (const i of rows) {
    L.push('    {');
    L.push(`      let w = wq[wb${i} + g];`);
    L.push(`      let s = scaleAt(wb${i} + g);`);
    for (const c of cols) {
      const d = [0, 1, 2, 3].map(k => `dot(lo4(w[${k}]), x${c}_${2 * k}) + dot(hi4(w[${k}]), x${c}_${2 * k + 1})`).join(' + ');
      L.push(`      a${i}_${c} = a${i}_${c} + s * ((${d}) - xs${c});`);
    }
    L.push('    }');
  }
  L.push('  }');
  }
  if (reduce === 'workgroup') {
    const ins: string[] = [], outs: string[] = [];
    for (const i of rows) for (const c of cols) { ins.push(`a${i}_${c}`); outs.push(`t${i}_${c}`); }
    if (norm) for (const c of cols) { ins.push(`ss${c}`); outs.push(`tss${c}`); }
    L.push(...wgReduce32(wg, slots, ins, outs, 'sum', '  '));
    if (norm) for (const c of cols) L.push(`  let rn${c} = inverseSqrt(tss${c} / f32(params.kVec4 * 4u) + params.eps);`);
    else for (const c of cols) L.push(`  let rn${c} = 1.0;`);
  } else {
  for (const i of rows) for (const c of cols) L.push(`  let t${i}_${c} = subgroupAdd(a${i}_${c});`);
  if (norm) for (const c of cols) L.push(`  let rn${c} = inverseSqrt(subgroupAdd(ss${c}) / f32(params.kVec4 * 4u) + params.eps);`);
  else for (const c of cols) L.push(`  let rn${c} = 1.0;`);
  }
  L.push('  if (lane == 0u) {');
  for (let i = 0; i < R; i++) {
    L.push(`    if (rowBase + ${i}u < params.numRows) {`);
    for (const c of cols) {
      const at = `dst[${c}u * params.dstStride + rowBase + ${i}u]`;
      const cv = (e: string) => (out16 ? `f16(${e})` : e);
      if (mode === 'store') L.push(`      ${at} = ${cv(`t${i}_${c} * rn${c}`)};`);
      else if (mode === 'add') L.push(`      ${at} = ${at} + t${i}_${c} * rn${c};`);
      else L.push(`      { let gt = t${i}_${c} * rn${c}; let up = t${i + R}_${c} * rn${c}; ${at} = ${cv('gt / (1.0 + exp(-gt)) * up')}; }`);
    }
    L.push('    }');
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

/** Workgroup grid for `rows` output rows, folded into 2D past 65535. */
export function gemvDispatch(o: GemvOpts, rows: number): [number, number, number] {
  const groups = Math.ceil(rows / gemvRowsPerWg(o));
  if (groups <= 65535) return [groups, 1, 1];
  const y = Math.ceil(groups / 65535);
  return [Math.ceil(groups / y), y, 1];
}

/** Params block: 8 u32. */
export function gemvParams(rows: number, K: number, eps: number, dstStride: number, xStride: number): ArrayBuffer {
  const b = new ArrayBuffer(32), u = new Uint32Array(b), f = new Float32Array(b);
  u[0] = rows; u[1] = K / 32; u[2] = K / 4; f[3] = eps; u[4] = dstStride; u[5] = xStride / 4;
  return b;
}

/** CPU reference for the same maths (f64 accumulate), used by the dev checks. */
export function gemvRef(wq: Uint32Array, sc: Uint16Array, x: Float32Array, rows: number, K: number, f16: (h: number) => number): Float64Array {
  const out = new Float64Array(rows), kw = K / 8;
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    for (let w = 0; w < kw; w++) {
      const word = wq[r * kw + w], s = f16(sc[r * (K / 32) + (w >> 2)]);
      for (let j = 0; j < 8; j++) acc += ((word >>> (4 * j)) & 15) - 8 === 0 ? 0 : (((word >>> (4 * j)) & 15) - 8) * s * x[w * 8 + j];
    }
    out[r] = acc;
  }
  return out;
}
