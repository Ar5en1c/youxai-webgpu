// SPDX-License-Identifier: Apache-2.0
// 8-bit group-32 GEMV (decode, C = 1..8 columns) for a mixed precision purrview-g32 export (Wave 8: int8 down_proj).
// Weights W [rows, K] are signed bytes, four to a u32 (code k at bits 8 (k % 4)), one f16 scale per 32 weights, w = code * scale (symmetric,
// codes -127..127, scale = absmax / 127). Row bytes = K, so a row is K / 8 vec2<u32> and a vec2 pairs with the same two f16 activation vec4s the
// 4-bit word form (gemvMulti.ts wordWgsl) loads per u32 of eight codes: a lane owns one vec2 (eight codes) per row, walks lane, lane + 32, ...,
// a subgroup owns R rows, f32 accumulate, subgroupAdd, one guarded store. No zero point to fold. Same bindings and param block as wordWgsl, so a
// call site swaps the pipeline. Weight bytes per weight: 1 + 2 / 32 = 1.0625 (4-bit g32: 0.5625).
import type { GemvMode } from './gemv';
import { wgReduce32, wgRedSlots, type ReduceMode } from './misc';

export interface Word8Opts { wg: number; R: number; C: number; mode: 'store' | 'add' }
export const word8Name = (o: Word8Opts) => `g32-gemvw8-${o.mode}-c${o.C}-w${o.wg}r${o.R}`;
export const word8RowsPerWg = (o: Word8Opts) => (o.wg / 32) * o.R;

/** Signed bytes of a u32 as four f32, byte 0 first: sign extension by shifting up then arithmetic shifting down. */
export const SB4_WGSL = 'fn sb4(w: u32) -> vec4<f32> { return vec4<f32>(vec4<i32>(bitcast<i32>(w << 24u) >> 24u, bitcast<i32>(w << 16u) >> 24u, bitcast<i32>(w << 8u) >> 24u, bitcast<i32>(w) >> 24u)); }';

export function word8Wgsl(o: Word8Opts, reduce: ReduceMode = 'subgroup', f16 = true): string {
  const { wg, R, C, mode } = o;
  if (wg % 32 || wg > 256 || R < 1 || R > 16 || C < 1 || C > 8) throw Error('gemvw8: bad geometry ' + JSON.stringify(o));
  const slots = wgRedSlots(wg, R * C);
  const rows = Array.from({ length: R }, (_, i) => i), cols = Array.from({ length: C }, (_, i) => i);
  const L: string[] = [];
  if (f16) L.push('enable f16;');
  if (reduce === 'subgroup') L.push('enable subgroups;');
  L.push('struct P { numRows: u32, nGroups: u32, kVec4: u32, eps: f32, dstStride: u32, xStride: u32, p0: u32, p1: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<vec2<u32>>;');
  L.push('@group(0) @binding(1) var<storage, read> sc: array<u32>;');
  L.push(`@group(0) @binding(2) var<storage, read> x: array<${f16 ? 'vec4<f16>' : 'vec4<f32>'}>;`);
  L.push('@group(0) @binding(3) var<storage, read_write> dst: array<f32>;');
  L.push('@group(0) @binding(4) var<uniform> params: P;');
  if (reduce === 'workgroup') L.push(`var<workgroup> wred: array<f32, ${slots * wg}>;`);
  L.push('fn scaleAt(i: u32) -> f32 { let p = unpack2x16float(sc[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }');
  L.push(SB4_WGSL);
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push('  let lane = lid & 31u;');
  L.push('  let group = wid.x + nwg.x * wid.y;');
  L.push(`  let rowBase = (group * ${wg / 32}u + (lid >> 5u)) * ${R}u;`);
  L.push('  let kPairs = params.nGroups * 4u;');
  for (const i of rows) L.push(`  let rr${i} = min(rowBase + ${i}u, params.numRows - 1u);`);
  for (const i of rows) for (const c of cols) L.push(`  var a${i}_${c} = 0.0;`);
  L.push('  for (var wi = lane; wi < kPairs; wi = wi + 32u) {');
  for (const c of cols) L.push(`    let xa${c} = ${f16 ? `vec4<f32>(x[${c}u * params.xStride + wi * 2u])` : `x[${c}u * params.xStride + wi * 2u]`}; let xb${c} = ${f16 ? `vec4<f32>(x[${c}u * params.xStride + wi * 2u + 1u])` : `x[${c}u * params.xStride + wi * 2u + 1u]`};`);
  for (const i of rows) {
    L.push('    {');
    L.push(`      let w = wq[rr${i} * kPairs + wi]; let s = scaleAt(rr${i} * params.nGroups + wi / 4u);`);
    L.push('      let u0 = sb4(w.x); let u1 = sb4(w.y);');
    for (const c of cols) L.push(`      a${i}_${c} = a${i}_${c} + s * (dot(u0, xa${c}) + dot(u1, xb${c}));`);
    L.push('    }');
  }
  L.push('  }');
  if (reduce === 'workgroup') {
    const ins: string[] = [], outs: string[] = [];
    for (const i of rows) for (const c of cols) { ins.push(`a${i}_${c}`); outs.push(`t${i}_${c}`); }
    L.push(...wgReduce32(wg, slots, ins, outs, 'sum', '  '));
  } else for (const i of rows) for (const c of cols) L.push(`  let t${i}_${c} = subgroupAdd(a${i}_${c});`);
  L.push('  if (lane == 0u) {');
  for (let i = 0; i < R; i++) {
    L.push(`    if (rowBase + ${i}u < params.numRows) {`);
    for (const c of cols) {
      const at = `dst[${c}u * params.dstStride + rowBase + ${i}u]`;
      L.push(mode === 'store' ? `      ${at} = t${i}_${c};` : `      ${at} = ${at} + t${i}_${c};`);
    }
    L.push('    }');
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

/** Same workgroup grid as the word form. */
export function word8Dispatch(o: Word8Opts, rows: number): [number, number, number] {
  const groups = Math.ceil(rows / word8RowsPerWg(o));
  if (groups <= 65535) return [groups, 1, 1];
  const y = Math.ceil(groups / 65535);
  return [Math.ceil(groups / y), y, 1];
}

/** int8 group-32 RTN of a row-major f32 matrix, the CPU reference the exporter and the tests use: codes in -127..127, scale = f16(absmax / 127). */
export function quantRtn8(w: Float32Array, rows: number, K: number, f16round: (x: number) => number): { codes: Int8Array; scales: Float32Array } {
  const codes = new Int8Array(rows * K), scales = new Float32Array(rows * (K / 32));
  for (let r = 0; r < rows; r++) for (let g = 0; g < K / 32; g++) {
    let am = 0; for (let j = 0; j < 32; j++) am = Math.max(am, Math.abs(w[r * K + g * 32 + j]));
    const s = f16round(am / 127); scales[r * (K / 32) + g] = s;
    for (let j = 0; j < 32; j++) codes[r * K + g * 32 + j] = s > 0 ? Math.max(-127, Math.min(127, Math.round(w[r * K + g * 32 + j] / s))) : 0;
  }
  return { codes, scales };
}
export type { GemvMode };
