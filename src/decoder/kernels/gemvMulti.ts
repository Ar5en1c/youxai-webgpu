// SPDX-License-Identifier: Apache-2.0
// Batched group-32 GEMV for C = 1..8 columns (decode, verify passes, lanes, short prefill tails).
// Every column's result is the same WGSL expression tree whatever C is: lanes walk groups lane,
// lane + 32, ... and each group adds `s * ((dot(u0, x0) + ... + dot(u7, x7)) - 8 * dot(x0 + ... + x7, 1))`
// before one subgroupAdd. So a verify pass at C columns gives, per column, exactly the bits a decode
// step at C = 1 gives, and drafting cannot change greedy output. (The C-wide form in gemv.ts is not
// bit-identical to this one: the compiler rounds the two templates differently.) The R rows' weights
// are loaded and unpacked once per group and shared by the columns, which are visited one at a time
// so only one column's eight activation vec4s are live.
// stage: the group's activations for all C columns come from workgroup memory, filled 32 groups
// (1,024 inputs) per stage by the whole workgroup, instead of from global memory.
import type { GemvMode } from './gemv';
import { wgReduce32, wgRedSlots, type ReduceMode } from './misc';

export interface MultiOpts { wg: number; R: number; C: number; mode: GemvMode; out16?: boolean; stage?: boolean }
export function multiName(o: MultiOpts) { return `g32-gemvm-${o.mode}${o.out16 ? '-o16' : ''}${o.stage ? '-st' : ''}-c${o.C}-w${o.wg}r${o.R}`; }
export function multiRowsPerWg(o: MultiOpts) { return (o.wg / 32) * o.R; }

// reduce 'workgroup': lane sums via workgroup memory (misc.ts wgReduce32). The staged-activation form
// needs C * 2,048 B on top of the reduction scratch; where that would pass the 16,384 B floor it is dropped
// and the activations are read from global memory (same values, same expression tree, same bits).
export function multiWgsl(o: MultiOpts, reduce: ReduceMode = 'subgroup'): string {
  const { wg, R, C, mode } = o;
  const out16 = !!o.out16;
  const nSlots0 = (mode === 'swiglu' ? 2 * R : R) * C, slots = wgRedSlots(wg, nSlots0);
  const stage = !!o.stage && (reduce === 'subgroup' || C * 256 * 8 + slots * wg * 4 <= 16384);
  if (out16 && mode === 'add') throw Error('gemvm: add accumulates into the f32 residual');
  const NR = mode === 'swiglu' ? 2 * R : R;
  const rows = Array.from({ length: NR }, (_, i) => i), cols = Array.from({ length: C }, (_, i) => i);
  const rowIdx = (i: number) => (mode === 'swiglu' ? (i < R ? `(rowBase + ${i}u)` : `(rowBase + ${i - R}u + params.numRows)`) : `(rowBase + ${i}u)`);
  const L: string[] = [];
  L.push('enable f16;');
  if (reduce === 'subgroup') L.push('enable subgroups;');
  L.push('struct P { numRows: u32, nGroups: u32, kVec4: u32, eps: f32, dstStride: u32, xStride: u32, p0: u32, p1: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<vec4<u32>>;');
  L.push('@group(0) @binding(1) var<storage, read> sc: array<u32>;');
  L.push('@group(0) @binding(2) var<storage, read> x: array<vec4<f16>>;');
  L.push(`@group(0) @binding(3) var<storage, read_write> dst: array<${out16 ? 'f16' : 'f32'}>;`);
  L.push('@group(0) @binding(4) var<uniform> params: P;');
  if (stage) L.push(`var<workgroup> xs: array<vec4<f16>, ${C * 256}>;`); // C columns x 32 groups x 8 vec4
  if (reduce === 'workgroup') L.push(`var<workgroup> wred: array<f32, ${slots * wg}>;`);
  L.push(`fn scaleAt(i: u32) -> f32 { let p = unpack2x16float(sc[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }`);
  L.push(`fn lo4(w: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)); }`);
  L.push(`fn hi4(w: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w) >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(15u)); }`);
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push('  let lane = lid & 31u;');
  L.push('  let group = wid.x + nwg.x * wid.y;');
  L.push(`  let rowBase = (group * ${wg / 32}u + (lid >> 5u)) * ${R}u;`);
  for (const i of rows) L.push(`  let wb${i} = min(${rowIdx(i)}, ${mode === 'swiglu' ? '2u * params.numRows - 1u' : 'params.numRows - 1u'}) * params.nGroups;`);
  for (const i of rows) for (const c of cols) L.push(`  var a${i}_${c} = 0.0;`);
  // Uniform loop over stages of 32 groups; lane owns group g0 + lane of each stage.
  L.push('  for (var g0 = 0u; g0 < params.nGroups; g0 = g0 + 32u) {');
  if (stage) {
    L.push('    workgroupBarrier();');
    L.push(`    for (var i = lid; i < ${C * 256}u; i = i + ${wg}u) {`);
    L.push('      let c = i / 256u; let r = i % 256u; let gg = g0 + r / 8u;');
    L.push('      var v = vec4<f16>(0.0h);');
    L.push('      if (gg < params.nGroups) { v = x[c * params.xStride + gg * 8u + r % 8u]; }');
    L.push('      xs[i] = v;');
    L.push('    }');
    L.push('    workgroupBarrier();');
  }
  L.push('    let g = g0 + lane;');
  L.push('    if (g < params.nGroups) {');
  // Each row's 32 codes are unpacked once per group and shared by every column.
  for (const i of rows) {
    L.push(`      let w${i} = wq[wb${i} + g]; let s${i} = scaleAt(wb${i} + g);`);
    for (let k = 0; k < 4; k++) L.push(`      let u${i}_${2 * k} = lo4(w${i}[${k}]); let u${i}_${2 * k + 1} = hi4(w${i}[${k}]);`);
  }
  for (const c of cols) {
    L.push('      {');
    for (let j = 0; j < 8; j++) {
      L.push(stage ? `        let x${j} = vec4<f32>(xs[${c * 256}u + lane * 8u + ${j}u]);`
        : `        let x${j} = vec4<f32>(x[${c}u * params.xStride + g * 8u + ${j}u]);`);
    }
    L.push(`        let xsum = 8.0 * dot(${Array.from({ length: 8 }, (_, j) => `x${j}`).join(' + ')}, vec4<f32>(1.0));`);
    for (const i of rows) {
      const d = Array.from({ length: 8 }, (_, j) => `dot(u${i}_${j}, x${j})`).join(' + ');
      L.push(`        a${i}_${c} = a${i}_${c} + s${i} * ((${d}) - xsum);`);
    }
    L.push('      }');
  }
  L.push('    }');
  L.push('  }');
  if (reduce === 'workgroup') {
    const ins: string[] = [], outs: string[] = [];
    for (const i of rows) for (const c of cols) { ins.push(`a${i}_${c}`); outs.push(`t${i}_${c}`); }
    L.push(...wgReduce32(wg, slots, ins, outs, 'sum', '  '));
  } else {
  for (const i of rows) for (const c of cols) L.push(`  let t${i}_${c} = subgroupAdd(a${i}_${c});`);
  }
  L.push('  if (lane == 0u) {');
  const cv = (e: string) => (out16 ? `f16(${e})` : e);
  for (let i = 0; i < R; i++) {
    L.push(`    if (rowBase + ${i}u < params.numRows) {`);
    for (const c of cols) {
      const at = `dst[${c}u * params.dstStride + rowBase + ${i}u]`;
      if (mode === 'store') L.push(`      ${at} = ${cv(`t${i}_${c} * 1.0`)};`);
      else if (mode === 'add') L.push(`      ${at} = ${at} + t${i}_${c} * 1.0;`);
      else L.push(`      { let gt = t${i}_${c} * 1.0; let up = t${i + R}_${c} * 1.0; ${at} = ${cv('gt / (1.0 + exp(-gt)) * up')}; }`);
    }
    L.push('    }');
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

export function multiDispatch(o: MultiOpts, rows: number): [number, number, number] {
  const groups = Math.ceil(rows / multiRowsPerWg(o));
  if (groups <= 65535) return [groups, 1, 1];
  const y = Math.ceil(groups / 65535);
  return [Math.ceil(groups / y), y, 1];
}

// Word form: lane owns one u32 word (8 codes) per row and walks words lane, lane + 32, ...; a subgroup
// owns R rows. Per word, each column's two activation vec4s are loaded once and shared by all R rows
// (activation traffic per weight byte falls by R against the group form above), and each row's word
// is unpacked once and shared by all C columns. Every column's result is the same expression tree
// whatever C is, so C = 1 (decode) and C > 1 (verify) agree bit for bit; it is not bit-identical to
// the group form or to gemv.ts.
export interface WordOpts { wg: number; R: number; C: number; mode: GemvMode; out16?: boolean }
export function wordName(o: WordOpts) { return `g32-gemvw-${o.mode}${o.out16 ? '-o16' : ''}-c${o.C}-w${o.wg}r${o.R}`; }

export function wordWgsl(o: WordOpts, reduce: ReduceMode = 'subgroup', f16 = true): string {
  const { wg, R, C, mode } = o;
  const out16 = f16 && !!o.out16;
  const slots = wgRedSlots(wg, (mode === 'swiglu' ? 2 * R : R) * C);
  if (out16 && mode === 'add') throw Error('gemvw: add accumulates into the f32 residual');
  const NR = mode === 'swiglu' ? 2 * R : R;
  const rows = Array.from({ length: NR }, (_, i) => i), cols = Array.from({ length: C }, (_, i) => i);
  const rowIdx = (i: number) => (mode === 'swiglu' ? (i < R ? `(rowBase + ${i}u)` : `(rowBase + ${i - R}u + params.numRows)`) : `(rowBase + ${i}u)`);
  const L: string[] = [];
  if (f16) L.push('enable f16;');
  if (reduce === 'subgroup') L.push('enable subgroups;');
  L.push('struct P { numRows: u32, nGroups: u32, kVec4: u32, eps: f32, dstStride: u32, xStride: u32, p0: u32, p1: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  L.push('@group(0) @binding(1) var<storage, read> sc: array<u32>;');
  L.push(`@group(0) @binding(2) var<storage, read> x: array<${f16 ? 'vec4<f16>' : 'vec4<f32>'}>;`);
  L.push(`@group(0) @binding(3) var<storage, read_write> dst: array<${out16 ? 'f16' : 'f32'}>;`);
  L.push('@group(0) @binding(4) var<uniform> params: P;');
  if (reduce === 'workgroup') L.push(`var<workgroup> wred: array<f32, ${slots * wg}>;`);
  L.push(`fn scaleAt(i: u32) -> f32 { let p = unpack2x16float(sc[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }`);
  L.push(`fn lo4(w: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)); }`);
  L.push(`fn hi4(w: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w) >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(15u)); }`);
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push('  let lane = lid & 31u;');
  L.push('  let group = wid.x + nwg.x * wid.y;');
  L.push(`  let rowBase = (group * ${wg / 32}u + (lid >> 5u)) * ${R}u;`);
  L.push('  let kWords = params.nGroups * 4u;');
  for (const i of rows) L.push(`  let rr${i} = min(${rowIdx(i)}, ${mode === 'swiglu' ? '2u * params.numRows - 1u' : 'params.numRows - 1u'});`);
  for (const i of rows) for (const c of cols) L.push(`  var a${i}_${c} = 0.0;`);
  L.push('  for (var wi = lane; wi < kWords; wi = wi + 32u) {');
  for (const c of cols) {
    L.push(`    let xa${c} = ${f16 ? `vec4<f32>(x[${c}u * params.xStride + wi * 2u])` : `x[${c}u * params.xStride + wi * 2u]`}; let xb${c} = ${f16 ? `vec4<f32>(x[${c}u * params.xStride + wi * 2u + 1u])` : `x[${c}u * params.xStride + wi * 2u + 1u]`};`);
    L.push(`    let xs${c} = 8.0 * dot(xa${c} + xb${c}, vec4<f32>(1.0));`);
  }
  for (const i of rows) {
    L.push('    {');
    L.push(`      let w = wq[rr${i} * kWords + wi]; let s = scaleAt(rr${i} * params.nGroups + wi / 4u);`);
    L.push('      let u0 = lo4(w); let u1 = hi4(w);');
    for (const c of cols) L.push(`      a${i}_${c} = a${i}_${c} + s * ((dot(u0, xa${c}) + dot(u1, xb${c})) - xs${c});`);
    L.push('    }');
  }
  L.push('  }');
  if (reduce === 'workgroup') {
    const ins: string[] = [], outs: string[] = [];
    for (const i of rows) for (const c of cols) { ins.push(`a${i}_${c}`); outs.push(`t${i}_${c}`); }
    L.push(...wgReduce32(wg, slots, ins, outs, 'sum', '  '));
  } else {
  for (const i of rows) for (const c of cols) L.push(`  let t${i}_${c} = subgroupAdd(a${i}_${c});`);
  }
  L.push('  if (lane == 0u) {');
  const cv = (e: string) => (out16 ? `f16(${e})` : e);
  for (let i = 0; i < R; i++) {
    L.push(`    if (rowBase + ${i}u < params.numRows) {`);
    for (const c of cols) {
      const at = `dst[${c}u * params.dstStride + rowBase + ${i}u]`;
      if (mode === 'store') L.push(`      ${at} = ${cv(`t${i}_${c}`)};`);
      else if (mode === 'add') L.push(`      ${at} = ${at} + t${i}_${c};`);
      else L.push(`      { let gt = t${i}_${c}; let up = t${i + R}_${c}; ${at} = ${cv('gt / (1.0 + exp(-gt)) * up')}; }`);
    }
    L.push('    }');
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}
