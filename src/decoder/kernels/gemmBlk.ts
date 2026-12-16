// SPDX-License-Identifier: Apache-2.0
// Prefill GEMM, register blocked with k-major workgroup tiles (best-engine prefill lane, Nov 15 2026):
// Y[T, rows] (+)= X16[T, K] . W^T with f16 activations and group-32 4-bit weights, the same bindings,
// params and dispatch semantics as kernels/gemm.ts, so it is a drop-in swap for it.
//
// Written from this repo's kernels/gemm.ts (same staging and dequant expression) and the schedule of
// the Gemma engine's kernels/qgemmBlocked.ts (k outermost in workgroup memory, four tokens or four rows
// to a vec4, so one k step is RQ + TQ shared loads feeding 16 RQ TQ multiply-adds).
//
// Geometry: NX x NY threads. Thread (tx, ty) owns row quads tx + NX r (r < RQ) and token quads
// ty + NY t (t < TQ); a workgroup owns BN = 4 NX RQ rows by BM = 4 NY TQ tokens and walks K one
// 32-wide group at a time. Each group's weights are dequantized once, (code - 8) * scale rounded to
// f16 exactly as gemm.ts's 'f16' tile does, so the operands are the same f16 values; the products
// are exact in f32 (11 + 11 significant bits) and accumulate in f32. Only the summation order
// differs from gemm.ts (one chain per output along k instead of dot4 partials), so outputs are not
// bit-identical to it; the engine checks hold it to the same KL against the HF reference.
// 'swiglu' stages gate rows r and up rows r + numRows together and writes silu(g) * u.
import type { GemvMode } from './gemv';
import { SB4_WGSL } from './gemv8';

export interface BlkOpts {
  RQ: number; TQ: number; NX: number; NY: number; mode: GemvMode; out16?: boolean;
  /** products rounded to f16 before the f32 add (the Gemma kernel's form): speed probe only, lossy here. */
  hmul?: boolean;
  /** manual unroll of the k loop (1, 2, 4, 8, 32). */
  U?: number;
  /** per-group partial sums: each 32-wide group sums from zero and is then added to the total
   *  (shorter f32 chains, closer to gemm.ts's rounding; one add per output per group). */
  pg?: boolean;
  /** dot4 form: every 4 consecutive k fold into one fma chain started from an exact product, then one add
   *  into the total (gemm.ts's dot4 rounding class, chain length K / 4, no extra accumulators). Needs U % 4 == 0. */
  d4?: boolean;
  /** 8-bit weights (kernels/gemv8.ts layout: signed bytes, w = code * scale, wq as vec2<u32> of eight codes): only the staging reads differ. */
  w8?: boolean;
  /** Wave 10E, opt-in: f16 partial sums. Each run of `hacc` consecutive k (8, 16 or 32; true = 32) multiply-adds in f16
   *  (fma on vec4<f16>, no widening), then the partial is widened and added to the f32 total once. Lossy (f16 rounding
   *  inside the run); never part of the 'exact' or 'fast' presets. */
  hacc?: boolean | 8 | 16 | 32;
}
// M1 pick: filled in from the kbench sweep (PREFILL.md).
export const BLK_DEFAULT: Omit<BlkOpts, 'mode'> = { RQ: 1, TQ: 2, NX: 16, NY: 8 };

export function blkName(o: BlkOpts): string {
  return `g32-blk-${o.mode}-r${o.RQ}t${o.TQ}x${o.NX}y${o.NY}${o.U ? 'u' + o.U : ''}${o.pg ? '-pg' : ''}${o.d4 ? '-d4' : ''}${o.w8 ? '-w8' : ''}${o.hmul ? '-hmul' : ''}${o.hacc ? '-hacc' + (o.hacc === true ? 32 : o.hacc) : ''}${o.out16 ? '-o16' : ''}`;
}

export function blkTile(o: BlkOpts) { return { BN: 4 * o.NX * o.RQ, BM: 4 * o.NY * o.TQ, threads: o.NX * o.NY }; }

export function blkWgsl(o: BlkOpts, f16 = true): string {
  const { RQ, TQ, NX, NY, mode } = o;
  const { BN, BM, threads: TH } = blkTile(o);
  const SW = mode === 'swiglu' ? 2 : 1;
  const WR = BN * SW;            // staged weight rows
  const XQ = BM / 4, WQ = WR / 4; // vec4 columns per k in xs / ws
  const XB = 2 * BM;             // x staging blocks: (BM / 4) token quads x 8 k quads
  const WB = WR;                 // w staging blocks: (WR / 4) row quads x 4 words
  const U = o.U ?? 1;
  const out16 = f16 && !!o.out16;
  const hmul = f16 && !!o.hmul;
  const hacc = f16 ? o.hacc : false;
  const vT = f16 ? 'vec4<f16>' : 'vec4<f32>';
  if (32 % U) throw Error('blk: U must divide 32');
  if (out16 && mode === 'add') throw Error('blk: add mode accumulates into the f32 residual');
  const L: string[] = [];
  if (f16) L.push('enable f16;');
  L.push('struct P { numRows: u32, K: u32, T: u32, nGroups: u32 }');
  L.push(`@group(0) @binding(0) var<storage, read> wq: array<${o.w8 ? 'vec2<u32>' : 'vec4<u32>'}>;`);
  L.push('@group(0) @binding(1) var<storage, read> sc: array<u32>;');
  L.push(`@group(0) @binding(2) var<storage, read> x: array<${vT}>;`);
  L.push(`@group(0) @binding(3) var<storage, read_write> dst: array<${out16 ? 'f16' : 'f32'}>;`);
  L.push('@group(0) @binding(4) var<uniform> params: P;');
  L.push(`var<workgroup> xs: array<${vT}, ${32 * XQ}>;`);
  L.push(`var<workgroup> ws: array<${vT}, ${32 * WQ}>;`);
  if (o.w8) L.push(SB4_WGSL);
  L.push('fn scaleAt(i: u32) -> f32 { let p = unpack2x16float(sc[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }');
  L.push(`@compute @workgroup_size(${TH})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push(`  let tx = lid % ${NX}u; let ty = lid / ${NX}u;`);
  L.push(`  let row0 = wid.x * ${BN}u; let tok0 = wid.y * ${BM}u;`);
  L.push('  let tLast = params.T - 1u;');
  L.push(`  let rLast = ${SW === 2 ? '2u * params.numRows' : 'params.numRows'} - 1u;`);
  L.push('  let kv4 = params.K / 4u;');
  // acc{t}_{c}_{r}: token 4 (ty + NY t) + c, row quad r (r >= RQ: the up rows in swiglu mode)
  const RR = RQ * SW;
  for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++) L.push(`  var a${t}_${c}_${r} = vec4<f32>(0.0);`);
  L.push('  for (var g = 0u; g < params.nGroups; g = g + 1u) {');
  // x staging: block b -> token quad b / 8, k quad b % 8
  for (let s = 0; s < Math.ceil(XB / TH); s++) {
    const guard = (s + 1) * TH > XB;
    L.push(`    { let b = lid + ${s * TH}u;${guard ? ` if (b < ${XB}u) {` : ''}`);
    L.push('      let tq = b / 8u; let kq = b % 8u; let t0 = tok0 + tq * 4u; let xo = g * 8u + kq;');
    for (let i = 0; i < 4; i++) L.push(`      let x${i} = x[min(t0 + ${i}u, tLast) * kv4 + xo];`);
    for (let c = 0; c < 4; c++) L.push(`      xs[(kq * 4u + ${c}u) * ${XQ}u + tq] = ${vT}(x0[${c}], x1[${c}], x2[${c}], x3[${c}]);`);
    L.push(`    }${guard ? ' }' : ''}`);
  }
  // w staging: block b -> row quad b / 4, word b % 4 (k 8 kw .. 8 kw + 7)
  for (let s = 0; s < Math.ceil(WB / TH); s++) {
    const guard = (s + 1) * TH > WB;
    L.push(`    { let b = lid + ${s * TH}u;${guard ? ` if (b < ${WB}u) {` : ''}`);
    L.push('      let rq = b / 4u; let kw = b % 4u;');
    for (let i = 0; i < 4; i++) {
      const lr = `rq * 4u + ${i}u`;
      const gr = SW === 2 ? `select(row0 + ${lr}, row0 + ${lr} - ${BN}u + params.numRows, ${lr} >= ${BN}u)` : `row0 + ${lr}`;
      if (o.w8) {
        L.push(`      let rr${i} = min(${gr}, rLast); let w${i} = wq[(rr${i} * params.nGroups + g) * 4u + kw]; let s${i} = scaleAt(rr${i} * params.nGroups + g);`);
        L.push(`      let lo${i} = ${f16 ? `vec4<f16>(sb4(w${i}.x) * s${i})` : `sb4(w${i}.x) * s${i}`};`);
        L.push(`      let hi${i} = ${f16 ? `vec4<f16>(sb4(w${i}.y) * s${i})` : `sb4(w${i}.y) * s${i}`};`);
      } else {
        L.push(`      let rr${i} = min(${gr}, rLast); let w${i} = wq[rr${i} * params.nGroups + g][kw]; let s${i} = scaleAt(rr${i} * params.nGroups + g);`);
        L.push(`      let lo${i} = ${f16 ? 'vec4<f16>(' : ''}(vec4<f32>((vec4<u32>(w${i}) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)) - vec4<f32>(8.0)) * s${i}${f16 ? ')' : ''};`);
        L.push(`      let hi${i} = ${f16 ? 'vec4<f16>(' : ''}(vec4<f32>((vec4<u32>(w${i}) >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(15u)) - vec4<f32>(8.0)) * s${i}${f16 ? ')' : ''};`);
      }
    }
    for (let j = 0; j < 8; j++) {
      const src = j < 4 ? 'lo' : 'hi', cc = j % 4;
      L.push(`      ws[(kw * 8u + ${j}u) * ${WQ}u + rq] = ${vT}(${src}0[${cc}], ${src}1[${cc}], ${src}2[${cc}], ${src}3[${cc}]);`);
    }
    L.push(`    }${guard ? ' }' : ''}`);
  }
  L.push('    workgroupBarrier();');
  if (hacc) {
    const HK = hacc === true ? 32 : hacc;
    if (![8, 16, 32].includes(HK) || HK % U) throw Error('blk: hacc must be 8, 16 or 32 and a multiple of U');
    if (o.pg || o.d4 || hmul) throw Error('blk: hacc excludes pg, d4 and hmul');
    L.push(`    for (var kh = 0u; kh < 32u; kh = kh + ${HK}u) {`);
    for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++) L.push(`      var p${t}_${c}_${r} = vec4<f16>(0.0h);`);
    L.push(`      for (var k1 = 0u; k1 < ${HK}u; k1 = k1 + ${U}u) {`);
    for (let u = 0; u < U; u++) {
      const kk = u ? `(kh + k1 + ${u}u)` : '(kh + k1)';
      for (let t = 0; t < TQ; t++) L.push(`        let x${u}_${t} = xs[${kk} * ${XQ}u + ty + ${NY * t}u];`);
      for (let r = 0; r < RR; r++) {
        const col = r < RQ ? `tx + ${NX * r}u` : `tx + ${BN / 4 + NX * (r - RQ)}u`;
        L.push(`        let q${u}_${r} = ws[${kk} * ${WQ}u + ${col}];`);
      }
      for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++)
        L.push(`        p${t}_${c}_${r} = fma(vec4<f16>(x${u}_${t}[${c}]), q${u}_${r}, p${t}_${c}_${r});`);
    }
    L.push('      }');
    for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++) L.push(`      a${t}_${c}_${r} = a${t}_${c}_${r} + vec4<f32>(p${t}_${c}_${r});`);
    L.push('    }');
  } else {
  const A = o.pg ? 'p' : 'a';
  if (o.pg) for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++) L.push(`    var p${t}_${c}_${r} = vec4<f32>(0.0);`);
  L.push(`    for (var k0 = 0u; k0 < 32u; k0 = k0 + ${U}u) {`);
  if (o.d4 && U % 4) throw Error('blk: d4 needs U a multiple of 4');
  for (let u = 0; u < U; u++) {
    const kk = u ? `(k0 + ${u}u)` : 'k0';
    for (let t = 0; t < TQ; t++) L.push(`      let x${u}_${t} = xs[${kk} * ${XQ}u + ty + ${NY * t}u];`);
    for (let r = 0; r < RR; r++) {
      const col = r < RQ ? `tx + ${NX * r}u` : `tx + ${BN / 4 + NX * (r - RQ)}u`;
      L.push(`      let q${u}_${r} = ${hmul || !f16 ? '' : 'vec4<f32>('}ws[${kk} * ${WQ}u + ${col}]${hmul || !f16 ? '' : ')'};`);
    }
    if (o.d4) {
      if (u % 4 !== 3) continue;
      const b = u - 3;
      const X = (uu: number, t: number, c: number) => (f16 ? `vec4<f32>(f32(x${uu}_${t}[${c}]))` : `vec4<f32>(x${uu}_${t}[${c}])`);
      for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++)
        L.push(`      ${A}${t}_${c}_${r} = ${A}${t}_${c}_${r} + fma(${X(b + 3, t, c)}, q${b + 3}_${r}, fma(${X(b + 2, t, c)}, q${b + 2}_${r}, fma(${X(b + 1, t, c)}, q${b + 1}_${r}, ${X(b, t, c)} * q${b}_${r})));`);
      continue;
    }
    for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++) {
      if (hmul) L.push(`      ${A}${t}_${c}_${r} = ${A}${t}_${c}_${r} + vec4<f32>(x${u}_${t}[${c}] * q${u}_${r});`);
      else L.push(`      ${A}${t}_${c}_${r} = fma(${f16 ? `vec4<f32>(f32(x${u}_${t}[${c}]))` : `vec4<f32>(x${u}_${t}[${c}])`}, q${u}_${r}, ${A}${t}_${c}_${r});`);
    }
  }
  L.push('    }');
  if (o.pg) for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++) L.push(`    a${t}_${c}_${r} = a${t}_${c}_${r} + p${t}_${c}_${r};`);
  }
  L.push('    workgroupBarrier();');
  L.push('  }');
  // epilogue
  const cv = (e: string) => (out16 ? `f16(${e})` : e);
  for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) {
    L.push(`  { let tk = tok0 + (ty + ${NY * t}u) * 4u + ${c}u; if (tk < params.T) {`);
    for (let r = 0; r < RQ; r++) {
      L.push(`    { let r0 = row0 + (tx + ${NX * r}u) * 4u; if (r0 < params.numRows) { let o = tk * params.numRows + r0; let v = a${t}_${c}_${r};`);
      for (let e = 0; e < 4; e++) {
        const at = `dst[o + ${e}u]`;
        if (mode === 'store') L.push(`      ${at} = ${cv(`v[${e}]`)};`);
        else if (mode === 'add') L.push(`      ${at} = ${at} + v[${e}];`);
        else L.push(`      { let gt = v[${e}]; ${at} = ${cv(`gt / (1.0 + exp(-gt)) * a${t}_${c}_${r + RQ}[${e}]`)}; }`);
      }
      L.push('    } }');
    }
    L.push('  } }');
  }
  L.push('}');
  return L.join('\n');
}

export function blkDispatch(o: BlkOpts, rows: number, T: number): [number, number, number] {
  const { BN, BM } = blkTile(o);
  return [Math.ceil(rows / BN), Math.ceil(T / BM), 1];
}
