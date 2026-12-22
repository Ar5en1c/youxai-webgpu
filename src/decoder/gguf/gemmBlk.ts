// SPDX-License-Identifier: Apache-2.0
// Register blocked prefill GEMM over GGML blocks: the same bindings, params, tiles and staged values as gemm.ts, on the schedule of
// kernels/gemmBlk.ts. The tiles in workgroup memory are k-major with four rows or four tokens to a vec4, so one k step is RQ + TQ shared loads
// (RQ * 2 + TQ with swiglu) feeding 16 RQ TQ multiply-adds, where gemm.ts spends 8 loads on 64.
//
// Geometry: NX x NY threads. Thread (tx, ty) owns row quads tx + NX r (r < RQ) and token quads ty + NY t (t < TQ); a workgroup owns BN = 4 NX RQ rows by
// BM = 4 NY TQ tokens and walks K one 32-weight unit at a time. A staging thread decodes SB k quads of one row quad, so a sub-block's scale is unpacked
// 8 / SB times per row instead of 8.
// `d4` folds every four consecutive k into one fma chain that starts from an exact product and is then added to the total: the rounding of gemm.ts's dot().
import { gpuQuant } from './dequant';
import { GGML } from './reader';
import { typeFns, type GgmlMode } from './wgsl';

export interface GgmlBlkGeom { RQ: number; TQ: number; NX: number; NY: number; /** k steps per loop turn (1, 2, 4, 8). */ U?: number; d4?: boolean; /** k quads per staging block (1, 2, 4, 8). */ SB?: number; /** f16 partial sums over this many k (8, 16, 32). Lossy. */ hacc?: number; /** Unpack each row's scale once, one unit ahead, into workgroup memory instead of in every staging block. */ SA?: boolean; /** Form of one step: 'fma' (default), 'muladd', or 'hmul' (f16 product, f32 sum). */ step?: 'fma' | 'muladd' | 'hmul'; /** Bench only: leave out the multiply loop, or stage the first unit only. */ diag?: 'nocompute' | 'nostage' | 'nox' | 'now' | 'noscale' }
export interface GgmlBlkOpts extends GgmlBlkGeom { type: number; type2?: number; mode: GgmlMode; xf16: boolean; out16?: boolean }

export const ggmlBlkTile = (o: GgmlBlkGeom) => ({ BN: 4 * o.NX * o.RQ, BM: 4 * o.NY * o.TQ, threads: o.NX * o.NY });
export function ggmlBlkSharedBytes(o: GgmlBlkOpts): number { const { BN, BM } = ggmlBlkTile(o), WR = BN * (o.mode === 'swiglu' ? 2 : 1); return 8 * (BM + WR) * (o.xf16 ? 8 : 16) + (o.SA ? 16 * WR : 0); }
/** Types whose two 16-weight halves have their own scale and no min (uScale: x, y, 0); for every other type the halves share one (x, x, z). */
const twoScales = (type: number) => type === GGML.Q6_K || type === GGML.Q3_K;
export function ggmlBlkName(o: GgmlBlkOpts): string {
  return `ggml-blk-${gpuQuant(o.type).name}${o.type2 !== undefined && o.type2 !== o.type ? '+' + gpuQuant(o.type2).name : ''}-${o.mode}-r${o.RQ}t${o.TQ}x${o.NX}y${o.NY}u${o.U ?? 1}${o.d4 ? '-d4' : ''}${o.step ? '-' + o.step : ''}${o.hacc ? '-h' + o.hacc : ''}-s${o.SB ?? 2}${o.SA ? 'a' : ''}${o.xf16 ? '-x16' : '-x32'}${o.out16 ? '-o16' : ''}`;
}

/** Bindings: 0 w (gate), [1 w2 (up), swiglu only], then x (T rows of K), dst, params (ggmlGemvParams with `T`). */
export function ggmlBlkWgsl(o: GgmlBlkOpts): string {
  const { RQ, TQ, NX, NY, mode, xf16 } = o, { BN, BM, threads: TH } = ggmlBlkTile(o), sw = mode === 'swiglu', U = o.U ?? 1, SB = o.SB ?? 2, hacc = xf16 ? o.hacc ?? 0 : 0;
  if (o.out16 && (!xf16 || !sw)) throw Error('ggml blk: out16 is the f16 swiglu output only');
  if (![1, 2, 4, 8].includes(U) || ![1, 2, 4, 8].includes(SB) || (o.d4 && U % 4)) throw Error('ggml blk: U and SB are 1, 2, 4 or 8, and d4 needs U 4 or 8');
  if (hacc && (![8, 16, 32].includes(hacc) || o.d4)) throw Error('ggml blk: hacc is 8, 16 or 32 without d4');
  const RR = RQ * (sw ? 2 : 1), WQ = NX * RR, XQ = BM / 4, V = xf16 ? 'vec4<f16>' : 'vec4<f32>', L: string[] = [];
  const each = (f: (t: number, c: number, r: number) => string) => { for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) for (let r = 0; r < RR; r++) L.push(f(t, c, r)); };
  /** Runs `n` staging blocks on TH threads. */
  const blocks = (n: number, body: () => void) => { for (let s = 0; s * TH < n; s++) { L.push(`    { let b = lid + ${s * TH}u; if (b < ${n}u) {`); body(); L.push('    } }'); } };
  if (xf16) L.push('enable f16;');
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, T: u32, tok0: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<${V}>;`, `@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`, `@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(`var<workgroup> xs: array<${V}, ${32 * XQ}>;`, `var<workgroup> ws: array<${V}, ${32 * WQ}>;`, typeFns(o.type, '', 'wq'));
  if (o.SA) L.push(`var<workgroup> ss: array<vec2<f32>, ${2 * BN * (sw ? 2 : 1)}>;`);
  if (sw) L.push(typeFns(o.type2 ?? o.type, 'U', 'wq2'));
  L.push(`@compute @workgroup_size(${TH})`, 'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {', `  let tx = lid % ${NX}u; let ty = lid / ${NX}u; let row0 = wid.x * ${BN}u; let tok0 = params.tok0 + wid.y * ${BM}u;`);
  each((t, c, r) => `  var a${t}_${c}_${r} = vec4<f32>(0.0);`);
  const rowAt = (s: string, r: string) => `(min(row0 + ${r}, params.rows - 1u) + params.rowOff${s ? 1 : 0}) * params.rowWords${s ? '2' : ''}`, WR = BN * (sw ? 2 : 1);
  /** ss[(unit & 1) * WR + row] = the scale pair of that row's unit. */
  const scales = (unit: string) => {
    for (let at = 0; at * TH < WR; at++) {
      L.push(`    { let r = lid + ${at * TH}u; let un = ${unit};`);
      (sw ? ['', 'U'] : ['']).forEach((s, i) => L.push(`      if (r >= ${i * BN}u && r < ${(i + 1) * BN}u) { let v = uScale${s}(${rowAt(s, `r - ${i * BN}u`)} + unitWord${s}(un), unitSub${s}(un)); ss[(un & 1u) * ${WR}u + r] = v.${twoScales(i ? o.type2 ?? o.type : o.type) ? 'xy' : 'xz'}; }`));
      L.push('    }');
    }
  };
  if (o.SA) { scales('0u'); L.push('  workgroupBarrier();'); }
  L.push('  for (var u = 0u; u < params.units; u = u + 1u) {');
  if (o.SA) { L.push('    if (u + 1u < params.units) {'); scales('u + 1u'); L.push('    }'); }
  const first = (on: boolean, f: () => void) => { if (on) L.push('    if (u == 0u) {'); f(); if (on) L.push('    }'); };
  first(o.diag === 'nostage' || o.diag === 'nox', () => blocks(XQ * 8, () => {
    L.push('      let tq = b >> 3u; let kq = b & 7u;');
    for (let i = 0; i < 4; i++) L.push(`      var x${i} = ${V}(); if (tok0 + tq * 4u + ${i}u < params.T) { x${i} = x[(tok0 + tq * 4u + ${i}u) * params.xStride4 + u * 8u + kq]; }`);
    for (let c = 0; c < 4; c++) L.push(`      xs[(kq * 4u + ${c}u) * ${XQ}u + tq] = ${V}(x0[${c}], x1[${c}], x2[${c}], x3[${c}]);`);
  }));
  first(o.diag === 'nostage' || o.diag === 'now', () => { for (const s of sw ? ['', 'U'] : ['']) blocks((BN / 4) * (8 / SB), () => {
    L.push(`      let rq = b / ${8 / SB}u; let w0 = (b % ${8 / SB}u) * ${SB}u; let j = unitSub${s}(u); let uw = unitWord${s}(u);`);
    const two = twoScales(s ? o.type2 ?? o.type : o.type);
    for (let i = 0; i < 4; i++) {
      L.push(`      let ub${i} = ${rowAt(s, `rq * 4u + ${i}u`)} + uw;`);
      if (o.diag === 'noscale') L.push(`      let s${i} = vec3<f32>(0.01, 0.01, 0.05);`);
      else if (o.SA) L.push(`      let p${i} = ss[(u & 1u) * ${WR}u + ${s ? BN : 0}u + rq * 4u + ${i}u]; let s${i} = vec3<f32>(p${i}.x, p${i}.${two ? 'y, 0.0' : 'x, p' + i + '.y'});`);
      else L.push(`      let s${i} = uScale${s}(ub${i}, j);`);
    }
    for (let k = 0; k < SB; k++) {
      L.push(`      { let w = w0 + ${k}u;`);
      for (let i = 0; i < 4; i++) L.push(`      let q${i} = ${V}(uCodes${s}(ub${i}, j, w) * ${two ? `select(s${i}.x, s${i}.y, w >= 4u)` : `s${i}.x`}${two ? '' : ` - s${i}.z`});`);
      for (let c = 0; c < 4; c++) L.push(`      ws[(w * 4u + ${c}u) * ${WQ}u + ${s ? BN / 4 : 0}u + rq] = ${V}(q0[${c}], q1[${c}], q2[${c}], q3[${c}]);`);
      L.push('      }');
    }
  }); });
  L.push('    workgroupBarrier();');
  const load = (k: string, u: number, wide: boolean) => {
    for (let t = 0; t < TQ; t++) L.push(`      let x${u}_${t} = xs[${k} * ${XQ}u + ty + ${NY * t}u];`);
    for (let r = 0; r < RR; r++) L.push(`      let q${u}_${r} = ${wide ? 'vec4<f32>' : ''}(ws[${k} * ${WQ}u + tx + ${r < RQ ? NX * r : BN / 4 + NX * (r - RQ)}u]);`);
  };
  const X = (u: number, t: number, c: number) => `vec4<f32>(f32(x${u}_${t}[${c}]))`;
  if (hacc) {
    L.push(`    for (var kh = 0u; kh < 32u; kh = kh + ${hacc}u) {`);
    each((t, c, r) => `      var p${t}_${c}_${r} = vec4<f16>();`);
    L.push(`      for (var k0 = kh; k0 < kh + ${hacc}u; k0 = k0 + ${U}u) {`);
    for (let u = 0; u < U; u++) { load(`(k0 + ${u}u)`, u, false); each((t, c, r) => `      p${t}_${c}_${r} = p${t}_${c}_${r} + x${u}_${t}[${c}] * q${u}_${r};`); }
    L.push('      }');
    each((t, c, r) => `      a${t}_${c}_${r} = a${t}_${c}_${r} + vec4<f32>(p${t}_${c}_${r});`);
    L.push('    }');
  } else {
    L.push(`    for (var k0 = 0u; k0 < ${o.diag === 'nocompute' ? U : 32}u; k0 = k0 + ${U}u) {`);
    for (let u = 0; u < U; u++) {
      load(`(k0 + ${u}u)`, u, o.step !== 'hmul');
      if (o.step === 'muladd') each((t, c, r) => `      a${t}_${c}_${r} = a${t}_${c}_${r} + ${X(u, t, c)} * q${u}_${r};`);
      else if (o.step === 'hmul') each((t, c, r) => `      a${t}_${c}_${r} = a${t}_${c}_${r} + vec4<f32>(x${u}_${t}[${c}] * q${u}_${r});`);
      else if (!o.d4) each((t, c, r) => `      a${t}_${c}_${r} = fma(${X(u, t, c)}, q${u}_${r}, a${t}_${c}_${r});`);
      else if (u % 4 === 3) each((t, c, r) => `      a${t}_${c}_${r} = a${t}_${c}_${r} + fma(${X(u, t, c)}, q${u}_${r}, fma(${X(u - 1, t, c)}, q${u - 1}_${r}, fma(${X(u - 2, t, c)}, q${u - 2}_${r}, ${X(u - 3, t, c)} * q${u - 3}_${r})));`);
    }
    L.push('    }');
  }
  L.push('    workgroupBarrier();', '  }');
  for (let t = 0; t < TQ; t++) for (let c = 0; c < 4; c++) {
    L.push(`  { let tk = tok0 + (ty + ${NY * t}u) * 4u + ${c}u; if (tk < params.T) {`);
    for (let r = 0; r < RQ; r++) {
      L.push(`    { let r0 = row0 + (tx + ${NX * r}u) * 4u; let at = tk * params.dstStride + params.dstOff + r0;`);
      for (let e = 0; e < 4; e++) {
        const v = `a${t}_${c}_${r}[${e}]`, sv = `${v} / (1.0 + exp(-${v})) * a${t}_${c}_${r + RQ}[${e}]`;
        L.push(`      if (r0 + ${e}u < params.rows) { dst[at + ${e}u] = ${mode === 'store' ? v : mode === 'add' ? `dst[at + ${e}u] + ${v}` : o.out16 ? `f16(${sv})` : sv}; }`);
      }
      L.push('    }');
    }
    L.push('  } }');
  }
  L.push('}');
  return L.join('\n');
}
/** M1 picks (scripts/bench-gguf-gemm-chrome.mjs, LFM3 2B Q4_K_M, 512 tokens): 13% faster than gemm.ts on Q4_K, 9% on Q6_K. `short` is the tile for at most 32 tokens. */
export const GGML_BLK_FULL: GgmlBlkGeom = { RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4, SB: 1, SA: true, step: 'muladd' };
export const GGML_BLK_SHORT: GgmlBlkGeom = { ...GGML_BLK_FULL, TQ: 1 };
/** Dispatches that cover T tokens: full tiles, and the short tile for a rest of at most 32. `tok0` goes to params word 10. */
export function ggmlBlkPlan(T: number): { geom: GgmlBlkGeom; tok0: number; T: number }[] {
  const { BM } = ggmlBlkTile(GGML_BLK_FULL), rest = T % BM, full = rest && rest <= ggmlBlkTile(GGML_BLK_SHORT).BM ? T - rest : T;
  return [...(full ? [{ geom: GGML_BLK_FULL, tok0: 0, T: full }] : []), ...(full < T ? [{ geom: GGML_BLK_SHORT, tok0: full, T: T - full }] : [])];
}
export function ggmlBlkGrid(o: GgmlBlkGeom, rows: number, T: number): [number, number, number] { const { BN, BM } = ggmlBlkTile(o); return [Math.ceil(rows / BN), Math.ceil(T / BM), 1]; }
