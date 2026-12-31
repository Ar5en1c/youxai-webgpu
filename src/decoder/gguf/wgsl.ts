// SPDX-License-Identifier: Apache-2.0
// WGSL GEMV and embedding kernels that read GGML blocks (Q1_0, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16, F32) straight from the GPU copy of a
// GGUF tensor (layout in dequant.ts). One 32-lane workgroup per output row (Q1_0 with C == 1 uses the multi-row kernel at the end of this file); a lane owns whole 32-weight units (one sub-block of a
// K-quant, one block of Q4_0 / Q8_0, 32 weights of F16 / F32), dealt across the lanes; accumulation is f32 throughout.
//
// Tier policy (matches the engine's three tiers):
//   fast-sg32-f16     reduce 'subgroup'  : `enable subgroups;` and subgroupAdd (the workgroup is exactly one 32-lane subgroup).
//   portable-wg-f16   reduce 'workgroup' : activations are f16 (`enable f16;`), the lane sums go through a workgroup tree. No subgroup*.
//   portable-wg-f32   reduce 'workgroup' + xf16 false : core WebGPU 1.0 only: no `enable f16`, no f16 type, no subgroup*.
// Workgroup memory is 32 * (accumulators) * 4 B, at most 2 KiB (C = 8, swiglu), far under the 16,384 B floor.
//
// Per unit the kernel decodes the unit's affine once, [a for weights 0..15, a2 for 16..31, b], then per 4-weight group w (0..7) the
// integer-valued codes q: weight = a' * q - b. That is ggml's dequantization (d * sc * q - dmin * m for Q4_K / Q5_K, d * sc * (q - 32)
// for Q6_K, d * (q - 8) for Q4_0, d * q for Q8_0) evaluated in f32.
import { GGML } from './reader';
import { gpuQuant, KVALUES_IQ4NL } from './dequant';

export type GgmlMode = 'store' | 'add' | 'swiglu';
export type GgmlReduce = 'subgroup' | 'workgroup';
export interface GgmlGemvOpts {
  type: number;
  /** swiglu only: GGML type of the second (up) matrix when it differs from `type` (a Q4_K gate with an F16 or Q6_K up). Default `type`. */
  type2?: number;
  /** Activation columns per dispatch, 1..GGML_GEMV_MAX_C (16). */
  C: number;
  mode: GgmlMode;
  /** Activations (x) are f16 (portable-wg-f16, fast-sg32-f16) or f32 (portable-wg-f32). */
  xf16: boolean;
  /** swiglu only: the SwiGLU output is f16 (it only feeds the next GEMV) or f32 on the f32 tier. */
  out16?: boolean;
  reduce: GgmlReduce;
  /** Enable coalesced Q4_0 C = 1 decode kernel (ggmlQ4FastWgsl). Defaults to true; Qwen3Engine sets false on Apple Silicon or when the load-time fast-kernel self-test fails. */
  fastQ4?: boolean;
  /** Enable coalesced K-quant decode/verify kernels (ggmlK1Wgsl, ggmlKMcWgsl). Defaults to true; Qwen3Engine and Lfm3Engine set false if the load-time fast-kernel self-test fails, falling back to the 0.5.0 generic kernel. */
  fastK?: boolean;
  /** Wide-row Q2_0/PQ2_0 C = 1 geometry (wg=32, R=8, KL=32, bit-exact with q2mc) for non-Apple GPUs. */
  q2FastC1?: boolean;
  /** Split-K Q2_0/PQ2_0 C = 1 kernel (wg=128 = 4 warps cooperating on R rows) for small-row wide-K shapes (rows <= 2560) on non-Apple GPUs. */
  q2SplitK?: boolean;
  /** Coalesced vec4<f32> Split-K F32 C = 1 kernel (wg=128 = 4 warps per row) for DeltaNet ssm_beta / ssm_alpha projections on fast-sg32-f16. */
  fastF32?: boolean;
  /**
   * Fused LoRA epilogue (decode GEMV of an active adapter's site, see lora.ts): after the row's final reduction the writer adds
   * scale * dot(Bt[:, o], h[c, hOff..hOff + r]) per module of the site, in f32 and in the same operation order as the separate B pass
   * (loraUpWgsl): a = a + b * h over j, then y = y + scale * a. nd 2 is the swiglu form: the gate delta (module sel 0) and the up delta
   * (sel 1) are added BEFORE silu(g) * u. Extra bindings after params: B (packed f16 pairs on the f16 tiers, f32 on portable-wg-f32,
   * the layout of buildLoraSitePack), h ([C, R] f32, written by loraDownWgsl) and the site table as a uniform (ggmlLoraTable), so the
   * kernel reads at most 6 storage buffers. Omitted (the default): the kernel text is exactly the one without LoRA.
   */
  lora?: { nd: 1 | 2 };
  /**
   * Row map (the script-aware MTP draft head, ../draftRows.ts): output row r reads matrix row rowIds[dstOff + r] + rowOff0, a u32 table bound right after
   * params, so a GEMV over any chosen rows reads them where they are and no weight is copied. rowOff0 is a wrapping u32: -row0 for a row slice that starts at
   * row0. Store mode, one matrix, C = 1, no LoRA. A row's arithmetic is the same kernel's, so its value is bit-identical to the unmapped one.
   */
  rowMap?: boolean;
}

/** Most activation columns one GGUF GEMV dispatch takes (a verify pass of up to 15 drafts; the Q2 word-fold family runs every C up to this). */
export const GGML_GEMV_MAX_C = 16;

/** Modules of one fused LoRA site in the GEMV epilogue's uniform table (lora.ts LORA_SITE_MODS_MAX). */
export const GGML_LORA_TABLE_MODS = 3;
/**
 * The uniform the fused LoRA epilogue reads: { R (h row stride), nm, 0, 0 } then GGML_LORA_TABLE_MODS module records of 8 words
 * { rows, r, hOff, bOff, dstOff, scale (f32 bits), sel, 0 }, exactly the module table of buildLoraSitePack (`table`, 8 words per module).
 */
export function ggmlLoraTable(R: number, nm: number, table: Uint32Array): ArrayBuffer {
  if (nm < 1 || nm > GGML_LORA_TABLE_MODS || table.length < nm * 8) throw Error(`ggml gemv lora: a site has 1 to ${GGML_LORA_TABLE_MODS} modules, got ${nm}`);
  const b = new ArrayBuffer(16 + GGML_LORA_TABLE_MODS * 32), u = new Uint32Array(b);
  u[0] = R; u[1] = nm;
  u.set(table.subarray(0, nm * 8), 4);
  return b;
}

/** Rank steps per loop trip of the fused epilogue dot: the loads of a trip are independent, so they issue together instead of one per trip. */
const LORA_EPI_UNROLL = 8;
/** Bindings, the table struct and loraDelta(v, s, sel, c) for the fused LoRA epilogue; `first` is the first free binding (after params). */
function ggmlLoraDecls(o: GgmlGemvOpts, first: number): string {
  if (!o.lora) return '';
  if ((o.lora.nd === 2) !== (o.mode === 'swiglu')) throw Error('ggml gemv lora: nd 2 is the swiglu (gate + up) epilogue, nd 1 every other mode');
  return `struct LMod { rows: u32, r: u32, hOff: u32, bOff: u32, dstOff: u32, scale: f32, sel: u32, p7: u32 }
struct LTab { R: u32, nm: u32, p2: u32, p3: u32, m: array<LMod, ${GGML_LORA_TABLE_MODS}> }
@group(0) @binding(${first}) var<storage, read> lB: array<${o.xf16 ? 'u32' : 'f32'}>;
@group(0) @binding(${first + 1}) var<storage, read> lH: array<f32>;
@group(0) @binding(${first + 2}) var<uniform> lT: LTab;
${o.xf16 ? 'fn lbw(i: u32) -> f32 { let v = unpack2x16float(lB[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }' : 'fn lbw(i: u32) -> f32 { return lB[i]; }'}
fn loraDelta(v: f32, s: u32, sel: u32, c: u32) -> f32 {
  var y = v;
  for (var k = 0u; k < lT.nm; k = k + 1u) {
    let m = lT.m[k];
    if (m.sel == sel && s >= m.dstOff && s < m.dstOff + m.rows) {
      let o = s - m.dstOff; let hb = c * lT.R + m.hOff;
      var a = 0.0;
      // ${LORA_EPI_UNROLL} independent loads first, then the same serial a = a + b * h chain (j ascending) as the B pass
      var j = 0u;
      for (; j + ${LORA_EPI_UNROLL}u <= m.r; j = j + ${LORA_EPI_UNROLL}u) {
        let b0 = lbw(m.bOff + (j + 0u) * m.rows + o); let h0 = lH[hb + j + 0u]; let b1 = lbw(m.bOff + (j + 1u) * m.rows + o); let h1 = lH[hb + j + 1u]; let b2 = lbw(m.bOff + (j + 2u) * m.rows + o); let h2 = lH[hb + j + 2u]; let b3 = lbw(m.bOff + (j + 3u) * m.rows + o); let h3 = lH[hb + j + 3u]; let b4 = lbw(m.bOff + (j + 4u) * m.rows + o); let h4 = lH[hb + j + 4u]; let b5 = lbw(m.bOff + (j + 5u) * m.rows + o); let h5 = lH[hb + j + 5u]; let b6 = lbw(m.bOff + (j + 6u) * m.rows + o); let h6 = lH[hb + j + 6u]; let b7 = lbw(m.bOff + (j + 7u) * m.rows + o); let h7 = lH[hb + j + 7u];
        a = a + b0 * h0; a = a + b1 * h1; a = a + b2 * h2; a = a + b3 * h3; a = a + b4 * h4; a = a + b5 * h5; a = a + b6 * h6; a = a + b7 * h7;
      }
      for (; j < m.r; j = j + 1u) { a = a + lbw(m.bOff + j * m.rows + o) * lH[hb + j]; }
      y = y + m.scale * a;
    }
  }
  return y;
}`;
}

/** First word of the matrix row behind the output row expression `r`: the row itself, or the one the row map names for it. */
function rowBase(o: GgmlGemvOpts, r: string, off = 'rowOff0', rw = 'rowWords'): string {
  return `(${o.rowMap ? `rowIds[params.dstOff + ${r}]` : r} + params.${off}) * params.${rw}`;
}
/** Declarations after params: the fused LoRA epilogue's bindings, or the row map. */
function gemvExtraDecls(o: GgmlGemvOpts, first: number): string[] {
  if (o.lora) return [ggmlLoraDecls(o, first)];
  return o.rowMap ? [`@group(0) @binding(${first}) var<storage, read> rowIds: array<u32>;`] : [];
}

/** WGSL functions `uScale<sfx>(ub, j) -> vec3<f32>` and `uCodes<sfx>(ub, j, w) -> vec4<f32>` over the u32 array `buf`, plus `unitWord(u)` / `unitSub(u)`. */
export function typeFns(type: number, sfx: string, buf: string): string {
  const q = gpuQuant(type), GW = q.gpuWords;
  // units (32 weights) per block: 1 (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, F16, F32), 4 (Q1_0, PQ2_0, PTQ1_0), 8 (K-quants, IQ4_XS, TQ1_0, TQ2_0)
  const upb = Math.max(1, q.blockElems / 32), upbShift = Math.log2(upb);
  const sh4 = 'vec4<u32>(0u, 8u, 16u, 24u)';
  const nib = (word: string, shift: string, mask = '15u') => `((vec4<u32>(${word} >> ${shift}) >> ${sh4}) & vec4<u32>(${mask}))`;
  let scale = '', codes = '', fns = '';
  switch (type) {
    case GGML.Q1_0:
      // ggml dequantize_row_q1_0: a set bit is +d, a clear bit is -d (weight = d * (2 * bit - 1), exact in f32). Unit j of the block is qs word 1 + j.
      scale = `let d = unpack2x16float(${buf}[ub]).x; return vec3<f32>(d, d, 0.0);`;
      codes = `let wd = ${buf}[ub + 1u + j]; return vec4<f32>((vec4<u32>(wd >> (4u * w)) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u)) * 2.0 - vec4<f32>(1.0);`;
      break;
    case GGML.Q2_0: case GGML.PQ2_0: case GGML.PTQ1_0:
      // PTQ1_0 is repacked to the PQ2_0 GPU block at load (dequant.ts repackForGpu), so it shares this decoder word for word.
      // ggml dequantize_row_q2_0: (code - 1) * d with 2-bit codes, 16 per word, lowest bits first. Unit j of the block is qs words 2j and 2j + 1;
      // 4-weight group w (0..7) is byte (w & 3) of word 2j + (w >> 2).
      scale = `let d = unpack2x16float(${buf}[ub]).x; return vec3<f32>(d, d, 0.0);`;
      codes = `let wd = ${buf}[ub + 1u + 2u * j + (w >> 2u)]; return vec4<f32>((vec4<u32>(wd >> ((w & 3u) * 8u)) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u)) - vec4<f32>(1.0);`;
      break;
    case GGML.TQ1_0: case GGML.TQ2_0: {
      // Repacked at load into TWO PQ2_0 GPU blocks (9 words each, same f16 d in both) per 256 weights: unit j (0..7) of the block is unit j & 3 of PQ2_0 block j >> 2.
      const pb = `(ub + 9u * (j >> 2u))`;
      scale = `let d = unpack2x16float(${buf}[${pb}]).x; return vec3<f32>(d, d, 0.0);`;
      codes = `let wd = ${buf}[${pb} + 1u + 2u * (j & 3u) + (w >> 2u)]; return vec4<f32>((vec4<u32>(wd >> ((w & 3u) * 8u)) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u)) - vec4<f32>(1.0);`;
      break;
    }
    case GGML.Q4_1:
      // ggml dequantize_row_q4_1: d * q + m with q 0..15; the unit contract is a * q - b, so b = -m (the f32 sum is the same).
      scale = `let dm = unpack2x16float(${buf}[ub]); return vec3<f32>(dm.x, dm.x, -dm.y);`;
      codes = `let wd = ${buf}[ub + 1u + (w & 3u)]; return vec4<f32>(${nib('wd', '((w >> 2u) * 4u)')});`;
      break;
    case GGML.Q5_1:
      scale = `let dm = unpack2x16float(${buf}[ub]); return vec3<f32>(dm.x, dm.x, -dm.y);`;
      codes = `let wd = ${buf}[ub + 2u + (w & 3u)]; let qh = ${buf}[ub + 1u];
  let hb = (vec4<u32>(qh >> (4u * w)) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
  return vec4<f32>(${nib('wd', '((w >> 2u) * 4u)')} | (hb << vec4<u32>(4u)));`;
      break;
    case GGML.IQ4_NL:
      // the Q4_0 block with the IQ4 codebook: weight = d * kvalues[nibble]
      scale = `let d = unpack2x16float(${buf}[ub]).x; return vec3<f32>(d, d, 0.0);`;
      codes = `let wd = ${buf}[ub + 1u + (w & 3u)];
  let n = ${nib('wd', '((w >> 2u) * 4u)')};
  return vec4<f32>(KV${sfx}[n.x], KV${sfx}[n.y], KV${sfx}[n.z], KV${sfx}[n.w]);`;
      break;
    case GGML.Q2_K:
      // ggml dequantize_row_q2_K: weight = dl * q - ml per 16 weights with dl = d * (sc & 15), ml = dmin * (sc >> 4). A sub-block has its own min, which the
      // (a, a2, b) unit contract cannot carry, so the scale is 1 and the codes return the finished weight (the same two f32 roundings as ggml).
      // Words: scales[16] @0..3, qs[64] @4..19, d | dmin @20. Unit j: qs bytes 32 (j >> 2) + t, shift 2 (j & 3); sub-block scale byte 2 j + (t >> 4).
      scale = 'return vec3<f32>(1.0, 1.0, 0.0);';
      codes = `let wd = ${buf}[ub + 4u + 8u * (j >> 2u) + w];
  let si = 2u * j + (w >> 2u);
  let sb = (${buf}[ub + (si >> 2u)] >> ((si & 3u) * 8u)) & 255u;
  let dd = unpack2x16float(${buf}[ub + 20u]);
  return vec4<f32>(${nib('wd', '((j & 3u) * 2u)', '3u')}) * (dd.x * f32(sb & 15u)) - vec4<f32>(dd.y * f32(sb >> 4u));`;
      break;
    case GGML.Q3_K:
      // ggml dequantize_row_q3_K: weight = d * (scale - 32) * (q2 - (hmask bit ? 0 : 4)). Words (112 B): hmask[32] @0..7, qs[64] @8..23, scales[12] @24..26, d @27 (low half).
      // Unit j: qs bytes 32 (j >> 2) + t, shift 2 (j & 3); hmask byte t, bit j; the two 16-weight halves use scales 2 j and 2 j + 1.
      fns = `fn q3sc${sfx}(ub: u32, i: u32) -> i32 {
  let lb = ${buf}[ub + 24u + ((i & 7u) >> 2u)] >> ((i & 3u) * 8u);
  let lo = select(lb & 15u, (lb >> 4u) & 15u, i >= 8u);
  let hi = ((${buf}[ub + 26u] >> ((i & 3u) * 8u)) >> (2u * (i >> 2u))) & 3u;
  return i32(lo | (hi << 4u)) - 32;
}
`;
      scale = `let d = unpack2x16float(${buf}[ub + 27u]).x;
  return vec3<f32>(d * f32(q3sc${sfx}(ub, 2u * j)), d * f32(q3sc${sfx}(ub, 2u * j + 1u)), 0.0);`;
      codes = `let qw = ${buf}[ub + 8u + 8u * (j >> 2u) + w]; let hw = ${buf}[ub + w];
  return vec4<f32>(${nib('qw', '((j & 3u) * 2u)', '3u')}) + 4.0 * vec4<f32>(${nib('hw', 'j', '1u')}) - vec4<f32>(4.0);`;
      break;
    case GGML.Q4_0:
      scale = `let d = unpack2x16float(${buf}[ub]).x; return vec3<f32>(d, d, 0.0);`;
      codes = `let wd = ${buf}[ub + 1u + (w & 3u)]; return vec4<f32>(${nib('wd', '((w >> 2u) * 4u)')}) - vec4<f32>(8.0);`;
      break;
    case GGML.Q5_0:
      scale = `let d = unpack2x16float(${buf}[ub]).x; return vec3<f32>(d, d, 0.0);`;
      // 4 weights 4w..4w+3: low (w < 4) or high (w >= 4) nibbles of one qs word, fifth bits = bits 4w..4w+3 of qh
      codes = `let wd = ${buf}[ub + 2u + (w & 3u)]; let qh = ${buf}[ub + 1u];
  let hb = (vec4<u32>(qh >> (4u * w)) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u);
  return vec4<f32>(${nib('wd', '((w >> 2u) * 4u)')} | (hb << vec4<u32>(4u))) - vec4<f32>(16.0);`;
      break;
    case GGML.IQ4_XS:
      scale = `let w0 = ${buf}[ub]; let sl = ${buf}[ub + 1u];
  let ls = ((sl >> (4u * j)) & 15u) | ((((w0 >> 16u) >> (2u * j)) & 3u) << 4u);
  let a = unpack2x16float(w0).x * f32(i32(ls) - 32);
  return vec3<f32>(a, a, 0.0);`;
      codes = `let wd = ${buf}[ub + 2u + 4u * j + (w & 3u)];
  let n = ${nib('wd', '((w >> 2u) * 4u)')};
  return vec4<f32>(KV${sfx}[n.x], KV${sfx}[n.y], KV${sfx}[n.z], KV${sfx}[n.w]);`;
      break;
    case GGML.Q8_0:
      scale = `let d = unpack2x16float(${buf}[ub]).x; return vec3<f32>(d, d, 0.0);`;
      codes = `let wd = ${buf}[ub + 1u + w]; return vec4<f32>((vec4<i32>(bitcast<i32>(wd)) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));`;
      break;
    case GGML.Q4_K: case GGML.Q5_K: {
      const sb = (i: string) => `((${buf}[ub + 1u + ((${i}) >> 2u)] >> (((${i}) & 3u) * 8u)) & 255u)`;
      scale = `let dd = unpack2x16float(${buf}[ub]);
  var sc = 0u; var mn = 0u;
  if (j < 4u) { sc = ${sb('j')} & 63u; mn = ${sb('j + 4u')} & 63u; }
  else { sc = (${sb('j + 4u')} & 15u) | ((${sb('j - 4u')} >> 6u) << 4u); mn = (${sb('j + 4u')} >> 4u) | ((${sb('j')} >> 6u) << 4u); }
  let a = dd.x * f32(sc);
  return vec3<f32>(a, a, dd.y * f32(mn));`;
      codes = type === GGML.Q4_K
        ? `let wd = ${buf}[ub + 4u + 8u * (j >> 1u) + w]; return vec4<f32>(${nib('wd', '((j & 1u) * 4u)')});`
        : `let wd = ${buf}[ub + 12u + 8u * (j >> 1u) + w];
  let hw = ${buf}[ub + 4u + w];
  return vec4<f32>(${nib('wd', '((j & 1u) * 4u)')}) + 16.0 * vec4<f32>(${nib('hw', 'j', '1u')});`;
      break;
    }
    case GGML.Q6_K:
      scale = `let d = unpack2x16float(${buf}[ub + 52u]).x;
  let i0 = 2u * j; let i1 = i0 + 1u;
  let s0 = bitcast<i32>(((${buf}[ub + 48u + (i0 >> 2u)] >> ((i0 & 3u) * 8u)) & 255u) << 24u) >> 24u;
  let s1 = bitcast<i32>(((${buf}[ub + 48u + (i1 >> 2u)] >> ((i1 & 3u) * 8u)) & 255u) << 24u) >> 24u;
  return vec3<f32>(d * f32(s0), d * f32(s1), 0.0);`;
      codes = `let h = j >> 2u; let c = j & 3u;
  let lw = ${buf}[ub + 16u * h + 8u * (c & 1u) + w];
  let hw = ${buf}[ub + 32u + 8u * h + w];
  return vec4<f32>(${nib('lw', '((c >> 1u) * 4u)')} | (${nib('hw', '(2u * c)', '3u')} << vec4<u32>(4u))) - vec4<f32>(32.0);`;
      break;
    case GGML.F16:
      scale = 'return vec3<f32>(1.0, 1.0, 0.0);';
      codes = `let a = unpack2x16float(${buf}[ub + 2u * w]); let b = unpack2x16float(${buf}[ub + 2u * w + 1u]); return vec4<f32>(a, b);`;
      break;
    case GGML.F32:
      scale = 'return vec3<f32>(1.0, 1.0, 0.0);';
      codes = `return vec4<f32>(bitcast<f32>(${buf}[ub + 4u * w]), bitcast<f32>(${buf}[ub + 4u * w + 1u]), bitcast<f32>(${buf}[ub + 4u * w + 2u]), bitcast<f32>(${buf}[ub + 4u * w + 3u]));`;
      break;
    default: throw Error('ggml wgsl: unsupported type ' + type);
  }
  const pre = fns + (type === GGML.IQ4_XS || type === GGML.IQ4_NL ? `var<private> KV${sfx}: array<f32, 16> = array<f32, 16>(${KVALUES_IQ4NL.map((v) => `${v}.0`).join(', ')});\n` : '');
  return `${pre}fn uScale${sfx}(ub: u32, j: u32) -> vec3<f32> {
  ${scale}
}
fn uCodes${sfx}(ub: u32, j: u32, w: u32) -> vec4<f32> {
  ${codes}
}
fn unitWord${sfx}(u: u32) -> u32 { return ${upb > 1 ? `(u >> ${upbShift}u) * ${GW}u` : `u * ${GW}u`}; }
fn unitSub${sfx}(u: u32) -> u32 { return ${upb > 1 ? `u & ${upb - 1}u` : '0u'}; }`;
}

export function ggmlGemvName(o: GgmlGemvOpts): string {
  if (o.rowMap) return `${ggmlGemvName({ ...o, rowMap: undefined })}-map`;
  const lo = o.lora ? `-lora${o.lora.nd}` : '';
  if (f32FastEligible(o)) return `ggml-F32-f32f-${o.mode}-w128-sg`;
  if (q2SplitKEligible(o)) { const g = q2SplitKGeom(o); return `ggml-${gpuQuant(o.type).name}-q2sk-${o.mode}-r${g.R}w${g.wg}-sg`; }
  if (q2McEligible(o)) { const g = q2McGeom(o.mode, o.C, !!o.q2FastC1); return `ggml-${gpuQuant(o.type).name}-q2mc-${o.mode}-c${o.C}-r${g.R}k${g.KL}w${g.wg}${o.out16 ? '-o16' : ''}-sg${lo}`; }
  if (q4FastEligible(o)) return `ggml-Q4_0-q4f-${o.mode}-r${Q4_FAST_GEOM.R}w${Q4_FAST_GEOM.wg}${o.out16 ? '-o16' : ''}-sg${lo}`;
  if (k1Eligible(o)) { const g = k1Geom(o); return `ggml-${gpuQuant(o.type).name}-k1-${o.mode}-r${g.R}w${g.wg}${o.out16 ? '-o16' : ''}-sg${lo}`; }
  if (kMcEligible(o)) { const g = kMcGeom(o.mode, o.C, o.type); return `ggml-${gpuQuant(o.type).name}-kmc-${o.mode}-c${o.C}-r${g.R}k${g.KL}w${g.wg}${o.out16 ? '-o16' : ''}-sg${lo}`; }
  if (q2FastEligible(o)) { const v = Q2_FAST[o.mode === 'swiglu' ? 'swiglu' : 'rw']; return `ggml-${gpuQuant(o.type).name}-q2f-${o.mode}-r${v.R}${o.xf16 ? '-x16' : '-x32'}${o.out16 ? '-o16' : ''}-${o.reduce === 'subgroup' ? 'sg' : 'wg'}${lo}`; }
  if (q1FastEligible(o)) { const v = Q1_FAST[o.mode === 'swiglu' ? 'swiglu' : 'rw']; return `ggml-Q1_0-q1f-${o.mode}-r${v.R}${o.xf16 ? '-x16' : '-x32'}${o.out16 ? '-o16' : ''}-${o.reduce === 'subgroup' ? 'sg' : 'wg'}${lo}`; }
  return `ggml-${gpuQuant(o.type).name}${o.type2 !== undefined && o.type2 !== o.type ? '+' + gpuQuant(o.type2).name : ''}-${o.mode}-c${o.C}${o.xf16 ? '-x16' : '-x32'}${o.out16 ? '-o16' : ''}-${o.reduce === 'subgroup' ? 'sg' : 'wg'}${lo}`;
}

/** Bindings: 0 w (gate), [1 w2 (up), swiglu only], then x, dst, params, and with `lora` the B, h and table bindings (ggmlLoraDecls). Params: see ggmlGemvParams. */
export function ggmlGemvWgsl(o: GgmlGemvOpts): string {
  const { C, mode } = o;
  if (C < 1 || C > GGML_GEMV_MAX_C) throw Error(`ggml gemv: C 1..${GGML_GEMV_MAX_C}`);
  if (o.rowMap && (C !== 1 || mode !== 'store' || o.lora || o.q2SplitK || o.fastF32)) throw Error('ggml gemv: a row map is the C = 1 store GEMV of one matrix, without LoRA, split-K or the F32 kernel');
  if (f32FastEligible(o)) return ggmlF32FastWgsl(o);
  if (q2SplitKEligible(o)) return ggmlQ2SplitKWgsl(o);
  if (q2McEligible(o)) return ggmlQ2McWgsl(o, q2McGeom(o.mode, o.C, !!o.q2FastC1));
  if (q4FastEligible(o)) return ggmlQ4FastWgsl(o);
  if (k1Eligible(o)) return ggmlK1Wgsl(o);
  if (kMcEligible(o)) return ggmlKMcWgsl(o);
  if (q2FastEligible(o)) return ggmlQ2GemvWgsl(o, Q2_FAST[mode === 'swiglu' ? 'swiglu' : 'rw']);
  if (q1FastEligible(o)) return ggmlQ1GemvWgsl(o, Q1_FAST[mode === 'swiglu' ? 'swiglu' : 'rw']);
  return ggmlGemvGenericWgsl(o);
}

/** The generic one-row-per-workgroup kernel (every type, C 1..8); the Q1_0 fast path above replaces it for Q1_0, C = 1. */
export function ggmlGemvGenericWgsl(o: GgmlGemvOpts): string {
  const { C, mode } = o;
  if (o.out16 && !o.xf16) throw Error('ggml gemv: an f16 output needs f16 activations (shader-f16)');
  if (o.out16 && mode !== 'swiglu') throw Error('ggml gemv: out16 is the swiglu output only');
  if (o.reduce === 'subgroup' && !o.xf16) throw Error('ggml gemv: the subgroup tier runs shader-f16');
  const sw = mode === 'swiglu';
  const cols = Array.from({ length: C }, (_, i) => i);
  const NV = sw ? 2 * C : C;
  const L: string[] = [];
  if (o.xf16) L.push('enable f16;');
  if (o.reduce === 'subgroup') L.push('enable subgroups;');
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, p10: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<${o.xf16 ? 'vec4<f16>' : 'vec4<f32>'}>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push(`@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(...gemvExtraDecls(o, b));
  if (o.reduce === 'workgroup') L.push(`var<workgroup> red: array<f32, ${32 * NV}>;`);
  L.push(typeFns(o.type, '', 'wq'));
  if (sw) L.push(typeFns(o.type2 ?? o.type, 'U', 'wq2'));
  L.push('@compute @workgroup_size(32)');
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {');
  L.push('  let row = wid.x + nwg.x * wid.y;');
  L.push('  let rr = min(row, params.rows - 1u);');
  L.push(`  let rb = ${rowBase(o, 'rr')};`);
  if (sw) L.push('  let rbU = (rr + params.rowOff1) * params.rowWords2;');
  for (const c of cols) { L.push(`  var a${c} = 0.0;`); if (sw) L.push(`  var u${c} = 0.0;`); }
  L.push('  for (var u = lane; u < params.units; u = u + 32u) {');
  L.push('    let ub = rb + unitWord(u); let j = unitSub(u);');
  L.push('    let sc = uScale(ub, j);');
  if (sw) L.push('    let ubU = rbU + unitWordU(u); let jU = unitSubU(u); let sc2 = uScaleU(ubU, jU);');
  L.push('    for (var w = 0u; w < 8u; w = w + 1u) {');
  L.push('      let ak = select(sc.x, sc.y, w >= 4u);');
  L.push('      let wv = uCodes(ub, j, w) * ak - sc.z;');
  if (sw) L.push('      let ak2 = select(sc2.x, sc2.y, w >= 4u);\n      let wv2 = uCodesU(ubU, jU, w) * ak2 - sc2.z;');
  for (const c of cols) {
    const xl = `${o.xf16 ? 'vec4<f32>(x[' : '(x['}${c}u * params.xStride4 + u * 8u + w]${o.xf16 ? ')' : ')'}`;
    L.push(`      { let xv = ${xl}; a${c} = a${c} + dot(wv, xv);${sw ? ` u${c} = u${c} + dot(wv2, xv);` : ''} }`);
  }
  L.push('    }');
  L.push('  }');
  const accs = cols.flatMap((c) => (sw ? [`a${c}`, `u${c}`] : [`a${c}`]));
  if (o.reduce === 'subgroup') {
    for (const a of accs) L.push(`  let t_${a} = subgroupAdd(${a});`);
  } else {
    accs.forEach((a, i) => L.push(`  red[${i * 32}u + lane] = ${a};`));
    L.push('  workgroupBarrier();');
    for (const st of [16, 8, 4, 2, 1]) {
      L.push(`  if (lane < ${st}u) {`);
      accs.forEach((_, i) => L.push(`    red[${i * 32}u + lane] = red[${i * 32}u + lane] + red[${i * 32}u + lane + ${st}u];`));
      L.push('  }');
      L.push('  workgroupBarrier();');
    }
    accs.forEach((a, i) => L.push(`  let t_${a} = red[${i * 32}u];`));
  }
  L.push('  if (lane == 0u && row < params.rows) {');
  for (const c of cols) {
    const at = `dst[${c}u * params.dstStride + params.dstOff + row]`;
    if (o.lora) {
      // fused LoRA: the site row is dstOff + row; the base value first, then + scale * (B h) (the gate and up deltas before the activation)
      if (mode === 'swiglu') {
        L.push(`    { let g = loraDelta(t_a${c}, params.dstOff + row, 0u, ${c}u); let v = loraDelta(t_u${c}, params.dstOff + row, 1u, ${c}u);`);
        const e = 'g / (1.0 + exp(-g)) * v';
        L.push(`      ${at} = ${o.out16 ? `f16(${e})` : e}; }`);
      } else L.push(`    ${at} = loraDelta(${mode === 'add' ? `${at} + t_a${c}` : `t_a${c}`}, params.dstOff + row, 0u, ${c}u);`);
      continue;
    }
    if (mode === 'store') L.push(`    ${at} = t_a${c};`);
    else if (mode === 'add') L.push(`    ${at} = ${at} + t_a${c};`);
    else {
      const e = `t_a${c} / (1.0 + exp(-t_a${c})) * t_u${c}`;
      L.push(`    ${at} = ${o.out16 ? `f16(${e})` : e};`);
    }
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

/**
 * Fused LoRA epilogue of the R-row tile kernels (Q1_0 / Q2_0 fast paths, C = 1): lane k (k < R) writes row row0 + k, so the R per-row
 * B h dots run side by side instead of one after the other in lane 0. Every lane holds every reduced sum (subgroupAdd, or the workgroup
 * tree read after its last barrier); a lane picks its row's sums, then runs the same loraDelta. Only which lane stores changes.
 */
function rowTileLoraEpilogue(o: GgmlGemvOpts, R: number): string[] {
  const L: string[] = [];
  const sw = o.mode === 'swiglu';
  L.push('  var tA = t_a0;' + (sw ? ' var tU = t_u0;' : ''));
  for (let k = 1; k < R; k++) L.push(`  if (lane == ${k}u) { tA = t_a${k};${sw ? ` tU = t_u${k};` : ''} }`);
  L.push(`  let rl = row0 + lane;`);
  L.push(`  if (lane < ${R}u && rl < params.rows) {`);
  L.push('    let s = params.dstOff + rl;');
  if (sw) { const e = 'g / (1.0 + exp(-g)) * v'; L.push('    let g = loraDelta(tA, s, 0u, 0u); let v = loraDelta(tU, s, 1u, 0u);', `    dst[s] = ${o.out16 ? `f16(${e})` : e};`); }
  else L.push(`    dst[s] = loraDelta(${o.mode === 'add' ? 'dst[s] + tA' : 'tA'}, s, 0u, 0u);`);
  L.push('  }');
  return L;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Q1_0 decode fast path (C == 1, Q1_0 gate and, for swiglu, Q1_0 up). A 128-weight Q1_0 block is 20 B but its 128 f16 activations are
// 256 B, and decoding a sign bit with shifts, masks and int to float converts costs about 4 scalar ALU ops per weight, which is what
// bound the generic one-row-per-workgroup kernel (a kernel that only converts and multiplies runs at the memory roofline, measured).
// This kernel
//   * tiles R output rows per 32-lane workgroup: a lane loads its 8 activation vec4 once and reuses them for all R rows,
//   * decodes 4 sign bits per step with one 16-entry vec4 table of (+-1, +-1, +-1, +-1) in workgroup memory (256 B, filled by the first
//     16 lanes behind one barrier); a private-array table was measured 3x slower on Apple M1, so the table is workgroup memory,
//   * multiplies the unscaled sign dot of a 32-weight word by the block scale d once per word (no `- sc.z` term for a symmetric format),
//   * reads the 4 words of a block from 4 adjacent lanes, so one block's activations are 512 B contiguous across the lanes.
// Accumulation is f32 on every tier (f16 activations are widened on load). Weights, scales and signs are exact, so the only change from
// the generic kernel is the f32 summation order. Dispatch with ggmlGemvGrid(ceil(rows / ggmlGemvRowTile(o))).
export interface Q1FastVariant {
  /** Output rows per 32-lane workgroup. */
  R: number;
}
/** Measured on Apple M1 (Chrome, Bonsai-8B shapes): 8 rows is fastest for store / add, 4 rows for swiglu (two accumulators per row; 8 spills). */
export const Q1_FAST: { rw: Q1FastVariant; swiglu: Q1FastVariant } = { rw: { R: 8 }, swiglu: { R: 4 } };

export function q1FastEligible(o: GgmlGemvOpts): boolean {
  return o.type === GGML.Q1_0 && o.C === 1 && (o.mode !== 'swiglu' || o.type2 === undefined || o.type2 === GGML.Q1_0);
}
/** Output rows one workgroup covers: R for the Q1_0 fast path, 1 for every other kernel. */
export function ggmlGemvRowTile(o: GgmlGemvOpts): number {
  if (q2SplitKEligible(o)) return q2SplitKGeom(o).R;
  if (q2McEligible(o)) { const g = q2McGeom(o.mode, o.C, !!o.q2FastC1); return (g.wg / g.KL) * g.R; }
  if (q4FastEligible(o)) return (Q4_FAST_GEOM.wg / 32) * Q4_FAST_GEOM.R;
  if (k1Eligible(o)) { const g = k1Geom(o); return (g.wg / 32) * g.R; }
  if (kMcEligible(o)) { const g = kMcGeom(o.mode, o.C, o.type); return (g.wg / g.KL) * g.R; }
  return q2FastEligible(o) ? Q2_FAST[o.mode === 'swiglu' ? 'swiglu' : 'rw'].R : q1FastEligible(o) ? Q1_FAST[o.mode === 'swiglu' ? 'swiglu' : 'rw'].R : 1;
}

export function ggmlQ1GemvWgsl(o: GgmlGemvOpts, v: Q1FastVariant): string {
  if (o.type !== GGML.Q1_0 || o.C !== 1) throw Error('ggml q1 gemv: Q1_0, C = 1 only');
  if (o.mode === 'swiglu' && o.type2 !== undefined && o.type2 !== GGML.Q1_0) throw Error('ggml q1 gemv: swiglu requires Q1_0 for both matrices');
  if (!Number.isInteger(v.R) || v.R < 1) throw Error('ggml q1 gemv: R must be a positive integer');
  if (o.out16 && !o.xf16) throw Error('ggml gemv: an f16 output needs f16 activations (shader-f16)');
  if (o.out16 && o.mode !== 'swiglu') throw Error('ggml gemv: out16 is the swiglu output only');
  if (o.reduce === 'subgroup' && !o.xf16) throw Error('ggml gemv: the subgroup tier runs shader-f16');
  const sw = o.mode === 'swiglu', R = v.R, ks = Array.from({ length: R }, (_, k) => k);
  const NV = sw ? 2 * R : R;
  const L: string[] = [];
  if (o.xf16) L.push('enable f16;');
  if (o.reduce === 'subgroup') L.push('enable subgroups;');
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, p10: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<${o.xf16 ? 'vec4<f16>' : 'vec4<f32>'}>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push(`@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(...gemvExtraDecls(o, b));
  if (o.reduce === 'workgroup') L.push(`var<workgroup> red: array<f32, ${32 * NV}>;`);
  L.push('var<workgroup> SG: array<vec4<f32>, 16>;');
  L.push('@compute @workgroup_size(32)');
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {');
  // nibble n -> (+-1 x4): bit k set is +1, clear is -1 (ggml dequantize_row_q1_0); one write per lane, then a uniform barrier
  L.push('  if (lane < 16u) { SG[lane] = vec4<f32>(select(-1.0, 1.0, (lane & 1u) != 0u), select(-1.0, 1.0, (lane & 2u) != 0u), select(-1.0, 1.0, (lane & 4u) != 0u), select(-1.0, 1.0, (lane & 8u) != 0u)); }');
  L.push('  workgroupBarrier();');
  L.push(`  let row0 = (wid.x + nwg.x * wid.y) * ${R}u;`);
  for (const k of ks) {
    L.push(`  let r${k} = row0 + ${k}u;`);
    L.push(`  let rb${k} = ${rowBase(o, `min(r${k}, params.rows - 1u)`)};`);
    if (sw) L.push(`  let rc${k} = (min(r${k}, params.rows - 1u) + params.rowOff1) * params.rowWords2;`);
    L.push(`  var a${k} = 0.0;`);
    if (sw) L.push(`  var u${k} = 0.0;`);
  }
  // sum(sign * x) over one 32-weight word: 8 table lookups (4 sign bits each) and 8 vec4 dots against the activations x0..x7
  const wordDot = (wd: string) => '(' + Array.from({ length: 8 }, (_, i) => `dot(SG[(${wd} >> ${4 * i}u) & 15u], x${i})`).join(' + ') + ')';
  // lane = unit u = one 32-weight word; the 4 words of a block sit in 4 adjacent lanes
  L.push('  for (var u = lane; u < params.units; u = u + 32u) {');
  L.push('    let ub0 = (u >> 2u) * 5u; let j = 1u + (u & 3u);');
  for (let i = 0; i < 8; i++) L.push(`    let x${i} = ${o.xf16 ? 'vec4<f32>' : ''}(x[u * 8u + ${i}u]);`);
  for (const k of ks) {
    L.push(`    { let ub = rb${k} + ub0; a${k} = a${k} + unpack2x16float(wq[ub]).x * ${wordDot('wq[ub + j]')}; }`);
    if (sw) L.push(`    { let ub = rc${k} + ub0; u${k} = u${k} + unpack2x16float(wq2[ub]).x * ${wordDot('wq2[ub + j]')}; }`);
  }
  L.push('  }');
  const accs = ks.flatMap((k) => (sw ? [`a${k}`, `u${k}`] : [`a${k}`]));
  if (o.reduce === 'subgroup') {
    for (const a of accs) L.push(`  let t_${a} = subgroupAdd(${a});`);
  } else {
    accs.forEach((a, i) => L.push(`  red[${i * 32}u + lane] = ${a};`));
    L.push('  workgroupBarrier();');
    for (const st of [16, 8, 4, 2, 1]) {
      L.push(`  if (lane < ${st}u) {`);
      accs.forEach((_, i) => L.push(`    red[${i * 32}u + lane] = red[${i * 32}u + lane] + red[${i * 32}u + lane + ${st}u];`));
      L.push('  }');
      L.push('  workgroupBarrier();');
    }
    accs.forEach((a, i) => L.push(`  let t_${a} = red[${i * 32}u];`));
  }
  if (o.lora) L.push(...rowTileLoraEpilogue(o, R));
  else for (const k of ks) {
    L.push(`  if (lane == 0u && r${k} < params.rows) {`);
    const at = `dst[params.dstOff + r${k}]`;
    if (o.mode === 'store') L.push(`    ${at} = t_a${k};`);
    else if (o.mode === 'add') L.push(`    ${at} = ${at} + t_a${k};`);
    else { const e = `t_a${k} / (1.0 + exp(-t_a${k})) * t_u${k}`; L.push(`    ${at} = ${o.out16 ? `f16(${e})` : e};`); }
    L.push('  }');
  }
  L.push('}');
  return L.join('\n');
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Q2_0 / PQ2_0 decode fast path (C == 1; the ternary Bonsai-2 weights). Same structure as the Q1_0 fast path: R output rows per 32-lane workgroup, a lane
// loads the 16 activations of its u32 word once (four vec4) and reuses them for all R rows. A word holds 16 two-bit codes (weight = (code - 1) * d); the
// decode is a lookup of the 4 codes of each byte in a 256-entry vec4 table of (code - 1) values in workgroup memory (4 KiB, filled by the 32 lanes behind
// one barrier), so the per-weight work is one table load and a dot instead of the shift, mask, convert and subtract of the generic kernel. The block scale
// multiplies the unscaled dot of a word once. A block's words sit in adjacent lanes (Q2_0: 4 words, PQ2_0: 8). Accumulation is f32; the only change from the
// generic kernel is the f32 summation order. Dispatch with ggmlGemvGrid(ceil(rows / ggmlGemvRowTile(o))).
export interface Q2FastVariant {
  /** Output rows per 32-lane workgroup. */
  R: number;
}
/** Output rows per workgroup, store / add and swiglu (two accumulators per row). Chosen by the micro benchmark in scripts/bench-q2-gemv-chrome.mjs. */
export const Q2_FAST: { rw: Q2FastVariant; swiglu: Q2FastVariant } = { rw: { R: 8 }, swiglu: { R: 8 } };

/** Types whose GPU block is the Q2_0 / PQ2_0 one the fast kernel reads: PTQ1_0 is repacked to PQ2_0 at load. TQ1_0 / TQ2_0 are two PQ2_0 blocks per 256 weights (not one 256-code block), so they take the generic kernel. */
export const isTwoBitGpuType = (t: number): boolean => t === GGML.Q2_0 || t === GGML.PQ2_0 || t === GGML.PTQ1_0;

export function q2FastEligible(o: GgmlGemvOpts): boolean {
  const two = isTwoBitGpuType;
  return two(o.type) && o.C === 1 && (o.mode !== 'swiglu' || o.type2 === undefined || o.type2 === o.type);
}

export function ggmlQ2GemvWgsl(o: GgmlGemvOpts, v: Q2FastVariant): string {
  if (!isTwoBitGpuType(o.type) || o.C !== 1) throw Error('ggml q2 gemv: Q2_0 / PQ2_0 / PTQ1_0, C = 1 only');
  if (o.mode === 'swiglu' && o.type2 !== undefined && o.type2 !== o.type) throw Error('ggml q2 gemv: swiglu requires the same type for both matrices');
  if (!Number.isInteger(v.R) || v.R < 1) throw Error('ggml q2 gemv: R must be a positive integer');
  if (o.out16 && !o.xf16) throw Error('ggml gemv: an f16 output needs f16 activations (shader-f16)');
  if (o.out16 && o.mode !== 'swiglu') throw Error('ggml gemv: out16 is the swiglu output only');
  if (o.reduce === 'subgroup' && !o.xf16) throw Error('ggml gemv: the subgroup tier runs shader-f16');
  const q = gpuQuant(o.type), WB = q.blockElems / 16, BW = q.gpuWords; // qs words per block, words per GPU block
  const sw = o.mode === 'swiglu', R = v.R, ks = Array.from({ length: R }, (_, k) => k);
  const NV = sw ? 2 * R : R;
  const L: string[] = [];
  if (o.xf16) L.push('enable f16;');
  if (o.reduce === 'subgroup') L.push('enable subgroups;');
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, p10: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<${o.xf16 ? 'vec4<f16>' : 'vec4<f32>'}>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push(`@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(...gemvExtraDecls(o, b));
  if (o.reduce === 'workgroup') L.push(`var<workgroup> red: array<f32, ${32 * NV}>;`);
  L.push('var<workgroup> TB: array<vec4<f32>, 256>;');
  L.push('@compute @workgroup_size(32)');
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {');
  // byte -> (code - 1) x4: weight 0 is the lowest two bits (ggml dequantize_row_q2_0). 8 entries per lane, then a uniform barrier.
  L.push('  for (var e = 0u; e < 8u; e = e + 1u) { let n = lane * 8u + e; TB[n] = vec4<f32>(f32(n & 3u) - 1.0, f32((n >> 2u) & 3u) - 1.0, f32((n >> 4u) & 3u) - 1.0, f32(n >> 6u) - 1.0); }');
  L.push('  workgroupBarrier();');
  L.push(`  let row0 = (wid.x + nwg.x * wid.y) * ${R}u;`);
  for (const k of ks) {
    L.push(`  let r${k} = row0 + ${k}u;`);
    L.push(`  let rb${k} = ${rowBase(o, `min(r${k}, params.rows - 1u)`)};`);
    if (sw) L.push(`  let rc${k} = (min(r${k}, params.rows - 1u) + params.rowOff1) * params.rowWords2;`);
    L.push(`  var a${k} = 0.0;`);
    if (sw) L.push(`  var u${k} = 0.0;`);
  }
  const wordDot = (wd: string) => `(dot(TB[${wd} & 255u], x0) + dot(TB[(${wd} >> 8u) & 255u], x1) + dot(TB[(${wd} >> 16u) & 255u], x2) + dot(TB[${wd} >> 24u], x3))`;
  // lane = unit u = one 16-weight word; the WB words of a block sit in WB adjacent lanes; units = K / 32, so K / 16 words
  L.push('  for (var u = lane; u < params.units * 2u; u = u + 32u) {');
  L.push(`    let ub0 = (u / ${WB}u) * ${BW}u; let j = 1u + (u % ${WB}u);`);
  for (let i = 0; i < 4; i++) L.push(`    let x${i} = ${o.xf16 ? 'vec4<f32>' : ''}(x[u * 4u + ${i}u]);`);
  for (const k of ks) {
    L.push(`    { let ub = rb${k} + ub0; let wd = wq[ub + j]; a${k} = a${k} + unpack2x16float(wq[ub]).x * ${wordDot('wd')}; }`);
    if (sw) L.push(`    { let ub = rc${k} + ub0; let wd = wq2[ub + j]; u${k} = u${k} + unpack2x16float(wq2[ub]).x * ${wordDot('wd')}; }`);
  }
  L.push('  }');
  const accs = ks.flatMap((k) => (sw ? [`a${k}`, `u${k}`] : [`a${k}`]));
  if (o.reduce === 'subgroup') {
    for (const a of accs) L.push(`  let t_${a} = subgroupAdd(${a});`);
  } else {
    accs.forEach((a, i) => L.push(`  red[${i * 32}u + lane] = ${a};`));
    L.push('  workgroupBarrier();');
    for (const st of [16, 8, 4, 2, 1]) {
      L.push(`  if (lane < ${st}u) {`);
      accs.forEach((_, i) => L.push(`    red[${i * 32}u + lane] = red[${i * 32}u + lane] + red[${i * 32}u + lane + ${st}u];`));
      L.push('  }');
      L.push('  workgroupBarrier();');
    }
    accs.forEach((a, i) => L.push(`  let t_${a} = red[${i * 32}u];`));
  }
  if (o.lora) L.push(...rowTileLoraEpilogue(o, R));
  else for (const k of ks) {
    L.push(`  if (lane == 0u && r${k} < params.rows) {`);
    const at = `dst[params.dstOff + r${k}]`;
    if (o.mode === 'store') L.push(`    ${at} = t_a${k};`);
    else if (o.mode === 'add') L.push(`    ${at} = ${at} + t_a${k};`);
    else { const e = `t_a${k} / (1.0 + exp(-t_a${k})) * t_u${k}`; L.push(`    ${at} = ${o.out16 ? `f16(${e})` : e};`); }
    L.push('  }');
  }
  L.push('}');
  return L.join('\n');
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Q2_0 / PQ2_0 / PTQ1_0 word-fold multi-column GEMV (Lane 47C, `hmagic` decode), fast-sg32-f16 only, C = 1 .. GGML_GEMV_MAX_C.
// Port of youxai-moonshot-lab/register-blocked-verify/bench/kernels.mjs wfWgsl (fmt 't2', deq 'hmagic') to the GGUF GPU blocks:
//   Q2_0   one header word (f16 d in the low half) + 4 code words per 64 weights (5 words a block)
//   PQ2_0  one header word + 8 code words per 128 weights (9 words a block; PTQ1_0 is repacked to it at load)
// KL lanes share a row and walk its code words kl, kl + KL, ... (a KL lane segment reads KL consecutive words). A thread owns R rows x C columns
// of f32 accumulators. A word holds 16 two-bit codes; the f16 magic decode turns two codes into the f16 values 1024 + code with one AND and one
// OR per pair, and one f16 subtract of 1025 gives the exact integer code - 1. Each word is summed unscaled (one f32 FMA per weight per column, from 0), then
// enters the row's accumulator with one FMA by the block scale. Until v0.5 the scale multiplied every weight instead: one more multiply per weight, and at
// verify widths a decode of all R rows held in registers at once. Rows now run one after the other (row-first), so only one row's decoded word is live and
// the 16 activations a column stay f16 in registers until their FMA.
// Bit-exact family: per (row, column) the FMA sequence (words in the lane's order, codes 0..15 in order, then the scale) and the KL lane reduction are the
// same at every C and every R, so column c of a C-column pass equals the C = 1 pass on that column bit for bit: a verify column equals a plain decode
// step. R (rows per thread) and wg change only which rows a workgroup owns.
export interface Q2McGeom {
  /** Rows per thread. */
  R: number;
  /** Lanes per row (16 or 32; fixed for the whole family, it sets the lane partition and the reduction). */
  KL: number;
  /** Threads per workgroup (a multiple of KL). */
  wg: number;
}
/** Lanes per row of the word-fold multi-column family (32 across C >= 2 and q2FastC1; note discrete-GPU Split-K C = 1 uses 128 lanes across K and is verified by parity tests). */
export const Q2_MC_KL = 32;
/**
 * Geometry per mode and C (M1 Chrome, research/receipts/v050_wordfold_*.json, 4B PQ2_0 shapes). Rows share the activation loads, so more rows a thread are
 * better until the register file spills, which every measured point puts at 9 C + (matrices R) C > 84 live f32: 8 C for the f16 activations of a word, one
 * accumulator per row, matrix and column, one word sum per column.
 */
export function q2McGeom(mode: GgmlMode, C: number, fastC1 = false): Q2McGeom {
  if (fastC1 && C === 1 && mode !== 'swiglu') return { R: 8, KL: Q2_MC_KL, wg: 32 };
  const R = mode === 'swiglu' ? (C === 1 ? 2 : C <= 4 ? 4 : C === 5 ? 3 : C === 6 ? 2 : 1) : C <= 3 ? 4 : C === 4 ? 8 : C === 5 ? 6 : C === 6 ? 4 : C === 7 ? 3 : 2;
  return { R, KL: Q2_MC_KL, wg: 128 };
}
export function q2SplitKEligible(o: GgmlGemvOpts): boolean {
  return !!o.q2SplitK && isTwoBitGpuType(o.type) && o.reduce === 'subgroup' && o.xf16 && o.C === 1 && o.mode !== 'swiglu' && !o.lora;
}
export function q2SplitKGeom(_o: GgmlGemvOpts): { R: number; wg: number } {
  return { R: 8, wg: 128 };
}
/**
 * Split-K Q2_0 / PQ2_0 C = 1 decode GEMV for small-row wide-K matrices (e.g. down 2560x9216, ssm_out 2560x4096) on discrete GPUs:
 * all wg / 32 warps in a workgroup cooperate along K across R output rows with full activation reuse, reducing via subgroupAdd + 1 barrier.
 */
export function ggmlQ2SplitKWgsl(o: GgmlGemvOpts, g: { R: number; wg: number } = q2SplitKGeom(o)): string {
  if (!isTwoBitGpuType(o.type) || o.C !== 1 || o.mode === 'swiglu') throw Error('ggml q2 splitk: Q2_0/PQ2_0/PTQ1_0 C=1 store/add only');
  if (o.reduce !== 'subgroup' || !o.xf16) throw Error('ggml q2 splitk: fast-sg32-f16 only');
  const { R, wg } = g, warps = wg / 32;
  const q = gpuQuant(o.type), WB = q.blockElems / 16, BW = q.gpuWords, wShift = Math.log2(WB);
  const rows = Array.from({ length: R }, (_, i) => i), comps = ['x', 'y', 'z', 'w'];
  const hv = (T: string, h: string) => `vec4<f16>(${comps.map((cc) => `bitcast<vec2<f16>>(${T}.${cc}).${h}`).join(', ')})`;
  const L: string[] = [
    'enable f16;', 'enable subgroups;',
    'struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, col0: u32, p11: u32 }',
    '@group(0) @binding(0) var<storage, read> wq: array<u32>;',
    '@group(0) @binding(1) var<storage, read> x: array<vec4<f16>>;',
    '@group(0) @binding(2) var<storage, read_write> dst: array<f32>;',
    '@group(0) @binding(3) var<uniform> params: P;',
    `var<workgroup> sh: array<f32, ${warps * R}>;`,
    `@compute @workgroup_size(${wg})`,
    'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {',
    '  let lane = lid & 31u; let warp = lid >> 5u;',
    `  let row0 = (wid.x + nwg.x * wid.y) * ${R}u;`,
    '  let nW = params.units * 2u;',
  ];
  for (const r of rows) L.push(`  let rb${r} = (min(row0 + ${r}u, params.rows - 1u) + params.rowOff0) * params.rowWords;`);
  for (const r of rows) L.push(`  var a${r} = 0.0;`);
  L.push(`  for (var wi = lid; wi < nW; wi = wi + ${wg}u) {`);
  L.push(`    let bo = (wi >> ${wShift}u) * ${BW}u; let wo = bo + 1u + (wi & ${WB - 1}u);`);
  L.push('    let x0 = x[wi * 4u + 0u]; let x1 = x[wi * 4u + 1u]; let x2 = x[wi * 4u + 2u]; let x3 = x[wi * 4u + 3u];');
  for (const r of rows) {
    L.push(`    { let w = wq[rb${r} + wo]; let s = unpack2x16float(wq[rb${r} + bo]).x;`);
    L.push('      let T = ((vec4<u32>(w) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(0x00030003u)) | vec4<u32>(0x64006400u);');
    L.push('      let V = ((vec4<u32>(w) >> vec4<u32>(8u, 10u, 12u, 14u)) & vec4<u32>(0x00030003u)) | vec4<u32>(0x64006400u);');
    L.push('      var t0 = 0.0;');
    for (let k = 0; k < 4; k++) {
      L.push(`      { let q = ${hv(k & 1 ? 'V' : 'T', k > 1 ? 'y' : 'x')} - vec4<f16>(1025.0h);`);
      L.push('        ' + comps.map((p) => `t0 = fma(f32(q.${p}), f32(x${k}.${p}), t0);`).join(' '));
      L.push('      }');
    }
    L.push(`      a${r} = fma(t0, s, a${r}); }`);
  }
  L.push('  }');
  // Run every subgroupAdd unconditionally BEFORE any lane branch (avoids D3D12/DXC wave-op mis-predication on rows 1..R-1).
  for (const r of rows) L.push(`  let s_a${r} = subgroupAdd(a${r});`);
  L.push('  if (lane == 0u) {');
  for (const r of rows) L.push(`    sh[warp * ${R}u + ${r}u] = s_a${r};`);
  L.push('  }');
  L.push('  workgroupBarrier();');
  L.push('  if (lid == 0u) {');
  for (const r of rows) {
    const sum = Array.from({ length: warps }, (_, w) => `sh[${w * R + r}u]`).join(' + ');
    const rhs = o.mode === 'add' ? `dst[params.dstOff + row0 + ${r}u] + (${sum})` : sum;
    L.push(`    if (row0 + ${r}u < params.rows) { dst[params.dstOff + row0 + ${r}u] = ${rhs}; }`);
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}
/** Most columns one dispatch runs in the engine: past it the pass spills, and two narrow dispatches beat a wide one (C 8: 0.36 ms as 4 + 4, 0.51 ms as 8). */
export const Q2_MC_GROUP = 6;
/** The column groups [first column, columns] of a C column pass, as even as they come. The family is bit-exact, so the split changes no output bit. */
export function q2McGroups(C: number): [number, number][] {
  const n = Math.ceil(C / Q2_MC_GROUP), out: [number, number][] = [];
  for (let i = 0, c = 0; i < n; i++) { const k = Math.ceil((C - c) / (n - i)); out.push([c, k]); c += k; }
  return out;
}
export function q2McEligible(o: GgmlGemvOpts): boolean {
  return isTwoBitGpuType(o.type) && o.reduce === 'subgroup' && o.xf16 && o.C >= 1 && o.C <= GGML_GEMV_MAX_C && (o.mode !== 'swiglu' || o.type2 === undefined || o.type2 === o.type);
}

export function ggmlQ2McWgsl(o: GgmlGemvOpts, g: Q2McGeom = q2McGeom(o.mode, o.C)): string {
  if (!isTwoBitGpuType(o.type)) throw Error('ggml q2 mc gemv: Q2_0 / PQ2_0 / PTQ1_0 only');
  if (o.mode === 'swiglu' && o.type2 !== undefined && o.type2 !== o.type) throw Error('ggml q2 mc gemv: swiglu requires the same type for both matrices');
  if (o.reduce !== 'subgroup' || !o.xf16) throw Error('ggml q2 mc gemv: the fast-sg32-f16 tier only (subgroups and shader-f16)');
  if (o.C < 1 || o.C > GGML_GEMV_MAX_C) throw Error(`ggml q2 mc gemv: C 1..${GGML_GEMV_MAX_C}`);
  if (o.out16 && o.mode !== 'swiglu') throw Error('ggml gemv: out16 is the swiglu output only');
  const { R, KL, wg } = g;
  if (!Number.isInteger(R) || R < 1 || ![16, 32].includes(KL) || wg % KL || wg > 256) throw Error('ggml q2 mc gemv: bad geometry');
  const q = gpuQuant(o.type), WB = q.blockElems / 16, BW = q.gpuWords; // code words per block, words per GPU block
  const sw = o.mode === 'swiglu', C = o.C;
  const rows = Array.from({ length: R }, (_, i) => i), cols = Array.from({ length: C }, (_, i) => i), comps = ['x', 'y', 'z', 'w'];
  const mats = sw ? [['a', 'wq', 'rb', 'rowOff0', 'rowWords'], ['u', 'wq2', 'rc', 'rowOff1', 'rowWords2']] : [['a', 'wq', 'rb', 'rowOff0', 'rowWords']];
  const L: string[] = [];
  L.push('enable f16;', 'enable subgroups;');
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, col0: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<vec4<f16>>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push(`@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(...gemvExtraDecls(o, b));
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push(`  let kl = lid & ${KL - 1}u;`);
  L.push(`  let row0 = ((wid.x + nwg.x * wid.y) * ${wg / KL}u + lid / ${KL}u) * ${R}u;`);
  L.push('  let nW = params.units * 2u;');
  for (const r of rows) for (const [, , rb, off, rw] of mats) L.push(`  let ${rb}${r} = ${rowBase(o, `min(row0 + ${r}u, params.rows - 1u)`, off, rw)};`);
  for (const r of rows) for (const c of cols) for (const [a] of mats) L.push(`  var ${a}${r}_${c} = 0.0;`);
  const wShift = Math.log2(WB);
  L.push(`  for (var wi = kl; wi < nW; wi = wi + ${KL}u) {`);
  L.push(`    let bo = (wi >> ${wShift}u) * ${BW}u; let wo = bo + 1u + (wi & ${WB - 1}u);`);
  for (const c of cols) L.push('    ' + [0, 1, 2, 3].map((k) => `let x${c}_${k} = x[(params.col0 + ${c}u) * params.xStride4 + wi * 4u + ${k}u];`).join(' '));
  // per row (and matrix): the word, the block scale, the two magic vectors (codes 0..3 | 8..11 and 4..7 | 12..15), then 16 FMAs a column and the scale
  const hv = (T: string, h: string) => `vec4<f16>(${comps.map((cc) => `bitcast<vec2<f16>>(${T}.${cc}).${h}`).join(', ')})`;
  for (const r of rows) for (const [a, wbuf, rb] of mats) {
    L.push(`    { let w = ${wbuf}[${rb}${r} + wo]; let s = unpack2x16float(${wbuf}[${rb}${r} + bo]).x;`);
    L.push('      let T = ((vec4<u32>(w) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(0x00030003u)) | vec4<u32>(0x64006400u);');
    L.push('      let V = ((vec4<u32>(w) >> vec4<u32>(8u, 10u, 12u, 14u)) & vec4<u32>(0x00030003u)) | vec4<u32>(0x64006400u);');
    L.push('      ' + cols.map((c) => `var t${c} = 0.0;`).join(' '));
    for (let k = 0; k < 4; k++) {
      L.push(`      { let q = ${hv(k & 1 ? 'V' : 'T', k > 1 ? 'y' : 'x')} - vec4<f16>(1025.0h);`);
      for (const c of cols) L.push('        ' + comps.map((p) => `t${c} = fma(f32(q.${p}), f32(x${c}_${k}.${p}), t${c});`).join(' '));
      L.push('      }');
    }
    L.push('      ' + cols.map((c) => `${a}${r}_${c} = fma(t${c}, s, ${a}${r}_${c});`).join(' ') + ' }');
  }
  L.push('  }');
  for (const r of rows) for (const c of cols) for (const [a] of mats) {
    const v = `${a}${r}_${c}`;
    if (KL === 32) L.push(`  let t_${v} = subgroupAdd(${v});`);
    else { L.push(`  var t_${v} = ${v};`); for (let m = 1; m < KL; m *= 2) L.push(`  t_${v} = t_${v} + subgroupShuffleXor(t_${v}, ${m}u);`); }
  }
  L.push('  if (kl == 0u) {');
  for (const r of rows) {
    L.push(`    if (row0 + ${r}u < params.rows) {`);
    L.push(`      let s = params.dstOff + row0 + ${r}u;`);
    for (const c of cols) {
      const at = `dst[(params.col0 + ${c}u) * params.dstStride + s]`, ta = `t_a${r}_${c}`, tu = `t_u${r}_${c}`;
      if (o.lora) {
        if (sw) { const e = 'g / (1.0 + exp(-g)) * v'; L.push(`      { let g = loraDelta(${ta}, s, 0u, params.col0 + ${c}u); let v = loraDelta(${tu}, s, 1u, params.col0 + ${c}u); ${at} = ${o.out16 ? `f16(${e})` : e}; }`); }
        else L.push(`      ${at} = loraDelta(${o.mode === 'add' ? `${at} + ${ta}` : ta}, s, 0u, params.col0 + ${c}u);`);
      } else if (o.mode === 'store') L.push(`      ${at} = ${ta};`);
      else if (o.mode === 'add') L.push(`      ${at} = ${at} + ${ta};`);
      else { const e = `${ta} / (1.0 + exp(-${ta})) * ${tu}`; L.push(`      ${at} = ${o.out16 ? `f16(${e})` : e};`); }
    }
    L.push('    }');
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

/** Geometry of the coalesced 4-lanes-per-block (8 blocks per warp) Q4_0 single-column decode kernel (ggmlQ4FastWgsl). */
export const Q4_FAST_GEOM = { R: 4, wg: 64 } as const;

export function q4FastEligible(o: GgmlGemvOpts): boolean {
  return o.fastQ4 !== false && o.type === GGML.Q4_0 && o.reduce === 'subgroup' && o.xf16 && o.C === 1 && (o.mode !== 'swiglu' || o.type2 === undefined || o.type2 === GGML.Q4_0);
}

/**
 * Coalesced 4-lanes-per-block (8 Q4_0 blocks = 160 consecutive bytes per warp) C = 1 decode GEMV for Q4_0 on fast-sg32-f16.
 * Loads activations once and folds out the -8 zero-point across R = 4 output rows with zero workgroup memory or barriers.
 * Measured 2.4x to 5.0x faster than generic on RTX 5070 (636 GB/s on 164 MB Llama-3.2-1B lm_head).
 */
export function ggmlQ4FastWgsl(o: GgmlGemvOpts, g: { R: number; wg: number } = Q4_FAST_GEOM): string {
  if (o.type !== GGML.Q4_0 || o.C !== 1) throw Error('ggml q4 fast gemv: Q4_0, C = 1 only');
  if (o.mode === 'swiglu' && o.type2 !== undefined && o.type2 !== GGML.Q4_0) throw Error('ggml q4 fast gemv: swiglu requires Q4_0 for both matrices');
  if (o.reduce !== 'subgroup' || !o.xf16) throw Error('ggml q4 fast gemv: the fast-sg32-f16 tier only (subgroups and shader-f16)');
  if (o.out16 && o.mode !== 'swiglu') throw Error('ggml gemv: out16 is the swiglu output only');
  const { R, wg } = g;
  if (!Number.isInteger(R) || R < 1 || wg % 32 || wg > 256) throw Error('ggml q4 fast gemv: bad geometry');
  const sw = o.mode === 'swiglu';
  const rows = Array.from({ length: R }, (_, i) => i);
  const mats = sw ? [['a', 'wq', 'rb', 'rowOff0', 'rowWords'], ['u', 'wq2', 'rc', 'rowOff1', 'rowWords2']] : [['a', 'wq', 'rb', 'rowOff0', 'rowWords']];
  const L: string[] = ['enable f16;', 'enable subgroups;'];
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, col0: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<vec4<f16>>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push(`@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(...gemvExtraDecls(o, b));
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push('  let kl = lid & 31u;');
  L.push(`  let row0 = ((wid.x + nwg.x * wid.y) * ${wg / 32}u + (lid >> 5u)) * ${R}u;`);
  L.push('  let sh4 = vec4<u32>(0u, 8u, 16u, 24u);');
  for (const r of rows) for (const [, , rb, off, rw] of mats) L.push(`  let ${rb}${r} = ${rowBase(o, `min(row0 + ${r}u, params.rows - 1u)`, off, rw)};`);
  for (const r of rows) for (const [a] of mats) L.push(`  var ${a}${r} = 0.0;`);
  L.push('  for (var wi = kl; wi < params.units * 4u; wi = wi + 32u) {');
  L.push('    let bl = wi >> 2u; let m = wi & 3u; let bo = bl * 5u;');
  L.push('    let xl = vec4<f32>(x[bl * 8u + m]); let xh = vec4<f32>(x[bl * 8u + 4u + m]);');
  L.push('    let xs = 8.0 * dot(xl + xh, vec4<f32>(1.0));');
  for (const r of rows) for (const [a, wbuf, rb] of mats) {
    L.push(`    { let w = ${wbuf}[${rb}${r} + bo + 1u + m]; let d = unpack2x16float(${wbuf}[${rb}${r} + bo]).x;`);
    L.push('      let lo = vec4<f32>((vec4<u32>(w) >> sh4) & vec4<u32>(15u));');
    L.push('      let hi = vec4<f32>((vec4<u32>(w >> 4u) >> sh4) & vec4<u32>(15u));');
    L.push(`      ${a}${r} = ${a}${r} + d * (dot(lo, xl) + dot(hi, xh) - xs); }`);
  }
  L.push('  }');
  for (const r of rows) for (const [a] of mats) L.push(`  let t_${a}${r} = subgroupAdd(${a}${r});`);
  L.push('  if (kl == 0u) {');
  for (const r of rows) {
    L.push(`    if (row0 + ${r}u < params.rows) {`);
    L.push(`      let s = params.dstOff + row0 + ${r}u;`);
    const at = 'dst[s]', ta = `t_a${r}`, tu = `t_u${r}`;
    if (o.lora) {
      if (sw) { const e = 'g / (1.0 + exp(-g)) * v'; L.push(`      { let g = loraDelta(${ta}, s, 0u, 0u); let v = loraDelta(${tu}, s, 1u, 0u); ${at} = ${o.out16 ? `f16(${e})` : e}; }`); }
      else L.push(`      ${at} = loraDelta(${o.mode === 'add' ? `${at} + ${ta}` : ta}, s, 0u, 0u);`);
    } else if (o.mode === 'store') L.push(`      ${at} = ${ta};`);
    else if (o.mode === 'add') L.push(`      ${at} = ${at} + ${ta};`);
    else { const e = `${ta} / (1.0 + exp(-${ta})) * ${tu}`; L.push(`      ${at} = ${o.out16 ? `f16(${e})` : e};`); }
    L.push('    }');
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

/** K-quant and IQ4_XS types covered by the coalesced warp-per-block multi-column GEMV (ggmlKMcWgsl): 256 weights and 32 qs/ql words per block. */
export const isKMcGpuType = (t: number): boolean => t === GGML.Q4_K || t === GGML.Q5_K || t === GGML.Q6_K || t === GGML.IQ4_XS;

/** Geometry of the unit-stride 16-lane-per-block (2 super-blocks per warp) Q4_K / Q5_K single-column decode kernel (ggmlK1Wgsl). */
export const K1_GEOM = { R: 2, wg: 128 } as const;

export function k1Geom(o: Pick<GgmlGemvOpts, 'type' | 'mode'>): { R: number; wg: number } {
  // Unit-stride 16L Q5_K halves qh loads and peaks at R=4 on Apple M1 (1.385x vs 0.5.4 at R=4 vs 1.322x at R=2).
  if (o.type === GGML.Q5_K && o.mode !== 'swiglu') return { R: 4, wg: 128 };
  return K1_GEOM;
}

export function k1Eligible(o: GgmlGemvOpts): boolean {
  return o.fastK !== false && (o.type === GGML.Q4_K || o.type === GGML.Q5_K) && o.reduce === 'subgroup' && o.xf16 && o.C === 1 && (o.mode !== 'swiglu' || o.type2 === undefined || o.type2 === o.type);
}

/**
 * Unit-stride coalesced 16-lane-per-block (2 super-blocks per 32-lane subgroup) C = 1 decode GEMV for Q4_K and Q5_K on fast-sg32-f16.
 * Each lane hl = 0..15 reads contiguous words (bo + qsOff + hl, bo + qsOff + 16 + hl) covering sub-blocks (j0, j1) and (j0 + 4, j1 + 4),
 * eliminating all four hiG select() branches, halving Q5_K qh word loads (1 shared word for both halves), and unpacking nibbles via
 * IEEE-754 0x64006400 f16 bit-magic widened to exact f32 dot products (rel ~ 4e-7, 1.24x-1.39x over 0.5.4 on Apple M1).
 */
export function ggmlK1Wgsl(o: GgmlGemvOpts, g: { R: number; wg: number } = k1Geom(o)): string {
  if (o.type !== GGML.Q4_K && o.type !== GGML.Q5_K) throw Error('ggml k1 gemv: Q4_K / Q5_K only');
  if (o.mode === 'swiglu' && o.type2 !== undefined && o.type2 !== o.type) throw Error('ggml k1 gemv: swiglu requires the same type for both matrices');
  if (o.reduce !== 'subgroup' || !o.xf16) throw Error('ggml k1 gemv: the fast-sg32-f16 tier only (subgroups and shader-f16)');
  if (o.C !== 1) throw Error('ggml k1 gemv: C = 1 only');
  if (o.out16 && o.mode !== 'swiglu') throw Error('ggml gemv: out16 is the swiglu output only');
  const { R, wg } = g;
  if (!Number.isInteger(R) || R < 1 || wg % 32 || wg > 256) throw Error('ggml k1 gemv: bad geometry');
  const q = gpuQuant(o.type), BW = q.gpuWords;
  const sw = o.mode === 'swiglu';
  const isQ5 = o.type === GGML.Q5_K;
  const rows = Array.from({ length: R }, (_, i) => i);
  const mats = sw ? [['a', 'wq', 'rb', 'rowOff0', 'rowWords'], ['u', 'wq2', 'rc', 'rowOff1', 'rowWords2']] : [['a', 'wq', 'rb', 'rowOff0', 'rowWords']];
  const L: string[] = ['enable f16;', 'enable subgroups;'];
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, col0: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<vec4<f16>>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push(`@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(...gemvExtraDecls(o, b));
  if (!isQ5) {
    L.push('fn hm4(u: u32) -> vec4<f32> {');
    L.push('  let e = bitcast<vec2<f16>>((u & 0x000f000fu) | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  let o = bitcast<vec2<f16>>(((u >> 8u) & 0x000f000fu) | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  return vec4<f32>(f32(e.x), f32(o.x), f32(e.y), f32(o.y));');
    L.push('}');
  } else {
    L.push('fn hm5(u: u32, h: u32) -> vec4<f32> {');
    L.push('  let e = bitcast<vec2<f16>>(((u & 0x000f000fu) | ((h & 0x00010001u) << 4u)) | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  let o = bitcast<vec2<f16>>((((u >> 8u) & 0x000f000fu) | (((h >> 8u) & 0x00010001u) << 4u)) | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  return vec4<f32>(f32(e.x), f32(o.x), f32(e.y), f32(o.y));');
    L.push('}');
  }
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push('  let kl = lid & 31u; let half = kl >> 4u; let hl = kl & 15u;');
  L.push(`  let row0 = ((wid.x + nwg.x * wid.y) * ${wg / 32}u + (lid >> 5u)) * ${R}u;`);
  L.push('  let nB = params.units >> 3u;');
  L.push('  let p = hl >> 3u; let kw = hl & 7u; let b0 = p * 16u;');
  L.push('  let j0 = p * 2u; let j1 = j0 + 1u; let j2 = j0 + 4u; let j3 = j2 + 1u;');
  L.push('  let xo0 = j0 * 8u + kw; let xo1 = j1 * 8u + kw; let xo2 = j2 * 8u + kw; let xo3 = j3 * 8u + kw;');
  for (const r of rows) for (const [, , rb, off, rw] of mats) L.push(`  let ${rb}${r} = ${rowBase(o, `min(row0 + ${r}u, params.rows - 1u)`, off, rw)};`);
  for (const r of rows) for (const [a] of mats) L.push(`  var ${a}${r} = 0.0;`);
  L.push('  for (var blk = half; blk < nB; blk = blk + 2u) {');
  L.push(`    let bOff = blk * ${BW}u; let xb = blk * 64u;`);
  L.push('    let x0 = vec4<f32>(x[xb + xo0]); let x1 = vec4<f32>(x[xb + xo1]);');
  L.push('    let x2 = vec4<f32>(x[xb + xo2]); let x3 = vec4<f32>(x[xb + xo3]);');
  L.push('    let sx0 = dot(x0, vec4<f32>(1.0)); let sx1 = dot(x1, vec4<f32>(1.0));');
  L.push('    let sx2 = dot(x2, vec4<f32>(1.0)); let sx3 = dot(x3, vec4<f32>(1.0));');
  for (const r of rows) for (const [a, wbuf, rb] of mats) {
    L.push(`    { let bo = ${rb}${r} + bOff; let dd = unpack2x16float(${wbuf}[bo]);`);
    L.push(`      let s1 = ${wbuf}[bo + 1u]; let s2 = ${wbuf}[bo + 2u]; let s3 = ${wbuf}[bo + 3u];`);
    L.push('      let sc0 = dd.x * f32((s1 >> b0) & 63u); let mn0 = -dd.y * f32((s2 >> b0) & 63u);');
    L.push('      let sc1 = dd.x * f32((s1 >> (b0 + 8u)) & 63u); let mn1 = -dd.y * f32((s2 >> (b0 + 8u)) & 63u);');
    L.push('      let sc2 = dd.x * f32(((s3 >> b0) & 15u) | (((s1 >> (b0 + 6u)) & 3u) << 4u)); let mn2 = -dd.y * f32(((s3 >> (b0 + 4u)) & 15u) | (((s2 >> (b0 + 6u)) & 3u) << 4u));');
    L.push('      let sc3 = dd.x * f32(((s3 >> (b0 + 8u)) & 15u) | (((s1 >> (b0 + 14u)) & 3u) << 4u)); let mn3 = -dd.y * f32(((s3 >> (b0 + 12u)) & 15u) | (((s2 >> (b0 + 14u)) & 3u) << 4u));');
    if (!isQ5) {
      L.push(`      let wa = ${wbuf}[bo + 4u + hl]; let wb = ${wbuf}[bo + 20u + hl];`);
      L.push('      let q0 = hm4(wa); let q1 = hm4(wa >> 4u); let q2 = hm4(wb); let q3 = hm4(wb >> 4u);');
    } else {
      L.push(`      let wa = ${wbuf}[bo + 12u + hl]; let wb = ${wbuf}[bo + 28u + hl]; let hw = ${wbuf}[bo + 4u + kw];`);
      L.push('      let q0 = hm5(wa, hw >> j0); let q1 = hm5(wa >> 4u, hw >> j1); let q2 = hm5(wb, hw >> j2); let q3 = hm5(wb >> 4u, hw >> j3);');
    }
    L.push(`      ${a}${r} = fma(dot(q0, x0), sc0, fma(sx0, mn0, fma(dot(q1, x1), sc1, fma(sx1, mn1, fma(dot(q2, x2), sc2, fma(sx2, mn2, fma(dot(q3, x3), sc3, fma(sx3, mn3, ${a}${r})))))))); }`);
  }
  L.push('  }');
  for (const r of rows) for (const [a] of mats) L.push(`  let t_${a}${r} = subgroupAdd(${a}${r});`);
  L.push('  if (kl == 0u) {');
  for (const r of rows) {
    L.push(`    if (row0 + ${r}u < params.rows) {`);
    L.push(`      let s = params.dstOff + row0 + ${r}u;`);
    const at = 'dst[s]', ta = `t_a${r}`, tu = `t_u${r}`;
    if (o.lora) {
      if (sw) { const e = 'g / (1.0 + exp(-g)) * v'; L.push(`      { let g = loraDelta(${ta}, s, 0u, 0u); let v = loraDelta(${tu}, s, 1u, 0u); ${at} = ${o.out16 ? `f16(${e})` : e}; }`); }
      else L.push(`      ${at} = loraDelta(${o.mode === 'add' ? `${at} + ${ta}` : ta}, s, 0u, 0u);`);
    } else if (o.mode === 'store') L.push(`      ${at} = ${ta};`);
    else if (o.mode === 'add') L.push(`      ${at} = ${at} + ${ta};`);
    else { const e = `${ta} / (1.0 + exp(-${ta})) * ${tu}`; L.push(`      ${at} = ${o.out16 ? `f16(${e})` : e};`); }
    L.push('    }');
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

export function kMcGeom(mode: GgmlMode, C: number, type?: number): Q2McGeom {
  if (C === 1) {
    if (type === GGML.IQ4_XS && mode === 'swiglu') return { R: 1, KL: Q2_MC_KL, wg: 128 };
    if (type === GGML.Q6_K && mode !== 'swiglu') return { R: 1, KL: Q2_MC_KL, wg: 128 };
    return { R: 2, KL: Q2_MC_KL, wg: 128 };
  }
  if (mode === 'swiglu') {
    if (type === GGML.IQ4_XS) return { R: 1, KL: Q2_MC_KL, wg: 128 };
    return { R: C <= 3 ? 1 : C <= 6 ? 2 : 1, KL: Q2_MC_KL, wg: 128 };
  }
  return { R: C <= 4 ? 4 : C <= 6 ? 2 : 1, KL: Q2_MC_KL, wg: 128 };
}

export function kMcEligible(o: GgmlGemvOpts): boolean {
  return o.fastK !== false && isKMcGpuType(o.type) && o.reduce === 'subgroup' && o.xf16 && ((o.C >= 2 && o.C <= GGML_GEMV_MAX_C) || (o.C === 1 && (o.type === GGML.Q6_K || o.type === GGML.IQ4_XS))) && (o.mode !== 'swiglu' || o.type2 === undefined || o.type2 === o.type);
}

/**
 * Unit-stride coalesced 16-lane-per-block (2 super-blocks per warp) multi-row, multi-column decode and verify GEMV for Q4_K, Q5_K, Q6_K,
 * and IQ4_XS on fast-sg32-f16 (C = 2..GGML_GEMV_MAX_C, split by q2McGroups; also C = 1 for Q6_K and IQ4_XS).
 * All four quant families use unit-stride half-warp loads (bo + off + hl, bo + off + 16 + hl) and exact f32 dot accumulation (rel ~ 1.4e-7 to 4.3e-7)
 * with bit-identical per-column reduction order across C = 1 and C = 2..16:
 *   - Q6_K: unit-stride ql + qh with IEEE-754 0x64006400 hm6 bit-magic unpack and factored -32 * sum(x).
 *   - IQ4_XS: zero-private-array 1 KiB workgroup packed f16 byte-pair codebook KV2: array<u32, 256> widened to exact f32 dots (1.23x-1.46x over 0.5.4).
 *   - Q4_K / Q5_K: branch-free unit-stride hm4/hm5 bit-magic unpack matching ggmlK1Wgsl's exact 16-lane order (1.24x-1.39x over 0.5.4).
 */
export function ggmlKMcWgsl(o: GgmlGemvOpts, g: Q2McGeom = kMcGeom(o.mode, o.C, o.type)): string {
  if (!isKMcGpuType(o.type)) throw Error('ggml k mc gemv: Q4_K / Q5_K / Q6_K / IQ4_XS only');
  if (o.mode === 'swiglu' && o.type2 !== undefined && o.type2 !== o.type) throw Error('ggml k mc gemv: swiglu requires the same type for both matrices');
  if (o.reduce !== 'subgroup' || !o.xf16) throw Error('ggml k mc gemv: the fast-sg32-f16 tier only (subgroups and shader-f16)');
  if (o.C < 1 || o.C > GGML_GEMV_MAX_C) throw Error(`ggml k mc gemv: C 1..${GGML_GEMV_MAX_C}`);
  if (o.out16 && o.mode !== 'swiglu') throw Error('ggml gemv: out16 is the swiglu output only');
  const { R, KL, wg } = g;
  if (!Number.isInteger(R) || R < 1 || KL !== 32 || wg % KL || wg > 256) throw Error('ggml k mc gemv: bad geometry');
  const q = gpuQuant(o.type), BW = q.gpuWords;
  const sw = o.mode === 'swiglu', C = o.C;
  const rows = Array.from({ length: R }, (_, i) => i), cols = Array.from({ length: C }, (_, i) => i);
  const mats = sw ? [['a', 'wq', 'rb', 'rowOff0', 'rowWords'], ['u', 'wq2', 'rc', 'rowOff1', 'rowWords2']] : [['a', 'wq', 'rb', 'rowOff0', 'rowWords']];
  const isQ6 = o.type === GGML.Q6_K;
  const isIQ4 = o.type === GGML.IQ4_XS;
  const isQ5 = o.type === GGML.Q5_K;
  const L: string[] = [];
  L.push('enable f16;', 'enable subgroups;');
  L.push('struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, col0: u32, p11: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  let b = 1;
  if (sw) L.push(`@group(0) @binding(${b++}) var<storage, read> wq2: array<u32>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read> x: array<vec4<f16>>;`);
  L.push(`@group(0) @binding(${b++}) var<storage, read_write> dst: array<${o.out16 ? 'f16' : 'f32'}>;`);
  L.push(`@group(0) @binding(${b++}) var<uniform> params: P;`);
  L.push(...gemvExtraDecls(o, b));
  if (isIQ4) {
    L.push('var<workgroup> K16: array<f16, 16>;');
    L.push('var<workgroup> KV2: array<u32, 256>;');
  } else if (isQ6) {
    L.push('fn hm6(ql: u32, qh: u32) -> vec4<f32> {');
    L.push('  let m0 = (ql & 0x000f000fu) | ((qh & 0x00030003u) << 4u);');
    L.push('  let m1 = ((ql >> 8u) & 0x000f000fu) | (((qh >> 8u) & 0x00030003u) << 4u);');
    L.push('  let e = bitcast<vec2<f16>>(m0 | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  let o = bitcast<vec2<f16>>(m1 | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  return vec4<f32>(f32(e.x), f32(o.x), f32(e.y), f32(o.y));');
    L.push('}');
  } else if (o.type === GGML.Q4_K) {
    L.push('fn hm4(u: u32) -> vec4<f32> {');
    L.push('  let e = bitcast<vec2<f16>>((u & 0x000f000fu) | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  let o = bitcast<vec2<f16>>(((u >> 8u) & 0x000f000fu) | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  return vec4<f32>(f32(e.x), f32(o.x), f32(e.y), f32(o.y));');
    L.push('}');
  } else {
    L.push('fn hm5(u: u32, h: u32) -> vec4<f32> {');
    L.push('  let e = bitcast<vec2<f16>>(((u & 0x000f000fu) | ((h & 0x00010001u) << 4u)) | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  let o = bitcast<vec2<f16>>((((u >> 8u) & 0x000f000fu) | (((h >> 8u) & 0x00010001u) << 4u)) | 0x64006400u) - vec2<f16>(1024.0h);');
    L.push('  return vec4<f32>(f32(e.x), f32(o.x), f32(e.y), f32(o.y));');
    L.push('}');
  }
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  if (isIQ4) {
    L.push(`  if (lid == 0u) { K16 = array<f16, 16>(${KVALUES_IQ4NL.map((v) => `${v}.0h`).join(', ')}); }`);
    L.push('  workgroupBarrier();');
    L.push(`  for (var e = lid; e < 256u; e = e + ${wg}u) { KV2[e] = bitcast<u32>(vec2<f16>(K16[e & 15u], K16[e >> 4u])); }`);
    L.push('  workgroupBarrier();');
  }
  L.push('  let kl = lid & 31u; let half = kl >> 4u; let hl = kl & 15u;');
  L.push(`  let row0 = ((wid.x + nwg.x * wid.y) * ${wg / KL}u + lid / 32u) * ${R}u;`);
  L.push('  let nB = params.units >> 3u;');
  if (isQ6) {
    L.push('  let qho = hl & 7u; let hiq = (hl & 8u) >> 2u;');
    L.push('  let sLoA = hl >> 2u; let sHiA = sLoA + 4u; let sLoB = sLoA + 8u; let sHiB = sLoA + 12u;');
    L.push('  let xo0 = hl; let xo1 = 16u + hl; let xo2 = 32u + hl; let xo3 = 48u + hl;');
  } else if (isIQ4) {
    L.push('  let sb0 = hl >> 2u; let sb1 = sb0 + 4u; let lw = hl & 3u;');
    L.push('  let xo0a = sb0 * 8u + lw; let xo0b = xo0a + 4u; let xo1a = sb1 * 8u + lw; let xo1b = xo1a + 4u;');
  } else {
    L.push('  let p = hl >> 3u; let kw = hl & 7u; let b0 = p * 16u;');
    L.push('  let j0 = p * 2u; let j1 = j0 + 1u; let j2 = j0 + 4u; let j3 = j2 + 1u;');
    L.push('  let xo0 = j0 * 8u + kw; let xo1 = j1 * 8u + kw; let xo2 = j2 * 8u + kw; let xo3 = j3 * 8u + kw;');
  }
  for (const r of rows) for (const [, , rb, off, rw] of mats) L.push(`  let ${rb}${r} = ${rowBase(o, `min(row0 + ${r}u, params.rows - 1u)`, off, rw)};`);
  for (const r of rows) for (const c of cols) for (const [a] of mats) L.push(`  var ${a}${r}_${c} = 0.0;`);
  L.push('  for (var blk = half; blk < nB; blk = blk + 2u) {');
  L.push(`    let bOff = blk * ${BW}u; let xb = blk * 64u;`);
  if (isQ6) {
    for (const c of cols) {
      L.push(`    let x0_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo0]); let x1_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo1]);`);
      L.push(`    let x2_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo2]); let x3_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo3]);`);
      L.push(`    let sx0_${c} = -32.0 * dot(x0_${c}, vec4<f32>(1.0)); let sx1_${c} = -32.0 * dot(x1_${c}, vec4<f32>(1.0)); let sx2_${c} = -32.0 * dot(x2_${c}, vec4<f32>(1.0)); let sx3_${c} = -32.0 * dot(x3_${c}, vec4<f32>(1.0));`);
    }
  } else if (isIQ4) {
    for (const c of cols) {
      L.push(`    let x0a_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo0a]); let x0b_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo0b]);`);
      L.push(`    let x1a_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo1a]); let x1b_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo1b]);`);
    }
  } else {
    for (const c of cols) {
      L.push(`    let x0_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo0]); let x1_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo1]);`);
      L.push(`    let x2_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo2]); let x3_${c} = vec4<f32>(x[(params.col0 + ${c}u) * params.xStride4 + xb + xo3]);`);
      L.push(`    let sx0_${c} = dot(x0_${c}, vec4<f32>(1.0)); let sx1_${c} = dot(x1_${c}, vec4<f32>(1.0)); let sx2_${c} = dot(x2_${c}, vec4<f32>(1.0)); let sx3_${c} = dot(x3_${c}, vec4<f32>(1.0));`);
    }
  }
  for (const r of rows) for (const [a, wbuf, rb] of mats) {
    if (isQ6) {
      L.push(`    { let bo = ${rb}${r} + bOff; let d = unpack2x16float(${wbuf}[bo + 52u]).x;`);
      L.push(`      let scA0 = ${wbuf}[bo + 48u + (sLoA >> 2u)]; let scA1 = ${wbuf}[bo + 48u + (sHiA >> 2u)];`);
      L.push(`      let scB0 = ${wbuf}[bo + 48u + (sLoB >> 2u)]; let scB1 = ${wbuf}[bo + 48u + (sHiB >> 2u)];`);
      L.push('      let d0 = d * f32(extractBits(i32(scA0), (sLoA & 3u) * 8u, 8u)); let d1 = d * f32(extractBits(i32(scA1), (sHiA & 3u) * 8u, 8u));');
      L.push('      let d2 = d * f32(extractBits(i32(scB0), (sLoB & 3u) * 8u, 8u)); let d3 = d * f32(extractBits(i32(scB1), (sHiB & 3u) * 8u, 8u));');
      L.push(`      let la = ${wbuf}[bo + hl]; let ha = ${wbuf}[bo + 32u + qho];`);
      L.push(`      let lb = ${wbuf}[bo + 16u + hl]; let hb = ${wbuf}[bo + 40u + qho];`);
      L.push('      let q0 = hm6(la, ha >> hiq); let q1 = hm6(la >> 4u, ha >> (hiq + 4u));');
      L.push('      let q2 = hm6(lb, hb >> hiq); let q3 = hm6(lb >> 4u, hb >> (hiq + 4u));');
      L.push('      ' + cols.map((c) => `${a}${r}_${c} = fma(d0, dot(q0, x0_${c}) + sx0_${c}, fma(d1, dot(q1, x1_${c}) + sx1_${c}, fma(d2, dot(q2, x2_${c}) + sx2_${c}, fma(d3, dot(q3, x3_${c}) + sx3_${c}, ${a}${r}_${c}))));`).join(' ') + ' }');
    } else if (isIQ4) {
      L.push(`    { let bo = ${rb}${r} + bOff; let w0h = ${wbuf}[bo]; let sl = ${wbuf}[bo + 1u]; let d = unpack2x16float(w0h).x;`);
      L.push('      let sc0 = d * f32(i32(((sl >> (sb0 * 4u)) & 15u) | (((w0h >> (16u + sb0 * 2u)) & 3u) << 4u)) - 32);');
      L.push('      let sc1 = d * f32(i32(((sl >> (sb1 * 4u)) & 15u) | (((w0h >> (16u + sb1 * 2u)) & 3u) << 4u)) - 32);');
      L.push(`      let wa = ${wbuf}[bo + 2u + hl]; let wb = ${wbuf}[bo + 18u + hl];`);
      L.push('      let pa0 = bitcast<vec2<f16>>(KV2[wa & 255u]); let pa1 = bitcast<vec2<f16>>(KV2[(wa >> 8u) & 255u]); let pa2 = bitcast<vec2<f16>>(KV2[(wa >> 16u) & 255u]); let pa3 = bitcast<vec2<f16>>(KV2[wa >> 24u]);');
      L.push('      let pb0 = bitcast<vec2<f16>>(KV2[wb & 255u]); let pb1 = bitcast<vec2<f16>>(KV2[(wb >> 8u) & 255u]); let pb2 = bitcast<vec2<f16>>(KV2[(wb >> 16u) & 255u]); let pb3 = bitcast<vec2<f16>>(KV2[wb >> 24u]);');
      L.push('      let q0a = vec4<f32>(f32(pa0.x), f32(pa1.x), f32(pa2.x), f32(pa3.x)); let q0b = vec4<f32>(f32(pa0.y), f32(pa1.y), f32(pa2.y), f32(pa3.y));');
      L.push('      let q1a = vec4<f32>(f32(pb0.x), f32(pb1.x), f32(pb2.x), f32(pb3.x)); let q1b = vec4<f32>(f32(pb0.y), f32(pb1.y), f32(pb2.y), f32(pb3.y));');
      L.push('      ' + cols.map((c) => `${a}${r}_${c} = fma(sc0, dot(q0a, x0a_${c}) + dot(q0b, x0b_${c}), fma(sc1, dot(q1a, x1a_${c}) + dot(q1b, x1b_${c}), ${a}${r}_${c}));`).join(' ') + ' }');
    } else {
      L.push(`    { let bo = ${rb}${r} + bOff; let dd = unpack2x16float(${wbuf}[bo]);`);
      L.push(`      let s1 = ${wbuf}[bo + 1u]; let s2 = ${wbuf}[bo + 2u]; let s3 = ${wbuf}[bo + 3u];`);
      L.push('      let sc0 = dd.x * f32((s1 >> b0) & 63u); let mn0 = -dd.y * f32((s2 >> b0) & 63u);');
      L.push('      let sc1 = dd.x * f32((s1 >> (b0 + 8u)) & 63u); let mn1 = -dd.y * f32((s2 >> (b0 + 8u)) & 63u);');
      L.push('      let sc2 = dd.x * f32(((s3 >> b0) & 15u) | (((s1 >> (b0 + 6u)) & 3u) << 4u)); let mn2 = -dd.y * f32(((s3 >> (b0 + 4u)) & 15u) | (((s2 >> (b0 + 6u)) & 3u) << 4u));');
      L.push('      let sc3 = dd.x * f32(((s3 >> (b0 + 8u)) & 15u) | (((s1 >> (b0 + 14u)) & 3u) << 4u)); let mn3 = -dd.y * f32(((s3 >> (b0 + 12u)) & 15u) | (((s2 >> (b0 + 14u)) & 3u) << 4u));');
      if (!isQ5) {
        L.push(`      let wa = ${wbuf}[bo + 4u + hl]; let wb = ${wbuf}[bo + 20u + hl];`);
        L.push('      let q0 = hm4(wa); let q1 = hm4(wa >> 4u); let q2 = hm4(wb); let q3 = hm4(wb >> 4u);');
      } else {
        L.push(`      let wa = ${wbuf}[bo + 12u + hl]; let wb = ${wbuf}[bo + 28u + hl]; let hw = ${wbuf}[bo + 4u + kw];`);
        L.push('      let q0 = hm5(wa, hw >> j0); let q1 = hm5(wa >> 4u, hw >> j1); let q2 = hm5(wb, hw >> j2); let q3 = hm5(wb >> 4u, hw >> j3);');
      }
      L.push('      ' + cols.map((c) => `${a}${r}_${c} = fma(dot(q0, x0_${c}), sc0, fma(sx0_${c}, mn0, fma(dot(q1, x1_${c}), sc1, fma(sx1_${c}, mn1, fma(dot(q2, x2_${c}), sc2, fma(sx2_${c}, mn2, fma(dot(q3, x3_${c}), sc3, fma(sx3_${c}, mn3, ${a}${r}_${c}))))))));`).join(' ') + ' }');
    }
  }
  L.push('  }');
  for (const r of rows) for (const c of cols) for (const [a] of mats) {
    const v = `${a}${r}_${c}`;
    L.push(`  let t_${v} = subgroupAdd(${v});`);
  }
  L.push('  if (kl == 0u) {');
  for (const r of rows) {
    L.push(`    if (row0 + ${r}u < params.rows) {`);
    L.push(`      let s = params.dstOff + row0 + ${r}u;`);
    for (const c of cols) {
      const at = `dst[(params.col0 + ${c}u) * params.dstStride + s]`, ta = `t_a${r}_${c}`, tu = `t_u${r}_${c}`;
      if (o.lora) {
        if (sw) { const e = 'g / (1.0 + exp(-g)) * v'; L.push(`      { let g = loraDelta(${ta}, s, 0u, params.col0 + ${c}u); let v = loraDelta(${tu}, s, 1u, params.col0 + ${c}u); ${at} = ${o.out16 ? `f16(${e})` : e}; }`); }
        else L.push(`      ${at} = loraDelta(${o.mode === 'add' ? `${at} + ${ta}` : ta}, s, 0u, params.col0 + ${c}u);`);
      } else if (o.mode === 'store') L.push(`      ${at} = ${ta};`);
      else if (o.mode === 'add') L.push(`      ${at} = ${at} + ${ta};`);
      else { const e = `${ta} / (1.0 + exp(-${ta})) * ${tu}`; L.push(`      ${at} = ${o.out16 ? `f16(${e})` : e};`); }
    }
    L.push('    }');
  }
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

/** Rows per thread and lanes per row of ggmlQ4McWgsl. */
export const Q4_MC = { R: 4, KL: 32, wg: 128 } as const;
/**
 * Q4_0 multi-column GEMV for the MTP drafter's K + 1 column sync pass (fast-sg32-f16, store / add, C 2..8): each code word is decoded once for all C columns and
 * each activation is loaded once for R rows, where the generic kernel runs one row per workgroup. Its summation order is not the generic kernel's, so only a
 * drafter's matrices use it (a draft changes speed, never a token); trunk matrices keep one kernel family per type.
 */
export function ggmlQ4McWgsl(o: { C: number; mode: 'store' | 'add' }): string {
  const { C } = o, { R, KL, wg } = Q4_MC, rs = Array.from({ length: R }, (_, i) => i), cs = Array.from({ length: C }, (_, i) => i);
  if (!Number.isInteger(C) || C < 2 || C > 8) throw Error('ggml q4 mc gemv: C 2..8');
  return `enable f16;
enable subgroups;
struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, p10: u32, p11: u32 }
@group(0) @binding(0) var<storage, read> wq: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: P;
@compute @workgroup_size(${wg})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let kl = lid & ${KL - 1}u; let row0 = ((wid.x + nwg.x * wid.y) * ${wg / KL}u + lid / ${KL}u) * ${R}u;
${rs.map((r) => `  let rb${r} = (min(row0 + ${r}u, params.rows - 1u) + params.rowOff0) * params.rowWords; ${cs.map((c) => `var a${r}_${c} = 0.0;`).join(' ')}`).join('\n')}
  for (var wi = kl; wi < params.units * 4u; wi = wi + ${KL}u) {
    let bl = wi >> 2u; let m = wi & 3u; let bo = bl * 5u;
${cs.map((c) => `    let l${c} = vec4<f32>(x[${c}u * params.xStride4 + bl * 8u + m]); let h${c} = vec4<f32>(x[${c}u * params.xStride4 + bl * 8u + 4u + m]);`).join('\n')}
${rs.map((r) => `    { let w = wq[rb${r} + bo + 1u + m]; let d = unpack2x16float(wq[rb${r} + bo]).x;
      let lo = (vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(15u)) - 8.0) * d; let hi = (vec4<f32>((vec4<u32>(w) >> vec4<u32>(4u, 12u, 20u, 28u)) & vec4<u32>(15u)) - 8.0) * d;
      ${cs.map((c) => `a${r}_${c} = a${r}_${c} + dot(lo, l${c}) + dot(hi, h${c});`).join(' ')} }`).join('\n')}
  }
${rs.map((r) => cs.map((c) => `  let t${r}_${c} = subgroupAdd(a${r}_${c});`).join('\n')).join('\n')}
  if (kl == 0u) {
${rs.map((r) => `    if (row0 + ${r}u < params.rows) { let s = params.dstOff + row0 + ${r}u; ${cs.map((c) => `dst[${c}u * params.dstStride + s] = ${o.mode === 'add' ? `dst[${c}u * params.dstStride + s] + ` : ''}t${r}_${c};`).join(' ')} }`).join('\n')}
  }
}
`;
}

/** y[t * rows + r] += bias[r] over `T` rows of f32 (the qwen2 q | k | v bias, added to the fused qkv rows before QK-norm and RoPE). Bindings: 0 y, 1 bias, 2 params { rows, T }. */
export function ggmlBiasWgsl(): string {
  return `struct P { rows: u32, T: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<uniform> params: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.rows * params.T) { return; }
  y[i] = y[i] + bias[i % params.rows];
}
`;
}

export function f32FastEligible(o: GgmlGemvOpts): boolean {
  return !!o.fastF32 && o.type === GGML.F32 && o.C === 1 && (o.mode === 'store' || o.mode === 'add') && o.reduce === 'subgroup' && o.xf16 && !o.lora;
}

/**
 * Coalesced vec4<f32> Split-K C = 1 GEMV for F32 weights (DeltaNet ssm_beta / ssm_alpha) on fast-sg32-f16.
 * Replaces the 128-byte-strided scalar generic loop with 4 warps (128 lanes) reading contiguous vec4<f32> chunks
 * along K, reducing via 1 subgroupAdd + 1 workgroupBarrier (16 B shared memory).
 */
export function ggmlF32FastWgsl(o: GgmlGemvOpts): string {
  if (!f32FastEligible(o)) throw Error('ggml f32 fast: F32 store/add C = 1 on fast-sg32-f16 without lora only');
  const at = 'dst[params.dstOff + row]';
  return `enable f16;
enable subgroups;
struct P { rows: u32, units: u32, rowWords: u32, xStride4: u32, dstStride: u32, dstOff: u32, rowOff0: u32, rowOff1: u32, rowWords2: u32, p9: u32, col0: u32, p11: u32 }
@group(0) @binding(0) var<storage, read> wq: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: P;
var<workgroup> sh: array<f32, 4>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wid.x + nwg.x * wid.y;
  let rr = min(row, params.rows - 1u);
  let rb4 = (rr + params.rowOff0) * (params.rowWords >> 2u);
  let n4 = params.units * 8u;
  var a = 0.0;
  for (var i = lid; i < n4; i = i + 128u) {
    a = a + dot(wq[rb4 + i], vec4<f32>(x[i]));
  }
  let ws = subgroupAdd(a);
  if ((lid & 31u) == 0u) { sh[lid >> 5u] = ws; }
  workgroupBarrier();
  if (lid == 0u && row < params.rows) {
    let total = (sh[0] + sh[1]) + (sh[2] + sh[3]);
    ${o.mode === 'add' ? `${at} = ${at} + total;` : `${at} = total;`}
  }
}
`;
}

/** Workgroup grid for `rows` output rows, folded into 2D past 65535. */
export function ggmlGemvGrid(rows: number): [number, number, number] {
  if (rows <= 65535) return [rows, 1, 1];
  const y = Math.ceil(rows / 65535);
  return [Math.ceil(rows / y), y, 1];
}

export interface GgmlGemvParams {
  rows: number; K: number; type: number;
  /** swiglu only: type of the second (up) matrix when it differs from `type`. Its row stride is derived from K. */
  type2?: number;
  /** Activation column stride in weights (a multiple of 4). */
  xStride: number;
  dstStride: number;
  /** GEMM only (gemm.ts): activation rows (tokens). */
  T?: number;
  /** Word-fold GEMV only (ggmlQ2McWgsl): first column of the dispatch (q2McGroups). */
  col0?: number;
  /** Output row offset added to every dst index (a q / k / v part of the fused qkv rows). */
  dstOff?: number;
  /** Row offsets into w and w2 (a fused gate | up tensor: 0 and rows). */
  rowOff0?: number; rowOff1?: number;
}
export function ggmlGemvParams(p: GgmlGemvParams): ArrayBuffer {
  const b = new ArrayBuffer(48), u = new Uint32Array(b), q = gpuQuant(p.type), q2 = gpuQuant(p.type2 ?? p.type);
  if (p.K % q.blockElems) throw Error(`ggml gemv: K ${p.K} is not a whole number of ${q.name} blocks`);
  if (p.K % q2.blockElems) throw Error(`ggml gemv: K ${p.K} is not a whole number of ${q2.name} blocks`);
  u[8] = (p.K / q2.blockElems) * q2.gpuWords; u[9] = p.T ?? 0; u[10] = p.col0 ?? 0;
  u[0] = p.rows; u[1] = p.K / 32; u[2] = (p.K / q.blockElems) * q.gpuWords; u[3] = p.xStride / 4; u[4] = p.dstStride; u[5] = p.dstOff ?? 0; u[6] = p.rowOff0 ?? 0; u[7] = p.rowOff1 ?? 0;
  return b;
}

/**
 * out[c, k] = dequant(embed[ids[c], k]) as f32; one thread per 4 weights. Bindings: 0 w, 1 ids, 2 out (vec4<f32>), 3 params { H, cols, rowWords,
 * rowStart, rowEnd }. `w` holds the table rows [rowStart, rowEnd) (one row slice of a table too large for one binding, gguf/rowSplit.ts): a column
 * whose id is outside the range is left for another slice's dispatch, a column inside reads local row id - rowStart. A whole table is the range
 * [0, rows), so the values written are the same as a gather that never checks.
 */
export function ggmlEmbedWgsl(type: number): string {
  return `struct P { H: u32, cols: u32, rowWords: u32, rowStart: u32, rowEnd: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> wq: array<u32>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> outv: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: P;
${typeFns(type, '', 'wq')}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let per = params.H / 4u;
  let i = gid.x;
  if (i >= per * params.cols) { return; }
  let c = i / per; let k4 = i % per;
  let id = ids[c];
  if (id < params.rowStart || id >= params.rowEnd) { return; }
  let u = k4 / 8u; let w = k4 % 8u;
  let ub = (id - params.rowStart) * params.rowWords + unitWord(u); let j = unitSub(u);
  let s = uScale(ub, j);
  outv[i] = uCodes(ub, j, w) * select(s.x, s.y, w >= 4u) - s.z;
}
`;
}

/** Uniform of ggmlEmbedWgsl. [rowStart, rowEnd) is the row range the bound buffer holds; the default is every id (a whole table). */
export function ggmlEmbedParams(H: number, cols: number, K: number, type: number, rowStart = 0, rowEnd = 0xffffffff): ArrayBuffer {
  const q = gpuQuant(type), b = new ArrayBuffer(32), u = new Uint32Array(b);
  if (K % q.blockElems) throw Error(`ggml embed: K ${K} is not a whole number of ${q.name} blocks`);
  if (!(rowStart >= 0 && rowEnd > rowStart && rowEnd <= 0xffffffff)) throw Error(`ggml embed: bad row range [${rowStart}, ${rowEnd})`);
  u[0] = H; u[1] = cols; u[2] = (K / q.blockElems) * q.gpuWords; u[3] = rowStart; u[4] = rowEnd;
  return b;
}
