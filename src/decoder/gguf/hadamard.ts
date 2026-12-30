// SPDX-License-Identifier: Apache-2.0
// Blockwise Walsh-Hadamard rotation of the ternary Bonsai-2 GGUF weights (PrismML `prism.hadamard.*` metadata, llama.cpp b11556+).
//
// Format facts (read from llama-model.cpp load_hparams_hadamard / load_tensors_hadamard and llama-graph.cpp build_hadamard_input, and checked against the
// real Ternary-Bonsai-2-4B GGUF header):
//   * A rotated ("folded") weight is W_f = W D H: D is a +-1 sign vector over the input dimension (`prism.hadamard.sign_values`, one vector per width listed in
//     `sign_widths`, the vector whose width equals the weight's input dimension ne[0]) and H is the NORMALIZED Sylvester Walsh-Hadamard matrix of
//     `prism.hadamard.block_size` (512), applied independently to each block of 512 consecutive input features: H[r][c] = (-1)^popcount(r & c) / sqrt(512).
//   * H * H = I and D * D = I, so W x = W_f (H (D x)): the runtime multiplies the matmul input by D, then by H per block, then runs the ternary matmul.
//   * `weight_names` lists the rotated matmul weights (attn_qkv, attn_gate, attn_q / k / v, attn_output, ffn_gate / up / down, ssm_out of every layer). Not
//     rotated: ssm_alpha / ssm_beta (F32), every norm, ssm_conv1d, ssm_a, ssm_dt.
//   * Version 2 ties the head: there is no output.weight; token_embd.weight is both the head (a rotated weight: logits = W_f H D x_norm) and, listed in
//     `inverse_weight_names`, a latent table: the embedding of a token is s * (H z) per block, i.e. the inverse transform on the looked up row.
//   * `gdn_v_grouped`: the GDN output projection `ssm_out` was folded with its 4096 input features in the Hugging Face (grouped) value head order, while the
//     graph (and this engine) produce them in llama.cpp's tiled order. The input is permuted tiled [hd, nk, rep] -> grouped [hd, rep, nk] before D and H
//     (llama-graph.cpp build_hadamard_input, llama_hadamard_transform::set_gdn_v_perm): grouped index (h, r, k) takes the tiled value at (h, k, r).
import type { GgufValue } from './reader';

export interface HadamardMeta {
  version: number;
  blockSize: number;
  tiedOutput: boolean;
  gdnVGrouped: boolean;
  /** Names of the rotated matmul weights (token_embd.weight included for a tied head). */
  weightNames: ReadonlySet<string>;
  /** Latent tables whose looked up rows take the inverse transform (token_embd.weight). */
  inverseNames: ReadonlySet<string>;
  /** Sign vectors by width, concatenated in `signWidths` order in `signs`; `signOffset(width)` is the start of one. */
  signWidths: readonly number[];
  signs: Float32Array;
}

/** Largest `prism.hadamard.block_size` the kernels run (Ternary-Bonsai-2-9B uses 4096). */
export const HADAMARD_MAX_BLOCK = 4096;
/**
 * Largest block one workgroup transforms on its own (block * 4 B of f32 workgroup memory, 2 KiB). A larger block N runs as two dispatches
 * (hadamardStages): stage 'a' does the first log2(512) butterfly stages on every contiguous 512 run in workgroup memory and writes f32 to a scratch,
 * stage 'b' does the remaining log2(N / 512) stages on the N / 512 values 512 apart, one line per thread in registers, then the scale (and the
 * inverse's signs). Butterfly stage h of the radix-2 transform pairs (j, j + h): h < 512 stays inside a 512 run, h >= 512 joins values 512 apart, so
 * the two stages run exactly the CPU reference's additions in the same order per value and the result is the same bit for bit. No workgroup over
 * 2 KiB on any tier, no subgroup operation, and f32 in the shared state.
 */
export const HADAMARD_STAGE_BLOCK = 512;
/** Number of dispatches one rotation takes: 1 up to 512, 2 above. */
export const hadamardStages = (block: number): 1 | 2 => (block > HADAMARD_STAGE_BLOCK ? 2 : 1);

const str = (v: GgufValue | undefined): string => (typeof v === 'string' ? v : '');
const arr = (v: GgufValue | undefined): unknown[] => (Array.isArray(v) ? v : []);

/** Parse and validate `prism.hadamard.*`; null when the file has no Hadamard metadata (every other GGUF). Throws on anything llama.cpp rejects. */
export function readHadamardMeta(kv: Map<string, GgufValue>): HadamardMeta | null {
  const ver = kv.get('prism.hadamard.version');
  if (ver === undefined) return null;
  const version = Number(ver);
  if (version !== 1 && version !== 2) throw Error(`gguf: unsupported prism.hadamard.version ${String(ver)}`);
  const tiedOutput = kv.get('prism.hadamard.tied_output') === true;
  if ((version === 2) !== tiedOutput) throw Error('gguf: prism.hadamard version 2 requires tied_output = true; version 1 forbids it');
  const blockSize = Number(kv.get('prism.hadamard.block_size'));
  if (!Number.isInteger(blockSize) || blockSize < 2 || (blockSize & (blockSize - 1)) !== 0 || blockSize > HADAMARD_MAX_BLOCK) throw Error(`gguf: unsupported prism.hadamard.block_size ${String(kv.get('prism.hadamard.block_size'))} (a power of two up to ${HADAMARD_MAX_BLOCK})`);
  if (str(kv.get('prism.hadamard.transform')) !== 'normalized-sylvester-walsh-hadamard') throw Error(`gguf: unsupported prism.hadamard.transform '${str(kv.get('prism.hadamard.transform'))}'`);
  if (str(kv.get('prism.hadamard.axis')) !== 'input-last-dimension') throw Error(`gguf: unsupported prism.hadamard.axis '${str(kv.get('prism.hadamard.axis'))}'`);
  const signMode = str(kv.get('prism.hadamard.sign_mode'));
  if (signMode !== 'identity' && signMode !== 'explicit') throw Error(`gguf: unsupported prism.hadamard.sign_mode '${signMode}'`);
  const weightNames = new Set(arr(kv.get('prism.hadamard.weight_names')).map(String));
  if (weightNames.size === 0) throw Error('gguf: prism.hadamard.weight_names is empty');
  const inverseNames = new Set(arr(kv.get('prism.hadamard.inverse_weight_names')).map(String));
  for (const n of inverseNames) if (n !== 'token_embd.weight') throw Error(`gguf: prism.hadamard inverse weight '${n}' is not token_embd.weight`);
  if (tiedOutput) {
    if (!inverseNames.has('token_embd.weight')) throw Error('gguf: prism.hadamard.tied_output requires a latent token embedding');
    weightNames.add('token_embd.weight');
  }
  let signWidths: number[] = [], signs = new Float32Array(0);
  if (signMode === 'explicit') {
    signWidths = arr(kv.get('prism.hadamard.sign_widths')).map(Number);
    const vals = arr(kv.get('prism.hadamard.sign_values')).map(Number);
    if (signWidths.length === 0) throw Error('gguf: prism.hadamard.sign_mode is explicit but sign_widths is empty');
    let off = 0;
    for (const w of signWidths) {
      if (!(w > 0) || w % blockSize !== 0 || off + w > vals.length) throw Error(`gguf: invalid prism.hadamard sign width ${w}`);
      off += w;
    }
    if (off !== vals.length) throw Error('gguf: prism.hadamard.sign_values length does not match sign_widths');
    if (new Set(signWidths).size !== signWidths.length) throw Error('gguf: duplicate prism.hadamard sign width');
    for (const v of vals) if (v !== 1 && v !== -1) throw Error('gguf: prism.hadamard sign values must be +1 or -1');
    signs = Float32Array.from(vals);
  }
  return { version, blockSize, tiedOutput, gdnVGrouped: kv.get('prism.hadamard.gdn_v_grouped') === true, weightNames, inverseNames, signWidths, signs };
}

/** Start of the sign vector of `width` inside `meta.signs`; -1 when the file lists no vector of that width (identity signs when there are none at all). */
export function signOffset(meta: HadamardMeta, width: number): number {
  if (meta.signWidths.length === 0) return -1;
  let off = 0;
  for (const w of meta.signWidths) { if (w === width) return off; off += w; }
  throw Error(`gguf: prism.hadamard has no sign vector for width ${width}`);
}

/** Tiled -> grouped value head order of the GDN output projection input (see the header). */
export interface GdnPerm { hd: number; nk: number; rep: number }

/** Source index (tiled order) of grouped feature `i`. */
export function gdnPermSource(p: GdnPerm, i: number): number {
  const h = i % p.hd, rest = Math.floor(i / p.hd), r = rest % p.rep, k = Math.floor(rest / p.rep);
  return h + p.hd * (k + p.nk * r);
}

// ---------------------------------------------------------------------------------------------------------------------------------- CPU reference
/** In-place normalized Walsh-Hadamard transform of every `block` consecutive values of `x` (f32 butterflies, then one multiply by 1 / sqrt(block)). */
export function whtBlocksInPlace(x: Float32Array, block: number): void {
  const f = Math.fround, scale = f(1 / Math.sqrt(block));
  for (let b = 0; b < x.length; b += block) {
    for (let h = 1; h < block; h *= 2) {
      for (let i = 0; i < block; i += 2 * h) for (let j = i; j < i + h; j++) {
        const a = x[b + j], c = x[b + j + h];
        x[b + j] = f(a + c); x[b + j + h] = f(a - c);
      }
    }
    for (let j = 0; j < block; j++) x[b + j] = f(x[b + j] * scale);
  }
}

/** Matmul input rotation of one row: optional GDN head permutation, then the sign vector, then the blockwise transform (what build_hadamard_input does). */
export function hadamardForwardRef(x: Float32Array, block: number, signs?: Float32Array, perm?: GdnPerm): Float32Array {
  const f = Math.fround, y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = perm ? x[gdnPermSource(perm, i)] : x[i];
  if (signs) for (let i = 0; i < y.length; i++) y[i] = f(y[i] * signs[i]);
  whtBlocksInPlace(y, block);
  return y;
}

/** Embedding lookup of a latent row: the blockwise transform, then the sign vector (llama-graph.cpp build_inp_embd: h = s * (H z)). */
export function hadamardInverseRef(z: Float32Array, block: number, signs?: Float32Array): Float32Array {
  const f = Math.fround, y = Float32Array.from(z);
  whtBlocksInPlace(y, block);
  if (signs) for (let i = 0; i < y.length; i++) y[i] = f(y[i] * signs[i]);
  return y;
}

// ---------------------------------------------------------------------------------------------------------------------------------- WGSL
export interface HadamardKernelOpts {
  block: number;
  /** Activations are f16 (shader-f16 tiers) or f32. */
  xf16: boolean;
  /** inverse: transform first, signs after, f32 in place (the embedding rows); otherwise signs first, then the transform. */
  inverse?: boolean;
  /** Read the input in tiled value head order and write grouped order (the GDN output projection input). */
  perm?: boolean;
  /** Input and output element types (default: the activation type on both sides). */
  inF32?: boolean;
  outF32?: boolean;
  /** A block over HADAMARD_STAGE_BLOCK runs as two dispatches (see HADAMARD_STAGE_BLOCK): 'a' then 'b', through an f32 scratch of K floats a row. */
  stage?: 'a' | 'b';
  /** Subgroup-32 1-barrier fast path for block = 512 (fast-sg32-f16 only; stages h = 1..16 via subgroupShuffleXor, h = 32..256 in registers around 1 barrier). */
  sg?: boolean;
}

export function hadamardName(o: HadamardKernelOpts): string {
  return `wht${o.block}${o.stage ? '-s' + o.stage : ''}-${o.inverse ? 'inv' : 'fwd'}${o.perm ? '-perm' : ''}${o.xf16 && !o.inF32 && o.stage !== 'b' ? '-i16' : '-i32'}${o.xf16 && !o.outF32 && o.stage !== 'a' ? '-o16' : '-o32'}${o.sg && o.block === HADAMARD_STAGE_BLOCK && !o.stage ? '-sg' : ''}`;
}

/**
 * One workgroup transforms one block of `block` features of one row (token): grid (K / block, T). Bindings: 0 x (input rows), 1 signs (f32), 2 dst, 3 params.
 * Params: { K, T, xStride, dstStride, signOff, hd, nk, rep } (strides in elements; signOff = u32::MAX for identity signs; hd = 0 for no permutation).
 * The butterflies run in workgroup memory in f32 (block * 4 B, at most 2 KiB) with `block / 2` lanes capped at 256; no subgroup operation and no f16 in the
 * shared state, so the kernel text is the same on all three tiers except for the activation element type.
 */
export function hadamardWgsl(o: HadamardKernelOpts): string {
  if (!Number.isInteger(o.block) || o.block < 2 || o.block > HADAMARD_MAX_BLOCK || (o.block & (o.block - 1)) !== 0) throw Error(`hadamard: block must be a power of two in [2, ${HADAMARD_MAX_BLOCK}]`);
  if ((hadamardStages(o.block) === 2) !== (o.stage !== undefined)) throw Error(`hadamard: a block of ${o.block} runs ${hadamardStages(o.block) === 2 ? "as stage 'a' then stage 'b'" : 'in one dispatch (no stage)'}`);
  if (o.stage === 'b') return hadamardStageBWgsl(o);
  if (o.sg && o.block === HADAMARD_STAGE_BLOCK && !o.stage) return hadamard512SgWgsl(o);
  const stageA = o.stage === 'a';
  const N = stageA ? HADAMARD_STAGE_BLOCK : o.block;
  const W = Math.min(256, N / 2);
  // stage 'a' writes the unscaled partial transform as f32 to the scratch (row stride K) and leaves the scale and the inverse's signs to stage 'b'
  const inT = o.xf16 && !o.inF32 ? 'f16' : 'f32', outT = stageA ? 'f32' : o.xf16 && !o.outF32 ? 'f16' : 'f32';
  const L: string[] = [];
  if (inT === 'f16' || outT === 'f16') L.push('enable f16;');
  L.push('struct P { K: u32, T: u32, xStride: u32, dstStride: u32, signOff: u32, hd: u32, nk: u32, rep: u32 }');
  L.push(`@group(0) @binding(0) var<storage, read> x: array<${inT}>;`);
  L.push('@group(0) @binding(1) var<storage, read> sg: array<f32>;');
  L.push(`@group(0) @binding(2) var<storage, read_write> dst: array<${outT}>;`);
  L.push('@group(0) @binding(3) var<uniform> params: P;');
  L.push(`var<workgroup> sh: array<f32, ${N}>;`);
  L.push(`@compute @workgroup_size(${W})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {');
  L.push(`  let blk = wid.x; let row = wid.y; let base = blk * ${N}u;`);
  L.push('  let hasSign = params.signOff != 0xffffffffu;');
  L.push(`  for (var e = t; e < ${N}u; e = e + ${W}u) {`);
  L.push('    let i = base + e;');
  if (o.inverse) {
    L.push('    sh[e] = f32(x[row * params.xStride + i]);');
  } else {
    if (o.perm) {
      L.push('    var si = i;');
      L.push('    if (params.hd != 0u) { let h = i % params.hd; let rest = i / params.hd; let r = rest % params.rep; let k = rest / params.rep; si = h + params.hd * (k + params.nk * r); }');
      L.push('    var v = f32(x[row * params.xStride + si]);');
    } else L.push('    var v = f32(x[row * params.xStride + i]);');
    L.push('    if (hasSign) { v = v * sg[params.signOff + i]; }');
    L.push('    sh[e] = v;');
  }
  L.push('  }');
  L.push('  workgroupBarrier();');
  for (let h = 1; h < N; h *= 2) {
    L.push(`  for (var q = t; q < ${N / 2}u; q = q + ${W}u) {`);
    L.push(`    let i0 = ((q / ${h}u) * ${2 * h}u) + (q % ${h}u);`);
    L.push(`    let a = sh[i0]; let b = sh[i0 + ${h}u];`);
    L.push(`    sh[i0] = a + b; sh[i0 + ${h}u] = a - b;`);
    L.push('  }');
    L.push('  workgroupBarrier();');
  }
  if (stageA) {
    L.push(`  for (var e = t; e < ${N}u; e = e + ${W}u) { dst[row * params.K + base + e] = sh[e]; }`);
    // the inverse's signs belong to stage 'b'; this never-taken read keeps binding 1 in the auto layout (signOff is a real offset or 0xffffffff)
    if (o.inverse) L.push('  if (params.signOff == 0xfffffffeu) { dst[0] = sg[0]; }');
    L.push('}');
    return L.join('\n');
  }
  L.push(`  let scale = ${(Math.fround(1 / Math.sqrt(N))).toPrecision(9)};`);
  L.push(`  for (var e = t; e < ${N}u; e = e + ${W}u) {`);
  L.push('    let i = base + e;');
  L.push('    var v = sh[e] * scale;');
  if (o.inverse) L.push('    if (hasSign) { v = v * sg[params.signOff + i]; }');
  L.push(`    dst[row * params.dstStride + i] = ${outT === 'f16' ? 'f16(v)' : 'v'};`);
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

/**
 * Subgroup-32 1-barrier Walsh-Hadamard transform for block = 512 (workgroup_size 128, 4 warps of 32 lanes, 4 values per thread).
 * Butterfly stages h = 1, 2, 4, 8, 16 run in-warp via subgroupShuffleXor (exact f32 addition order), h = 32 and 64 in registers,
 * then one workgroupBarrier() transpose through 2 KiB of shared f32, then h = 128 and 256 in registers, scale, and store.
 * Bit-for-bit identical to the 10-barrier hadamardWgsl on f32 and f16 inputs/outputs.
 */
function hadamard512SgWgsl(o: HadamardKernelOpts): string {
  const inT = o.xf16 && !o.inF32 ? 'f16' : 'f32', outT = o.xf16 && !o.outF32 ? 'f16' : 'f32';
  const L: string[] = [];
  if (inT === 'f16' || outT === 'f16') L.push('enable f16;');
  L.push('enable subgroups;');
  L.push('struct P { K: u32, T: u32, xStride: u32, dstStride: u32, signOff: u32, hd: u32, nk: u32, rep: u32 }');
  L.push(`@group(0) @binding(0) var<storage, read> x: array<${inT}>;`);
  L.push('@group(0) @binding(1) var<storage, read> sg: array<f32>;');
  L.push(`@group(0) @binding(2) var<storage, read_write> dst: array<${outT}>;`);
  L.push('@group(0) @binding(3) var<uniform> params: P;');
  L.push('var<workgroup> sh: array<f32, 512>;');
  L.push('@compute @workgroup_size(128)');
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {');
  L.push('  let blk = wid.x; let row = wid.y; let base = blk * 512u;');
  L.push('  let hasSign = params.signOff != 0xffffffffu;');
  L.push('  let w = t >> 5u; let l = t & 31u; let wBase = w * 128u + l;');
  for (let k = 0; k < 4; k++) {
    const off = k * 32;
    if (o.inverse) {
      L.push(`  var v${k} = f32(x[row * params.xStride + base + wBase + ${off}u]);`);
    } else if (o.perm) {
      L.push(`  var v${k}: f32; { let i = base + wBase + ${off}u; var si = i; if (params.hd != 0u) { let h = i % params.hd; let rest = i / params.hd; let r = rest % params.rep; let kk = rest / params.rep; si = h + params.hd * (kk + params.nk * r); } v${k} = f32(x[row * params.xStride + si]); if (hasSign) { v${k} = v${k} * sg[params.signOff + i]; } }`);
    } else {
      L.push(`  var v${k} = f32(x[row * params.xStride + base + wBase + ${off}u]); if (hasSign) { v${k} = v${k} * sg[params.signOff + base + wBase + ${off}u]; }`);
    }
  }
  for (const h of [1, 2, 4, 8, 16]) {
    L.push(`  { let hi = (l & ${h}u) != 0u;`);
    for (let k = 0; k < 4; k++) L.push(`    { let p = subgroupShuffleXor(v${k}, ${h}u); v${k} = select(v${k} + p, p - v${k}, hi); }`);
    L.push('  }');
  }
  L.push('  { let a0 = v0; let b0 = v1; v0 = a0 + b0; v1 = a0 - b0; let a1 = v2; let b1 = v3; v2 = a1 + b1; v3 = a1 - b1; }');
  L.push('  { let a0 = v0; let b0 = v2; v0 = a0 + b0; v2 = a0 - b0; let a1 = v1; let b1 = v3; v1 = a1 + b1; v3 = a1 - b1; }');
  L.push('  sh[wBase] = v0; sh[wBase + 32u] = v1; sh[wBase + 64u] = v2; sh[wBase + 96u] = v3;');
  L.push('  workgroupBarrier();');
  L.push('  var u0 = sh[t]; var u1 = sh[t + 128u]; var u2 = sh[t + 256u]; var u3 = sh[t + 384u];');
  L.push('  { let a0 = u0; let b0 = u1; u0 = a0 + b0; u1 = a0 - b0; let a1 = u2; let b1 = u3; u2 = a1 + b1; u3 = a1 - b1; }');
  L.push('  { let a0 = u0; let b0 = u2; u0 = a0 + b0; u2 = a0 - b0; let a1 = u1; let b1 = u3; u1 = a1 + b1; u3 = a1 - b1; }');
  L.push(`  let scale = ${(Math.fround(1 / Math.sqrt(512))).toPrecision(9)};`);
  for (let k = 0; k < 4; k++) {
    const off = k * 128;
    if (o.inverse) {
      L.push(`  { let i = base + t + ${off}u; var vv = u${k} * scale; if (hasSign) { vv = vv * sg[params.signOff + i]; } dst[row * params.dstStride + i] = ${outT === 'f16' ? 'f16(vv)' : 'vv'}; }`);
    } else {
      L.push(`  dst[row * params.dstStride + base + t + ${off}u] = ${outT === 'f16' ? `f16(u${k} * scale)` : `u${k} * scale`};`);
    }
  }
  L.push('}');
  return L.join('\n');
}

/** Threads per workgroup of stage 'b' (one 512-run offset `lo` per thread). */
const STAGE_B_WG = 64;

/**
 * Stage 'b' of a block N > 512: bindings 0 the f32 scratch stage 'a' wrote (row stride K), 1 signs, 2 dst, 3 params (the same uniform as stage 'a').
 * Thread `line` of a row owns offset lo = line % 512 of block line / 512: the n = N / 512 values lo + 512 e, read once, transformed in registers by the
 * butterfly stages h = 1 .. n / 2 (the reference's stages 512 h), scaled, signed (inverse) and written. Grid hadamardGrid(K, T, N, 'b').
 */
function hadamardStageBWgsl(o: HadamardKernelOpts): string {
  const N = o.block, S = HADAMARD_STAGE_BLOCK, n = N / S;
  const outT = o.xf16 && !o.outF32 ? 'f16' : 'f32';
  const es = Array.from({ length: n }, (_, e) => e);
  const L: string[] = [];
  if (outT === 'f16') L.push('enable f16;');
  L.push('struct P { K: u32, T: u32, xStride: u32, dstStride: u32, signOff: u32, hd: u32, nk: u32, rep: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> x: array<f32>;');
  L.push('@group(0) @binding(1) var<storage, read> sg: array<f32>;');
  L.push(`@group(0) @binding(2) var<storage, read_write> dst: array<${outT}>;`);
  L.push('@group(0) @binding(3) var<uniform> params: P;');
  L.push(`@compute @workgroup_size(${STAGE_B_WG})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {');
  L.push(`  let row = wid.y; let line = wid.x * ${STAGE_B_WG}u + t;`);
  L.push(`  let i0 = (line / ${S}u) * ${N}u + (line % ${S}u);`);
  L.push('  if (i0 >= params.K) { return; }');
  L.push('  let hasSign = params.signOff != 0xffffffffu;');
  L.push('  let src = row * params.K + i0;');
  for (const e of es) L.push(`  var v${e} = x[src + ${e * S}u];`);
  for (let h = 1; h < n; h *= 2) {
    for (let i = 0; i < n; i += 2 * h) for (let j = i; j < i + h; j++) L.push(`  { let a = v${j}; let b = v${j + h}; v${j} = a + b; v${j + h} = a - b; }`);
  }
  L.push(`  let scale = ${(Math.fround(1 / Math.sqrt(N))).toPrecision(9)};`);
  for (const e of es) {
    L.push(`  { let i = i0 + ${e * S}u; var v = v${e} * scale;`);
    if (o.inverse) L.push('    if (hasSign) { v = v * sg[params.signOff + i]; }');
    L.push(`    dst[row * params.dstStride + i] = ${outT === 'f16' ? 'f16(v)' : 'v'}; }`);
  }
  // the forward's signs were applied by stage 'a'; this never-taken read keeps binding 1 in the auto layout (signOff is a real offset or 0xffffffff)
  if (!o.inverse) L.push(`  if (params.signOff == 0xfffffffeu) { dst[0] = ${outT === 'f16' ? 'f16(sg[0])' : 'sg[0]'}; }`);
  L.push('}');
  return L.join('\n');
}

export function hadamardParams(p: { K: number; T: number; xStride: number; dstStride: number; signOff: number; perm?: GdnPerm }): ArrayBuffer {
  const b = new ArrayBuffer(32), u = new Uint32Array(b);
  u[0] = p.K; u[1] = p.T; u[2] = p.xStride; u[3] = p.dstStride; u[4] = p.signOff < 0 ? 0xffffffff : p.signOff;
  if (p.perm) { u[5] = p.perm.hd; u[6] = p.perm.nk; u[7] = p.perm.rep; }
  return b;
}

/** Workgroup grid of one transform (or of one stage of a block over 512): K / block blocks by T rows; stage 'a' K / 512, stage 'b' 8 per block. */
export function hadamardGrid(K: number, T: number, block: number, stage?: 'a' | 'b'): [number, number, number] {
  if (K % block) throw Error(`hadamard: K ${K} is not a whole number of ${block} blocks`);
  if (stage === 'a') return [K / HADAMARD_STAGE_BLOCK, T, 1];
  if (stage === 'b') return [(K / block) * (HADAMARD_STAGE_BLOCK / STAGE_B_WG), T, 1];
  return [K / block, T, 1];
}
