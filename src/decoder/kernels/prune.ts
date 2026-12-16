// SPDX-License-Identifier: Apache-2.0
// Wave 9A kernels for the hybrid (Qwen3.5) decoder: mid-prefill token pruning and the logit mask of the JSON decode options.
//
//   attnImportanceWgsl  softmax attention of a few query columns of one full-attention layer over every key row before them, per query head,
//                       written out as probabilities so the host can sum what each key row receives.
//   gatherRowsWgsl      dst row i = src row idx[idxOff + i], in u32 words, over `planes` planes (a KV cache is [kvHead][maxCtx][row]).
//   LOGIT_MASK_WGSL     logits[id] = -3.0e38 for up to 6 ids while cfg.enable is set (suppress end tokens inside an open JSON object).

/** Attention probabilities of Qn query columns over key rows 0..row(q). Grid (nq, Qn), 256 threads, head_dim 256, G query heads per KV head.
 *  Bindings: 0 q (f32 [T][nq][256], RoPE applied), 1 kc (vec4<f16> [kvHead][maxCtx][64]), 2 out (f32 [Qn][nq][stride]), 3 params
 *  {nq, maxCtx, qCol0, qRow0, nKeys, stride, scale, G}. A key row after the query's own row gets 0. */
export function attnImportanceWgsl(f16 = true): string {
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { nq: u32, maxCtx: u32, qCol0: u32, qRow0: u32, nKeys: u32, stride: u32, scale: f32, G: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<${f16 ? 'vec4<f16>' : 'vec2<u32>'}>;
@group(0) @binding(2) var<storage, read_write> outp: array<f32>;
@group(0) @binding(3) var<uniform> params: P;
var<workgroup> qs: array<vec4<f32>, 64>;
var<workgroup> red: array<f32, 256>;
${f16 ? '' : 'fn unpack4(u: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(u.x), unpack2x16float(u.y)); }'}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let h = wid.x; let qi = wid.y; let kvh = h / params.G;
  let col = params.qCol0 + qi; let row = params.qRow0 + qi;
  if (lid < 64u) {
    let b = (col * params.nq + h) * 256u + lid * 4u;
    qs[lid] = vec4<f32>(q[b], q[b + 1u], q[b + 2u], q[b + 3u]);
  }
  workgroupBarrier();
  let ob = (qi * params.nq + h) * params.stride;
  let nK = min(row + 1u, params.nKeys);
  var mx = -3.0e38;
  for (var j = lid; j < nK; j = j + 256u) {
    var s = 0.0;
    let kb = (kvh * params.maxCtx + j) * 64u;
    for (var i = 0u; i < 64u; i = i + 1u) { s = s + dot(qs[i], ${f16 ? 'vec4<f32>(kc[kb + i])' : 'unpack4(kc[kb + i])'}); }
    s = s * params.scale;
    outp[ob + j] = s;
    mx = max(mx, s);
  }
  red[lid] = mx;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (lid < s) { red[lid] = max(red[lid], red[lid + s]); }
    workgroupBarrier();
  }
  let M = red[0];
  workgroupBarrier();
  var sm = 0.0;
  for (var j = lid; j < nK; j = j + 256u) { sm = sm + exp(outp[ob + j] - M); }
  red[lid] = sm;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (lid < s) { red[lid] = red[lid] + red[lid + s]; }
    workgroupBarrier();
  }
  let S = red[0];
  for (var j = lid; j < params.nKeys; j = j + 256u) {
    if (j < nK) { outp[ob + j] = exp(outp[ob + j] - M) / S; } else { outp[ob + j] = 0.0; }
  }
}
`;
}

/** Row gather in u32 words. Grid (ceil(rowWords / 64), nRows, planes), 64 threads.
 *  Bindings: 0 src (u32), 1 dst (u32), 2 idx (u32 row indices into src), 3 params {nRows, rowWords, srcPlane, dstPlane, srcRow0, dstRow0, idxOff, 0}.
 *  dst[(p * dstPlane) + (dstRow0 + i) * rowWords + w] = src[(p * srcPlane) + (srcRow0 + idx[idxOff + i]) * rowWords + w]. src and dst must not alias. */
export function gatherRowsWgsl(): string {
  return /* wgsl */ `
struct P { nRows: u32, rowWords: u32, srcPlane: u32, dstPlane: u32, srcRow0: u32, dstRow0: u32, idxOff: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> idx: array<u32>;
@group(0) @binding(3) var<uniform> params: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = gid.x; let i = gid.y; let p = gid.z;
  if (w >= params.rowWords || i >= params.nRows) { return; }
  let s = p * params.srcPlane + (params.srcRow0 + idx[params.idxOff + i]) * params.rowWords + w;
  let d = p * params.dstPlane + (params.dstRow0 + i) * params.rowWords + w;
  dst[d] = src[s];
}
`;
}

export function gatherParams(nRows: number, rowWords: number, srcPlane: number, dstPlane: number, srcRow0: number, dstRow0: number, idxOff: number): ArrayBuffer {
  return new Uint32Array([nRows, rowWords, srcPlane, dstPlane, srcRow0, dstRow0, idxOff, 0]).buffer;
}

/** cfg: [enable, n, id0..id5] (u32). One workgroup of 8 threads. */
export const LOGIT_MASK_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> logits: array<f32>;
@group(0) @binding(1) var<storage, read> cfg: array<u32>;
@compute @workgroup_size(8)
fn main(@builtin(local_invocation_index) i: u32) {
  if (cfg[0] == 0u || i >= min(cfg[1], 6u)) { return; }
  logits[cfg[2u + i]] = -3.0e38;
}
`;

/**
 * Host side of the prune: which positions of [e0, e1) survive, given what each received. Keeps round(keep * (e1 - e0)) of them, the highest
 * scores, ties to the earlier position. Returns the kept positions of [p0, n) in ascending order (everything outside [e0, e1) is kept).
 */
export function choosePrunedPositions(p0: number, n: number, e0: number, e1: number, score: (pos: number) => number, keep: number): number[] {
  const elig = Array.from({ length: Math.max(0, e1 - e0) }, (_, i) => e0 + i);
  const k = Math.max(0, Math.min(elig.length, Math.round(keep * elig.length)));
  const ranked = elig.slice().sort((a, b) => score(b) - score(a) || a - b);
  const drop = new Set(ranked.slice(k));
  const out: number[] = [];
  for (let p = p0; p < n; p++) if (!drop.has(p)) out.push(p);
  return out;
}

/** The structural state of a JSON reply so far: brace/bracket depth outside strings, whether a string is open, and the count of commas
 *  at depth 1 (between the root object's members). Fences and text before the first `{` are skipped. */
export function jsonReplyState(text: string): { depth: number; inString: boolean; topCommas: number; started: boolean } {
  let depth = 0, inString = false, esc = false, topCommas = 0, started = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (!started) { if (ch === '{') { started = true; depth = 1; } continue; }
    if (depth === 0) break;
    if (inString) {
      if (esc) esc = false;
      else if (ch === '\\') esc = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') inString = true;
    else if (ch === '{' || ch === '[') depth++;
    else if (ch === '}' || ch === ']') depth--;
    else if (ch === ',' && depth === 1) topCommas++;
  }
  return { depth, inString, topCommas, started };
}

/** Teleport spans for a flat JSON object reply written as `{"k0": v0, "k1": v1, ...}` (a space after each colon and comma, the shape
 *  short structured-extraction replies take). `open` is fed after the prompt (it is prefilled with it); `afterComma[i]` right after the reply's (i+1)-th top-level
 *  comma. A number value's span ends with the space before the digits, a string's with the opening quote; an array (or any other) value's span
 *  ends at the colon, so the model writes ` [` or ` []` itself. */
export function buildJsonTeleport(encode: (s: string) => number[], keys: readonly { name: string; type: 'number' | 'string' | 'array' | 'other' }[]): { open: number[]; afterComma: number[][] } {
  const tail = (t: string) => (t === 'number' ? ': ' : t === 'string' ? ': "' : ':');
  const open = encode(`{"${keys[0].name}"${tail(keys[0].type)}`);
  const afterComma = keys.slice(1).map((k) => encode(` "${k.name}"${tail(k.type)}`));
  return { open, afterComma };
}
