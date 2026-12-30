// SPDX-License-Identifier: Apache-2.0
// Wave 14A: GPU-resident EAGLE speculation for the hybrid (Gated DeltaNet) decoder.
//
// One round is draft -> verify -> greedy accept -> DeltaNet commit or replay, all on the GPU, so B rounds go into ONE queue.submit with
// ONE readback at the end (the Wave 11A loop paid two mapAsync round trips and three submits per round). The control block lives in a
// small storage buffer (SpecState below). Everything the CPU used to decide between rounds is decided by three one-thread kernels:
//
//   spec-begin   reads pos / lastTok / featCol: writes the position into the recorded verify pass's uniforms (proU and the per-column
//                attention uniforms live in one UNIFORM | STORAGE buffer, 256 byte slots), the drafter's first embed row
//                (tokBuf[0] = t2d[lastTok]) and copies featBuf[featCol] into the drafter's hidden input. (Workgroup 256: every thread
//                copies hidden; thread 0 does the scalars.) The attention grids are sized by the CPU for the furthest position the
//                batch can reach: a flash-decode chunk past a column's last row loops zero times and the merge never reads it.
//   spec-ids     after the drafter chain: ids = [lastTok, d1..dK] for the verify pass. A draft token outside the target vocabulary (a hot
//                token the trim dropped) is kept raw in SpecState.draft, so it can never be accepted, and fed as id 0 (its column is
//                discarded anyway: the column before it can never match it).
//   spec-accept  after the verify pass (ids now hold the C column argmaxes): j = matched drafts, k = j + 1; appends preds[0..k) to the
//                out ring, advances pos, sets lastTok / featCol, flags an end token, and writes the indirect grids of the DeltaNet
//                commit (k == C: copy sOut into the live state) or replay (k < C: conv + recurrence over the k saved projection rows,
//                with T = k written into the replay's uniform slots). Both are plain dispatches gated by those slots: the commit copy
//                returns at once when its flag is 0, the replay's prep and recurrence return at once when T is 0 (deltanet.ts guard
//                builds). No indirect dispatch, so no per-dispatch validation pass. A round that starts with the end flag set does
//                nothing: commit off, T = 0.
//
// The arithmetic of every pass is the Wave 10C verify's, kernel for kernel, so the tokens stay bit-identical to plain greedy decoding.
// The pure-TS mirror of spec-accept (specAcceptRef) is what sdk/tests/wave14a-gpuresident-spec.node.ts drives against the DeltaNet oracle.

import { ARGMAX_NAN_SENTINEL } from './misc';

/** SpecState word offsets (u32). The first 16 words are the 64 byte control block; per-round accept lengths and the out ring follow. */
export const SPEC = {
  POS: 0, PAR: 1, LAST: 2, K: 3, FEAT: 4, OUTN: 5, EOS: 6, ROUND: 7, DRAFT: 8, // DRAFT: raw draft slots 8..15 (K <= 7)
  ROUNDK: 16, // MAX_ROUNDS accept lengths (0 = the round did nothing)
  OUT: 32, // out ring: MAX_ROUNDS * MAX_COLS tokens
  MAX_ROUNDS: 8,
  MAX_COLS: 8,
  WORDS: 32 + 8 * 8,
} as const;

/** Uniform slots (256 bytes each) of the dynamic uniform buffer: 0 = proU, 1..C = column t's attention uniform, C+1 / C+2 = replay prep / rec
 *  params (word 0 = T), C+3 = the commit flag (word 0), C+4 = verify delta-prep params (word 0 = T: C while live, 0 after EOS so empty rounds leave the live conv ring untouched). */
export const SPEC_SLOT_BYTES = 256;
export const specSlots = (C: number) => ({ PRO: 0, COL: 1, PREP: C + 1, REC: C + 2, COMMIT: C + 3, VPREP: C + 4, COUNT: C + 5 });

export interface SpecConfig {
  /** Verify columns (K + 1). */
  C: number;
  /** Draft tokens per round. */
  K: number;
  /** Target vocabulary (ids the head can produce). */
  vocab: number;
  /** End ids (at most 4). */
  eos: readonly number[];
  /** Hidden size (feature row length). */
  hidden: number;
}

export function specCheck(c: SpecConfig): void {
  if (c.C !== c.K + 1 || c.C < 2 || c.C > SPEC.MAX_COLS) throw Error(`spec: C = K + 1 in 2..${SPEC.MAX_COLS}, got C ${c.C} K ${c.K}`);
  if (c.eos.length < 1 || c.eos.length > 4) throw Error('spec: 1 to 4 end ids');
}

const eosExpr = (c: SpecConfig, v: string) => c.eos.map((e) => `${v} == ${e >>> 0}u`).join(' || ');

/** spec-begin: bindings 0 state (ro), 1 feat (ro), 2 hidden (rw), 3 tok (rw), 4 t2d (ro), 5 dyn (rw). Grid ceil(hidden / 256). */
export function specBeginWgsl(c: SpecConfig): string {
  specCheck(c);
  const S = SPEC, sl = specSlots(c.C), W = SPEC_SLOT_BYTES / 4;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> st: array<u32>;
@group(0) @binding(1) var<storage, read> feat: array<f32>;
@group(0) @binding(2) var<storage, read_write> hid: array<f32>;
@group(0) @binding(3) var<storage, read_write> tok: array<u32>;
@group(0) @binding(4) var<storage, read> t2d: array<u32>;
@group(0) @binding(5) var<storage, read_write> dyn: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < ${c.hidden}u && st[${S.EOS}] < 2u) { hid[i] = feat[st[${S.FEAT}] * ${c.hidden}u + i]; }
  if (i == 0u) {
    let pos = st[${S.POS}];
    dyn[${sl.PRO * W + 2}u] = pos;
    for (var t = 0u; t < ${c.C}u; t = t + 1u) {
      dyn[(${sl.COL}u + t) * ${W}u + 2u] = pos + t;
    }
    dyn[${sl.VPREP * W}u] = select(${c.C}u, 0u, st[${S.EOS}] != 0u);
    tok[0] = t2d[st[${S.LAST}]];
  }
}
`;
}

/** spec-ids: bindings 0 state (rw), 1 draft out (ro, target ids), 2 ids (rw). Grid 1. */
export function specIdsWgsl(c: SpecConfig): string {
  specCheck(c);
  const S = SPEC;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> st: array<u32>;
@group(0) @binding(1) var<storage, read> dout: array<u32>;
@group(0) @binding(2) var<storage, read_write> ids: array<u32>;
@compute @workgroup_size(1)
fn main() {
  ids[0] = st[${S.LAST}];
  for (var i = 0u; i < ${c.K}u; i = i + 1u) {
    let d = dout[i];
    st[${S.DRAFT}u + i] = d;
    ids[1u + i] = select(d, 0u, d >= ${c.vocab}u);
  }
}
`;
}

/** spec-accept: bindings 0 state (rw), 1 ids (ro, the verify argmaxes), 2 dyn (rw). Grid 1. */
export function specAcceptWgsl(c: SpecConfig): string {
  specCheck(c);
  const S = SPEC, sl = specSlots(c.C), W = SPEC_SLOT_BYTES / 4;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> st: array<u32>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> dyn: array<u32>;
fn gates(commit: u32, t: u32) { dyn[${sl.COMMIT * W}u] = commit; dyn[${sl.PREP * W}u] = t; dyn[${sl.REC * W}u] = t; }
@compute @workgroup_size(1)
fn main() {
  let r = st[${S.ROUND}];
  st[${S.ROUND}] = r + 1u;
  if (st[${S.EOS}] != 0u) {
    st[${S.EOS}] = 2u;
    st[${S.ROUNDK}u + r] = 0u;
    gates(0u, 0u);
    return;
  }
  var j = 0u;
  loop {
    if (j >= ${c.K}u) { break; }
    if (st[${S.DRAFT}u + j] != ids[j]) { break; }
    j = j + 1u;
  }
  let k = j + 1u;
  var n = st[${S.OUTN}];
  var eos = 0u;
  for (var i = 0u; i < k; i = i + 1u) {
    let t = ids[i];
    st[${S.OUT}u + n] = t;
    n = n + 1u;
    if (${eosExpr(c, 't')} || t == ${ARGMAX_NAN_SENTINEL}u) { eos = 1u; }
  }
  st[${S.OUTN}] = n;
  st[${S.LAST}] = ids[k - 1u];
  st[${S.FEAT}] = k - 1u;
  st[${S.POS}] = st[${S.POS}] + k;
  st[${S.K}] = k;
  st[${S.PAR}] = st[${S.PAR}] ^ 1u;
  st[${S.ROUNDK}u + r] = k;
  st[${S.EOS}] = eos;
  if (k == ${c.C}u) { gates(1u, 0u); } else { gates(0u, k); }
}
`;
}

/** spec-commit: dst = src when the commit flag is set, `vec4s` vec4 words (one DeltaNet layer's state). Bindings 0 src (ro), 1 dst (rw), 2 flag (uniform slot). Grid ceil(vec4s / 256). */
export function specCommitWgsl(vec4s: number): string {
  return /* wgsl */ `
struct F { on: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> flag: F;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (flag.on == 0u) { return; }
  let i = gid.x;
  if (i < ${vec4s}u) { dst[i] = src[i]; }
}
`;
}

// ---------------------------------------------------------------------------------------------- the pure-TS mirror (tests)

/** What spec-accept leaves in the gate slots: the commit flag and the replay length T (0 = no replay). */
export interface SpecGates { commit: boolean; replayT: number }

/** spec-ids on the CPU: the verify input ids for the drafter's raw output `dout` (state.draft updated). */
export function specIdsRef(c: SpecConfig, st: Uint32Array, dout: ArrayLike<number>): number[] {
  const ids = [st[SPEC.LAST]];
  for (let i = 0; i < c.K; i++) { const d = dout[i] >>> 0; st[SPEC.DRAFT + i] = d; ids.push(d >= c.vocab ? 0 : d); }
  return ids;
}

/** spec-accept on the CPU, word for word what the WGSL does to SpecState, plus the gates it writes. */
export function specAcceptRef(c: SpecConfig, st: Uint32Array, preds: ArrayLike<number>): SpecGates {
  const r = st[SPEC.ROUND]; st[SPEC.ROUND] = r + 1;
  if (st[SPEC.EOS] !== 0) { st[SPEC.EOS] = 2; st[SPEC.ROUNDK + r] = 0; return { commit: false, replayT: 0 }; }
  let j = 0;
  while (j < c.K && st[SPEC.DRAFT + j] === (preds[j] >>> 0)) j++;
  const k = j + 1;
  let n = st[SPEC.OUTN], eos = 0;
  for (let i = 0; i < k; i++) { const t = preds[i] >>> 0; st[SPEC.OUT + n] = t; n++; if (c.eos.includes(t) || t === ARGMAX_NAN_SENTINEL) eos = 1; }
  st[SPEC.OUTN] = n; st[SPEC.LAST] = preds[k - 1]; st[SPEC.FEAT] = k - 1; st[SPEC.POS] += k; st[SPEC.K] = k; st[SPEC.PAR] ^= 1;
  st[SPEC.ROUNDK + r] = k; st[SPEC.EOS] = eos;
  return k === c.C ? { commit: true, replayT: 0 } : { commit: false, replayT: k };
}

/** The tokens a finished batch produced, cut at the first end id (inclusive), and the live / no-op round counts. */
export function specReadBatch(c: SpecConfig, words: Uint32Array, rounds: number): { tokens: number[]; all: number[]; roundK: number[]; live: number; noop: number; eos: boolean; pos: number } {
  const n = words[SPEC.OUTN], all = Array.from(words.subarray(SPEC.OUT, SPEC.OUT + n));
  const roundK = Array.from(words.subarray(SPEC.ROUNDK, SPEC.ROUNDK + rounds));
  const cut = all.findIndex((t) => c.eos.includes(t));
  const live = roundK.filter((k) => k > 0).length;
  return { tokens: cut >= 0 ? all.slice(0, cut + 1) : all, all, roundK, live, noop: rounds - live, eos: words[SPEC.EOS] !== 0, pos: words[SPEC.POS] };
}
