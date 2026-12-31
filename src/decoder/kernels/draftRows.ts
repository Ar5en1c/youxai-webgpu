// SPDX-License-Identifier: Apache-2.0
// The rows a GGUF MTP draft head scores, picked on the GPU every round from the trunk's own logits.
//
// The draft head is a GEMV over rows of the tied output table, and its cost is the rows it reads: 8.6 ms a step for all 248,320 rows of OCC-4B's Q6_K table on
// an M1, 1.1 ms for the 32,768 lowest ids that 0.5.5 scored. BPE ids are merge order, and merge order is mostly English: of Qwen3.5's 956 Devanagari tokens
// that prefix holds 2, of its 55,335 Han tokens none, so a Hindi or Chinese draft could hardly ever be right.
//
// The trunk already knows what the text is made of. The logits that produced the last kept token rank its script, its names and its likely next words, and
// they are on the GPU when the next round starts. So a round drafts over `rows` ids: the first `core` ids (punctuation, white space, byte fragments, common
// pieces, which the ranking of one position can miss) and the highest trunk logits among the rest. No script table, no language detection, no host round
// trip: a reply that changes script changes its rows in the same round. The weights are read where they are (GgmlGemvOpts.rowMap), so nothing is copied.
// Every emitted token is still the trunk's argmax: the rows decide speed, never a token.
//
// Selection is a counting sort on quantized logits: level = 8 steps per logit below the best one, 0..255. Take whole levels from the top while they fit, then
// ids of the next level in ascending order until the table is full. The table is ascending and has exactly `rows` distinct ids, so argmax ties go to the
// lowest id as they do over the whole vocabulary. End ids are left out: an end token arrives as the round's own verified token anyway, and drafting it would
// move the live state past the end of the reply. draftRowsReference() is the same rule in plain JavaScript; the GPU self test compares them id for id.
//
// Prior art: NanoSpec (arXiv 2605.26444) builds a draft vocabulary from the prompt, the draft tree and the verifier's top candidates on server GPUs.

/** Quantized logit levels, steps per logit, and ids per workgroup of the two passes over the logits. */
export const DRAFT_ROWS = { LEVELS: 256, STEPS: 8, CHUNK: 4096 } as const;

export interface DraftRowsConfig {
  /** Rows of the output table (ids the trunk can produce). */
  vocab: number;
  /** Ids in the table. */
  rows: number;
  /** Ids 0..core-1 are always in the table. */
  core: number;
  /** End ids, never in the table. */
  eos: readonly number[];
}

/** Workgroups of the two passes over the logits, and the sizes of the scratch buffers in bytes. */
export const draftRowsChunks = (c: DraftRowsConfig): number => Math.ceil(c.vocab / DRAFT_ROWS.CHUNK);
export const draftRowsScratch = (c: DraftRowsConfig): { hist: number; plan: number } => ({ hist: draftRowsChunks(c) * DRAFT_ROWS.LEVELS * 4, plan: (1 + 2 * draftRowsChunks(c)) * 4 });

export function draftRowsCheck(c: DraftRowsConfig): void {
  const ok = Number.isInteger(c.rows) && Number.isInteger(c.core) && c.core >= 0 && c.core <= c.rows && c.rows >= 1;
  if (!ok || c.rows > c.vocab - c.eos.length) throw Error(`draft rows: ${c.rows} rows with a core of ${c.core} do not fit a vocabulary of ${c.vocab} with ${c.eos.length} end ids`);
}

/** The table by definition: order the ids by (level, id), keep the first `rows`, sort ascending. `logits` is one column, `last` the id it produced. */
export function draftRowsReference(logits: Float32Array, last: number, c: DraftRowsConfig): Uint32Array {
  draftRowsCheck(c);
  const L = DRAFT_ROWS.LEVELS, bins: number[][] = Array.from({ length: L }, () => []), top = logits[last];
  for (let i = 0; i < c.vocab; i++) {
    if (c.eos.includes(i)) continue;
    const d = Math.fround(top - logits[i]);
    bins[i < c.core ? 0 : d < (L - 1) / DRAFT_ROWS.STEPS ? Math.floor(Math.max(d, 0) * DRAFT_ROWS.STEPS) : L - 1].push(i);
  }
  return Uint32Array.from(bins.flat().slice(0, c.rows)).sort();
}

/** level(i): the quantized distance of id i's logit from the best one; LEVELS for an id that is never drafted. Needs `l` and `st`. */
const levelFn = (c: DraftRowsConfig, featWord: number, lastWord: number): string => `fn column() -> vec2<u32> { let base = st[${featWord}] * ${c.vocab}u; return vec2<u32>(base, bitcast<u32>(l[base + min(st[${lastWord}], ${c.vocab - 1}u)])); }
fn level(i: u32, col: vec2<u32>) -> u32 {
  if (i >= ${c.vocab}u${c.eos.map((e) => ` || i == ${e}u`).join('')}) { return ${DRAFT_ROWS.LEVELS}u; }
  if (i < ${c.core}u) { return 0u; }
  return min(u32(clamp(bitcast<f32>(col.y) - l[col.x + i], 0.0, ${(DRAFT_ROWS.LEVELS - 1) / DRAFT_ROWS.STEPS}) * ${DRAFT_ROWS.STEPS}.0), ${DRAFT_ROWS.LEVELS - 1}u);
}`;

/** Ids per level of every chunk. Bindings: 0 verify logits (column st[feat] is read), 1 SpecState, 2 hist (rw). Grid draftRowsChunks. */
export function draftRowsHistWgsl(c: DraftRowsConfig, featWord: number, lastWord: number): string {
  draftRowsCheck(c);
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> l: array<f32>;
@group(0) @binding(1) var<storage, read> st: array<u32>;
@group(0) @binding(2) var<storage, read_write> hist: array<u32>;
var<workgroup> n: array<atomic<u32>, ${DRAFT_ROWS.LEVELS}>;
${levelFn(c, featWord, lastWord)}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let col = column();
  for (var j = 0u; j < ${DRAFT_ROWS.CHUNK / 256}u; j = j + 1u) {
    let q = level(wid.x * ${DRAFT_ROWS.CHUNK}u + j * 256u + t, col);
    if (q < ${DRAFT_ROWS.LEVELS}u) { atomicAdd(&n[q], 1u); }
  }
  workgroupBarrier();
  hist[wid.x * ${DRAFT_ROWS.LEVELS}u + t] = atomicLoad(&n[t]);
}
`;
}

/** The cut and each chunk's place in the table. plan[0] = the level that no longer fits whole; plan[1 + 2c], plan[2 + 2c] = chunk c's first slot and how many
 *  ids of the cut level it may still place. Bindings: 0 hist, 1 plan (rw). Grid 1. */
export function draftRowsCutWgsl(c: DraftRowsConfig): string {
  draftRowsCheck(c);
  const CH = draftRowsChunks(c), L = DRAFT_ROWS.LEVELS;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> hist: array<u32>;
@group(0) @binding(1) var<storage, read_write> plan: array<u32>;
var<workgroup> tot: array<u32, ${L}>;
var<workgroup> cut: u32;
var<workgroup> room: u32;
var<workgroup> part: array<vec2<u32>, ${CH}>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var s = 0u;
  for (var k = 0u; k < ${CH}u; k = k + 1u) { s = s + hist[k * ${L}u + t]; }
  tot[t] = s;
  workgroupBarrier();
  if (t == 0u) {
    var q = 0u; var r = ${c.rows}u;
    while (q < ${L}u && tot[min(q, ${L - 1}u)] <= r) { r = r - tot[q]; q = q + 1u; }
    cut = q; room = r;
  }
  workgroupBarrier();
  let q = cut;
  for (var k = t; k < ${CH}u; k = k + 256u) {
    var below = 0u; var at = 0u;
    for (var b = 0u; b < q; b = b + 1u) { below = below + hist[k * ${L}u + b]; }
    if (q < ${L}u) { at = hist[k * ${L}u + q]; }
    part[k] = vec2<u32>(below, at);
  }
  workgroupBarrier();
  if (t == 0u) {
    var off = 0u; var left = room;
    plan[0] = q;
    for (var k = 0u; k < ${CH}u; k = k + 1u) {
      let take = min(part[k].y, left);
      plan[1u + 2u * k] = off; plan[2u + 2u * k] = take;
      off = off + part[k].x + take; left = left - take;
    }
  }
}
`;
}

/** Write the table, ascending. Bindings: 0 verify logits, 1 SpecState, 2 plan, 3 rows (rw). Grid draftRowsChunks. */
export function draftRowsWriteWgsl(c: DraftRowsConfig, featWord: number, lastWord: number): string {
  draftRowsCheck(c);
  const per = DRAFT_ROWS.CHUNK / 256;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> l: array<f32>;
@group(0) @binding(1) var<storage, read> st: array<u32>;
@group(0) @binding(2) var<storage, read> plan: array<u32>;
@group(0) @binding(3) var<storage, read_write> rows: array<u32>;
var<workgroup> n: array<vec2<u32>, 256>;
${levelFn(c, featWord, lastWord)}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let col = column(); let cut = plan[0]; let off = plan[1u + 2u * wid.x]; let quota = plan[2u + 2u * wid.x];
  let first = wid.x * ${DRAFT_ROWS.CHUNK}u + t * ${per}u;
  var lv: array<u32, ${per}>;
  var c = vec2<u32>(0u);
  for (var j = 0u; j < ${per}u; j = j + 1u) { let q = level(first + j, col); lv[j] = q; c = c + vec2<u32>(select(0u, 1u, q < cut), select(0u, 1u, q == cut && q < ${DRAFT_ROWS.LEVELS}u)); }
  n[t] = c;
  workgroupBarrier();
  if (t == 0u) { var s = vec2<u32>(0u); for (var i = 0u; i < 256u; i = i + 1u) { let k = n[i]; n[i] = s; s = s + k; } }
  workgroupBarrier();
  c = n[t]; // ids of this chunk before mine: below the cut, and at it
  for (var j = 0u; j < ${per}u; j = j + 1u) {
    let q = lv[j];
    if (q < cut) { rows[off + c.x + min(c.y, quota)] = first + j; c.x = c.x + 1u; }
    else if (q == cut && q < ${DRAFT_ROWS.LEVELS}u) { if (c.y < quota) { rows[off + c.x + c.y] = first + j; } c.y = c.y + 1u; }
  }
}
`;
}
