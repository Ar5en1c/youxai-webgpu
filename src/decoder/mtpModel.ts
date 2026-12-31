// SPDX-License-Identifier: Apache-2.0
// The native Qwen3.5 MTP head as a drafter: its file format, and the CPU-side bookkeeping the engine uses to keep the head's own KV cache exact
// across chunked prefills and reused prefixes. Everything here is pure TypeScript (no GPU), so sdk/tests/mtp-native.node.ts drives it directly.
//
// File (tools/export_mtp_head.py): a safetensors file with __metadata__ { format: 'purrview-g32', arch: 'qwen3_5_mtp' } holding the 15 `mtp.*`
// tensors in the engine's g32 layout (4-bit codes as I32 words, f16 scales, one per 32 inputs; norms stored as 1 + w) plus `mtp.hot_rows`, the
// hot-token ranking as engine row ids (any prefix is a hot list; the 16K hot head is gathered from the engine's tied embedding table on the GPU).
//
// MTP KV rows. The head is one full-attention layer with its own KV cache. Row t holds fc([ne(emb(x_{t+1})), nh(H_t)]), where H_t is the target's
// final-norm row at position t. So row t needs the token at t + 1 and the target's hidden state at t: a prompt of P tokens fills rows 0..P-2 during
// its prefill, and row P-1 (whose next token is the first reply token) is written by the first speculation round. A reused prefix of R tokens
// (live state or a prefix-cache snapshot) brings its trunk KV and recurrent state, but MTP row R-1 still depends on the token at R, which the new
// prompt may change. The engine therefore keeps H_{R-1} (the "boundary" row) next to the MTP rows and recomputes row R-1 for the new prompt.
// MtpRowTracker below records which MTP rows hold exact content for which tokens, so a request either makes every row it reads exact or falls
// back to plain decoding for that request. The drafter never changes the output (every emitted token is a verify argmax), only the speed.

export const MTP_ARCH = 'qwen3_5_mtp';
export const MTP_FORMAT = 'purrview-g32';
/** The demo's default hot head size (16,384 rows gathered from the tied embedding table). */
export const MTP_DEFAULT_HOT = 16384;

export interface MtpTensorInfo { dtype: string; shape: number[]; data_offsets: [number, number] }

export interface MtpShape {
  /** Target hidden size (2,048 on Qwen3.5-2B). */
  hidden: number;
  /** MLP intermediate size (6,144). */
  intermediate: number;
  /** Rows of the attention in-projection: [q | gate] per head, then k and v (5,120). */
  qkvRows: number;
  /** heads * headDim: the attention output width (2,048). */
  attnDim: number;
  /** headDim (256): the q / k norm length. */
  headDim: number;
  /** Rows of the target's (trimmed) embedding table; hot rows index it. */
  vocab: number;
}

export interface MtpModel {
  bytes: Uint8Array;
  meta: Record<string, string>;
  tensors: Record<string, MtpTensorInfo>;
  /** The hot ranking as engine row ids, hottest first. */
  hotRows: Int32Array;
  /** A copy of one tensor's bytes. */
  tensor(name: string): Uint8Array;
}

const readHeader = (b: Uint8Array): { hdr: Record<string, unknown>; body: number } | null => {
  if (b.byteLength < 16) return null;
  const n = Number(new DataView(b.buffer, b.byteOffset, 8).getBigUint64(0, true));
  if (!Number.isFinite(n) || n < 2 || 8 + n > b.byteLength || n > 16 * 1024 * 1024) return null;
  try {
    const hdr = JSON.parse(new TextDecoder().decode(b.subarray(8, 8 + n)));
    return hdr && typeof hdr === 'object' ? { hdr, body: 8 + n } : null;
  } catch { return null; }
};

const asBytes = (src: Uint8Array | ArrayBuffer): Uint8Array => (src instanceof Uint8Array ? src : new Uint8Array(src));

/** True when `bytes` is a native MTP head export (safetensors, arch qwen3_5_mtp). An EAGL1 file (magic 'EAGL') is not. */
export function isMtpSafetensors(src: Uint8Array | ArrayBuffer): boolean {
  const h = readHeader(asBytes(src));
  const meta = h?.hdr.__metadata__ as Record<string, string> | undefined;
  return !!meta && meta.arch === MTP_ARCH;
}

/** The tensors an MTP head file must hold, with dtype and shape, for a target of shape `s`. */
export function mtpExpectedTensors(s: Omit<MtpShape, 'vocab'>): Record<string, { dtype: string; shape: number[] }> {
  const H = s.hidden, I = s.intermediate;
  const q4 = (rows: number, K: number) => ({ q: { dtype: 'I32', shape: [rows, K / 8] }, s: { dtype: 'F16', shape: [rows, K / 32] } });
  const out: Record<string, { dtype: string; shape: number[] }> = {};
  for (const n of ['input_norm', 'post_norm', 'norm', 'ne', 'nh']) out[`mtp.${n}`] = { dtype: 'F32', shape: [H] };
  out['mtp.q_norm'] = { dtype: 'F32', shape: [s.headDim] };
  out['mtp.k_norm'] = { dtype: 'F32', shape: [s.headDim] };
  for (const [n, rows, K] of [['fc', H, 2 * H], ['qkv', s.qkvRows, H], ['o', H, s.attnDim], ['gate_up', 2 * I, H], ['down', H, I]] as [string, number, number][]) {
    const t = q4(rows, K);
    out[`mtp.${n}.qweight`] = t.q; out[`mtp.${n}.scales`] = t.s;
  }
  return out;
}

/**
 * Parse and validate an MTP head file against the target's shape: format and arch metadata, every tensor present with the right dtype and shape,
 * offsets inside the file, and every hot row a valid row of the target's embedding table. Throws with the first problem.
 */
export function decodeMtpModel(src: Uint8Array | ArrayBuffer, s?: MtpShape): MtpModel {
  const bytes = asBytes(src);
  const h = readHeader(bytes);
  if (!h) throw Error('mtp: not a safetensors file');
  const meta = (h.hdr.__metadata__ ?? {}) as Record<string, string>;
  if (meta.arch !== MTP_ARCH) throw Error(`mtp: arch ${JSON.stringify(meta.arch)} is not ${MTP_ARCH} (an EAGL1 drafter file is attached with attachEagle)`);
  if (meta.format !== MTP_FORMAT) throw Error(`mtp: format ${JSON.stringify(meta.format)} is not ${MTP_FORMAT}`);
  if (meta.group_size !== undefined && meta.group_size !== '32') throw Error(`mtp: group size ${meta.group_size}, the engine reads g32`);
  const tensors: Record<string, MtpTensorInfo> = {};
  const bodyLen = bytes.byteLength - h.body;
  for (const [k, v] of Object.entries(h.hdr)) {
    if (k === '__metadata__') continue;
    const t = v as MtpTensorInfo;
    if (!t || !Array.isArray(t.shape) || !Array.isArray(t.data_offsets)) throw Error(`mtp: tensor ${k} has no shape or offsets`);
    const [a, b] = t.data_offsets;
    if (!(Number.isInteger(a) && Number.isInteger(b) && a >= 0 && b >= a && b <= bodyLen)) throw Error(`mtp: tensor ${k} offsets ${a}..${b} outside the file`);
    const el = t.shape.reduce((x, y) => x * y, 1), w = t.dtype === 'F16' ? 2 : 4;
    if (el * w !== b - a) throw Error(`mtp: tensor ${k} holds ${b - a} B, shape ${JSON.stringify(t.shape)} ${t.dtype} needs ${el * w}`);
    tensors[k] = t;
  }
  const hr = tensors['mtp.hot_rows'];
  if (!hr || hr.dtype !== 'I32' || hr.shape.length !== 1 || hr.shape[0] < 1) throw Error('mtp: missing mtp.hot_rows (I32 [N])');
  const slice = (n: string) => { const t = tensors[n]; if (!t) throw Error('mtp: missing ' + n); return bytes.slice(h.body + t.data_offsets[0], h.body + t.data_offsets[1]); };
  const hotRows = new Int32Array(slice('mtp.hot_rows').buffer);
  if (s) {
    for (const [n, e] of Object.entries(mtpExpectedTensors(s))) {
      const t = tensors[n];
      if (!t) throw Error('mtp: missing ' + n);
      if (t.dtype !== e.dtype || t.shape.length !== e.shape.length || t.shape.some((d, i) => d !== e.shape[i])) {
        throw Error(`mtp: ${n} is ${t.dtype} ${JSON.stringify(t.shape)}, the target needs ${e.dtype} ${JSON.stringify(e.shape)}`);
      }
    }
    for (let i = 0; i < hotRows.length; i++) if (hotRows[i] < 0 || hotRows[i] >= s.vocab) throw Error(`mtp: hot row ${i} = ${hotRows[i]} outside the target vocabulary (0..${s.vocab - 1})`);
  }
  return { bytes, meta, tensors, hotRows, tensor: slice };
}

// ------------------------------------------------------------------------------------ prompt rows of a chunked prefill
/**
 * The MTP rows a prefill chunk at positions [pos0, pos0 + T) of a P-token prompt fills: [pos0, min(pos0 + T, P - 1)). Row t needs the token at
 * t + 1, so the chunk holding the prompt's last token stops one short. Every row 0..P-2 belongs to exactly one chunk.
 */
export function mtpChunkRows(pos0: number, T: number, P: number): [number, number] {
  const from = pos0, to = Math.min(pos0 + T, P - 1);
  return to > from ? [from, to] : [from, from];
}

/** Rows [from, to) split into GEMV passes of at most `cols` columns: { p0, C }. */
export function mtpRowPasses(from: number, to: number, cols = 8): { p0: number; C: number }[] {
  const out: { p0: number; C: number }[] = [];
  for (let p = from; p < to; p += cols) out.push({ p0: p, C: Math.min(cols, to - p) });
  return out;
}

/**
 * Whether a prefill chunk of T columns leaves the last layer unfinished for all but its last column (the shipped last-layer pruning: a GEMM chunk,
 * pruning on, a full-attention last layer). The MTP rows then need that layer's attention, o and MLP over the chunk's columns: the "tail".
 */
export function mtpTailNeeded(T: number, pruneLastLayer: boolean | undefined, lastLayerIsAttn: boolean): boolean {
  return T > 1 && pruneLastLayer !== false && lastLayerIsAttn;
}

// ------------------------------------------------------------------------------------ which MTP rows are exact
/**
 * Which rows of the MTP KV cache hold exact content, for which tokens. Row t is exact for `ids` when it was computed from ids[0..t+1]. `rows`
 * leading rows are exact for `this.ids`; `boundPos` = n means the boundary buffer holds H_{n-1} for ids[0..n-1] (-1: it holds nothing usable).
 * A request reusing R prompt tokens can run the MTP head exactly when rows 0..R-2 are exact for its prompt and the boundary sits at R, so row R-1
 * can be recomputed with the prompt's own token at R. Plain and EAGL1 requests never touch the MTP rows or the boundary.
 */
export class MtpRowTracker {
  ids: number[] = [];
  rows = 0;
  boundPos = -1;

  /** Nothing is known to be exact (attach, an error, a failed request). */
  invalidate(): void { this.ids = []; this.rows = 0; this.boundPos = -1; }

  /** A prompt's prefill filled rows 0..P-2 (rows below a reused boundary were already exact) and saved H_{P-1} as the boundary. */
  promptFilled(ids: readonly number[]): void { this.ids = ids.slice(); this.rows = Math.max(0, ids.length - 1); this.boundPos = ids.length; }

  /** Rows 0..n-2 and the boundary H_{n-1} are exact for `tokens` (n = tokens.length): a synced decode end, or a restored snapshot. */
  exactTo(tokens: readonly number[]): void { this.ids = tokens.slice(); this.rows = Math.max(0, tokens.length - 1); this.boundPos = tokens.length; }

  /** Decode ran past the prompt and its live state is not reusable: the prompt's rows 0..P-2 are still exact, the boundary is gone. */
  decodeLost(promptIds: readonly number[]): void {
    let m = 0;
    const keep = Math.min(this.rows, Math.max(0, promptIds.length - 1), Math.max(0, this.ids.length - 1));
    while (m < keep && this.ids[m + 1] === promptIds[m + 1]) m++;
    if (this.ids[0] !== promptIds[0]) m = 0;
    this.ids = m > 0 ? promptIds.slice(0, m + 1) : []; this.rows = m; this.boundPos = -1;
  }

  /** Can a request whose prompt is `ids` and that reuses its first R tokens run the MTP head with every row it reads exact? */
  canReuse(ids: readonly number[], R: number): boolean {
    if (R <= 0) return true;
    if (this.boundPos !== R || this.rows < R - 1 || this.ids.length < R || ids.length < R) return false;
    for (let i = 0; i < R; i++) if (this.ids[i] !== ids[i]) return false;
    return true;
  }
}

/** Drafts per round the automatic MTP draft count chooses from on Apple M1 and general GPUs: 1 .. this. K = 4 did not beat K = 2 or 3 on the M1 suite (research/receipts/v050). */
export const MTP_AUTO_MAX = 3;
/** GPU time of a K = 1, 2, 3 round (draft, verify, accept, roll back) in plain decode steps: Ternary-Bonsai-2-4B, M1 Chrome, 12 prompts x 3 rounds (research/receipts/v050). */
export const MTP_ROUND_COST: readonly number[] = [1.30, 1.64, 2.03];
/**
 * The same rounds on a K-quant or IQ4_XS trunk: a plain step there waits on memory, and the extra verify columns share its weight reads. OCC-4B-IQ4_XS, M1 Chrome,
 * guided draft rows: 54.2, 59.7 and 69.8 ms of GPU time against a 45.7 ms step.
 */
export const MTP_ROUND_COST_APPLE_K: readonly number[] = [1.19, 1.31, 1.53];
/** Automatic draft cap on NVIDIA GPUs calibrated on RTX 5070 (Qwen3.5-4B-Q4_K_M, K = 1..4 sweep); explicit `draft` up to 4 stays available. */
export const MTP_AUTO_MAX_NVIDIA = 4;
/** Measured GPU time of a K = 1, 2, 3, 4 round in plain decode steps on NVIDIA RTX 5070 (Qwen3.5-4B-Q4_K_M: 10.52, 12.46, 13.83, 16.38 ms vs 6.845 ms plain). */
export const MTP_ROUND_COST_NVIDIA: readonly number[] = [1.54, 1.82, 2.02, 2.39];

export interface MtpDeviceProfile {
  /** Initial draft count when a GGUF MTP request omits `draft`. */
  defaultDraft: number;
  /** Maximum draft count for automatic per-batch K selection. */
  maxAuto: number;
  /** Round cost table (length `maxAuto`) in plain decode steps. */
  roundCost: readonly number[];
  /** Accepted share of drafted tokens under which drafting is not worth it, a little above break-even (cost[K] - 1) / K. Absent: the engine's 0.35. */
  minAcc?: number;
}

/** True when adapter vendor/device strings identify an NVIDIA GPU. */
export function isNvidiaAdapter(vendor = '', device = ''): boolean {
  const v = `${vendor} ${device}`.toLowerCase();
  return v.includes('nvidia') || /\brtx\b|\bgeforce\b|\bquadro\b|\btesla\b/.test(v);
}

/** True when adapter vendor/device strings identify an Apple GPU. */
export function isAppleAdapter(vendor = '', device = ''): boolean {
  const v = `${vendor} ${device}`.toLowerCase();
  return /\bapple\b/.test(v);
}

/** Pick the MTP draft profile from adapter vendor/device: K = 2 (auto 1..3) on Apple M1 and general GPUs; K = 2 (auto 1..4, RTX 5070 calibrated) on NVIDIA GPUs. Explicit `draft` (1..4) always stays fixed.
 *  `kQuant`: the trunk's weights are K-quants or IQ4_XS (their own costs on Apple; the NVIDIA table was measured on one). */
export function mtpDeviceProfile(vendor = '', device = '', kQuant = false): MtpDeviceProfile {
  if (isNvidiaAdapter(vendor, device)) {
    return { defaultDraft: 2, maxAuto: MTP_AUTO_MAX_NVIDIA, roundCost: MTP_ROUND_COST_NVIDIA };
  }
  if (kQuant && isAppleAdapter(vendor, device)) return { defaultDraft: 2, maxAuto: MTP_AUTO_MAX, roundCost: MTP_ROUND_COST_APPLE_K, minAcc: 0.2 };
  return { defaultDraft: 2, maxAuto: MTP_AUTO_MAX, roundCost: MTP_ROUND_COST };
}
/**
 * Picks the next batch's draft count from the acceptance seen so far: the K with the most expected tokens per unit of round cost. p[i] is the chance that draft
 * i + 1 is accepted given the ones before it were; every round's evidence fades by `decay`, and a position not seen lately falls back to a little under
 * the one before it, so a request that settled on K = 1 tries longer drafts again once its initial drafts land. Speed only: every emitted token is the trunk's argmax.
 */
export class MtpAutoDraft {
  private readonly hit: number[]; private readonly seen: number[];
  constructor(private readonly cost: readonly number[] = MTP_ROUND_COST, private readonly decay = 0.92, private readonly prior = 4, private readonly initialK?: number) { this.hit = cost.map(() => 0); this.seen = cost.map(() => 0); }
  record(K: number, accepted: number): void {
    for (let i = 0; i < this.cost.length; i++) { this.hit[i] *= this.decay; this.seen[i] *= this.decay; if (i < K && i <= accepted) { this.seen[i]++; if (i < accepted) this.hit[i]++; } }
  }
  next(): number {
    if (this.seen[0] === 0 && this.initialK !== undefined) return Math.max(1, Math.min(this.cost.length, this.initialK));
    let best = 1, rate = 0, p = 0.85 / 0.92, reach = 1, tokens = 1;
    for (let i = 0; i < this.cost.length; i++) {
      p = (this.hit[i] + this.prior * 0.92 * p) / (this.seen[i] + this.prior); reach *= p; tokens += reach;
      if (tokens / this.cost[i] > rate) { rate = tokens / this.cost[i]; best = i + 1; }
    }
    return best;
  }
}
