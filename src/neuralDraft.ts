// Written from ./draft.ts (the Drafter contract and the adaptive lookup drafter's K ramp and circuit
// breaker, whose policy this file repeats), ./kernels/qgemv.ts (the 4-bit word layout and the
// `mmSum` reduction prelude, both reused here), and the public descriptions of EAGLE style feature
// drafters and multi token prediction heads. No vendored bundle, no extracted kernel and no third
// party engine source was read.
//
// SPDX-License-Identifier: Apache-2.0
//
// PLUGGABLE NEURAL SPECULATIVE DRAFTER: the EAGL1 / MTP4 contract.
//
// WHAT THIS IS. A compact 4-bit, one layer drafter that reads the target's final hidden state (and,
// EAGLE style, the embedding of the token the target just chose), runs one gated MLP block and a
// small "hot vocabulary" head, and proposes the next 1 to 4 tokens. It is the drafter the Colab
// notebook `03_train_eagle_mtp_webgpu_drafter.ipynb` exports, and `EAGL1` below is the file that
// notebook writes. A drafter is a performance policy and never a correctness input: runSpeculativeLoop
// (draft.ts) accepts a draft token only where the target itself chose it, so the greedy transcript is
// identical whatever this file proposes.
//
// THE FILE (`EAGL1`, little endian):
//
//   bytes 0..7    magic 'EAGL1\0\0\0'
//   bytes 8..11   u32 headerLen: JSON bytes including trailing space padding, so that
//                 12 + headerLen is a multiple of 16 and the payload is 16 byte aligned
//   bytes 12..    UTF-8 JSON header {format, version, kind, config, scaleDtype, payloadBytes, tensors[]}
//   payload       tensors back to back, each at a 16 byte aligned `offset` (relative to the payload)
//
// Tensors, all named by the header: `norm.weight` f32 [H]; optional `mlp_norm.weight` and
// `out_norm.weight` (default to `norm.weight`); `fc.{qweight,scales}` [H, 2H] (EAGLE: fc over the
// concatenation [rmsnorm(hidden); embed(token)]) or [H, H] (MTP: fc over rmsnorm(hidden), the token
// embedding added as a residual when an embed table is present); `mlp.{gate,up}.{qweight,scales}`
// [I, H]; `mlp.down.{qweight,scales}` [H, I]; `lm_head.{qweight,scales}` [draftVocab, H]; optional
// `embed.{qweight,scales}` [embedRows, H]; optional `draft_to_target` u32 [draftVocab], required when
// draftVocab < vocab so that a 16K or 32K hot vocabulary head maps back to target tokenizer ids.
//
// 4 BIT LAYOUT. `qweight` [rows, cols] is packed along K into u32 words, 8 codes per word, code i of a
// row at word i >> 3 and shift 4 * (i & 7), zero point 8 (dequantised value (code - 8) * scale). That
// is the engine's own 4-bit word layout (kernels/qlayout.ts WGSL_UNPACK4), so one unpack serves both.
// `scales` [rows, cols / groupSize] are per row, per group of `groupSize` (32 or 128) along K, stored
// f32 or f16 on disk (`scaleDtype`) and always f32 in memory.
//
// ONE STEP (what eagleForwardCpu defines and the WGSL kernels reproduce), `h` the incoming hidden:
//   hn = rmsnorm(h) * norm            z = hasFcFusion ? fc([hn; e]) : fc(hn) + e      (e only if embed)
//   zn = rmsnorm(z) * mlp_norm        a = act(gate(zn)) * up(zn)                      (act silu | gelu)
//   h' = z + down(a)                  logits = lm_head(rmsnorm(h') * out_norm)
//   draft index = first argmax(logits); target token = draft_to_target[index] (or the index itself)
// Step s + 1 feeds h' as the hidden and the chosen token as the embedded token, on the GPU, with no
// host round trip between steps: a K token draft is one submission and one 4 * K byte readback.

import type { Drafter } from './draft';
import { matmulReducePrelude } from './kernels/qgemv';

// ============================================================================ config and model

export type EagleActivation = 'silu' | 'gelu';
export type EagleReduceVariant = 'subgroup' | 'workgroup';
export type EagleScaleDtype = 'f16' | 'f32';
export type EagleKind = 'eagle' | 'mtp';

export interface EagleConfig {
  /** Target model hidden width, e.g. 1536 for Gemma 4 E2B. */
  hiddenSize: number;
  /** MLP width, e.g. 2048 or 3072. */
  intermediateSize: number;
  /** Target tokenizer vocabulary, e.g. 262144. */
  vocabSize: number;
  /** Rows of the head: the full vocabulary, or a hot subset (16384, 32768) mapped by draft_to_target. */
  draftVocabSize: number;
  /** Tokens one chain drafts, 1 to 4 (a four column verify carries three of them). */
  maxDraftSteps: number;
  groupSize: 32 | 128;
  rmsEps: number;
  /** EAGLE `fc([hidden, embed])` when true, MTP style residual fusion when false. */
  hasFcFusion: boolean;
  activation: EagleActivation;
  /** Multiplies every dequantised embedding row (Gemma scales its embedding by sqrt(hidden)). */
  embedScale: number;
}

export interface EagleQuantTensor {
  rows: number;
  /** K, the packed axis. A multiple of 8 and of the model's groupSize. */
  cols: number;
  qweight: Uint32Array;
  scales: Float32Array;
}

export interface EagleModel {
  config: EagleConfig;
  kind: EagleKind;
  norm: Float32Array;
  mlpNorm?: Float32Array;
  outNorm?: Float32Array;
  fc: EagleQuantTensor;
  gate: EagleQuantTensor;
  up: EagleQuantTensor;
  down: EagleQuantTensor;
  lmHead: EagleQuantTensor;
  embed?: EagleQuantTensor;
  draftToTarget?: Uint32Array;
}

export const EAGLE_MAGIC = 'EAGL1\0\0\0';
export const EAGLE_FORMAT = 'EAGL1';
export const EAGLE_VERSION = 1;
/** The size budget a shipped drafter has to fit in. */
export const EAGLE_MAX_BYTES = 35 * 1024 * 1024;

export function normalizeEagleConfig(input: Partial<EagleConfig> & { hiddenSize: number; intermediateSize: number }): EagleConfig {
  const vocabSize = input.vocabSize ?? 262144;
  const config: EagleConfig = {
    hiddenSize: input.hiddenSize,
    intermediateSize: input.intermediateSize,
    vocabSize,
    draftVocabSize: input.draftVocabSize ?? vocabSize,
    maxDraftSteps: input.maxDraftSteps ?? 3,
    groupSize: (input.groupSize ?? 128) as 32 | 128,
    rmsEps: input.rmsEps ?? 1e-6,
    hasFcFusion: input.hasFcFusion ?? true,
    activation: input.activation ?? 'silu',
    embedScale: input.embedScale ?? 1,
  };
  validateEagleConfig(config);
  return config;
}

export function validateEagleConfig(c: EagleConfig): void {
  const int = (name: string, v: number, lo: number): void => {
    if (!Number.isInteger(v) || v < lo) throw new Error(`eagle config: ${name} must be an integer >= ${lo}, got ${v}`);
  };
  int('hiddenSize', c.hiddenSize, 8);
  int('intermediateSize', c.intermediateSize, 8);
  int('vocabSize', c.vocabSize, 1);
  int('draftVocabSize', c.draftVocabSize, 1);
  if (c.draftVocabSize > c.vocabSize) throw new Error(`eagle config: draftVocabSize ${c.draftVocabSize} exceeds vocabSize ${c.vocabSize}`);
  if (!Number.isInteger(c.maxDraftSteps) || c.maxDraftSteps < 1 || c.maxDraftSteps > 4) {
    throw new Error(`eagle config: maxDraftSteps must be 1..4, got ${c.maxDraftSteps}`);
  }
  if (c.groupSize !== 32 && c.groupSize !== 128) throw new Error(`eagle config: groupSize must be 32 or 128, got ${c.groupSize}`);
  if (c.hiddenSize % c.groupSize !== 0) throw new Error(`eagle config: hiddenSize ${c.hiddenSize} is not a multiple of groupSize ${c.groupSize}`);
  if (c.intermediateSize % c.groupSize !== 0) throw new Error(`eagle config: intermediateSize ${c.intermediateSize} is not a multiple of groupSize ${c.groupSize}`);
  if (!(c.rmsEps > 0) || !Number.isFinite(c.rmsEps)) throw new Error(`eagle config: rmsEps must be positive, got ${c.rmsEps}`);
  if (c.activation !== 'silu' && c.activation !== 'gelu') throw new Error(`eagle config: unknown activation ${String(c.activation)}`);
  if (!Number.isFinite(c.embedScale)) throw new Error('eagle config: embedScale must be finite');
  if (typeof c.hasFcFusion !== 'boolean') throw new Error('eagle config: hasFcFusion must be a boolean');
}

/** Rows of `fc`'s K axis: 2H for the EAGLE concatenation, H otherwise. */
export const eagleFcCols = (c: EagleConfig): number => (c.hasFcFusion ? 2 * c.hiddenSize : c.hiddenSize);

function checkQ(name: string, t: EagleQuantTensor | undefined, rows: number, cols: number, groupSize: number): void {
  if (!t) throw new Error(`eagle model: missing tensor ${name}`);
  if (t.rows !== rows || t.cols !== cols) throw new Error(`eagle model: ${name} is [${t.rows}, ${t.cols}], expected [${rows}, ${cols}]`);
  if (cols % 8 !== 0 || cols % groupSize !== 0) throw new Error(`eagle model: ${name} K ${cols} is not a multiple of 8 and of groupSize ${groupSize}`);
  if (t.qweight.length !== (rows * cols) / 8) throw new Error(`eagle model: ${name}.qweight has ${t.qweight.length} words, expected ${(rows * cols) / 8}`);
  if (t.scales.length !== (rows * cols) / groupSize) throw new Error(`eagle model: ${name}.scales has ${t.scales.length} values, expected ${(rows * cols) / groupSize}`);
}

export function validateEagleModel(m: EagleModel): void {
  const c = m.config;
  validateEagleConfig(c);
  const H = c.hiddenSize;
  const g = c.groupSize;
  for (const [name, v] of [['norm.weight', m.norm], ['mlp_norm.weight', m.mlpNorm], ['out_norm.weight', m.outNorm]] as const) {
    if (v === undefined && name !== 'norm.weight') continue;
    if (!v || v.length !== H) throw new Error(`eagle model: ${name} has ${v?.length ?? 0} values, expected ${H}`);
  }
  checkQ('fc', m.fc, H, eagleFcCols(c), g);
  checkQ('mlp.gate', m.gate, c.intermediateSize, H, g);
  checkQ('mlp.up', m.up, c.intermediateSize, H, g);
  checkQ('mlp.down', m.down, H, c.intermediateSize, g);
  checkQ('lm_head', m.lmHead, c.draftVocabSize, H, g);
  if (m.embed) {
    checkQ('embed', m.embed, m.embed.rows, H, g);
    if (m.embed.rows !== c.draftVocabSize && m.embed.rows !== c.vocabSize) {
      throw new Error(`eagle model: embed has ${m.embed.rows} rows, expected draftVocabSize ${c.draftVocabSize} or vocabSize ${c.vocabSize}`);
    }
  } else if (c.hasFcFusion) {
    throw new Error('eagle model: hasFcFusion needs an embed table (embed.qweight); a hidden only drafter sets hasFcFusion false');
  }
  if (c.draftVocabSize < c.vocabSize && !m.draftToTarget) {
    throw new Error(`eagle model: draftVocabSize ${c.draftVocabSize} < vocabSize ${c.vocabSize} needs draft_to_target`);
  }
  if (m.draftToTarget) {
    if (m.draftToTarget.length !== c.draftVocabSize) {
      throw new Error(`eagle model: draft_to_target has ${m.draftToTarget.length} entries, expected ${c.draftVocabSize}`);
    }
    for (let i = 0; i < m.draftToTarget.length; i += 1) {
      if (m.draftToTarget[i]! >= c.vocabSize) throw new Error(`eagle model: draft_to_target[${i}] = ${m.draftToTarget[i]} is outside vocabSize ${c.vocabSize}`);
    }
  }
  for (const [name, t] of [['fc', m.fc], ['mlp.gate', m.gate], ['mlp.up', m.up], ['mlp.down', m.down], ['lm_head', m.lmHead], ['embed', m.embed]] as const) {
    if (!t) continue;
    for (let i = 0; i < t.scales.length; i += 1) {
      if (!Number.isFinite(t.scales[i]!)) throw new Error(`eagle model: ${name}.scales[${i}] is not finite`);
    }
  }
}

/** The embed table is indexed by draft vocabulary index when it has draftVocabSize rows and a LUT exists. */
export function eagleEmbedByTarget(m: EagleModel): boolean {
  return !!m.embed && !(m.draftToTarget && m.embed.rows === m.config.draftVocabSize && m.config.draftVocabSize < m.config.vocabSize);
}

/** Inverse of draft_to_target, built once. Target ids outside the hot vocabulary have no entry. */
export function eagleTargetToDraft(m: EagleModel): Map<number, number> {
  const inv = new Map<number, number>();
  if (m.draftToTarget) for (let i = m.draftToTarget.length - 1; i >= 0; i -= 1) inv.set(m.draftToTarget[i]!, i);
  return inv;
}

/** The embed row for a target token id. Out of vocabulary tokens read row 0, the drafter's unknown row. */
export function eagleEmbedRow(m: EagleModel, targetId: number, inverse?: Map<number, number>): number {
  if (!m.embed) return 0;
  if (eagleEmbedByTarget(m)) return targetId < m.embed.rows ? targetId : 0;
  return (inverse ?? eagleTargetToDraft(m)).get(targetId) ?? 0;
}

/** In memory size of the weights as the file stores them (scales at the given width). */
export function eagleModelBytes(m: EagleModel, scaleBytes = 2): number {
  let n = m.norm.byteLength + (m.mlpNorm?.byteLength ?? 0) + (m.outNorm?.byteLength ?? 0) + (m.draftToTarget?.byteLength ?? 0);
  for (const t of [m.fc, m.gate, m.up, m.down, m.lmHead, m.embed]) if (t) n += t.qweight.byteLength + t.scales.length * scaleBytes;
  return n;
}

// ================================================================================== f16 helpers

const f32One = new Float32Array(1);
const u32One = new Uint32Array(f32One.buffer);

export function f32ToF16Bits(value: number): number {
  f32One[0] = value;
  const x = u32One[0]!;
  const sign = (x >>> 16) & 0x8000;
  let exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  exp = exp - 127 + 15;
  if (exp >= 0x1f) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    let half = mant >> shift;
    const rem = mant & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (rem > halfway || (rem === halfway && (half & 1) === 1)) half += 1;
    return sign | half;
  }
  let half = (exp << 10) | (mant >> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (half & 1) === 1)) half += 1;
  return sign | half;
}

export function f16BitsToF32(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

/** The f32 value a stored f16 scale decodes to. Synthetic models draw scales from this set. */
export const roundToF16 = (v: number): number => f16BitsToF32(f32ToF16Bits(v));

// ======================================================================= binary encode / decode

interface TensorEntry {
  name: string;
  dtype: 'f32' | 'f16' | 'q4' | 'u32';
  shape: number[];
  offset: number;
  bytes: number;
}

const align16 = (n: number): number => (n + 15) & ~15;

/** Serialise a model as `EAGL1`. Scales are rounded to f16 when `scaleDtype` is 'f16'. */
export function encodeEagleModel(model: EagleModel, options: { scaleDtype?: EagleScaleDtype } = {}): Uint8Array {
  validateEagleModel(model);
  const scaleDtype = options.scaleDtype ?? 'f16';
  const parts: { entry: TensorEntry; data: Uint8Array }[] = [];
  let cursor = 0;
  const add = (name: string, dtype: TensorEntry['dtype'], shape: number[], data: Uint8Array): void => {
    const entry: TensorEntry = { name, dtype, shape, offset: cursor, bytes: data.byteLength };
    parts.push({ entry, data });
    cursor = align16(cursor + data.byteLength);
  };
  const bytesOf = (a: Float32Array | Uint32Array): Uint8Array => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  const scaleBytes = (s: Float32Array): Uint8Array => {
    if (scaleDtype === 'f32') return bytesOf(s);
    const h = new Uint16Array(s.length);
    for (let i = 0; i < s.length; i += 1) h[i] = f32ToF16Bits(s[i]!);
    return new Uint8Array(h.buffer);
  };
  const addQ = (prefix: string, t: EagleQuantTensor): void => {
    add(`${prefix}.qweight`, 'q4', [t.rows, t.cols], bytesOf(t.qweight));
    add(`${prefix}.scales`, scaleDtype, [t.rows, t.cols / model.config.groupSize], scaleBytes(t.scales));
  };
  add('norm.weight', 'f32', [model.norm.length], bytesOf(model.norm));
  if (model.mlpNorm) add('mlp_norm.weight', 'f32', [model.mlpNorm.length], bytesOf(model.mlpNorm));
  if (model.outNorm) add('out_norm.weight', 'f32', [model.outNorm.length], bytesOf(model.outNorm));
  addQ('fc', model.fc);
  addQ('mlp.gate', model.gate);
  addQ('mlp.up', model.up);
  addQ('mlp.down', model.down);
  addQ('lm_head', model.lmHead);
  if (model.embed) addQ('embed', model.embed);
  if (model.draftToTarget) add('draft_to_target', 'u32', [model.draftToTarget.length], bytesOf(model.draftToTarget));

  const payloadBytes = align16(cursor);
  const header = {
    format: EAGLE_FORMAT,
    version: EAGLE_VERSION,
    kind: model.kind,
    config: model.config,
    scaleDtype,
    payloadBytes,
    tensors: parts.map((p) => p.entry),
  };
  const json = new TextEncoder().encode(JSON.stringify(header));
  const headerLen = align16(12 + json.length) - 12;
  const out = new Uint8Array(12 + headerLen + payloadBytes);
  for (let i = 0; i < 8; i += 1) out[i] = EAGLE_MAGIC.charCodeAt(i);
  new DataView(out.buffer).setUint32(8, headerLen, true);
  out.fill(0x20, 12, 12 + headerLen);
  out.set(json, 12);
  const base = 12 + headerLen;
  for (const p of parts) out.set(p.data, base + p.entry.offset);
  return out;
}

const asBytes = (input: Uint8Array | ArrayBuffer): Uint8Array => (input instanceof Uint8Array ? input : new Uint8Array(input));

/** True when the bytes begin with the EAGL1 magic. */
export function isEagleBinary(input: Uint8Array | ArrayBuffer): boolean {
  const b = asBytes(input);
  if (b.length < 8) return false;
  for (let i = 0; i < 8; i += 1) if (b[i] !== EAGLE_MAGIC.charCodeAt(i)) return false;
  return true;
}

/** Parse and validate an `EAGL1` file. Every malformed input throws a message naming what is wrong. */
export function decodeEagleModel(input: Uint8Array | ArrayBuffer): EagleModel {
  const bytes = asBytes(input);
  if (!isEagleBinary(bytes)) throw new Error('eagle: bad magic, not an EAGL1 file');
  if (bytes.length < 16) throw new Error('eagle: truncated, no header');
  const headerLen = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(8, true);
  if ((12 + headerLen) % 16 !== 0) throw new Error(`eagle: header length ${headerLen} does not align the payload to 16 bytes`);
  if (headerLen === 0 || 12 + headerLen > bytes.length) throw new Error(`eagle: header length ${headerLen} runs past the end of the file`);
  let header: {
    format?: unknown; version?: unknown; kind?: unknown; config?: unknown; scaleDtype?: unknown; payloadBytes?: unknown; tensors?: unknown;
  };
  try {
    header = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes.subarray(12, 12 + headerLen)));
  } catch (error) {
    throw new Error(`eagle: header is not valid JSON (${error instanceof Error ? error.message : String(error)})`);
  }
  if (typeof header !== 'object' || header === null) throw new Error('eagle: header is not an object');
  if (header.format !== EAGLE_FORMAT) throw new Error(`eagle: unknown format ${JSON.stringify(header.format)}`);
  if (header.version !== EAGLE_VERSION) throw new Error(`eagle: unsupported version ${JSON.stringify(header.version)}`);
  const kind = header.kind === 'mtp' ? 'mtp' : header.kind === 'eagle' ? 'eagle' : null;
  if (!kind) throw new Error(`eagle: unknown kind ${JSON.stringify(header.kind)}`);
  const scaleDtype = header.scaleDtype;
  if (scaleDtype !== 'f16' && scaleDtype !== 'f32') throw new Error(`eagle: unknown scaleDtype ${JSON.stringify(scaleDtype)}`);
  if (typeof header.config !== 'object' || header.config === null) throw new Error('eagle: header has no config');
  const config = header.config as EagleConfig;
  validateEagleConfig(config);
  const payloadStart = 12 + headerLen;
  if (!Number.isInteger(header.payloadBytes) || (header.payloadBytes as number) < 0 || payloadStart + (header.payloadBytes as number) !== bytes.length) {
    throw new Error(`eagle: payload is ${bytes.length - payloadStart} bytes, the header says ${String(header.payloadBytes)}`);
  }
  if (!Array.isArray(header.tensors)) throw new Error('eagle: header has no tensor list');
  const entries = new Map<string, TensorEntry>();
  for (const raw of header.tensors as TensorEntry[]) {
    if (!raw || typeof raw.name !== 'string') throw new Error('eagle: a tensor entry has no name');
    if (entries.has(raw.name)) throw new Error(`eagle: duplicate tensor ${raw.name}`);
    if (!['f32', 'f16', 'q4', 'u32'].includes(raw.dtype)) throw new Error(`eagle: tensor ${raw.name} has unknown dtype ${String(raw.dtype)}`);
    if (!Array.isArray(raw.shape) || raw.shape.some((d) => !Number.isInteger(d) || d <= 0)) throw new Error(`eagle: tensor ${raw.name} has a bad shape`);
    if (!Number.isInteger(raw.offset) || raw.offset < 0 || raw.offset % 16 !== 0) throw new Error(`eagle: tensor ${raw.name} offset ${raw.offset} is not 16 byte aligned`);
    if (!Number.isInteger(raw.bytes) || raw.bytes < 0 || raw.offset + raw.bytes > (header.payloadBytes as number)) {
      throw new Error(`eagle: tensor ${raw.name} runs past the payload`);
    }
    const count = raw.shape.reduce((a, b) => a * b, 1);
    const expected = raw.dtype === 'q4' ? count / 2 : raw.dtype === 'f16' ? count * 2 : count * 4;
    if (raw.bytes !== expected) throw new Error(`eagle: tensor ${raw.name} holds ${raw.bytes} bytes, its shape needs ${expected}`);
    if ((raw.dtype === 'q4' || raw.dtype === 'f32' || raw.dtype === 'u32') && raw.bytes % 4 !== 0) {
      throw new Error(`eagle: tensor ${raw.name} (${raw.dtype}) byte length ${raw.bytes} is not a multiple of 4`);
    }
    if (raw.dtype === 'f16' && raw.bytes % 2 !== 0) {
      throw new Error(`eagle: tensor ${raw.name} (f16) byte length ${raw.bytes} is not a multiple of 2`);
    }
    entries.set(raw.name, raw);
  }
  const need = (name: string, dtype: TensorEntry['dtype'] | TensorEntry['dtype'][]): TensorEntry => {
    const e = entries.get(name);
    if (!e) throw new Error(`eagle: missing tensor ${name}`);
    const ok = Array.isArray(dtype) ? dtype.includes(e.dtype) : e.dtype === dtype;
    if (!ok) throw new Error(`eagle: tensor ${name} has dtype ${e.dtype}`);
    return e;
  };
  const slice = (e: TensorEntry): ArrayBuffer => bytes.buffer.slice(bytes.byteOffset + payloadStart + e.offset, bytes.byteOffset + payloadStart + e.offset + e.bytes) as ArrayBuffer;
  const f32Of = (name: string): Float32Array => new Float32Array(slice(need(name, 'f32')));
  const scalesOf = (prefix: string): Float32Array => {
    const e = need(`${prefix}.scales`, ['f16', 'f32']);
    if (e.dtype === 'f32') return new Float32Array(slice(e));
    const half = new Uint16Array(slice(e));
    const out = new Float32Array(half.length);
    for (let i = 0; i < half.length; i += 1) out[i] = f16BitsToF32(half[i]!);
    return out;
  };
  const quantOf = (prefix: string): EagleQuantTensor => {
    const q = need(`${prefix}.qweight`, 'q4');
    if (q.shape.length !== 2) throw new Error(`eagle: tensor ${prefix}.qweight is not 2 dimensional`);
    return { rows: q.shape[0]!, cols: q.shape[1]!, qweight: new Uint32Array(slice(q)), scales: scalesOf(prefix) };
  };
  const model: EagleModel = {
    config,
    kind,
    norm: f32Of('norm.weight'),
    fc: quantOf('fc'),
    gate: quantOf('mlp.gate'),
    up: quantOf('mlp.up'),
    down: quantOf('mlp.down'),
    lmHead: quantOf('lm_head'),
  };
  if (entries.has('mlp_norm.weight')) model.mlpNorm = f32Of('mlp_norm.weight');
  if (entries.has('out_norm.weight')) model.outNorm = f32Of('out_norm.weight');
  if (entries.has('embed.qweight')) model.embed = quantOf('embed');
  if (entries.has('draft_to_target')) model.draftToTarget = new Uint32Array(slice(need('draft_to_target', 'u32')));
  validateEagleModel(model);
  return model;
}

// ================================================================== safetensors header adapter

/**
 * Read a safetensors file (the format the Colab notebook can also save) into an EagleModel.
 *
 * Tensor names are the EAGL1 names. `qweight` may be U32 or I32 words [rows, cols / 8] or U8 bytes
 * [rows, cols / 2] (two codes a byte, low nibble first, which is the same bytes); `scales` F32, F16
 * or BF16 [rows, cols / groupSize]; `draft_to_target` U32, I32 or I64. The config comes from
 * `__metadata__.eagle_config` (a JSON string) merged under `override`, and every field the tensors
 * imply (hidden, intermediate and draft vocabulary, group size, EAGLE versus MTP fusion) is inferred
 * when absent, so a notebook only has to name what the shapes cannot tell: `activation`, and `vocabSize` when no
 * `draft_to_target` is present (with one, the vocabulary is inferred as its largest id plus one).
 */
export function parseEagleSafetensors(input: Uint8Array | ArrayBuffer, override: Partial<EagleConfig> = {}): EagleModel {
  const bytes = asBytes(input);
  if (bytes.length < 8) throw new Error('safetensors: truncated, no header length');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const lenBig = dv.getBigUint64(0, true);
  if (lenBig > BigInt(bytes.length - 8)) throw new Error('safetensors: header length runs past the end of the file');
  const headerLen = Number(lenBig);
  let header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] } | Record<string, string>>;
  try {
    header = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes.subarray(8, 8 + headerLen)));
  } catch (error) {
    throw new Error(`safetensors: header is not valid JSON (${error instanceof Error ? error.message : String(error)})`);
  }
  const dataStart = 8 + headerLen;
  const dataLen = bytes.length - dataStart;
  const meta = (header.__metadata__ ?? {}) as Record<string, string>;
  const tensors = new Map<string, { dtype: string; shape: number[]; start: number; end: number }>();
  for (const [name, raw] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const t = raw as { dtype: string; shape: number[]; data_offsets: [number, number] };
    if (!t || !Array.isArray(t.shape) || !Array.isArray(t.data_offsets)) throw new Error(`safetensors: tensor ${name} is malformed`);
    const [start, end] = t.data_offsets;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start || end > dataLen) {
      throw new Error(`safetensors: tensor ${name} data offsets [${start}, ${end}] are outside the ${dataLen} byte data section`);
    }
    tensors.set(name, { dtype: t.dtype, shape: t.shape, start, end });
  }
  const get = (name: string) => {
    const t = tensors.get(name);
    if (!t) throw new Error(`safetensors: missing tensor ${name}`);
    return t;
  };
  const raw = (t: { start: number; end: number }): ArrayBuffer => bytes.buffer.slice(bytes.byteOffset + dataStart + t.start, bytes.byteOffset + dataStart + t.end) as ArrayBuffer;
  const floatOf = (name: string): Float32Array => {
    const t = get(name);
    const buf = raw(t);
    if (t.dtype === 'F32') {
      if (buf.byteLength % 4 !== 0) throw new Error(`safetensors: tensor ${name} (F32) byte length ${buf.byteLength} is not a multiple of 4`);
      return new Float32Array(buf);
    }
    if (t.dtype === 'F16') {
      if (buf.byteLength % 2 !== 0) throw new Error(`safetensors: tensor ${name} (F16) byte length ${buf.byteLength} is not a multiple of 2`);
      const h = new Uint16Array(buf);
      return Float32Array.from(h, f16BitsToF32);
    }
    if (t.dtype === 'BF16') {
      if (buf.byteLength % 2 !== 0) throw new Error(`safetensors: tensor ${name} (BF16) byte length ${buf.byteLength} is not a multiple of 2`);
      const h = new Uint16Array(buf);
      const out = new Float32Array(h.length);
      const u = new Uint32Array(out.buffer);
      for (let i = 0; i < h.length; i += 1) u[i] = h[i]! << 16;
      return out;
    }
    throw new Error(`safetensors: tensor ${name} has unsupported float dtype ${t.dtype}`);
  };
  const wordsOf = (name: string): Uint32Array => {
    const t = get(name);
    if (t.dtype === 'U32' || t.dtype === 'I32' || t.dtype === 'U8' || t.dtype === 'I8') {
      const buf = raw(t);
      if (buf.byteLength % 4 !== 0) throw new Error(`safetensors: tensor ${name} is not a whole number of words`);
      return new Uint32Array(buf);
    }
    throw new Error(`safetensors: tensor ${name} has unsupported packed dtype ${t.dtype}`);
  };
  const quantOf = (prefix: string, groupSize: number | undefined): { q: EagleQuantTensor; groupSize: number } => {
    const qt = get(`${prefix}.qweight`);
    const st = get(`${prefix}.scales`);
    if (st.shape.length !== 2) throw new Error(`safetensors: ${prefix}.scales is not 2 dimensional`);
    const rows = qt.shape[0]!;
    const perRowCodes = qt.dtype === 'U8' || qt.dtype === 'I8' ? qt.shape[1]! * 2 : qt.shape[1]! * 8;
    if (qt.shape.length !== 2 || st.shape[0] !== rows) throw new Error(`safetensors: ${prefix} qweight and scales disagree on rows`);
    const g = groupSize ?? perRowCodes / st.shape[1]!;
    if (perRowCodes !== st.shape[1]! * g) throw new Error(`safetensors: ${prefix}.scales [${st.shape.join(', ')}] do not cover ${perRowCodes} codes at group ${g}`);
    return { q: { rows, cols: perRowCodes, qweight: wordsOf(`${prefix}.qweight`), scales: floatOf(`${prefix}.scales`) }, groupSize: g };
  };
  let fromMeta: Partial<EagleConfig> = {};
  if (typeof meta.eagle_config === 'string') {
    try { fromMeta = JSON.parse(meta.eagle_config) as Partial<EagleConfig>; } catch { throw new Error('safetensors: __metadata__.eagle_config is not valid JSON'); }
  }
  const merged = { ...fromMeta, ...override };
  const probeGroup = merged.groupSize;
  const lmProbe = quantOf('lm_head', probeGroup);
  const groupSize = lmProbe.groupSize as 32 | 128;
  const norm = floatOf('norm.weight');
  const gateProbe = get('mlp.gate.qweight');
  const fcProbe = get('fc.qweight');
  const hiddenSize = merged.hiddenSize ?? norm.length;
  const draftVocabSize = merged.draftVocabSize ?? lmProbe.q.rows;
  let draftToTarget: Uint32Array | undefined;
  if (tensors.has('draft_to_target')) {
    const t = get('draft_to_target');
    const buf = raw(t);
    if (t.dtype === 'U32' || t.dtype === 'I32') {
      if (buf.byteLength % 4 !== 0) throw new Error(`safetensors: draft_to_target byte length ${buf.byteLength} is not a multiple of 4`);
      draftToTarget = new Uint32Array(buf);
    } else if (t.dtype === 'I64') {
      if (buf.byteLength % 8 !== 0) throw new Error(`safetensors: draft_to_target (I64) byte length ${buf.byteLength} is not a multiple of 8`);
      const wide = new BigInt64Array(buf);
      draftToTarget = Uint32Array.from(wide, (v) => {
        if (v < 0n || v > 0xffffffffn) throw new Error(`safetensors: draft_to_target value ${v} is not a u32`);
        return Number(v);
      });
    } else throw new Error(`safetensors: draft_to_target has unsupported dtype ${t.dtype}`);
  }
  // Without a stated vocabulary: the head height, or one past the largest LUT id for a hot vocabulary head.
  let inferredVocab = draftVocabSize;
  if (draftToTarget) for (let i = 0; i < draftToTarget.length; i += 1) inferredVocab = Math.max(inferredVocab, draftToTarget[i]! + 1);
  const fcCols = fcProbe.dtype === 'U8' || fcProbe.dtype === 'I8' ? fcProbe.shape[1]! * 2 : fcProbe.shape[1]! * 8;
  const config = normalizeEagleConfig({
    ...merged,
    hiddenSize,
    intermediateSize: merged.intermediateSize ?? gateProbe.shape[0]!,
    draftVocabSize,
    vocabSize: merged.vocabSize ?? inferredVocab,
    groupSize,
    hasFcFusion: merged.hasFcFusion ?? fcCols === 2 * hiddenSize,
  });
  const model: EagleModel = {
    config,
    kind: tensors.has('embed.qweight') && config.hasFcFusion ? 'eagle' : 'mtp',
    norm,
    fc: quantOf('fc', groupSize).q,
    gate: quantOf('mlp.gate', groupSize).q,
    up: quantOf('mlp.up', groupSize).q,
    down: quantOf('mlp.down', groupSize).q,
    lmHead: lmProbe.q,
  };
  if (tensors.has('mlp_norm.weight')) model.mlpNorm = floatOf('mlp_norm.weight');
  if (tensors.has('out_norm.weight')) model.outNorm = floatOf('out_norm.weight');
  if (tensors.has('embed.qweight')) model.embed = quantOf('embed', groupSize).q;
  if (draftToTarget) model.draftToTarget = draftToTarget;
  validateEagleModel(model);
  return model;
}

// ============================================================================== synthetic model

/** mulberry32: a small deterministic generator, the same stream in Node and the browser. */
export function eagleRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SyntheticEagleOptions extends Partial<EagleConfig> {
  seed?: number;
  /** Include an embed table (indexed by draft vocabulary). Default true when hasFcFusion, else false. */
  withEmbed?: boolean;
  kind?: EagleKind;
}

function syntheticQ(rng: () => number, rows: number, cols: number, groupSize: number): EagleQuantTensor {
  const qweight = new Uint32Array((rows * cols) / 8);
  for (let i = 0; i < qweight.length; i += 1) qweight[i] = (rng() * 4294967296) >>> 0;
  const scales = new Float32Array((rows * cols) / groupSize);
  // Uniform codes have std about 4.6 around -0.5, so a scale of 1 / (4.6 sqrt(K)) keeps a unit input
  // near unit output; the f16 round makes every scale exactly storable in EAGL1.
  const base = 1 / (4.6 * Math.sqrt(cols));
  for (let i = 0; i < scales.length; i += 1) scales[i] = roundToF16(base * (0.6 + 0.8 * rng()));
  return { rows, cols, qweight, scales };
}

/**
 * A deterministic model of realistic E2B dimensions (hidden 1536, intermediate 2048, 16384 hot
 * vocabulary of 262144, group 128): about 19 MB as a hidden only MTP head, about 33 MB as an EAGLE
 * drafter with its own embedding table. Weights are random, so a synthetic drafter's tokens are noise
 * and its acceptance is whatever chance gives; it exists to measure the drafter's COST and to prove the
 * GPU and CPU forwards agree (use createOracleSimulatedDrafter for acceptance sweeps).
 */
export function buildSyntheticEagleModel(options: SyntheticEagleOptions = {}): EagleModel {
  const hasFcFusion = options.hasFcFusion ?? false;
  const config = normalizeEagleConfig({
    ...options,
    hiddenSize: options.hiddenSize ?? 1536,
    intermediateSize: options.intermediateSize ?? 2048,
    vocabSize: options.vocabSize ?? 262144,
    draftVocabSize: options.draftVocabSize ?? 16384,
    maxDraftSteps: options.maxDraftSteps ?? 3,
    groupSize: options.groupSize ?? 128,
    hasFcFusion,
  });
  const rng = eagleRng(options.seed ?? 1);
  const H = config.hiddenSize;
  const norm = (): Float32Array => Float32Array.from({ length: H }, () => 0.9 + 0.2 * rng());
  const withEmbed = options.withEmbed ?? hasFcFusion;
  const model: EagleModel = {
    config,
    kind: options.kind ?? (hasFcFusion ? 'eagle' : 'mtp'),
    norm: norm(),
    mlpNorm: norm(),
    outNorm: norm(),
    fc: syntheticQ(rng, H, eagleFcCols(config), config.groupSize),
    gate: syntheticQ(rng, config.intermediateSize, H, config.groupSize),
    up: syntheticQ(rng, config.intermediateSize, H, config.groupSize),
    down: syntheticQ(rng, H, config.intermediateSize, config.groupSize),
    lmHead: syntheticQ(rng, config.draftVocabSize, H, config.groupSize),
  };
  if (withEmbed) model.embed = syntheticQ(rng, config.draftVocabSize, H, config.groupSize);
  if (config.draftVocabSize < config.vocabSize) {
    // An odd stride is coprime with any power of two vocabulary, so the ids are distinct.
    const stride = 40503;
    const lut = new Uint32Array(config.draftVocabSize);
    const seen = new Set<number>();
    for (let j = 0; j < lut.length; j += 1) {
      let id = (j * stride + 17) % config.vocabSize;
      while (seen.has(id)) id = (id + 1) % config.vocabSize;
      seen.add(id);
      lut[j] = id;
    }
    model.draftToTarget = lut;
  }
  validateEagleModel(model);
  return model;
}

// ==================================================================== CPU f64 reference forward

function gemvQ4Cpu(t: EagleQuantTensor, x: ArrayLike<number>, groupSize: number): Float64Array {
  const out = new Float64Array(t.rows);
  const wordsPerRow = t.cols / 8;
  const groupsPerRow = t.cols / groupSize;
  const wordsPerGroup = groupSize / 8;
  for (let r = 0; r < t.rows; r += 1) {
    let acc = 0;
    for (let g = 0; g < groupsPerRow; g += 1) {
      let s = 0;
      for (let w = 0; w < wordsPerGroup; w += 1) {
        const word = t.qweight[r * wordsPerRow + g * wordsPerGroup + w]!;
        const k0 = (g * wordsPerGroup + w) * 8;
        for (let j = 0; j < 8; j += 1) s += (((word >>> (4 * j)) & 0xf) - 8) * x[k0 + j]!;
      }
      acc += t.scales[r * groupsPerRow + g]! * s;
    }
    out[r] = acc;
  }
  return out;
}

/** Dequantise one row of a 4-bit tensor to f64. */
export function eagleDequantRow(t: EagleQuantTensor, row: number, groupSize: number): Float64Array {
  const out = new Float64Array(t.cols);
  const wordsPerRow = t.cols / 8;
  const groupsPerRow = t.cols / groupSize;
  for (let i = 0; i < t.cols; i += 1) {
    const word = t.qweight[row * wordsPerRow + (i >> 3)]!;
    out[i] = (((word >>> (4 * (i & 7))) & 0xf) - 8) * t.scales[row * groupsPerRow + Math.floor(i / groupSize)]!;
  }
  return out;
}

function rmsnormCpu(x: ArrayLike<number>, w: ArrayLike<number>, eps: number): Float64Array {
  let ss = 0;
  for (let i = 0; i < x.length; i += 1) ss += x[i]! * x[i]!;
  const inv = 1 / Math.sqrt(ss / x.length + eps);
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i += 1) out[i] = x[i]! * inv * w[i]!;
  return out;
}

export function eagleActivationCpu(kind: EagleActivation, v: number): number {
  if (kind === 'silu') return v / (1 + Math.exp(-v));
  const inner = Math.max(-15, Math.min(15, 0.7978845608028654 * (v + 0.044715 * v * v * v)));
  return 0.5 * v * (1 + Math.tanh(inner));
}

export interface EagleStepResult {
  /** Hidden state after the block, h'. The next step's hidden. */
  hidden: Float64Array;
  logits: Float64Array;
  /** First argmax over the draft vocabulary. */
  draftIndex: number;
  /** The target tokenizer id of that index. */
  token: number;
}

/** One drafter step on the CPU, in f64. `embedRow` is ignored when the model has no embed table. */
export function eagleStepCpu(model: EagleModel, hidden: ArrayLike<number>, embedRow: number): EagleStepResult {
  const c = model.config;
  const H = c.hiddenSize;
  const hn = rmsnormCpu(hidden, model.norm, c.rmsEps);
  let e: Float64Array | undefined;
  if (model.embed) {
    e = eagleDequantRow(model.embed, embedRow, c.groupSize);
    for (let i = 0; i < H; i += 1) e[i] = e[i]! * c.embedScale;
  }
  let z: Float64Array;
  if (c.hasFcFusion) {
    const cat = new Float64Array(2 * H);
    cat.set(hn, 0);
    cat.set(e!, H);
    z = gemvQ4Cpu(model.fc, cat, c.groupSize);
  } else {
    z = gemvQ4Cpu(model.fc, hn, c.groupSize);
    if (e) for (let i = 0; i < H; i += 1) z[i] = z[i]! + e[i]!;
  }
  const zn = rmsnormCpu(z, model.mlpNorm ?? model.norm, c.rmsEps);
  const g = gemvQ4Cpu(model.gate, zn, c.groupSize);
  const u = gemvQ4Cpu(model.up, zn, c.groupSize);
  const a = new Float64Array(g.length);
  for (let i = 0; i < a.length; i += 1) a[i] = eagleActivationCpu(c.activation, g[i]!) * u[i]!;
  const d = gemvQ4Cpu(model.down, a, c.groupSize);
  const h2 = new Float64Array(H);
  for (let i = 0; i < H; i += 1) h2[i] = z[i]! + d[i]!;
  const hf = rmsnormCpu(h2, model.outNorm ?? model.norm, c.rmsEps);
  const logits = gemvQ4Cpu(model.lmHead, hf, c.groupSize);
  let best = 0;
  for (let i = 1; i < logits.length; i += 1) if (logits[i]! > logits[best]!) best = i;
  return { hidden: h2, logits, draftIndex: best, token: model.draftToTarget ? model.draftToTarget[best]! : best };
}

export interface EagleForwardResult {
  tokens: number[];
  draftIndices: number[];
  steps: EagleStepResult[];
}

/**
 * The f64 reference for a K token chain: step 0 reads `hidden` and the embedding of `lastToken` (a
 * target id); each later step reads the previous step's hidden and the token it chose.
 */
export function eagleForwardCpu(model: EagleModel, hidden: ArrayLike<number>, lastToken: number, steps: number): EagleForwardResult {
  if (!Number.isInteger(steps) || steps < 1 || steps > model.config.maxDraftSteps) {
    throw new Error(`eagleForwardCpu: steps must be 1..${model.config.maxDraftSteps}, got ${steps}`);
  }
  if (hidden.length !== model.config.hiddenSize) throw new Error(`eagleForwardCpu: hidden has ${hidden.length} values, expected ${model.config.hiddenSize}`);
  const inverse = eagleTargetToDraft(model);
  const byTarget = eagleEmbedByTarget(model);
  const out: EagleForwardResult = { tokens: [], draftIndices: [], steps: [] };
  let h: ArrayLike<number> = hidden;
  let row = eagleEmbedRow(model, lastToken, inverse);
  for (let s = 0; s < steps; s += 1) {
    const r = eagleStepCpu(model, h, row);
    out.steps.push(r);
    out.tokens.push(r.token);
    out.draftIndices.push(r.draftIndex);
    h = r.hidden;
    row = byTarget ? Math.min(r.token, (model.embed?.rows ?? 1) - 1) : r.draftIndex;
  }
  return out;
}

// ========================================================================== WGSL compute kernels

/** Threads in the rmsnorm workgroup and in the GEMV workgroup (four 32 lane subgroups). */
export const EAGLE_WG = 128;
/** Output rows a GEMV workgroup covers: one per 32 lane subgroup. */
export const EAGLE_GEMV_ROWS_PER_WG = EAGLE_WG / 32;
/** Logits one argmax stage 1 workgroup scans. */
export const EAGLE_ARGMAX_CHUNK = 1024;
export const EAGLE_ARGMAX_WG = 256;

export type EagleBindingKind = 'ro' | 'rw' | 'uniform';
export type EagleGemvMode = 'plain' | 'residual' | 'gateup';
export type EagleArgmaxStage = 'partial' | 'final';

export interface EagleWgslOptions {
  groupSize?: 32 | 128;
  mode?: EagleGemvMode;
  activation?: EagleActivation;
  stage?: EagleArgmaxStage;
}

/** log2(groupSize / 8): the shift from a word index to its scale group within a row. */
export const eagleGroupWordShift = (groupSize: number): number => Math.log2(groupSize / 8);

export const EAGLE_RMSNORM_BINDINGS: readonly EagleBindingKind[] = ['ro', 'ro', 'ro', 'ro', 'ro', 'rw', 'uniform'];

/**
 * `eagle-rmsnorm-fuse`: one workgroup computes `out[outOffset + i] = x[inOffset + i] * rsqrt(mean(x^2) +
 * eps) * w[i]` and, when `useEmbed` is set, dequantises row `tokBuf[tokenSlot]` of the 4-bit embed table
 * (scaled by `embedScale`) into `out[embedOffset + i]`, so the EAGLE concatenation [rmsnorm(hidden);
 * embed(token)] is built in one dispatch. The same kernel is the drafter's second and final norm with
 * `useEmbed` 0. Bindings: x, w, embQ, embS, tokBuf, out (rw), params.
 */
export function eagleRmsnormFuseWgsl(variant: EagleReduceVariant): string {
  return /* wgsl */ `${matmulReducePrelude(variant, EAGLE_WG)}
struct RmsParams {
  n: u32,
  useEmbed: u32,
  groupWordShift: u32,
  tokenSlot: u32,
  eps: f32,
  embedScale: f32,
  outOffset: u32,
  embedOffset: u32,
  groupsPerRow: u32,
  inOffset: u32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<storage, read> xIn: array<f32>;
@group(0) @binding(1) var<storage, read> normW: array<f32>;
@group(0) @binding(2) var<storage, read> embQ: array<u32>;
@group(0) @binding(3) var<storage, read> embS: array<f32>;
@group(0) @binding(4) var<storage, read> tokBuf: array<u32>;
@group(0) @binding(5) var<storage, read_write> outBuf: array<f32>;
@group(0) @binding(6) var<uniform> params: RmsParams;

var<workgroup> partial: array<f32, ${EAGLE_WG / 32}>;

@compute @workgroup_size(${EAGLE_WG})
fn main(@builtin(local_invocation_index) lid: u32) {
  var ss = 0.0;
  for (var i = lid; i < params.n; i = i + ${EAGLE_WG}u) {
    let v = xIn[params.inOffset + i];
    ss = ss + v * v;
  }
  // Every reduction runs here, in uniform control flow, before any divergent store.
  let s = mmSum(ss, lid);
  if ((lid & 31u) == 0u) {
    partial[lid >> 5u] = s;
  }
  workgroupBarrier();
  var total = 0.0;
  for (var g = 0u; g < ${EAGLE_WG / 32}u; g = g + 1u) {
    total = total + partial[g];
  }
  let inv = 1.0 / sqrt(total / f32(params.n) + params.eps);
  for (var i = lid; i < params.n; i = i + ${EAGLE_WG}u) {
    outBuf[params.outOffset + i] = xIn[params.inOffset + i] * inv * normW[i];
  }
  if (params.useEmbed != 0u) {
    let row = tokBuf[params.tokenSlot];
    let wordsPerRow = params.n >> 3u;
    for (var i = lid; i < params.n; i = i + ${EAGLE_WG}u) {
      let word = embQ[row * wordsPerRow + (i >> 3u)];
      let code = (word >> ((i & 7u) * 4u)) & 0xfu;
      let sc = embS[row * params.groupsPerRow + (i >> (3u + params.groupWordShift))];
      outBuf[params.embedOffset + i] = (f32(code) - 8.0) * sc * params.embedScale;
    }
  }
}
`;
}

const GEMV_BINDING_NAMES: Record<EagleGemvMode, readonly string[]> = {
  plain: ['wq', 'scales', 'x', 'out', 'params'],
  residual: ['wq', 'scales', 'x', 'resid', 'out', 'params'],
  gateup: ['wq', 'scales', 'wq2', 'scales2', 'x', 'out', 'params'],
};

export function eagleGemvBindingNames(mode: EagleGemvMode): readonly string[] {
  return GEMV_BINDING_NAMES[mode];
}

export function eagleGemvBindingKinds(mode: EagleGemvMode): readonly EagleBindingKind[] {
  return GEMV_BINDING_NAMES[mode].map((n) => (n === 'out' ? 'rw' : n === 'params' ? 'uniform' : 'ro'));
}

const ACTIVATION_WGSL: Record<EagleActivation, string> = {
  silu: `fn actFn(v: f32) -> f32 {
  return v / (1.0 + exp(-v));
}`,
  gelu: `fn actFn(v: f32) -> f32 {
  let inner = clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), -15.0, 15.0);
  return 0.5 * v * (1.0 + tanh(inner));
}`,
};

/**
 * `eagle-qgemv4`: the drafter's 4-bit group quantised GEMV. One 32 lane subgroup owns one output row,
 * so a 128 thread workgroup covers four rows; each lane walks the row's u32 words (8 codes each, the
 * engine's own layout), multiplies the unpacked codes against the activation and applies the group
 * scale once per word, and a 32 lane `mmSum` closes the row (butterfly under 'subgroup', a shared
 * memory tree under 'workgroup').
 *
 * Modes: `plain` writes the row; `residual` adds `resid[row + residOffset]` (the MTP embedding
 * residual, and the block's `z + down(a)` skip); `gateup` runs two weight matrices over one activation
 * and writes `act(gate) * up`, the fused SiLU or GELU gated MLP input, so the intermediate vectors never
 * touch memory. Bindings by mode: see eagleGemvBindingNames. No `enable f16;` anywhere.
 */
export function eagleQgemv4Wgsl(variant: EagleReduceVariant, options: EagleWgslOptions = {}): string {
  const mode = options.mode ?? 'plain';
  const activation = options.activation ?? 'silu';
  const groupSize = options.groupSize ?? 128;
  if (groupSize !== 32 && groupSize !== 128) throw new Error(`eagle-qgemv4: groupSize must be 32 or 128, got ${groupSize}`);
  const names = GEMV_BINDING_NAMES[mode];
  const decl = names.map((n, i) => {
    if (n === 'params') return `@group(0) @binding(${i}) var<uniform> params: GemvParams;`;
    if (n === 'out') return `@group(0) @binding(${i}) var<storage, read_write> out: array<f32>;`;
    if (n === 'x') return `@group(0) @binding(${i}) var<storage, read> x: array<vec4<f32>>;`;
    if (n.startsWith('scales') || n === 'resid') return `@group(0) @binding(${i}) var<storage, read> ${n}: array<f32>;`;
    return `@group(0) @binding(${i}) var<storage, read> ${n}: array<u32>;`;
  }).join('\n');
  const dual = mode === 'gateup';
  const accDecl = dual ? '  var accA = 0.0;\n  var accB = 0.0;' : '  var acc = 0.0;';
  const unpack = (word: string): string => `    let lo = vec4<f32>((vec4<u32>(${word}) >> sh) & vec4<u32>(0xfu)) - vec4<f32>(8.0);
    let hi = vec4<f32>((vec4<u32>(${word} >> 16u) >> sh) & vec4<u32>(0xfu)) - vec4<f32>(8.0);`;
  const loopBody = dual
    ? `    let wA = wq[wBase + wi];
    let wB = wq2[wBase + wi];
    let sA = scales[sBase + (wi >> params.groupWordShift)];
    let sB = scales2[sBase + (wi >> params.groupWordShift)];
    {
${unpack('wA').replace(/^ {4}/gm, '      ').replace(/\blo\b/g, 'loA').replace(/\bhi\b/g, 'hiA')}
      accA = accA + sA * (dot(loA, x0) + dot(hiA, x1));
    }
    {
${unpack('wB').replace(/^ {4}/gm, '      ').replace(/\blo\b/g, 'loB').replace(/\bhi\b/g, 'hiB')}
      accB = accB + sB * (dot(loB, x0) + dot(hiB, x1));
    }`
    : `    let w = wq[wBase + wi];
    let sc = scales[sBase + (wi >> params.groupWordShift)];
${unpack('w')}
    acc = acc + sc * (dot(lo, x0) + dot(hi, x1));`;
  const reduce = dual
    ? '  let sumA = mmSum(accA, lid);\n  let sumB = mmSum(accB, lid);'
    : '  let sum = mmSum(acc, lid);';
  const store = dual
    ? '    out[row] = actFn(sumA) * sumB;'
    : mode === 'residual'
      ? '    out[row] = sum + resid[row + params.residOffset];'
      : '    out[row] = sum;';
  return /* wgsl */ `${matmulReducePrelude(variant, EAGLE_WG)}
struct GemvParams {
  kWords: u32,
  rows: u32,
  groupWordShift: u32,
  groupsPerRow: u32,
  residOffset: u32,
  // Activation offset in f32 elements, a multiple of 4.
  xOffset: u32,
  pad0: u32,
  pad1: u32,
}

${decl}

${ACTIVATION_WGSL[activation]}

// groupSize ${groupSize}: one scale per ${groupSize / 8} words, so the scale index is wi >> ${eagleGroupWordShift(groupSize)}.
@compute @workgroup_size(${EAGLE_WG})
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = lid & 31u;
  let vsg = lid >> 5u;
  let group = wid.x + nwg.x * wid.y;
  let row = group * ${EAGLE_GEMV_ROWS_PER_WG}u + vsg;
  let rowC = min(row, params.rows - 1u);
  let wBase = rowC * params.kWords;
  let sBase = rowC * params.groupsPerRow;
  let sh = vec4<u32>(0u, 4u, 8u, 12u);
${accDecl}
  for (var wi = lane; wi < params.kWords; wi = wi + 32u) {
    let xv = (params.xOffset >> 2u) + wi * 2u;
    let x0 = x[xv];
    let x1 = x[xv + 1u];
${loopBody}
  }
${reduce}
  if (lane == 0u && row < params.rows) {
${store}
  }
}
`;
}

export const EAGLE_ARGMAX_PARTIAL_BINDINGS: readonly EagleBindingKind[] = ['ro', 'rw', 'rw', 'uniform'];
export const EAGLE_ARGMAX_FINAL_BINDINGS: readonly EagleBindingKind[] = ['ro', 'ro', 'ro', 'rw', 'rw', 'uniform'];

/**
 * `eagle-argmax`: a two stage first-max argmax over the draft vocabulary.
 *
 * Stage `partial` (bindings: logits, partVal, partIdx, params): workgroup w scans `chunk` logits,
 * each thread keeping its first strict maximum, and a shared memory ladder with a lowest-index
 * tie-break writes (value, index) to slot w. Stage `final` (partVal, partIdx, lut, tokBuf, outTargets,
 * params): one workgroup reduces the partials the same way and writes the winning DRAFT index into
 * `tokBuf[step + 1]` (the next step's embed row, or the mapped target id when the embed table is
 * indexed by target token) and the TARGET token id, `lut[index]` when `useLut` is set, into
 * `outTargets[step]`, so a whole K token chain needs no host round trip. The ladder is pure
 * workgroup memory, so the text is the same under both reduce policies: an index tie-break is not a
 * butterfly's job.
 */
export function eagleArgmaxWgsl(_variant: EagleReduceVariant, options: EagleWgslOptions = {}): string {
  const stage = options.stage ?? 'partial';
  const header = /* wgsl */ `struct ArgmaxParams {
  n: u32,
  chunk: u32,
  step: u32,
  useLut: u32,
  embedByTarget: u32,
  nPartials: u32,
  pad0: u32,
  pad1: u32,
}

var<workgroup> sv: array<f32, ${EAGLE_ARGMAX_WG}>;
var<workgroup> si: array<u32, ${EAGLE_ARGMAX_WG}>;

fn better(ov: f32, oi: u32, bv: f32, bi: u32) -> bool {
  return ov > bv || (ov == bv && oi < bi);
}
`;
  const ladder = /* wgsl */ `  sv[lid] = bv;
  si[lid] = bi;
  workgroupBarrier();
  for (var s = ${EAGLE_ARGMAX_WG / 2}u; s > 0u; s = s >> 1u) {
    if (lid < s) {
      let ov = sv[lid + s];
      let oi = si[lid + s];
      if (better(ov, oi, sv[lid], si[lid])) {
        sv[lid] = ov;
        si[lid] = oi;
      }
    }
    workgroupBarrier();
  }`;
  if (stage === 'partial') {
    return /* wgsl */ `${header}
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> partVal: array<f32>;
@group(0) @binding(2) var<storage, read_write> partIdx: array<u32>;
@group(0) @binding(3) var<uniform> params: ArgmaxParams;

@compute @workgroup_size(${EAGLE_ARGMAX_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let start = wid.x * params.chunk;
  let end = min(start + params.chunk, params.n);
  var bv = -3.4028234e38;
  var bi = 0xffffffffu;
  for (var i = start + lid; i < end; i = i + ${EAGLE_ARGMAX_WG}u) {
    let v = logits[i];
    if (v > bv) {
      bv = v;
      bi = i;
    }
  }
${ladder}
  if (lid == 0u) {
    partVal[wid.x] = sv[0];
    partIdx[wid.x] = si[0];
  }
}
`;
  }
  return /* wgsl */ `${header}
@group(0) @binding(0) var<storage, read> partVal: array<f32>;
@group(0) @binding(1) var<storage, read> partIdx: array<u32>;
@group(0) @binding(2) var<storage, read> lut: array<u32>;
@group(0) @binding(3) var<storage, read_write> tokBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> outTargets: array<u32>;
@group(0) @binding(5) var<uniform> params: ArgmaxParams;

@compute @workgroup_size(${EAGLE_ARGMAX_WG})
fn main(@builtin(local_invocation_index) lid: u32) {
  var bv = -3.4028234e38;
  var bi = 0xffffffffu;
  for (var i = lid; i < params.nPartials; i = i + ${EAGLE_ARGMAX_WG}u) {
    let v = partVal[i];
    let ix = partIdx[i];
    if (better(v, ix, bv, bi)) {
      bv = v;
      bi = ix;
    }
  }
${ladder}
  if (lid == 0u) {
    let rawIdx = si[0];
    let idx = select(rawIdx, 0u, rawIdx == 0xffffffffu);
    let tgt = select(idx, lut[idx], params.useLut != 0u);
    outTargets[params.step] = tgt;
    tokBuf[params.step + 1u] = select(idx, tgt, params.embedByTarget != 0u);
  }
}
`;
}

export interface EagleKernelSpec {
  readonly name: 'eagle-rmsnorm-fuse' | 'eagle-qgemv4' | 'eagle-argmax';
  readonly entry: 'main';
  readonly note: string;
  /** The option sets a runtime instantiates, so a lint can sweep every build. */
  readonly builds: readonly EagleWgslOptions[];
  wgslFor(variant: EagleReduceVariant, options?: EagleWgslOptions): string;
}

function eagleGemvBuilds(): EagleWgslOptions[] {
  const out: EagleWgslOptions[] = [];
  for (const groupSize of [32, 128] as const) {
    out.push({ mode: 'plain', groupSize }, { mode: 'residual', groupSize });
    for (const activation of ['silu', 'gelu'] as const) out.push({ mode: 'gateup', groupSize, activation });
  }
  return out;
}

/** The three standalone drafter kernels, under both reduce policies, with no `enable f16;`. */
export const EAGLE_WGSL_KERNELS: readonly EagleKernelSpec[] = Object.freeze([
  {
    name: 'eagle-rmsnorm-fuse', entry: 'main',
    note: 'rmsnorm(hidden) fused with the 4-bit embedding row dequant into the fc input concatenation',
    builds: [{}],
    wgslFor: (variant: EagleReduceVariant) => eagleRmsnormFuseWgsl(variant),
  },
  {
    name: 'eagle-qgemv4', entry: 'main',
    note: '4-bit group quantised GEMV, one 32 lane subgroup a row, with a residual and a fused gate*up epilogue',
    builds: eagleGemvBuilds(),
    wgslFor: (variant: EagleReduceVariant, options?: EagleWgslOptions) => eagleQgemv4Wgsl(variant, options),
  },
  {
    name: 'eagle-argmax', entry: 'main',
    note: 'two stage first-max argmax over the draft vocabulary with the draft to target id map',
    builds: [{ stage: 'partial' }, { stage: 'final' }],
    wgslFor: (variant: EagleReduceVariant, options?: EagleWgslOptions) => eagleArgmaxWgsl(variant, options),
  },
]);

// ===================================================================== drafter policy and stats

export interface NeuralDrafterOptions {
  /** Reduction build: 'auto' picks 'subgroup' when the device has the subgroups feature. */
  reduce?: EagleReduceVariant | 'auto';
  /** Lookahead the drafter starts at. Default min(2, maxDraftSteps). */
  initialK?: number;
  minK?: number;
  /** Ceiling. Default the model's maxDraftSteps. */
  maxK?: number;
  /** Consecutive fully accepted proposals before K steps up by one. Default 1. */
  rampAfter?: number;
  /** Consecutive proposals with nothing accepted that open the circuit breaker. Default 3. */
  missCooldownThreshold?: number;
  /** Passes the breaker stays open, proposing nothing. Default 8. */
  cooldownSteps?: number;
  /** Draft again from a hidden state already used once. Default false: a stale hidden proposes nothing. */
  reuseHidden?: boolean;
  /** Keep logits and hidden readable through `debugRead()`. */
  debug?: boolean;
  name?: string;
}

export interface NeuralDrafterStats {
  /** Proposals that ran the drafter. */
  drafts: number;
  /** Draft tokens produced. */
  draftSteps: number;
  totalDraftMs: number;
  meanMsPerDraftToken: number;
  modelVramBytes: number;
  proposed: number;
  accepted: number;
  /** Verify passes that reported an outcome, and the ones that rejected a token. */
  passes: number;
  rejectedPasses: number;
  /** accepted / proposed. */
  acceptanceRate: number;
  currentK: number;
  cooldownLeft: number;
  skipped: number;
  skippedStale: number;
}

abstract class NeuralDrafterBase implements Drafter {
  readonly name: string;
  protected readonly model: EagleModel;
  private readonly minK: number;
  private readonly maxK: number;
  private readonly rampAfter: number;
  private readonly missThreshold: number;
  private readonly cooldownSteps: number;
  private readonly reuseHidden: boolean;
  private currentK: number;
  private hits = 0;
  private misses = 0;
  private cooldownLeft = 0;
  private fresh = false;
  private busy = false;
  private readonly counters = { drafts: 0, draftSteps: 0, ms: 0, proposed: 0, accepted: 0, passes: 0, rejected: 0, skipped: 0, skippedStale: 0 };
  private readonly inverse: Map<number, number>;

  protected constructor(model: EagleModel, options: NeuralDrafterOptions, kind: string) {
    validateEagleModel(model);
    this.model = model;
    this.name = options.name ?? `neural-${model.kind}-${kind}-h${model.config.hiddenSize}-v${model.config.draftVocabSize}`;
    this.minK = Math.max(1, Math.trunc(options.minK ?? 1));
    this.maxK = Math.max(this.minK, Math.min(model.config.maxDraftSteps, Math.trunc(options.maxK ?? model.config.maxDraftSteps)));
    this.currentK = Math.max(this.minK, Math.min(this.maxK, Math.trunc(options.initialK ?? Math.min(2, model.config.maxDraftSteps))));
    this.rampAfter = Math.max(1, Math.trunc(options.rampAfter ?? 1));
    this.missThreshold = Math.max(1, Math.trunc(options.missCooldownThreshold ?? 3));
    this.cooldownSteps = Math.max(0, Math.trunc(options.cooldownSteps ?? 8));
    this.reuseHidden = options.reuseHidden ?? false;
    this.inverse = eagleTargetToDraft(model);
  }

  /** Install the target's final hidden state: the one that produced the last token of `tokens`. */
  abstract setLastHidden(hidden: Float32Array | Float64Array | GPUBuffer): void;
  protected abstract run(embedRow: number, lastToken: number, steps: number): Promise<number[]>;
  abstract readonly vramBytes: number;
  abstract dispose(): void;
  /** Resolves when the drafter is ready to propose. */
  get ready(): Promise<void> { return Promise.resolve(); }

  protected markFresh(): void { this.fresh = true; }

  async propose(tokens: readonly number[], want: number): Promise<number[]> {
    const wanted = Math.max(0, Math.trunc(want));
    if (wanted === 0 || tokens.length === 0) return [];
    if (this.cooldownLeft > 0) {
      this.cooldownLeft -= 1;
      this.counters.skipped += 1;
      return [];
    }
    if (!this.fresh && !this.reuseHidden) {
      this.counters.skippedStale += 1;
      return [];
    }
    if (this.busy) throw new Error('neural drafter: propose called while a draft is in flight');
    const steps = Math.min(wanted, this.currentK);
    this.busy = true;
    const t0 = performance.now();
    try {
      await this.ready;
      const last = tokens[tokens.length - 1]!;
      const out = await this.run(eagleEmbedRow(this.model, last, this.inverse), last, steps);
      this.fresh = false;
      this.counters.drafts += 1;
      this.counters.draftSteps += out.length;
      this.counters.ms += performance.now() - t0;
      return out;
    } finally {
      this.busy = false;
    }
  }

  /** Wave 14A: the embed row `propose` would use for every target id below `vocab` (eagleEmbedRow), as a GPU lookup table. */
  embedRowTable(vocab: number): Uint32Array {
    const t = new Uint32Array(vocab);
    for (let id = 0; id < vocab; id++) t[id] = eagleEmbedRow(this.model, id, this.inverse);
    return t;
  }

  onOutcome(proposed: number, accepted: number): void {
    if (!(proposed > 0)) return;
    this.counters.proposed += proposed;
    this.counters.accepted += accepted;
    this.counters.passes += 1;
    if (accepted >= proposed) {
      this.misses = 0;
      this.hits += 1;
      if (this.hits >= this.rampAfter) { this.currentK = Math.min(this.maxK, this.currentK + 1); this.hits = 0; }
    } else if (accepted <= 0) {
      this.counters.rejected += 1;
      this.hits = 0;
      this.currentK = Math.max(this.minK, Math.floor(this.currentK / 2));
      this.misses += 1;
      if (this.misses >= this.missThreshold) { this.cooldownLeft = this.cooldownSteps; this.misses = 0; }
    } else {
      this.counters.rejected += 1;
      this.hits = 0;
      this.misses = 0;
      this.currentK = Math.max(this.minK, Math.min(this.currentK, accepted));
    }
  }

  stats(): NeuralDrafterStats {
    const c = this.counters;
    return {
      drafts: c.drafts, draftSteps: c.draftSteps, totalDraftMs: c.ms,
      meanMsPerDraftToken: c.draftSteps === 0 ? 0 : c.ms / c.draftSteps,
      modelVramBytes: this.vramBytes,
      proposed: c.proposed, accepted: c.accepted, passes: c.passes, rejectedPasses: c.rejected,
      acceptanceRate: c.proposed === 0 ? 0 : c.accepted / c.proposed,
      currentK: this.currentK, cooldownLeft: this.cooldownLeft, skipped: c.skipped, skippedStale: c.skippedStale,
    };
  }

  /** Forget adaptive state and counters, as if freshly created. The model and its buffers stay. */
  resetPolicy(): void {
    this.currentK = Math.max(this.minK, Math.min(this.maxK, Math.min(2, this.model.config.maxDraftSteps)));
    this.hits = 0;
    this.misses = 0;
    this.cooldownLeft = 0;
    this.fresh = false;
    for (const k of Object.keys(this.counters) as (keyof typeof this.counters)[]) this.counters[k] = 0;
  }
}

// ----------------------------------------------------------------------------------- CPU drafter

/**
 * The same drafter on the CPU in f64. It is the parity oracle for the GPU build and a working drafter
 * for tests and for a device with no WebGPU subgroups; at 1536 wide it is far too slow to speculate with.
 */
export class CpuNeuralDrafter extends NeuralDrafterBase {
  private hidden: Float64Array | null = null;
  readonly vramBytes = 0;
  constructor(model: EagleModel, options: NeuralDrafterOptions = {}) {
    super(model, options, 'cpu');
  }
  setLastHidden(hidden: Float32Array | Float64Array | GPUBuffer): void {
    if (!(hidden instanceof Float32Array) && !(hidden instanceof Float64Array)) throw new Error('CpuNeuralDrafter.setLastHidden takes a Float32Array or Float64Array');
    if (hidden.length !== this.model.config.hiddenSize) throw new Error(`setLastHidden: ${hidden.length} values, expected ${this.model.config.hiddenSize}`);
    this.hidden = Float64Array.from(hidden);
    this.markFresh();
  }
  protected async run(_embedRow: number, lastToken: number, steps: number): Promise<number[]> {
    if (!this.hidden) return [];
    return eagleForwardCpu(this.model, this.hidden, lastToken, steps).tokens;
  }
  dispose(): void { this.hidden = null; }
}

export function createCpuNeuralDrafter(model: EagleModel, options: NeuralDrafterOptions = {}): CpuNeuralDrafter {
  return new CpuNeuralDrafter(model, options);
}

// ----------------------------------------------------------------------------------- GPU drafter

interface Inst {
  pipeline: GPUComputePipeline;
  bind: GPUBindGroup;
  dispatch: readonly [number, number, number];
}

const foldDispatch = (groups: number): [number, number, number] => [Math.min(groups, 32768), Math.ceil(groups / 32768), 1];

/**
 * The WebGPU drafter. `createNeuralDrafter` uploads the 4-bit weights once, builds the pipelines for
 * the chosen reduce policy, and plans K chained steps (nine dispatches each) into one command buffer:
 * `propose` writes the embed row of the last token, copies the hidden state in, runs the chain, and
 * reads back 4 * K bytes. The drafter is silent (returns []) until `setLastHidden` has been called
 * since its last proposal, unless `reuseHidden` is set.
 */
export class GpuNeuralDrafter extends NeuralDrafterBase {
  readonly vramBytes: number;
  private readonly device: GPUDevice;
  private readonly reduce: EagleReduceVariant;
  private readonly owned: GPUBuffer[] = [];
  private readonly plan: Inst[][] = [];
  private readonly hiddenBuf: GPUBuffer;
  private readonly h2Buf: GPUBuffer;
  private readonly logitsBuf: GPUBuffer;
  private readonly tokBuf: GPUBuffer;
  private readonly outBuf: GPUBuffer;
  private readonly staging: GPUBuffer;
  private readonly debugStaging: GPUBuffer | null;
  private readonly readyPromise: Promise<void>;
  private disposed = false;
  private lastSteps = 0;
  /** A target feature row queued by `setTargetFeature`, copied inside the next draft's own command buffer. */
  private pendingFeature: { buffer: GPUBuffer; byteOffset: number } | null = null;

  constructor(device: GPUDevice, model: EagleModel, options: NeuralDrafterOptions = {}) {
    super(model, options, 'gpu');
    this.device = device;
    const hasSubgroups = (device.features as unknown as Set<string>).has('subgroups');
    const reduce = options.reduce ?? 'auto';
    this.reduce = reduce === 'auto' ? (hasSubgroups ? 'subgroup' : 'workgroup') : reduce;
    if (this.reduce === 'subgroup' && !hasSubgroups) throw new Error("neural drafter: the 'subgroup' reduce build needs the subgroups device feature");
    const c = model.config;
    const H = c.hiddenSize;
    let weightBytes = 0;
    const storage = (label: string, data: ArrayBufferView | number, extra = 0): GPUBuffer => {
      const size = Math.max(16, ((typeof data === 'number' ? data : data.byteLength) + 3) & ~3);
      const buffer = device.createBuffer({ label: `eagle ${label}`, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra });
      if (typeof data !== 'number') {
        device.queue.writeBuffer(buffer, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
        weightBytes += size;
      }
      this.owned.push(buffer);
      return buffer;
    };
    const upload = (label: string, t: EagleQuantTensor): { q: GPUBuffer; s: GPUBuffer } => ({ q: storage(`${label}.q`, t.qweight), s: storage(`${label}.s`, t.scales) });
    const normBuf = storage('norm', model.norm);
    const mlpNormBuf = model.mlpNorm ? storage('mlp_norm', model.mlpNorm) : normBuf;
    const outNormBuf = model.outNorm ? storage('out_norm', model.outNorm) : normBuf;
    const fc = upload('fc', model.fc);
    const gate = upload('gate', model.gate);
    const up = upload('up', model.up);
    const down = upload('down', model.down);
    const head = upload('lm_head', model.lmHead);
    const dummy = storage('dummy', 16);
    const embed = model.embed ? upload('embed', model.embed) : { q: dummy, s: dummy };
    const lutBuf = model.draftToTarget ? storage('draft_to_target', model.draftToTarget) : dummy;

    const act = (label: string, n: number): GPUBuffer => storage(label, n * 4);
    this.hiddenBuf = act('hidden', H);
    this.h2Buf = act('h2', H);
    const cat = act('cat', 2 * H);
    const z = act('z', H);
    const zn = act('zn', H);
    const a = act('act', c.intermediateSize);
    const hf = act('hf', H);
    this.logitsBuf = act('logits', c.draftVocabSize);
    const nPartials = Math.ceil(c.draftVocabSize / EAGLE_ARGMAX_CHUNK);
    const partVal = act('partVal', nPartials);
    const partIdx = act('partIdx', nPartials);
    this.tokBuf = act('tok', c.maxDraftSteps + 1);
    this.outBuf = act('out', c.maxDraftSteps);
    this.staging = device.createBuffer({ label: 'eagle staging', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.owned.push(this.staging);
    this.debugStaging = options.debug
      ? device.createBuffer({ label: 'eagle debug staging', size: Math.max(16, (H + c.draftVocabSize) * 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      : null;
    if (this.debugStaging) this.owned.push(this.debugStaging);

    // ---- pipelines, one per kernel build, with an explicit layout so a binding can go unused.
    const modules: Promise<void>[] = [];
    device.pushErrorScope('validation');
    const pipelineFor = (label: string, wgsl: string, kinds: readonly EagleBindingKind[]): { pipeline: GPUComputePipeline; layout: GPUBindGroupLayout } => {
      const layout = device.createBindGroupLayout({
        label: `eagle ${label}`,
        entries: kinds.map((k, i) => ({
          binding: i,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: k === 'ro' ? 'read-only-storage' as const : k === 'rw' ? 'storage' as const : 'uniform' as const },
        })),
      });
      const module = device.createShaderModule({ label: `eagle ${label}`, code: wgsl });
      modules.push(module.getCompilationInfo().then((info) => {
        const errors = info.messages.filter((m) => m.type === 'error');
        if (errors.length > 0) throw new Error(`eagle ${label} failed to compile: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`);
      }));
      const pipeline = device.createComputePipeline({
        label: `eagle ${label}`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module, entryPoint: 'main' },
      });
      return { pipeline, layout };
    };
    const rms = pipelineFor('rmsnorm', eagleRmsnormFuseWgsl(this.reduce), EAGLE_RMSNORM_BINDINGS);
    const gemvOf = (mode: EagleGemvMode) => pipelineFor(`qgemv4-${mode}`, eagleQgemv4Wgsl(this.reduce, { mode, groupSize: c.groupSize, activation: c.activation }), eagleGemvBindingKinds(mode));
    const gemvPlain = gemvOf('plain');
    const gemvResid = gemvOf('residual');
    const gemvGateUp = gemvOf('gateup');
    const amaxPartial = pipelineFor('argmax-partial', eagleArgmaxWgsl(this.reduce, { stage: 'partial' }), EAGLE_ARGMAX_PARTIAL_BINDINGS);
    const amaxFinal = pipelineFor('argmax-final', eagleArgmaxWgsl(this.reduce, { stage: 'final' }), EAGLE_ARGMAX_FINAL_BINDINGS);
    this.readyPromise = (async () => {
      const scopeError = await device.popErrorScope();
      await Promise.all(modules);
      if (scopeError) throw new Error(`eagle pipeline validation failed: ${scopeError.message}`);
    })();
    // A failure here must not be an unhandled rejection before propose awaits it.
    this.readyPromise.catch(() => undefined);

    // ---- the K step plan.
    const uniform = (label: string, words: (number | { f: number })[]): GPUBuffer => {
      const buf = new ArrayBuffer(Math.max(16, words.length * 4));
      const dv = new DataView(buf);
      words.forEach((w, i) => { if (typeof w === 'number') dv.setUint32(i * 4, w, true); else dv.setFloat32(i * 4, w.f, true); });
      const buffer = device.createBuffer({ label: `eagle ${label} params`, size: buf.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, buf);
      this.owned.push(buffer);
      return buffer;
    };
    const bindOf = (p: { layout: GPUBindGroupLayout }, buffers: GPUBuffer[]): GPUBindGroup => device.createBindGroup({
      layout: p.layout,
      entries: buffers.map((buffer, i) => ({ binding: i, resource: { buffer } })),
    });
    const gws = eagleGroupWordShift(c.groupSize);
    const gpr = (k: number): number => k / c.groupSize;
    const byTarget = eagleEmbedByTarget(model) ? 1 : 0;
    const gemvInst = (p: { pipeline: GPUComputePipeline; layout: GPUBindGroupLayout }, buffers: GPUBuffer[], rows: number, k: number, residOffset = 0): Inst => {
      const params = uniform('gemv', [k / 8, rows, gws, gpr(k), residOffset, 0, 0, 0]);
      return { pipeline: p.pipeline, bind: bindOf(p, [...buffers, params]), dispatch: foldDispatch(Math.ceil(rows / EAGLE_GEMV_ROWS_PER_WG)) };
    };
    const rmsInst = (input: GPUBuffer, w: GPUBuffer, out: GPUBuffer, useEmbed: boolean, outOffset: number, embedOffset: number, step: number): Inst => {
      const params = uniform('rms', [H, useEmbed ? 1 : 0, gws, step, { f: c.rmsEps }, { f: c.embedScale }, outOffset, embedOffset, gpr(H), 0, 0, 0]);
      return { pipeline: rms.pipeline, bind: bindOf(rms, [input, w, embed.q, embed.s, this.tokBuf, out, params]), dispatch: [1, 1, 1] };
    };
    for (let s = 0; s < c.maxDraftSteps; s += 1) {
      const hIn = s === 0 ? this.hiddenBuf : this.h2Buf;
      const insts: Inst[] = [];
      const useEmbed = !!model.embed;
      insts.push(rmsInst(hIn, normBuf, cat, useEmbed, 0, H, s));
      if (c.hasFcFusion) insts.push(gemvInst(gemvPlain, [fc.q, fc.s, cat, z], H, 2 * H));
      else if (useEmbed) insts.push(gemvInst(gemvResid, [fc.q, fc.s, cat, cat, z], H, H, H));
      else insts.push(gemvInst(gemvPlain, [fc.q, fc.s, cat, z], H, H));
      insts.push(rmsInst(z, mlpNormBuf, zn, false, 0, 0, s));
      insts.push(gemvInst(gemvGateUp, [gate.q, gate.s, up.q, up.s, zn, a], c.intermediateSize, H));
      insts.push(gemvInst(gemvResid, [down.q, down.s, a, z, this.h2Buf], H, c.intermediateSize, 0));
      insts.push(rmsInst(this.h2Buf, outNormBuf, hf, false, 0, 0, s));
      insts.push(gemvInst(gemvPlain, [head.q, head.s, hf, this.logitsBuf], c.draftVocabSize, H));
      const argParams = uniform('argmax', [c.draftVocabSize, EAGLE_ARGMAX_CHUNK, s, model.draftToTarget ? 1 : 0, byTarget, nPartials, 0, 0]);
      insts.push({ pipeline: amaxPartial.pipeline, bind: bindOf(amaxPartial, [this.logitsBuf, partVal, partIdx, argParams]), dispatch: [nPartials, 1, 1] });
      insts.push({ pipeline: amaxFinal.pipeline, bind: bindOf(amaxFinal, [partVal, partIdx, lutBuf, this.tokBuf, this.outBuf, argParams]), dispatch: [1, 1, 1] });
      this.plan.push(insts);
    }
    this.vramBytes = weightBytes;
  }

  override get ready(): Promise<void> { return this.readyPromise; }

  setLastHidden(hidden: Float32Array | Float64Array | GPUBuffer): void {
    if (this.disposed) throw new Error('neural drafter: disposed');
    this.pendingFeature = null;
    const H = this.model.config.hiddenSize;
    if (hidden instanceof Float32Array || hidden instanceof Float64Array) {
      if (hidden.length !== H) throw new Error(`setLastHidden: ${hidden.length} values, expected ${H}`);
      const f32 = hidden instanceof Float32Array ? hidden : Float32Array.from(hidden);
      this.device.queue.writeBuffer(this.hiddenBuf, 0, f32.buffer as ArrayBuffer, f32.byteOffset, f32.byteLength);
    } else {
      if (hidden.size < H * 4) throw new Error(`setLastHidden: buffer holds ${hidden.size} bytes, needs ${H * 4}`);
      const encoder = this.device.createCommandEncoder({ label: 'eagle hidden copy' });
      encoder.copyBufferToBuffer(hidden, 0, this.hiddenBuf, 0, H * 4);
      this.device.queue.submit([encoder.finish()]);
    }
    this.markFresh();
  }

  assertTargetCompatible(device: GPUDevice, hiddenSize: number): void {
    if (this.disposed) throw new Error('neural drafter: disposed');
    if (this.device !== device) {
      throw new Error('neural drafter: drafter was created on a different GPUDevice than the target engine');
    }
    if (this.model.config.hiddenSize !== hiddenSize) {
      throw new Error(`neural drafter: hiddenSize ${this.model.config.hiddenSize} does not match target hiddenSize ${hiddenSize}`);
    }
  }

  /**
   * Queue a row of the target's final-norm output (hiddenSize f32 at `byteOffset` of `buffer`) as the
   * next draft's hidden input. The copy rides at the head of that draft's own command buffer, so the
   * hand over costs no queue submission. The row must stay untouched until the next `propose`, which
   * the speculative loop guarantees: no target pass runs between the two.
   */
  setTargetFeature(buffer: GPUBuffer, byteOffset: number): void {
    if (this.disposed) throw new Error('neural drafter: disposed');
    const need = byteOffset + this.model.config.hiddenSize * 4;
    if (!Number.isInteger(byteOffset) || byteOffset < 0 || byteOffset % 4 !== 0 || buffer.size < need) {
      throw new Error(`setTargetFeature: offset ${byteOffset} needs a buffer of ${need} bytes, it holds ${buffer.size}`);
    }
    this.pendingFeature = { buffer, byteOffset };
    this.markFresh();
  }

  protected async run(embedRow: number, _lastToken: number, steps: number): Promise<number[]> {
    if (this.disposed) throw new Error('neural drafter: disposed');
    const k = Math.min(steps, this.plan.length);
    this.device.queue.writeBuffer(this.tokBuf, 0, Uint32Array.of(embedRow));
    const encoder = this.device.createCommandEncoder({ label: 'eagle draft chain' });
    if (this.pendingFeature) {
      encoder.copyBufferToBuffer(this.pendingFeature.buffer, this.pendingFeature.byteOffset, this.hiddenBuf, 0, this.model.config.hiddenSize * 4);
      this.pendingFeature = null;
    }
    const pass = encoder.beginComputePass({ label: 'eagle draft chain' });
    for (let s = 0; s < k; s += 1) {
      for (const inst of this.plan[s]!) {
        pass.setPipeline(inst.pipeline);
        pass.setBindGroup(0, inst.bind);
        pass.dispatchWorkgroups(inst.dispatch[0], inst.dispatch[1], inst.dispatch[2]);
      }
    }
    pass.end();
    encoder.copyBufferToBuffer(this.outBuf, 0, this.staging, 0, 16);
    this.device.queue.submit([encoder.finish()]);
    this.lastSteps = k;
    await this.staging.mapAsync(GPUMapMode.READ, 0, 16);
    const out = Array.from(new Uint32Array(this.staging.getMappedRange(0, 16).slice(0, 16)).subarray(0, k));
    this.staging.unmap();
    return out;
  }

  /** After a proposal built with `debug: true`: the last step's hidden state h' and logits, as f32. */
  async debugRead(): Promise<{ hidden: Float32Array; logits: Float32Array }> {
    if (!this.debugStaging) throw new Error('neural drafter: debugRead needs the debug option');
    const c = this.model.config;
    const encoder = this.device.createCommandEncoder({ label: 'eagle debug read' });
    encoder.copyBufferToBuffer(this.h2Buf, 0, this.debugStaging, 0, c.hiddenSize * 4);
    encoder.copyBufferToBuffer(this.logitsBuf, 0, this.debugStaging, c.hiddenSize * 4, c.draftVocabSize * 4);
    this.device.queue.submit([encoder.finish()]);
    await this.debugStaging.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(this.debugStaging.getMappedRange().slice(0));
    this.debugStaging.unmap();
    return { hidden: all.slice(0, c.hiddenSize), logits: all.slice(c.hiddenSize, c.hiddenSize + c.draftVocabSize) };
  }

  /**
   * Wave 14A, GPU-resident speculation: the drafter's input and output buffers, for a caller that fills them on the GPU (the engine's
   * spec-begin kernel copies the target feature into `hidden` and the first embed row into `tok[0]`; `out[0..K)` holds the drafted
   * target ids after `encodeChain`). No queue work, no readback.
   */
  gpuResidentIO(): { hidden: GPUBuffer; tok: GPUBuffer; out: GPUBuffer } {
    if (this.disposed) throw new Error('neural drafter: disposed');
    return { hidden: this.hiddenBuf, tok: this.tokBuf, out: this.outBuf };
  }

  /** Wave 14A: encode a `steps` step draft chain into the caller's compute pass (inputs already in place, see gpuResidentIO). */
  encodeChain(pass: GPUComputePassEncoder, steps: number): void {
    if (this.disposed) throw new Error('neural drafter: disposed');
    const k = Math.min(steps, this.plan.length);
    for (let s = 0; s < k; s += 1) {
      for (const inst of this.plan[s]!) {
        pass.setPipeline(inst.pipeline);
        pass.setBindGroup(0, inst.bind);
        pass.dispatchWorkgroups(inst.dispatch[0], inst.dispatch[1], inst.dispatch[2]);
      }
    }
  }

  /** Steps the last proposal ran. */
  get lastRunSteps(): number { return this.lastSteps; }

  get reduceVariant(): EagleReduceVariant { return this.reduce; }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.pendingFeature = null;
    for (const b of this.owned) b.destroy();
    this.owned.length = 0;
    this.plan.length = 0;
  }
}

export function createNeuralDrafter(device: GPUDevice, model: EagleModel, options: NeuralDrafterOptions = {}): GpuNeuralDrafter {
  return new GpuNeuralDrafter(device, model, options);
}

// ------------------------------------------------------------------- GPU against CPU parity check

export interface EagleParityReport {
  reduce: EagleReduceVariant;
  trials: number;
  /** Trials whose whole K token chain equals the f64 reference. */
  chainMatches: number;
  /** Trials whose first step's argmax equals the reference's. */
  firstTokenMatches: number;
  /** max |gpu - cpu| / (rms(cpu) + 1e-9) over the first step's hidden state and logits. */
  maxRelHidden: number;
  maxRelLogits: number;
}

/**
 * Run the GPU drafter and the f64 reference on the same random hidden states and report the gap.
 * Meant for a live device (a bench page or the GPU test driver); Node has no WebGPU.
 */
export async function verifyEagleGpuParity(
  device: GPUDevice,
  model: EagleModel,
  options: { trials?: number; seed?: number; steps?: number; reduce?: EagleReduceVariant | 'auto' } = {},
): Promise<EagleParityReport> {
  const trials = options.trials ?? 8;
  const steps = Math.min(options.steps ?? model.config.maxDraftSteps, model.config.maxDraftSteps);
  const rng = eagleRng(options.seed ?? 7);
  const H = model.config.hiddenSize;
  const gpu = createNeuralDrafter(device, model, { reduce: options.reduce ?? 'auto', initialK: steps, maxK: steps, debug: true, reuseHidden: true });
  await gpu.ready;
  const report: EagleParityReport = { reduce: gpu.reduceVariant, trials, chainMatches: 0, firstTokenMatches: 0, maxRelHidden: 0, maxRelLogits: 0 };
  const rel = (got: ArrayLike<number>, want: ArrayLike<number>): number => {
    let ss = 0;
    for (let i = 0; i < want.length; i += 1) ss += want[i]! * want[i]!;
    const rms = Math.sqrt(ss / want.length);
    let worst = 0;
    for (let i = 0; i < want.length; i += 1) worst = Math.max(worst, Math.abs(got[i]! - want[i]!));
    return worst / (rms + 1e-9);
  };
  try {
    for (let t = 0; t < trials; t += 1) {
      const hidden = Float32Array.from({ length: H }, () => (rng() - 0.5) * 4);
      const token = Math.floor(rng() * model.config.vocabSize);
      const want = eagleForwardCpu(model, hidden, token, steps);
      gpu.setLastHidden(hidden);
      const chain = await gpu.propose([token], steps);
      if (chain.length === steps && chain.every((v, i) => v === want.tokens[i])) report.chainMatches += 1;
      if (chain[0] === want.tokens[0]) report.firstTokenMatches += 1;
      // The first step's numbers, from a one step proposal.
      gpu.setLastHidden(hidden);
      const first = await gpu.propose([token], 1);
      void first;
      const dbg = await gpu.debugRead();
      report.maxRelHidden = Math.max(report.maxRelHidden, rel(dbg.hidden, want.steps[0]!.hidden));
      report.maxRelLogits = Math.max(report.maxRelLogits, rel(dbg.logits, want.steps[0]!.logits));
    }
  } finally {
    gpu.dispose();
  }
  return report;
}

// ==================================================================== oracle simulated drafter

/** The expected accepted drafts of a K token draft when every token is accepted with probability alpha. */
export function expectedAcceptedPerPass(alpha: number, k: number): number {
  if (alpha >= 1) return k;
  if (alpha <= 0) return 0;
  return (alpha * (1 - alpha ** k)) / (1 - alpha);
}

export interface OracleDrafterStats {
  /** Drafts offered and accepted, as the loop reported them. */
  proposed: number;
  accepted: number;
  passes: number;
  rejectedPasses: number;
  /** The per token acceptance probability the run realised: accepted / (accepted + passes that rejected one). */
  perTokenAcceptance: number;
  /** accepted / proposed, the figure speculationTelemetry calls acceptanceRate. */
  acceptanceRate: number;
}

export interface OracleSimulatedDrafter extends Drafter {
  readonly targetAcceptRate: number;
  stats(): OracleDrafterStats;
}

const hash32 = (a: number, b: number, c: number): number => {
  let h = (Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(b + 0x7f4a7c15, 0xc2b2ae35) ^ Math.imul(c + 0x165667b1, 0x27d4eb2f)) >>> 0;
  h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12; h = Math.imul(h, 0x297a2d39); h ^= h >>> 15;
  return h >>> 0;
};

/**
 * A drafter with a CONTROLLED acceptance rate, for roofline sweeps (60, 75, 85 and 95 percent) on live
 * silicon without a trained model. `referenceTokens` is the full greedy sequence the target will
 * produce, prompt included. Each draft slot is the true next token with probability
 * `targetAcceptRate` (the per token acceptance a speculative decoding paper calls alpha), independently,
 * and otherwise a different valid token, so a K token draft accepts a geometric prefix whose mean is
 * expectedAcceptedPerPass(alpha, K). The decision for a slot is a hash of (seed, position, slot), so the
 * same position always gets the same answer whatever order passes arrive in. The drafter never changes
 * what the loop emits: a wrong token is rejected by the target like any other.
 */
export function createOracleSimulatedDrafter(referenceTokens: readonly number[], targetAcceptRate: number, seed = 1): OracleSimulatedDrafter {
  if (!(targetAcceptRate >= 0 && targetAcceptRate <= 1)) throw new Error(`oracle drafter: targetAcceptRate must be in [0, 1], got ${targetAcceptRate}`);
  const counters = { proposed: 0, accepted: 0, passes: 0, rejected: 0 };
  return {
    name: `oracle-${Math.round(targetAcceptRate * 100)}`,
    targetAcceptRate,
    propose(tokens, want) {
      const wanted = Math.max(0, Math.trunc(want));
      const out: number[] = [];
      for (let i = 0; i < wanted; i += 1) {
        const pos = tokens.length + i;
        const truth = referenceTokens[pos];
        if (truth === undefined) break;
        const u = hash32(seed, pos, i) / 4294967296;
        out.push(u < targetAcceptRate ? truth : truth + 1 + (hash32(seed ^ 0x5bd1e995, pos, i) % 97));
      }
      return out;
    },
    onOutcome(proposed, accepted) {
      if (!(proposed > 0)) return;
      counters.proposed += proposed;
      counters.accepted += accepted;
      counters.passes += 1;
      if (accepted < proposed) counters.rejected += 1;
    },
    stats() {
      const trials = counters.accepted + counters.rejected;
      return {
        proposed: counters.proposed,
        accepted: counters.accepted,
        passes: counters.passes,
        rejectedPasses: counters.rejected,
        perTokenAcceptance: trials === 0 ? 0 : counters.accepted / trials,
        acceptanceRate: counters.proposed === 0 ? 0 : counters.accepted / counters.proposed,
      };
    },
  };
}
