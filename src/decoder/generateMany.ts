// SPDX-License-Identifier: Apache-2.0
// v0.4 generateMany: N independent greedy streams forked from one shared prefix and decoded together, one batched trunk pass per step
// (engine.ts generateMany), plus generateFields, the field-parallel JSON helper built on it. This file is the host side only: the request and
// result types, the stop-string matcher, the shared-prefix split and the field prompts / value parsing / object assembly. No GPU, so it runs in Node.

/** One stream of a generateMany request. */
export interface GenerateManyStream {
  /** Token ids this stream appends after the shared prefix (at least one: its last token produces the stream's first reply token). */
  suffix: number[];
  /** Adapter of this stream: a loaded LoRA id, or null / absent for the plain trunk. Streams with different adapters share every trunk pass. */
  loraId?: string | null;
  /** Reply token cap of this stream (default the request's maxNewTokens). */
  maxNewTokens?: number;
  /** Stop strings: the stream ends as soon as its decoded text contains one; the text is cut before it (the ids keep the token that completed it). */
  stop?: readonly string[];
}

export interface GenerateManyOptions {
  /** Default reply cap per stream (default 64). */
  maxNewTokens?: number;
  /** Batched steps in flight (default 2: step k + 1 is queued before step k is read). */
  depth?: number;
  /** Columns per trunk GEMV dispatch inside a batched step (default 4: N = 8 runs every matmul as two C = 4 dispatches). Any value gives the same ids. */
  colGroup?: number;
  /** Prefix cache knobs for the shared prefix's snapshot (one per adapter in the request). */
  prefixCacheTag?: string;
  pinPrefix?: boolean;
  savePrefix?: boolean;
  /** Called once per reply token as it is read back (stream index as given in the request, token id). */
  onToken?: (stream: number, token: number) => void;
  /**
   * v0.4 Wave 2: prefill the suffixes of the streams that share an adapter together, as the columns of one prefill pass (default true). false runs
   * one suffix prefill per stream (the Wave 1 fork). Both give the same ids; a suffix of one token, or longer than one prefill chunk, always forks alone.
   */
  batchFork?: boolean;
  /**
   * GEMM tile of a batched fork pass. 'natural' (default): the tile its T columns take (each output is one f32 chain over K in the same order whatever the tile
   * height, so a column equals its solo prefill; measured bit for bit on Apple M1). 'solo': every pass holds only suffixes of one tile class and runs the tile a
   * solo prefill of that length takes, so each column also runs the very same kernel text (more passes, more weight decodes).
   */
  forkTile?: 'natural' | 'solo';
}

export type GenerateManyFinish = 'eos' | 'length' | 'stop';

export interface GenerateManyStreamResult {
  /** Reply token ids (greedy), the stop token included when the stream ended on one. */
  tokens: number[];
  /** Decoded reply, cut before a matched stop string. */
  text: string;
  finishReason: GenerateManyFinish;
  loraId: string | null;
  /** Prompt tokens of this stream (shared prefix + its suffix). */
  promptTokens: number;
}

export interface GenerateManyMetrics {
  streams: number;
  prefixTokens: number;
  /** Per adapter: how the shared prefix was obtained ('live' = already in the engine, e.g. after importPrefix or warm; 'slot' = prefix cache; 'prefill'). */
  prefixSource: Record<string, 'live' | 'slot' | 'prefill'>;
  prefixMs: number;
  /** Fork: the suffix prefills and state copies, and the first token of every stream. */
  forkMs: number;
  /** Batched fork passes run (planForkPacks), the streams they carried, and the streams forked one by one. */
  forkPacks: number;
  forkPackedStreams: number;
  forkSoloStreams: number;
  decodeMs: number;
  totalMs: number;
  /** Batched passes run, and the columns they carried in total (a compacted step carries fewer). */
  steps: number;
  columnSteps: number;
  /** Times the batch dropped finished streams (each one drains the pipeline). */
  compactions: number;
  totalTokens: number;
  /** totalTokens / totalMs * 1000. */
  aggregateTokPerSec: number;
  /** Tokens produced by batched steps / decodeMs (the first token of each stream comes from its suffix prefill). */
  decodeTokPerSec: number;
  streamBytes: number;
}

export interface GenerateManyResult { streams: GenerateManyStreamResult[]; metrics: GenerateManyMetrics }

/** The earliest index where any stop string occurs in `text`, or -1. */
export function findStop(text: string, stop: readonly string[] | undefined): number {
  if (!stop || !stop.length) return -1;
  let at = -1;
  for (const s of stop) { if (!s) continue; const i = text.indexOf(s); if (i >= 0 && (at < 0 || i < at)) at = i; }
  return at;
}

/**
 * Split N full prompts into one shared prefix and N suffixes: the longest common token prefix, cut so every suffix keeps at least one token
 * (its last token is what produces the stream's first reply token).
 */
export function splitSharedPrefix(full: readonly (readonly number[])[]): { prefix: number[]; suffixes: number[][] } {
  if (!full.length) throw Error('generateMany: no prompts');
  let n = Math.min(...full.map((f) => f.length - 1));
  if (n < 0) throw Error('generateMany: an empty prompt');
  for (let i = 0; i < n; i++) { const t = full[0][i]; if (!full.every((f) => f[i] === t)) { n = i; break; } }
  return { prefix: full[0].slice(0, n), suffixes: full.map((f) => f.slice(n)) };
}

// ------------------------------------------------------------------------------------------------ batched fork (v0.4 Wave 2)
/** One stream inside a batched fork pass: its suffix occupies columns [col, col + n) of the pass. */
export interface ForkPackItem { stream: number; col: number; n: number }
/** One batched fork pass: T columns (padding included), every item of the same kernel class. */
export interface ForkPack { cls: string; T: number; items: ForkPackItem[] }

/**
 * Lay the suffixes of `order` (stream indices, lens[i] tokens each) out as the columns of batched prefill passes. A pass holds streams of one kernel class
 * (`classOf(n)`: the GEMM tile and LoRA tile a solo n-token prefill takes, so every column runs the solo kernel), each starting at a multiple of `align`
 * columns (binding offsets), at most `cap` columns in all. Streams shorter than `minLen` (a one-token suffix is a decode step, not a prefill chunk) or
 * longer than `cap` fork alone (`solo`). Packs are filled greedily in `order`, so the plan is deterministic.
 */
export function planForkPacks(order: readonly number[], lens: readonly number[], o: { cap: number; align: number; classOf: (n: number) => string; minLen?: number }): { packs: ForkPack[]; solo: number[] } {
  const cap = Math.floor(o.cap), align = Math.max(1, Math.floor(o.align)), minLen = o.minLen ?? 2;
  if (!(cap >= 1)) throw Error(`planForkPacks: cap ${o.cap} must be at least 1`);
  const solo: number[] = [], open = new Map<string, ForkPack>(), packs: ForkPack[] = [];
  for (const s of order) {
    const n = lens[s];
    if (!(Number.isInteger(n) && n >= 1)) throw Error(`planForkPacks: stream ${s} has ${n} suffix tokens`);
    if (n < minLen || n > cap) { solo.push(s); continue; }
    const cls = o.classOf(n);
    let pk = open.get(cls);
    let col = pk ? Math.ceil(pk.T / align) * align : 0;
    if (pk && col + n > cap) { pk = undefined; col = 0; }
    if (!pk) { pk = { cls, T: 0, items: [] }; open.set(cls, pk); packs.push(pk); }
    pk.items.push({ stream: s, col, n });
    pk.T = col + n;
  }
  return { packs, solo };
}

/** Least column step so that a column offset times every stride (bytes) is a multiple of the binding offset alignment `al`. */
export function forkColumnAlign(strides: readonly number[], al: number): number {
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
  let step = 1;
  for (const s of strides) { const need = al / gcd(al, s); step = (step * need) / gcd(step, need); }
  return step;
}

// ------------------------------------------------------------------------------------------------ field-parallel JSON (generateFields)
export type FieldType = 'string' | 'number' | 'integer' | 'boolean' | 'enum';

/** One field of a flat JSON object. */
export interface FieldSpec {
  key: string;
  /** What to ask for this field (appended to the shared context). Default: the key in words. */
  prompt?: string;
  type?: FieldType;
  /** Allowed values of an 'enum' field (matched case-insensitively against the reply). */
  options?: readonly string[];
  /** Reply cap of this field's stream (default 24). */
  maxTokens?: number;
  /** Extra stop strings (a newline always ends a field). */
  stop?: readonly string[];
  /** Adapter of this field's stream (default: the request's loraId). */
  loraId?: string | null;
  required?: boolean;
}

export interface FieldResult { key: string; raw: string; value: string | number | boolean | null; valid: boolean; error?: string; tokens: number }
export interface GenerateFieldsResult {
  /** The assembled object: every valid field's value (null for an invalid one). */
  object: Record<string, string | number | boolean | null>;
  /** JSON.stringify(object). */
  json: string;
  /** Every required field parsed to its type. */
  valid: boolean;
  fields: FieldResult[];
  metrics: GenerateManyMetrics;
}

/** The user turn that asks for one field's value (the shared context is the same for every field, so it stays in the shared prefix). */
export function fieldQuestion(f: FieldSpec): string {
  const ask = f.prompt ?? `the value of the field "${f.key}"`;
  const fmt = f.type === 'number' || f.type === 'integer' ? ' Reply with the number only.'
    : f.type === 'boolean' ? ' Reply with Yes or No only.'
    : f.type === 'enum' && f.options?.length ? ` Reply with exactly one of: ${f.options.join(', ')}.`
    : ' Reply with the value only, on one line.';
  return `Field "${f.key}": ${ask}.${fmt}`;
}

/** The stop strings of a field stream: a newline always, plus the field's own. */
export const fieldStops = (f: FieldSpec): string[] => ['\n', ...(f.stop ?? [])];

/** Parse one field's reply into its type. Never throws: an unparsable reply is { valid: false, value: null, error }. */
export function parseFieldValue(f: FieldSpec, raw: string): { value: string | number | boolean | null; valid: boolean; error?: string } {
  let s = raw.trim();
  s = s.replace(/^```[a-z]*\s*/i, '').replace(/```$/, '').trim();
  const kv = new RegExp(`^["']?${f.key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}["']?\\s*[:=]\\s*`, 'i');
  s = s.replace(kv, '').trim();
  if ((s.startsWith('"') && s.endsWith('"') && s.length >= 2) || (s.startsWith("'") && s.endsWith("'") && s.length >= 2)) s = s.slice(1, -1).trim();
  s = s.replace(/[,;]$/, '').trim();
  const type = f.type ?? 'string';
  if (type === 'number' || type === 'integer') {
    const m = /-?\$?\s*\d[\d,]*(\.\d+)?/.exec(s);
    if (!m) return { value: null, valid: false, error: `no number in ${JSON.stringify(raw)}` };
    const v = Number(m[0].replace(/[$,\s]/g, ''));
    if (!Number.isFinite(v) || (type === 'integer' && !Number.isInteger(v))) return { value: null, valid: false, error: `not a${type === 'integer' ? 'n integer' : ' number'}: ${m[0]}` };
    return { value: v, valid: true };
  }
  if (type === 'boolean') {
    if (/^(yes|true|y)\b/i.test(s)) return { value: true, valid: true };
    if (/^(no|false|n)\b/i.test(s)) return { value: false, valid: true };
    return { value: null, valid: false, error: `not yes / no: ${JSON.stringify(raw)}` };
  }
  if (type === 'enum') {
    const opts = f.options ?? [];
    const hit = opts.find((o) => o.toLowerCase() === s.toLowerCase()) ?? opts.find((o) => s.toLowerCase().startsWith(o.toLowerCase()));
    return hit !== undefined ? { value: hit, valid: true } : { value: null, valid: false, error: `${JSON.stringify(s)} is not one of ${opts.join(', ')}` };
  }
  return s.length ? { value: s, valid: true } : { value: null, valid: false, error: 'empty' };
}

/** Assemble the object from parsed fields (in field order). */
export function assembleFields(fields: readonly FieldSpec[], raws: readonly string[], tokens: readonly number[]): Omit<GenerateFieldsResult, 'metrics'> {
  const out: FieldResult[] = fields.map((f, i) => ({ key: f.key, raw: raws[i], tokens: tokens[i], ...parseFieldValue(f, raws[i]) }));
  const object: Record<string, string | number | boolean | null> = {};
  for (const r of out) object[r.key] = r.valid ? r.value : null;
  const valid = out.every((r, i) => r.valid || fields[i].required === false);
  return { object, json: JSON.stringify(object), valid, fields: out };
}

/** Validate a field list: non-empty, unique keys. */
export function checkFields(fields: readonly FieldSpec[]): void {
  if (!Array.isArray(fields) || fields.length === 0) throw Error('generateFields: at least one field');
  const seen = new Set<string>();
  for (const f of fields) {
    if (!f || typeof f.key !== 'string' || !f.key) throw Error('generateFields: every field needs a key');
    if (seen.has(f.key)) throw Error(`generateFields: duplicate key ${f.key}`);
    seen.add(f.key);
    if (f.type === 'enum' && !(f.options && f.options.length)) throw Error(`generateFields: enum field ${f.key} needs options`);
  }
}
