// SPDX-License-Identifier: Apache-2.0
// v0.4 persistent prefix state: the self-describing binary form of one hybrid (Qwen3.5) prefix, as exportPrefix() writes it and
// importPrefix() reads it back. Pure host code (no GPU), so the format, the fingerprint and every validation path run in Node.
//
// Layout (little endian):
//   0   magic   'YXPF' (4 bytes)
//   4   version u32 (PREFIX_STATE_VERSION)
//   8   header  u32 byte length H of the UTF-8 JSON header
//   12  header  H bytes of JSON (PrefixStateHeader)
//   ..  pad     zero bytes up to a multiple of 4
//   ..  ids     u32 x tokens (the prefix token ids)
//   ..  payload payloadBytes: for every full-attention layer in order its K rows then its V rows, head-major ([kvHead][token][headDim] f16,
//               tokens 0..n-1), then for every Gated DeltaNet layer in order its recurrent state (f32) then its current conv ring (f32 [3][C]).
//
// The bytes are the GPU's own state, so they are only valid on the device, tier, kernels, model and adapter that produced them. The header
// carries each of those facts and their SHA-256 fingerprint; import refuses any mismatch, and a payload SHA-256 catches edited bytes.

export const PREFIX_STATE_MAGIC = 0x46505859; // 'YXPF' read as a little endian u32
export const PREFIX_STATE_VERSION = 1;

/** Shape of the state a blob holds; importPrefix() checks every field against the importing engine. */
export interface PrefixStateLayout {
  /** Full-attention layer indices (in order). */
  attnLayers: number[];
  /** Gated DeltaNet layer indices (in order). */
  deltaLayers: number[];
  kvHeads: number;
  headDim: number;
  /** Bytes of one K (or V) element: 2 (f16, every tier stores the f16 value). */
  kvElemBytes: number;
  /** Bytes of one DeltaNet layer's recurrent state and of its conv ring. */
  stateBytes: number;
  convBytes: number;
}

export interface PrefixStateHeader {
  format: 'youxai-prefix-state';
  version: number;
  tokens: number;
  /** SHA-256 hex of (modelFingerprint, tier, kernelBuildHash, token ids, loraId): see prefixFingerprint. */
  fingerprint: string;
  modelFingerprint: string;
  tier: string;
  kernelBuildHash: string;
  /** Active LoRA adapter id when the prefix was prefilled; null for the plain trunk. */
  loraId: string | null;
  layout: PrefixStateLayout;
  payloadBytes: number;
  /** SHA-256 hex of the payload bytes. */
  payloadSha256: string;
  createdAt?: string;
}

/** Why an import was refused. */
export type PrefixStateErrorCode = 'BAD_MAGIC' | 'BAD_VERSION' | 'BAD_HEADER' | 'BOUNDS' | 'TAMPERED' | 'MODEL_MISMATCH' | 'TIER_MISMATCH' | 'KERNEL_MISMATCH'
  | 'ADAPTER_MISMATCH' | 'LAYOUT_MISMATCH' | 'FINGERPRINT_MISMATCH' | 'CONTEXT' | 'UNSUPPORTED';

export class PrefixStateError extends Error {
  readonly code: PrefixStateErrorCode;
  constructor(code: PrefixStateErrorCode, message: string) {
    super(`prefix state: ${message}`);
    this.name = 'PrefixStateError';
    this.code = code;
  }
}

/** Payload bytes of `tokens` prefix tokens under `layout`. */
export function prefixPayloadBytes(layout: PrefixStateLayout, tokens: number): number {
  const kv = layout.attnLayers.length * 2 * layout.kvHeads * tokens * layout.headDim * layout.kvElemBytes;
  return kv + layout.deltaLayers.length * (layout.stateBytes + layout.convBytes);
}

/** One copy of the payload: `bytes` at payload offset `off`. kind 'k' / 'v' carry the layer and head; 'state' / 'conv' the DeltaNet layer. */
export interface PrefixPayloadPart { kind: 'k' | 'v' | 'state' | 'conv'; layer: number; head: number; off: number; bytes: number }

/** Every piece of the payload, in payload order. The engine copies each from / to its GPU buffer; nothing here touches a GPU. */
export function prefixPayloadParts(layout: PrefixStateLayout, tokens: number): PrefixPayloadPart[] {
  const parts: PrefixPayloadPart[] = [];
  const row = tokens * layout.headDim * layout.kvElemBytes;
  let off = 0;
  for (const layer of layout.attnLayers) {
    for (const kind of ['k', 'v'] as const) for (let h = 0; h < layout.kvHeads; h++) { parts.push({ kind, layer, head: h, off, bytes: row }); off += row; }
  }
  for (const layer of layout.deltaLayers) {
    parts.push({ kind: 'state', layer, head: 0, off, bytes: layout.stateBytes }); off += layout.stateBytes;
    parts.push({ kind: 'conv', layer, head: 0, off, bytes: layout.convBytes }); off += layout.convBytes;
  }
  return parts;
}

type Digest = (data: Uint8Array) => Promise<Uint8Array>;
/** SHA-256 through WebCrypto (browsers, Node 20+, Deno). */
export const sha256: Digest = async (data) => {
  const c = (globalThis as { crypto?: Crypto }).crypto;
  if (!c?.subtle) throw new PrefixStateError('UNSUPPORTED', 'WebCrypto (crypto.subtle) is not available');
  // A view into a larger buffer is hashed as its own bytes only.
  return new Uint8Array(await c.subtle.digest('SHA-256', data as unknown as ArrayBuffer));
};
export const hex = (b: Uint8Array): string => Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');

/**
 * The compatibility fingerprint: SHA-256 over the length-prefixed fields modelFingerprint, tier, kernelBuildHash, the token ids (u32 little endian)
 * and the LoRA id ('' for none). Any change in any of them changes it, so a state never crosses a model, device tier, kernel build, prompt or adapter.
 */
export async function prefixFingerprint(f: { modelFingerprint: string; tier: string; kernelBuildHash: string; tokenIds: ArrayLike<number>; loraId: string | null }): Promise<string> {
  const te = new TextEncoder();
  const fields = [te.encode('youxai-prefix-state/1'), te.encode(f.modelFingerprint), te.encode(f.tier), te.encode(f.kernelBuildHash),
    new Uint8Array(Uint32Array.from(f.tokenIds).buffer), te.encode(f.loraId === null ? '' : `lora:${f.loraId}`)];
  let n = 0; for (const x of fields) n += 4 + x.length;
  const buf = new Uint8Array(n), dv = new DataView(buf.buffer);
  let o = 0;
  for (const x of fields) { dv.setUint32(o, x.length, true); o += 4; buf.set(x, o); o += x.length; }
  return hex(await sha256(buf));
}

const align4 = (n: number) => Math.ceil(n / 4) * 4;

/** Assemble a blob from its header fields, ids and payload. The payload SHA-256 and the fingerprint are computed here. */
export async function encodePrefixState(h: Omit<PrefixStateHeader, 'format' | 'version' | 'fingerprint' | 'payloadSha256' | 'payloadBytes' | 'tokens'>, ids: ArrayLike<number>, payload: Uint8Array): Promise<Uint8Array> {
  const tokens = ids.length;
  const want = prefixPayloadBytes(h.layout, tokens);
  if (payload.length !== want) throw new PrefixStateError('BOUNDS', `payload is ${payload.length} B, the layout needs ${want} B for ${tokens} tokens`);
  const header: PrefixStateHeader = {
    format: 'youxai-prefix-state', version: PREFIX_STATE_VERSION, tokens,
    fingerprint: await prefixFingerprint({ modelFingerprint: h.modelFingerprint, tier: h.tier, kernelBuildHash: h.kernelBuildHash, tokenIds: ids, loraId: h.loraId }),
    modelFingerprint: h.modelFingerprint, tier: h.tier, kernelBuildHash: h.kernelBuildHash, loraId: h.loraId, layout: h.layout,
    payloadBytes: payload.length, payloadSha256: hex(await sha256(payload)), ...(h.createdAt ? { createdAt: h.createdAt } : {}),
  };
  const hj = new TextEncoder().encode(JSON.stringify(header));
  const idsOff = align4(12 + hj.length), payOff = idsOff + 4 * tokens;
  const out = new Uint8Array(payOff + payload.length), dv = new DataView(out.buffer);
  dv.setUint32(0, PREFIX_STATE_MAGIC, true); dv.setUint32(4, PREFIX_STATE_VERSION, true); dv.setUint32(8, hj.length, true);
  out.set(hj, 12);
  for (let i = 0; i < tokens; i++) dv.setUint32(idsOff + 4 * i, ids[i], true);
  out.set(payload, payOff);
  return out;
}

export interface DecodedPrefixState { header: PrefixStateHeader; ids: number[]; payload: Uint8Array }

/** Parse a blob's framing and header without trusting it: magic, version, header JSON, every length checked against the blob. */
export function decodePrefixState(blob: Uint8Array): DecodedPrefixState {
  if (!(blob instanceof Uint8Array)) throw new PrefixStateError('BAD_HEADER', 'importPrefix takes a Uint8Array');
  if (blob.length < 12) throw new PrefixStateError('BAD_MAGIC', `blob is ${blob.length} B, shorter than the 12 B frame`);
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  if (dv.getUint32(0, true) !== PREFIX_STATE_MAGIC) throw new PrefixStateError('BAD_MAGIC', 'not a youxai prefix state (magic is not YXPF)');
  const ver = dv.getUint32(4, true);
  if (ver !== PREFIX_STATE_VERSION) throw new PrefixStateError('BAD_VERSION', `version ${ver}, this build reads ${PREFIX_STATE_VERSION}`);
  const hl = dv.getUint32(8, true);
  if (hl < 2 || 12 + hl > blob.length) throw new PrefixStateError('BOUNDS', `header length ${hl} does not fit the ${blob.length} B blob`);
  let header: PrefixStateHeader;
  try { header = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(blob.subarray(12, 12 + hl))); }
  catch (e) { throw new PrefixStateError('BAD_HEADER', `header is not UTF-8 JSON (${(e as Error).message})`); }
  if (!header || typeof header !== 'object' || header.format !== 'youxai-prefix-state' || header.version !== PREFIX_STATE_VERSION) throw new PrefixStateError('BAD_HEADER', 'header format / version fields are wrong');
  const L = header.layout;
  const int = (v: unknown, min = 0) => Number.isInteger(v) && (v as number) >= min;
  if (!L || !Array.isArray(L.attnLayers) || !Array.isArray(L.deltaLayers) || !L.attnLayers.every((x) => int(x)) || !L.deltaLayers.every((x) => int(x))
    || !int(L.kvHeads, 1) || !int(L.headDim, 1) || !int(L.kvElemBytes, 1) || !int(L.stateBytes) || !int(L.convBytes)) throw new PrefixStateError('BAD_HEADER', 'header layout is malformed');
  if (!int(header.tokens, 1)) throw new PrefixStateError('BOUNDS', `token count ${header.tokens} is not a positive integer`);
  for (const k of ['fingerprint', 'modelFingerprint', 'tier', 'kernelBuildHash', 'payloadSha256'] as const) {
    if (typeof header[k] !== 'string' || !header[k]) throw new PrefixStateError('BAD_HEADER', `header field ${k} is missing`);
  }
  if (header.loraId !== null && typeof header.loraId !== 'string') throw new PrefixStateError('BAD_HEADER', 'header loraId must be a string or null');
  const want = prefixPayloadBytes(L, header.tokens);
  if (header.payloadBytes !== want) throw new PrefixStateError('BOUNDS', `header says ${header.payloadBytes} payload bytes, the layout needs ${want}`);
  const idsOff = align4(12 + hl), payOff = idsOff + 4 * header.tokens;
  if (payOff + want !== blob.length) throw new PrefixStateError('BOUNDS', `blob is ${blob.length} B, the header describes ${payOff + want} B`);
  const ids = new Array<number>(header.tokens);
  for (let i = 0; i < header.tokens; i++) ids[i] = dv.getUint32(idsOff + 4 * i, true);
  return { header, ids, payload: blob.subarray(payOff, payOff + want) };
}

/** What the importing engine is: compared field by field so a refusal names its reason. */
export interface PrefixStateExpect { modelFingerprint: string; tier: string; kernelBuildHash: string; loraId: string | null; layout: PrefixStateLayout; maxContext: number }

const sameLayout = (a: PrefixStateLayout, b: PrefixStateLayout) => a.kvHeads === b.kvHeads && a.headDim === b.headDim && a.kvElemBytes === b.kvElemBytes
  && a.stateBytes === b.stateBytes && a.convBytes === b.convBytes && a.attnLayers.join(',') === b.attnLayers.join(',') && a.deltaLayers.join(',') === b.deltaLayers.join(',');

/**
 * Full validation of a decoded blob against the importing engine: model, tier, kernels, adapter, layout and context bounds (named errors), then the
 * fingerprint recomputed from the blob's own ids (catches an edited header or id list), then the payload SHA-256 (catches edited state bytes).
 */
export async function validatePrefixState(d: DecodedPrefixState, e: PrefixStateExpect, o: { checkPayloadHash?: boolean } = {}): Promise<void> {
  const h = d.header;
  if (h.modelFingerprint !== e.modelFingerprint) throw new PrefixStateError('MODEL_MISMATCH', `the blob was made by model ${h.modelFingerprint.slice(0, 16)}, this engine runs ${e.modelFingerprint.slice(0, 16)}`);
  if (h.tier !== e.tier) throw new PrefixStateError('TIER_MISMATCH', `the blob was made on tier '${h.tier}', this engine runs '${e.tier}'`);
  if (h.kernelBuildHash !== e.kernelBuildHash) throw new PrefixStateError('KERNEL_MISMATCH', `the blob was made by kernel build ${h.kernelBuildHash.slice(0, 16)}, this engine runs ${e.kernelBuildHash.slice(0, 16)}`);
  if ((h.loraId ?? null) !== (e.loraId ?? null)) throw new PrefixStateError('ADAPTER_MISMATCH', `the blob was prefilled with adapter ${h.loraId === null ? 'none' : `'${h.loraId}'`}, the active adapter is ${e.loraId === null ? 'none' : `'${e.loraId}'`}`);
  if (!sameLayout(h.layout, e.layout)) throw new PrefixStateError('LAYOUT_MISMATCH', 'the blob\'s layer / head / state layout differs from this engine\'s');
  if (h.tokens >= e.maxContext) throw new PrefixStateError('CONTEXT', `the blob holds ${h.tokens} tokens, this engine's context is ${e.maxContext}`);
  const fp = await prefixFingerprint({ modelFingerprint: h.modelFingerprint, tier: h.tier, kernelBuildHash: h.kernelBuildHash, tokenIds: d.ids, loraId: h.loraId });
  if (fp !== h.fingerprint) throw new PrefixStateError('FINGERPRINT_MISMATCH', 'the header fingerprint does not match its own fields and token ids (edited header or ids)');
  if (o.checkPayloadHash !== false) {
    const ph = hex(await sha256(d.payload));
    if (ph !== h.payloadSha256) throw new PrefixStateError('TAMPERED', 'the payload SHA-256 does not match the header (edited or truncated state bytes)');
  }
}
