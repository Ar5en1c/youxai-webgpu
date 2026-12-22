// SPDX-License-Identifier: Apache-2.0
// CPU side of loadGguf: open a GGUF (URL, bytes, Blob / File), read its header, build the ModelConfig and the tokenizer, and hand the
// engine a tensor reader. No GPU here, so it runs (and is tested) in Node.
import type { ModelConfig } from '../config';
import type { BpeTokenizer } from '../tokenizer';
import { parseGguf, toByteSource, rowBytes, ggmlTypeName, type ByteSource, type GgufFile, type GgufSource, type GgufTensorInfo, type GgufValue } from './reader';
import { ggufToConfig, type GgufModelInfo } from './config';
import { ggufTokenizer } from './tokenizer';
import { dequantTensor } from './dequant';
import { readHadamardMeta, type HadamardMeta } from './hadamard';

export interface GgufLoadOptions {
  /** fetch used for a URL source (default the global fetch). */
  fetch?: typeof fetch;
}

export interface GgufModel {
  file: GgufFile;
  src: ByteSource;
  cfg: ModelConfig;
  tok: BpeTokenizer;
  /** `prism.hadamard.*` of a rotation-folded GGUF (ternary Bonsai-2); null for every other file. */
  hadamard: HadamardMeta | null;
  info: GgufModelInfo & { fileLabel: string; headerBytes: number };
  /** Raw bytes of one tensor exactly as the file stores them (a fresh array: small tensors only; weights stream through streamTensor). */
  readRaw(t: GgufTensorInfo): Promise<Uint8Array>;
  /**
   * Fill dst's memory with the tensor's file bytes [at, at + dst.length) and return a view of them. With a source that reads in place (HTTP
   * BYOB) the returned view may be on a new ArrayBuffer object over the same memory and dst is then detached: keep the returned view's buffer.
   */
  readInto(t: GgufTensorInfo, at: number, dst: Uint8Array): Promise<Uint8Array>;
  /**
   * Stream a tensor's file bytes through ONE reusable scratch in chunks of at most `chunkBytes` (callers pass a multiple of the row or block
   * size so every chunk is whole rows); `onChunk` gets a view of the scratch and the chunk's byte offset in the tensor, and must be done with
   * the view when it returns (the next chunk overwrites it). `scratch` defaults to a fresh array of chunkBytes.
   */
  streamTensor(t: GgufTensorInfo, chunkBytes: number, onChunk: (bytes: Uint8Array, tensorOffset: number) => void | Promise<void>, scratch?: Uint8Array): Promise<void>;
  /** A small tensor (norm weights, rope factors) as f32, whatever its stored type. */
  readF32(name: string): Promise<Float32Array>;
}

/** Reads up to 32 MiB per request so a big tensor never needs one huge Range reply. */
const READ_CHUNK = 32 << 20;
/** Scratch chunk of the streaming weight loader: the JS heap holds a few of these, not a tensor (or a model) at a time. */
export const STREAM_CHUNK = 16 << 20;

/** The tensor byte readers of one parsed GGUF (shared by the model loader and the MTP side-load loader). */
export interface GgufTensorReader {
  file: GgufFile;
  src: ByteSource;
  readRaw(t: GgufTensorInfo): Promise<Uint8Array>;
  readInto(t: GgufTensorInfo, at: number, dst: Uint8Array): Promise<Uint8Array>;
  streamTensor(t: GgufTensorInfo, chunkBytes: number, onChunk: (bytes: Uint8Array, tensorOffset: number) => void | Promise<void>, scratch?: Uint8Array): Promise<void>;
  readF32(name: string): Promise<Float32Array>;
}

export function tensorReader(src: ByteSource, file: GgufFile): GgufTensorReader {
  const readRaw = async (t: GgufTensorInfo): Promise<Uint8Array> => {
    if (t.byteLength < 0) throw Error(`gguf: tensor ${t.name} has an unknown type ${t.type}`);
    const out = new Uint8Array(t.byteLength);
    for (let at = 0; at < t.byteLength; at += READ_CHUNK) {
      const n = Math.min(READ_CHUNK, t.byteLength - at);
      // A Range reply may hold fewer bytes than asked for; keep asking for the rest until `n` arrive, and fail only on an empty reply (end of file).
      let got = 0;
      while (got < n) {
        const b = await src.read(t.absOffset + at + got, n - got);
        if (b.length === 0) throw Error(`gguf: short read of ${t.name} (${got} of ${n} at ${t.absOffset + at})`);
        const take = Math.min(b.length, n - got);
        out.set(take === b.length ? b : b.subarray(0, take), at + got);
        got += take;
      }
    }
    return out;
  };
  const readInto = async (t: GgufTensorInfo, at: number, dst: Uint8Array): Promise<Uint8Array> => {
    if (t.byteLength < 0) throw Error(`gguf: tensor ${t.name} has an unknown type ${t.type}`);
    const n = dst.length;
    if (at < 0 || at + n > t.byteLength) throw Error(`gguf: read of ${t.name} [${at}, ${at + n}) is outside its ${t.byteLength} B`);
    let got = 0;
    if (src.readInto) {
      // In place (no per-request ArrayBuffer): each call may hand back the scratch's memory on a new ArrayBuffer object.
      let buf = dst.buffer as ArrayBuffer;
      const off = dst.byteOffset;
      while (got < n) {
        const v = await src.readInto(t.absOffset + at + got, new Uint8Array(buf, off + got, Math.min(READ_CHUNK, n - got)));
        buf = v.buffer as ArrayBuffer;
        if (v.length === 0) throw Error(`gguf: short read of ${t.name} (${got} of ${n} at ${t.absOffset + at})`);
        got += v.length;
      }
      return new Uint8Array(buf, off, n);
    }
    while (got < n) {
      const want = Math.min(READ_CHUNK, n - got);
      const b = await src.read(t.absOffset + at + got, want);
      if (b.length === 0) throw Error(`gguf: short read of ${t.name} (${got} of ${n} at ${t.absOffset + at})`);
      const take = Math.min(b.length, want);
      dst.set(take === b.length ? b : b.subarray(0, take), got);
      got += take;
    }
    return dst;
  };
  const streamTensor = async (t: GgufTensorInfo, chunkBytes: number, onChunk: (bytes: Uint8Array, tensorOffset: number) => void | Promise<void>, scratch?: Uint8Array): Promise<void> => {
    if (!(chunkBytes > 0)) throw Error(`gguf: stream chunk must be positive, got ${chunkBytes}`);
    const buf = scratch ?? new Uint8Array(Math.min(chunkBytes, Math.max(0, t.byteLength)));
    if (buf.length < Math.min(chunkBytes, t.byteLength)) throw Error(`gguf: stream scratch is ${buf.length} B, the chunk is ${chunkBytes}`);
    let mem = buf;
    for (let at = 0; at < t.byteLength; at += chunkBytes) {
      const n = Math.min(chunkBytes, t.byteLength - at);
      const off = mem.byteOffset, cap = mem.length; // read before the call: a detached array reports 0
      const v = await readInto(t, at, mem.subarray(0, n));
      mem = new Uint8Array(v.buffer, off, cap); // the same memory, possibly a new ArrayBuffer object (BYOB transfer)
      await onChunk(v, at);
    }
  };
  const readF32 = async (name: string): Promise<Float32Array> => {
    const t = file.tensors.get(name);
    if (!t) throw Error(`gguf: tensor ${name} is missing`);
    const n = t.ne.reduce((a, b) => a * b, 1);
    return dequantTensor(t.type, await readRaw(t), n);
  };
  return { file, src, readRaw, readInto, streamTensor, readF32 };
}

export async function loadGgufModel(source: GgufSource, o: GgufLoadOptions = {}): Promise<GgufModel> {
  const src = toByteSource(source, { fetch: o.fetch });
  const file = await parseGguf(src);
  const r = tensorReader(src, file);
  const { cfg, info } = await ggufToConfig(file, r.readF32);
  const tok = ggufTokenizer(file);
  return { ...r, cfg, tok, hadamard: readHadamardMeta(file.kv), info: { ...info, fileLabel: src.label, headerBytes: file.headerBytesFetched } };
}

// ------------------------------------------------------------------------------------------------ v0.4 Wave 2: standalone MTP side-load
/**
 * A standalone Qwen3.5 MTP side-load GGUF (tools/extract_mtp.py): only the native next-token layer `blk.{L}.*` of a `qwen35` model whose trunk
 * has L layers (nextn.eh_proj / enorm / hnorm / shared_head_norm, one gated attention block, the MLP), plus the trunk's `qwen35.*` hyperparameters.
 * No tokenizer and no trunk tensor. It attaches to a trunk GGUF that carries no MTP layer of its own (EngineOptions.ggufMtpSource), so a 949.5 MB
 * PTQ1_0 trunk drafts with a 68 MB Q4_0 (or 128 MB Q8_0) layer instead of downloading the 1.27 GB bundled file.
 */
export interface GgufMtpSideLoad extends GgufTensorReader {
  info: {
    arch: string; name: string;
    /** Trunk layers of the model this layer belongs to (its tensors are blk.{trunkLayers}.*). */
    trunkLayers: number;
    prefix: string;
    tensorBytes: number;
    quantTypes: Record<string, number>;
    /** `youxai.mtp.quant` as written by the extractor ('Q8_0', 'Q4_0'), else the matrix type names joined. */
    quant: string;
    /** `youxai.mtp.source.*`: the file the layer was extracted from (informational). */
    sourceName: string | null; sourceSha256: string | null;
    fileLabel: string; headerBytes: number; fileBytes: number | null;
  };
}

/** Hyperparameters a side-loaded MTP layer must share with its trunk (when both files carry them). */
export const MTP_SIDELOAD_MATCH_KEYS = ['embedding_length', 'feed_forward_length', 'attention.head_count', 'attention.head_count_kv', 'attention.key_length', 'attention.value_length',
  'attention.layer_norm_rms_epsilon', 'rope.freq_base', 'rope.dimension_count', 'full_attention_interval', 'vocab_size'] as const;

const kvNum = (v: GgufValue | undefined): number | undefined => (typeof v === 'number' ? v : undefined);
const kvStr = (v: GgufValue | undefined): string | null => (typeof v === 'string' ? v : null);

/** Validate the header of an MTP side-load GGUF on its own (no trunk needed). Throws with the reason; returns its layout. */
export function checkMtpSideLoadFile(file: GgufFile): { arch: string; trunkLayers: number; prefix: string } {
  const kv = file.kv, arch = String(kv.get('general.architecture') ?? '');
  if (arch !== 'qwen35') throw Error(`gguf mtp: a side-load layer is wired for qwen35 only, this file is '${arch}'`);
  const blocks = kvNum(kv.get(`${arch}.block_count`)), nextn = kvNum(kv.get(`${arch}.nextn_predict_layers`));
  if (blocks === undefined || nextn === undefined) throw Error(`gguf mtp: ${arch}.block_count and ${arch}.nextn_predict_layers are required`);
  if (nextn !== 1) throw Error(`gguf mtp: the side-load has ${nextn} nextn (MTP) layers; the engine drafts with exactly one`);
  const trunkLayers = blocks - nextn, prefix = `blk.${trunkLayers}.`;
  if (!(Number.isInteger(trunkLayers) && trunkLayers > 0)) throw Error(`gguf mtp: block_count ${blocks} leaves no trunk layers`);
  if (file.tensors.size === 0) throw Error('gguf mtp: the side-load holds no tensors');
  for (const name of file.tensors.keys()) if (!name.startsWith(prefix)) throw Error(`gguf mtp: ${name} is not a tensor of the MTP layer ${prefix}* (a side-load holds that layer only)`);
  for (const t of ['nextn.eh_proj.weight', 'nextn.enorm.weight', 'nextn.hnorm.weight', 'nextn.shared_head_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight',
    'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight', 'attn_norm.weight', 'post_attention_norm.weight', 'attn_q_norm.weight', 'attn_k_norm.weight']) {
    if (!file.tensors.has(prefix + t)) throw Error(`gguf mtp: ${prefix}${t} is missing`);
  }
  return { arch, trunkLayers, prefix };
}

/** Check a side-load against the trunk it attaches to: same architecture, trunk depth and shared hyperparameters, and a trunk without an MTP layer of its own. */
export function checkMtpSideLoadFits(side: GgufFile, trunk: GgufFile): void {
  const s = checkMtpSideLoadFile(side), tArch = String(trunk.kv.get('general.architecture') ?? '');
  if (tArch !== s.arch) throw Error(`gguf mtp: the side-load is '${s.arch}', the trunk is '${tArch}'`);
  const tBlocks = kvNum(trunk.kv.get(`${tArch}.block_count`)) ?? 0, tNextn = kvNum(trunk.kv.get(`${tArch}.nextn_predict_layers`)) ?? 0;
  if (tNextn > 0) throw Error('gguf mtp: the trunk file already holds its own MTP layer; load it without ggufMtpSource');
  if (tBlocks !== s.trunkLayers) throw Error(`gguf mtp: the side-load is layer blk.${s.trunkLayers} of a ${s.trunkLayers} layer trunk, this trunk has ${tBlocks} layers`);
  for (const k of MTP_SIDELOAD_MATCH_KEYS) {
    const a = side.kv.get(`${s.arch}.${k}`), b = trunk.kv.get(`${s.arch}.${k}`);
    if (a === undefined || b === undefined) continue;
    if (JSON.stringify(a) !== JSON.stringify(b)) throw Error(`gguf mtp: ${s.arch}.${k} is ${String(a)} in the side-load and ${String(b)} in the trunk`);
  }
}

/** Open an MTP side-load GGUF (URL, bytes, Blob / File): its header and tensor readers. Tensor bytes stream later, through the engine's loader. */
export async function loadGgufMtpSideLoad(source: GgufSource, o: GgufLoadOptions = {}): Promise<GgufMtpSideLoad> {
  const src = toByteSource(source, { fetch: o.fetch });
  const file = await parseGguf(src);
  const { arch, trunkLayers, prefix } = checkMtpSideLoadFile(file);
  const quantTypes: Record<string, number> = {};
  let tensorBytes = 0, end = 0;
  for (const t of file.tensors.values()) { const n = ggmlTypeName(t.type); quantTypes[n] = (quantTypes[n] ?? 0) + 1; tensorBytes += Math.max(0, t.byteLength); end = Math.max(end, t.absOffset + Math.max(0, t.byteLength)); }
  const mats = [...file.tensors.values()].filter((t) => t.ne.length === 2).map((t) => ggmlTypeName(t.type));
  const quant = kvStr(file.kv.get('youxai.mtp.quant')) ?? [...new Set(mats)].join('+');
  return { ...tensorReader(src, file), info: { arch, name: String(file.kv.get('general.name') ?? ''), trunkLayers, prefix, tensorBytes, quantTypes, quant,
    sourceName: kvStr(file.kv.get('youxai.mtp.source.name')), sourceSha256: kvStr(file.kv.get('youxai.mtp.source.sha256')), fileLabel: src.label, headerBytes: file.headerBytesFetched, fileBytes: src.size ?? (end || null) } };
}

/**
 * Undo llama.cpp's RoPE row permutation of `attn_q` / `attn_k` for the `llama` architecture (convert_hf_to_gguf.py permute()): GGUF row
 * 2t + h of a head holds Hugging Face row h * (headDim / 2) + t. The engine rotates half-split (Hugging Face) pairs, so the rows are put
 * back. Rows are independent quantized runs, so this moves whole rows of bytes and is exact. The permutation stays inside a head, so a run of
 * whole heads (one streaming chunk) unpermutes on its own: pass its rows and its head count. `out` (a reused scratch, at least raw.length B)
 * receives the result when given; the return value is always a view of exactly raw.length bytes.
 */
export function unpermuteRopeRows(raw: Uint8Array, type: number, K: number, rows: number, nHeads: number, out?: Uint8Array): Uint8Array {
  const rb = rowBytes(type, K), hd = rows / nHeads;
  if (!Number.isInteger(hd) || hd % 2) throw Error(`gguf: ${rows} rows do not split into ${nHeads} even heads`);
  if (raw.length !== rows * rb) throw Error(`gguf: ${raw.length} B is not ${rows} rows of ${rb} B`);
  if (out && out.length < raw.length) throw Error(`gguf: unpermute scratch is ${out.length} B, need ${raw.length}`);
  out = out ? out.subarray(0, raw.length) : new Uint8Array(raw.length);
  const half = hd / 2;
  for (let h = 0; h < nHeads; h++) for (let i = 0; i < hd; i++) {
    const hf = h * hd + i;                        // Hugging Face row
    const t = i % half, hh = i >= half ? 1 : 0;   // position in the head: pair index and which half
    const gg = h * hd + 2 * t + hh;               // GGUF row
    out.set(raw.subarray(gg * rb, (gg + 1) * rb), hf * rb);
  }
  return out;
}

/** The tensor names one dense layer needs, and which are optional. */
export function denseLayerTensors(file: GgufFile, i: number): { qkv: string[]; fusedQkv: boolean; gate: string | null; up: string; fusedGateUp: boolean } {
  const p = `blk.${i}.`;
  const fusedQkv = file.tensors.has(p + 'attn_qkv.weight');
  const hasGate = file.tensors.has(p + 'ffn_gate.weight');
  return { qkv: fusedQkv ? [p + 'attn_qkv.weight'] : [p + 'attn_q.weight', p + 'attn_k.weight', p + 'attn_v.weight'], fusedQkv, gate: hasGate ? p + 'ffn_gate.weight' : null, up: p + 'ffn_up.weight', fusedGateUp: !hasGate };
}

