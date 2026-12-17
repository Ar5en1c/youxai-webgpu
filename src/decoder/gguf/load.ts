// SPDX-License-Identifier: Apache-2.0
// CPU side of loadGguf: open a GGUF (URL, bytes, Blob / File), read its header, build the ModelConfig and the tokenizer, and hand the
// engine a tensor reader. No GPU here, so it runs (and is tested) in Node.
import type { ModelConfig } from '../config';
import type { BpeTokenizer } from '../tokenizer';
import { parseGguf, toByteSource, rowBytes, type ByteSource, type GgufFile, type GgufSource, type GgufTensorInfo } from './reader';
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
  /** Raw bytes of one tensor exactly as the file stores them. */
  readRaw(t: GgufTensorInfo): Promise<Uint8Array>;
  /** A small tensor (norm weights, rope factors) as f32, whatever its stored type. */
  readF32(name: string): Promise<Float32Array>;
}

/** Reads up to 32 MiB per request so a big tensor never needs one huge Range reply. */
const READ_CHUNK = 32 << 20;

export async function loadGgufModel(source: GgufSource, o: GgufLoadOptions = {}): Promise<GgufModel> {
  const src = toByteSource(source, { fetch: o.fetch });
  const file = await parseGguf(src);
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
  const readF32 = async (name: string): Promise<Float32Array> => {
    const t = file.tensors.get(name);
    if (!t) throw Error(`gguf: tensor ${name} is missing`);
    const n = t.ne.reduce((a, b) => a * b, 1);
    return dequantTensor(t.type, await readRaw(t), n);
  };
  const { cfg, info } = await ggufToConfig(file, readF32);
  const tok = ggufTokenizer(file);
  return { file, src, cfg, tok, hadamard: readHadamardMeta(file.kv), info: { ...info, fileLabel: src.label, headerBytes: file.headerBytesFetched }, readRaw, readF32 };
}

/**
 * Undo llama.cpp's RoPE row permutation of `attn_q` / `attn_k` for the `llama` architecture (convert_hf_to_gguf.py permute()): GGUF row
 * 2t + h of a head holds Hugging Face row h * (headDim / 2) + t. The engine rotates half-split (Hugging Face) pairs, so the rows are put
 * back. Rows are independent quantized runs, so this moves whole rows of bytes and is exact.
 */
export function unpermuteRopeRows(raw: Uint8Array, type: number, K: number, rows: number, nHeads: number): Uint8Array {
  const rb = rowBytes(type, K), hd = rows / nHeads;
  if (!Number.isInteger(hd) || hd % 2) throw Error(`gguf: ${rows} rows do not split into ${nHeads} even heads`);
  const out = new Uint8Array(raw.length), half = hd / 2;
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

