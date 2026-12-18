// SPDX-License-Identifier: Apache-2.0
// GGUF metadata -> the engine's ModelConfig. Builds the Hugging Face style config the existing `readConfig` understands (so every
// validity rule and the rope table maths stay in one place), then applies the pieces GGUF keeps in tensors instead of metadata:
// `rope_freqs.weight` (llama3 scaling factors) and `rope_factors_short.weight` (Phi longrope).
//
// Dense architectures: llama (Llama 3.x, SmolLM2), qwen2 (Qwen2.5, with its q / k / v bias tensors), qwen3, phi3 (Phi-3 / Phi-4-mini), smollm3.
// Hybrid: qwen35 (Qwen3.5 0.8B / 2B) maps its metadata to ModelConfig.hybrid; the weight loader wires its ssm_* / gated attention tensors (Qwen3Engine.loadGgufHybridLayers).
import { readConfig, type ModelConfig } from '../config';
import type { GgufFile, GgufValue } from './reader';
import { gpuQuant } from './dequant';
import { readHadamardMeta } from './hadamard';

export const GGUF_DENSE_ARCHS = ['llama', 'qwen2', 'qwen3', 'phi3', 'smollm3'] as const;
export const GGUF_HYBRID_ARCHS = ['qwen35'] as const;

const MODEL_TYPE: Record<string, string> = { llama: 'llama', qwen2: 'qwen2', qwen3: 'qwen3', phi3: 'phi3', smollm3: 'smollm3', qwen35: 'qwen3_5_text' };
const f = Math.fround;

export interface GgufModelInfo {
  arch: string;
  name: string;
  contextLength: number;
  /** Tensor count per ggml weight type name. */
  quantTypes: Record<string, number>;
  /** Total tensor bytes in the file. */
  tensorBytes: number;
  /**
   * `{arch}.nextn_predict_layers`: Qwen3.5's native MTP layers stored after the trunk (blk.{layers} ..), 0 when the file has none. `block_count`
   * counts them, so the trunk config built here runs block_count - nextnLayers layers; the engine loads the MTP layer as its drafter.
   */
  nextnLayers: number;
}

const num = (v: GgufValue | undefined): number | undefined => (typeof v === 'number' ? v : Array.isArray(v) && typeof v[0] === 'number' ? (v[0] as number) : undefined);

export async function ggufToConfig(file: GgufFile, readF32: (name: string) => Promise<Float32Array>): Promise<{ cfg: ModelConfig; info: GgufModelInfo; hf: Record<string, unknown> }> {
  const kv = file.kv;
  const arch = String(kv.get('general.architecture') ?? '');
  const modelType = MODEL_TYPE[arch];
  if (!modelType) throw Error(`gguf: architecture '${arch}' is not supported (dense: ${GGUF_DENSE_ARCHS.join(', ')}; hybrid metadata: ${GGUF_HYBRID_ARCHS.join(', ')})`);
  const A = (k: string): GgufValue | undefined => kv.get(`${arch}.${k}`);
  const need = (k: string): number => {
    const v = num(A(k));
    if (v === undefined) throw Error(`gguf: ${arch}.${k} is missing`);
    return v;
  };
  // block_count includes the native MTP (nextn) layers that follow the trunk: the trunk is the first block_count - nextn_predict_layers blocks.
  const nextnLayers = num(A('nextn_predict_layers')) ?? 0;
  const blocks = need('block_count');
  if (!(Number.isInteger(nextnLayers) && nextnLayers >= 0 && nextnLayers < blocks)) throw Error(`gguf: ${arch}.nextn_predict_layers ${nextnLayers} does not fit block_count ${blocks}`);
  if (nextnLayers > 0 && arch !== 'qwen35') throw Error(`gguf: nextn (MTP) layers are wired for qwen35 only, not '${arch}'`);
  const hidden = need('embedding_length'), layers = blocks - nextnLayers, heads = need('attention.head_count');
  const kvHeads = num(A('attention.head_count_kv')) ?? heads;
  const headDim = num(A('attention.key_length')) ?? hidden / heads;
  const theta = num(A('rope.freq_base')) ?? 10000;
  const rotDim = num(A('rope.dimension_count')) ?? headDim;
  const emb = file.tensors.get('token_embd.weight');
  if (!emb) throw Error('gguf: token_embd.weight is missing');
  const vocab = emb.ne[1];
  const hf: Record<string, unknown> = {
    model_type: modelType, hidden_size: hidden, intermediate_size: need('feed_forward_length'), num_hidden_layers: layers,
    num_attention_heads: heads, num_key_value_heads: kvHeads, head_dim: headDim, vocab_size: vocab, rope_theta: theta,
    rms_norm_eps: num(A('attention.layer_norm_rms_epsilon')) ?? 1e-5, tie_word_embeddings: !file.tensors.has('output.weight'),
    partial_rotary_factor: rotDim / headDim, hidden_act: 'silu',
  };
  if (arch === 'smollm3') {
    const step = num(A('no_rope_layer_step')) ?? 4;
    hf.no_rope_layers = Array.from({ length: layers }, (_, i) => ((i + 1) % step !== 0 ? 1 : 0));
  }
  if (arch === 'qwen35') {
    const interval = num(A('full_attention_interval')) ?? 4;
    hf.layer_types = Array.from({ length: layers }, (_, i) => ((i + 1) % interval === 0 ? 'full_attention' : 'linear_attention'));
    const inner = need('ssm.inner_size'), rank = need('ssm.time_step_rank');
    hf.linear_key_head_dim = need('ssm.state_size');
    hf.linear_value_head_dim = inner / rank;
    hf.linear_num_key_heads = need('ssm.group_count');
    hf.linear_num_value_heads = rank;
    hf.linear_conv_kernel_dim = need('ssm.conv_kernel');
    hf.attn_output_gate = true;
    hf.rope_parameters = { partial_rotary_factor: rotDim / headDim, rope_theta: theta };
    delete hf.partial_rotary_factor;
  }
  const scalingType = String(A('rope.scaling.type') ?? 'none');
  const cfg = readConfig(hf);
  // Hadamard-folded weights (ternary Bonsai-2): validated here so a bad file fails before any weight is read; the engine reads the signs from the same KV.
  const had = readHadamardMeta(kv);
  if (had) {
    if (arch !== 'qwen35') throw Error(`gguf: prism.hadamard is only wired for the qwen35 hybrid, not '${arch}'`);
    if (hidden % had.blockSize !== 0) throw Error(`gguf: prism.hadamard block size ${had.blockSize} does not divide the hidden size ${hidden}`);
    cfg.rotBlock = had.blockSize;
  }
  const half = cfg.rotaryDim / 2;
  const ff = file.tensors.get('rope_freqs.weight');
  const short = file.tensors.get('rope_factors_short.weight');
  if (ff) {
    const fac = await readF32('rope_freqs.weight');
    if (fac.length !== half) throw Error(`gguf: rope_freqs.weight has ${fac.length} factors, the model rotates ${half} pairs`);
    cfg.invFreq = Float32Array.from(cfg.invFreq, (v, i) => f(v / fac[i]));
  } else if (short) {
    const ext = await readF32('rope_factors_short.weight');
    if (ext.length !== half) throw Error(`gguf: rope_factors_short.weight has ${ext.length} factors, the model rotates ${half} pairs`);
    cfg.invFreq = Float32Array.from(ext, (e, i) => f(1 / f(f(e) * f(Math.pow(theta, f(f(2 * i) / cfg.rotaryDim))))));
    const ctx = num(A('context_length')) ?? 0, orig = num(A('rope.scaling.original_context_length')) ?? ctx;
    const factor = orig > 0 ? ctx / orig : 1;
    const attn = num(A('rope.scaling.attn_factor'));
    cfg.ropeScale = f(attn ?? (factor <= 1 ? 1 : Math.sqrt(1 + Math.log(factor) / Math.log(orig))));
    cfg.ropeExactUpTo = orig > 0 ? orig : Infinity;
  } else if (scalingType === 'yarn') {
    // llama.cpp ggml_rope_yarn (static YaRN, applied at every position): per rotated pair i the angle is blended between the interpolated
    // (freq_scale = 1 / factor) and the original frequency by a linear ramp over the correction dims [floor(dim(32)), ceil(dim(1))], and cos / sin
    // are multiplied by mscale = attn_factor * (1 + 0.1 ln(factor)). Defaults as llama.cpp: ext_factor 1, beta_fast 32, beta_slow 1, attn_factor 1.
    const factor = num(A('rope.scaling.factor')) ?? 1;
    const orig = num(A('rope.scaling.original_context_length')) ?? num(A('context_length')) ?? 0;
    if (!(factor >= 1) || !(orig > 0)) throw Error(`gguf: yarn rope scaling needs factor >= 1 and original_context_length (got ${factor}, ${orig})`);
    const betaFast = num(A('rope.scaling.beta_fast')) ?? 32;
    const betaSlow = num(A('rope.scaling.beta_slow')) ?? 1;
    const extFactor = num(A('rope.scaling.ext_factor')) ?? 1;
    const nDims = cfg.rotaryDim, corrDim = (beta: number) => (nDims * Math.log(orig / (beta * 2 * Math.PI))) / (2 * Math.log(theta));
    const low = Math.max(0, Math.floor(corrDim(betaFast))), high = Math.min(nDims - 1, Math.ceil(corrDim(betaSlow)));
    const freqScale = 1 / factor;
    cfg.invFreq = Float32Array.from(cfg.invFreq, (v, i) => {
      const ramp = (1 - Math.min(1, Math.max(0, (i - low) / Math.max(0.001, high - low)))) * extFactor;
      return f(v * (freqScale * (1 - ramp) + ramp));
    });
    cfg.ropeScale = f((num(A('rope.scaling.attn_factor')) ?? 1) * (1 + 0.1 * extFactor * Math.log(factor)));
  } else if (scalingType === 'linear') {
    const factor = num(A('rope.scaling.factor')) ?? 1;
    cfg.invFreq = Float32Array.from(cfg.invFreq, (v) => f(v / factor));
  }
  const quantTypes: Record<string, number> = {};
  let tensorBytes = 0;
  for (const t of file.tensors.values()) {
    if (!/\.weight$/.test(t.name) || t.ne.length < 2) continue;
    let nm: string;
    try { nm = gpuQuant(t.type).name; } catch { nm = `type${t.type}`; }
    quantTypes[nm] = (quantTypes[nm] ?? 0) + 1;
    tensorBytes += t.byteLength;
  }
  return { cfg, hf, info: { arch, name: String(kv.get('general.name') ?? ''), contextLength: num(A('context_length')) ?? 0, quantTypes, tensorBytes, nextnLayers } };
}
