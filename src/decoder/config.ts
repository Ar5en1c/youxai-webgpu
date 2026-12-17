// SPDX-License-Identifier: Apache-2.0
// Model config for Llama-style decoders, read from the HF config.json. Everything the forward pass
// needs comes from here; nothing in the engine is pinned to one model's sizes.
//
// Families: Qwen3 (QK-norm), SmolLM2 / Llama 3.2 (llama3 rope_scaling), Phi-3 / Phi-4-mini (fused
// projections in the export, partial rotary, longrope), SmolLM3 (NoPE layers), Qwen3.5 text (`qwen3_5_text`: 18 Gated
// DeltaNet layers + 6 gated full-attention layers, head_dim 256, partial rotary 0.25; the hybrid block below).
/** Qwen3.5's layer mix and DeltaNet geometry (kernels/deltanet.ts, kernels/attn256.ts). Absent for every other family. */
export interface HybridConfig {
  /** Per layer: a Gated DeltaNet (`linear_attention`) layer or a gated full-attention layer. */
  layerTypes: ('delta' | 'attn')[];
  /** DeltaNet key / value heads (equal; head dims are 128). */
  deltaHeads: number;
  /** DeltaNet key heads when fewer than the value heads (Qwen3.5-4B: 16 key, 32 value; value head h reads key head h % keyHeads). Absent = equal. */
  keyHeads?: number;
  /** Depthwise conv kernel of the DeltaNet's q/k/v stream. */
  convKernel: number;
  /** Full-attention layers carry an output gate (q_proj emits [q | gate] per head). */
  attnOutputGate: boolean;
}

export interface ModelConfig {
  family: string;
  hidden: number;
  intermediate: number;
  layers: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  vocab: number;
  ropeTheta: number;
  eps: number;
  qkNorm: boolean;
  tied: boolean;
  /** Rotated dims per head (partial_rotary_factor * headDim); the rest pass through. */
  rotaryDim: number;
  /** RoPE inverse frequencies (rotaryDim / 2), f32 as transformers computes them, scaling applied. */
  invFreq: Float32Array;
  /** cos/sin multiplier (longrope's attention factor; 1 otherwise). */
  ropeScale: number;
  /** Per layer: true when the layer applies RoPE (SmolLM3's NoPE layers are false). */
  ropeLayers: boolean[];
  /** Context length past which the rope table is not exact (longrope switches factors there). */
  ropeExactUpTo: number;
  /** Set for `qwen3_5_text` only. */
  hybrid?: HybridConfig;
  /** Hadamard block size of a rotation-folded GGUF (ternary Bonsai-2, `prism.hadamard.block_size`); absent for every other model. */
  rotBlock?: number;
}

const f = Math.fround;

/** transformers' rope init functions (modeling_rope_utils), in f32 step by step. */
function ropeInit(t: any, rotaryDim: number): { inv: Float32Array; scale: number; exactUpTo: number } {
  const base = t.rope_theta ?? t.rope_parameters?.rope_theta ?? 10000;
  const rs = t.rope_scaling ?? t.rope_parameters ?? null;
  const type = rs ? (rs.rope_type ?? rs.type ?? 'default') : 'default';
  const half = rotaryDim / 2;
  const plain = Array.from({ length: half }, (_, i) => f(Math.pow(base, f(f(2 * i) / rotaryDim))));
  if (type === 'default') return { inv: Float32Array.from(plain, p => f(1 / p)), scale: 1, exactUpTo: Infinity };
  if (type === 'llama3') {
    const factor = rs.factor, lo = rs.low_freq_factor, hi = rs.high_freq_factor, old = rs.original_max_position_embeddings;
    const loWave = old / lo, hiWave = old / hi;
    const inv = Float32Array.from(plain, p => {
      const fq = f(1 / p);
      // torch evaluates scalar / tensor as reciprocal(tensor) * scalar.
      const wave = f(f(1 / fq) * f(2 * Math.PI));
      let v = wave > loWave ? f(fq / factor) : fq;
      const smooth = f(f(f(f(1 / wave) * old) - lo) / (hi - lo));
      const smoothed = f(f(f(f(1 - smooth) * v) / factor) + f(smooth * v));
      if (!(wave < hiWave) && !(wave > loWave)) v = smoothed;
      return v;
    });
    return { inv, scale: 1, exactUpTo: Infinity };
  }
  if (type === 'longrope') {
    const orig = t.original_max_position_embeddings ?? rs.original_max_position_embeddings;
    let factor = rs.factor;
    if (t.original_max_position_embeddings) factor = t.max_position_embeddings / t.original_max_position_embeddings;
    let att = rs.attention_factor;
    if (att == null) att = factor <= 1 ? 1 : Math.sqrt(1 + Math.log(factor) / Math.log(orig));
    // Prompts up to the original context use the short factors; transformers switches every position to
    // the long factors past it, which a fixed table cannot do, so the engine is exact only up to `orig`.
    const ext: number[] = rs.short_factor;
    if (ext.length !== half) throw Error('config: longrope factor length ' + ext.length);
    return { inv: Float32Array.from(plain, (p, i) => f(1 / f(f(ext[i]) * p))), scale: f(att), exactUpTo: orig };
  }
  throw Error('config: rope_scaling ' + JSON.stringify(rs) + ' is not supported yet');
}

export function readConfig(c: any): ModelConfig {
  const t = c.text_config ?? c;
  const arch: string = (t.architectures ?? c.architectures ?? [''])[0] ?? '';
  const family = t.model_type ?? arch;
  const heads = t.num_attention_heads;
  const headDim = t.head_dim ?? t.hidden_size / heads;
  const isQwen35 = family === 'qwen3_5_text';
  // Qwen3.5 keeps partial_rotary_factor (and rope_theta) inside rope_parameters; every other family reads the top level only.
  const rotaryDim = Math.floor(headDim * (t.partial_rotary_factor ?? (isQwen35 ? t.rope_parameters?.partial_rotary_factor : undefined) ?? 1));
  const rope = ropeInit(t, rotaryDim);
  const layers = t.num_hidden_layers;
  const noRope: number[] | undefined = t.no_rope_layers;
  const cfg: ModelConfig = {
    family,
    hidden: t.hidden_size,
    intermediate: t.intermediate_size,
    layers,
    heads,
    kvHeads: t.num_key_value_heads ?? heads,
    headDim,
    vocab: t.vocab_size,
    ropeTheta: t.rope_theta ?? t.rope_parameters?.rope_theta ?? 10000,
    eps: t.rms_norm_eps ?? 1e-6,
    qkNorm: /qwen3/i.test(family),
    tied: t.tie_word_embeddings ?? false,
    rotaryDim,
    invFreq: rope.inv,
    ropeScale: rope.scale,
    // SmolLM3: no_rope_layers[i] is 1 when layer i uses RoPE.
    ropeLayers: Array.from({ length: layers }, (_, i) => (noRope ? !!noRope[i] : true)),
    ropeExactUpTo: rope.exactUpTo,
  };
  if (isQwen35) {
    const types: string[] = t.layer_types ?? [];
    if (types.length !== layers || types.some((x) => x !== 'linear_attention' && x !== 'full_attention')) throw Error('config: qwen3_5_text needs layer_types of linear_attention / full_attention for every layer');
    if (t.linear_key_head_dim !== 128 || t.linear_value_head_dim !== 128) throw Error('config: the DeltaNet kernels take head_dim 128');
    // Key heads may be fewer than value heads (Qwen3.5-4B: 16 and 32); the value heads are a whole multiple of the key heads and read them in tiled order.
    if (!(t.linear_num_key_heads >= 1) || !(t.linear_num_value_heads >= t.linear_num_key_heads) || t.linear_num_value_heads % t.linear_num_key_heads !== 0) throw Error('config: the DeltaNet value head count must be a whole multiple of the key head count');
    if (t.linear_conv_kernel_dim !== 4) throw Error('config: the DeltaNet kernels take conv kernel 4');
    if (t.attn_output_gate !== true) throw Error('config: qwen3_5_text without attn_output_gate is not supported');
    if (headDim !== 256 || heads / cfg.kvHeads !== 4) throw Error('config: the gated attention kernels take head_dim 256 with 4 query heads per KV head');
    if (rotaryDim !== 64) throw Error('config: the gated attention kernels take 64 rotary dims, got ' + rotaryDim);
    cfg.hybrid = { layerTypes: types.map((x) => (x === 'linear_attention' ? 'delta' : 'attn')), deltaHeads: t.linear_num_value_heads, ...(t.linear_num_key_heads !== t.linear_num_value_heads ? { keyHeads: t.linear_num_key_heads } : {}), convKernel: 4, attnOutputGate: true };
  }
  if (t.hidden_act && t.hidden_act !== 'silu') throw Error('config: hidden_act ' + t.hidden_act);
  if (t.attention_bias) throw Error('config: attention bias is not supported');
  if (t.use_sliding_window) throw Error('config: sliding window is not supported');
  if (cfg.heads % cfg.kvHeads) throw Error('config: heads not a multiple of kv heads');
  if (cfg.headDim !== 128 && cfg.headDim !== 64 && !cfg.hybrid) throw Error('config: the attention kernels take head_dim 64 or 128');
  if (rotaryDim % 2 || rotaryDim > headDim) throw Error('config: rotary dim ' + rotaryDim);
  if (cfg.hidden % 32 || cfg.intermediate % 32) throw Error('config: widths must be multiples of 32');
  return cfg;
}
