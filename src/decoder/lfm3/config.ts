// SPDX-License-Identifier: Apache-2.0
// Liquid LFM3 (GGUF architecture `lfm3`): gated short convolution layers mixed with gated, QK-normed GQA layers that are either full attention or a
// sliding window, sandwich RMS norms, SwiGLU. LFM3-Omni's text trunk and the d1 decision model (`lfm3.attention.causal = false`) share this graph.
import type { GgufFile, GgufValue } from '../gguf/reader';

export type Lfm3LayerKind = 'conv' | 'global' | 'window';
export interface Lfm3Config {
  hidden: number; intermediate: number; vocab: number; eps: number;
  heads: number; kvHeads: number; headDim: number;
  /** A layer without KV heads is a short convolution; `sliding_window_pattern` splits the rest. */
  layers: Lfm3LayerKind[];
  /** Tokens a window layer sees, itself included. */
  window: number;
  /** Causal depthwise kernel width of the short convolution (7): it keeps the last convKernel - 1 gated inputs as state. */
  convKernel: number;
  /** RoPE inverse frequencies of the full attention layers (rope_freqs.weight applied) and of the window layers (their own base, no factors). */
  invFreqGlobal: Float32Array; invFreqWindow: Float32Array;
  tied: boolean;
  /** Both a post operator norm and a post feed-forward norm (LFM3's sandwich norms), or neither. */
  postNorms: boolean;
  /**
   * Set for a decision model (d1): the full attention layers read the prompt both ways, the window and convolution layers stay causal, and the answer
   * is the softmax of the label logits at the last token divided by `temperature`. Nothing is generated and no state carries over.
   */
  decision: { type: string; temperature: Record<string, number> } | null;
  contextLength: number; name: string;
}

const f = Math.fround;
export async function readLfm3Config(file: GgufFile, readF32: (name: string) => Promise<Float32Array>): Promise<Lfm3Config> {
  const kv = file.kv, arch = String(kv.get('general.architecture') ?? '');
  if (arch !== 'lfm3') throw Error(`lfm3: this file is '${arch}'`);
  const A = (k: string): GgufValue | undefined => kv.get('lfm3.' + k);
  const need = (k: string): number => { const v = A(k); if (typeof v !== 'number') throw Error(`lfm3: lfm3.${k} is missing`); return v; };
  const n = need('block_count'), hidden = need('embedding_length'), heads = need('attention.head_count');
  const kvh = A('attention.head_count_kv'), pat = A('attention.sliding_window_pattern');
  if (!Array.isArray(kvh) || kvh.length !== n) throw Error('lfm3: attention.head_count_kv must list every layer');
  if (!Array.isArray(pat) || pat.length !== n) throw Error('lfm3: attention.sliding_window_pattern must list every layer');
  const layers = kvh.map((h, i): Lfm3LayerKind => (h === 0 ? 'conv' : pat[i] ? 'window' : 'global'));
  const kinds = new Set(kvh.filter((h) => h !== 0));
  if (kinds.size !== 1) throw Error('lfm3: every attention layer must have the same number of KV heads');
  const kvHeads = [...kinds][0] as number, headDim = typeof A('attention.key_length') === 'number' ? need('attention.key_length') : hidden / heads;
  const emb = file.tensors.get('token_embd.weight');
  if (!emb) throw Error('lfm3: token_embd.weight is missing');
  const rot = (A('rope.dimension_count') as number | undefined) ?? headDim, half = headDim / 2;
  if (rot !== headDim) throw Error('lfm3: partial rotary is not supported');
  if (headDim !== 128 || heads !== 4 * kvHeads || heads * headDim !== hidden) throw Error(`lfm3: the attention kernels take head_dim 128 with 4 query heads per KV head, got ${headDim}, ${heads}, ${kvHeads}`);
  if (hidden % 32 || need('feed_forward_length') % 32) throw Error('lfm3: widths must be multiples of 32');
  const inv = (base: number) => Float32Array.from({ length: half }, (_, i) => f(1 / f(Math.pow(base, f(f(2 * i) / headDim)))));
  const g = inv(need('rope.freq_base'));
  if (file.tensors.has('rope_freqs.weight')) {
    const fac = await readF32('rope_freqs.weight');
    if (fac.length !== half) throw Error(`lfm3: rope_freqs.weight has ${fac.length} factors, a head rotates ${half} pairs`);
    fac.forEach((v, i) => { g[i] = f(g[i] / v); });
  }
  const post = file.tensors.has('blk.0.post_attention_norm.weight');
  if (post !== file.tensors.has('blk.0.post_ffw_norm.weight')) throw Error('lfm3: both post norms or neither');
  const temperature: Record<string, number> = {};
  for (const [k, v] of kv) { const m = /^lfm3\.decision\.temperature\.(.+)$/.exec(k); if (m && typeof v === 'number') temperature[m[1]] = v; }
  return {
    hidden, intermediate: need('feed_forward_length'), vocab: emb.ne[1], eps: need('attention.layer_norm_rms_epsilon'), heads, kvHeads, headDim, layers,
    window: need('attention.sliding_window'), convKernel: need('shortconv.l_cache'), invFreqGlobal: g, invFreqWindow: inv(need('rope.freq_base_swa')),
    tied: !file.tensors.has('output.weight'), postNorms: post, contextLength: need('context_length'), name: String(kv.get('general.name') ?? ''),
    decision: A('attention.causal') === false ? { type: String(A('decision.type') ?? ''), temperature } : null,
  };
}
