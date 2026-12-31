// SPDX-License-Identifier: Apache-2.0
// The engine's BpeTokenizer built straight from GGUF metadata (tokenizer.ggml.*): no tokenizer.json, no extra files.
// Byte-level BPE only (`tokenizer.ggml.model` = gpt2): Qwen2 / Qwen3, Llama 3.x, SmolLM2 / SmolLM3, Phi-4-mini (gpt-4o pre-tokenizer).
// SentencePiece ('llama' model: Phi-3-mini, Llama 2) is not implemented and is refused with a clear error.
// Chat prompts come from the model's own chat_template through the engine's existing template styles.
import { BpeTokenizer, chatStyleOf } from '../tokenizer';
import type { GgufFile } from './reader';

const CONTRACTIONS = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";
const QWEN2 = `${CONTRACTIONS}|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+`;
// Qwen3.5's own split (tokenizer.json of Qwen/Qwen3.5-* and occ-ai/OCC-4B, llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35): Qwen2's with combining marks (\p{M})
// inside words. Qwen2's \p{L}+ cuts a Hindi, Thai, Bengali or pointed Arabic word at every vowel sign, so the model reads ids it never trained on.
const QWEN35 = `${CONTRACTIONS}|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+`;
const LLAMA3 = `${CONTRACTIONS}|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+`;
const GPT4O = `[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+${CONTRACTIONS}?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*${CONTRACTIONS}?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+`;

/** tokenizer.ggml.pre -> the pre-tokenizer sequence of the matching tokenizer.json. */
export function preTokenizerFor(pre: string): { type: string; pretokenizers?: unknown[]; pattern?: unknown; use_regex?: boolean; add_prefix_space?: boolean } {
  const byte = { type: 'ByteLevel', add_prefix_space: false, use_regex: false };
  const split = (re: string) => ({ type: 'Sequence', pretokenizers: [{ type: 'Split', pattern: { Regex: re }, behavior: 'Isolated' }, byte] });
  switch (pre) {
    case 'qwen2': case 'deepseek-r1-qwen': return split(QWEN2);
    case 'qwen35': return split(QWEN35);
    case 'llama-bpe': case 'llama3': case 'lfm2': return split(LLAMA3); // lfm2 is LFM2 and LFM3: llama.cpp maps it to the Llama 3 split
    case 'gpt-4o': case 'smaug-bpe': return split(GPT4O);
    // SmolLM2: individual digits, then the GPT-2 split (the model's tokenizer.json: Digits + ByteLevel use_regex).
    case 'smollm': return { type: 'Sequence', pretokenizers: [{ type: 'Digits', individual_digits: true }, { type: 'ByteLevel', add_prefix_space: false, use_regex: true }] };
    case 'gpt-2': case 'default': case '': return { type: 'ByteLevel', add_prefix_space: false, use_regex: true };
    default: throw Error(`gguf tokenizer: pre-tokenizer '${pre}' is not supported (qwen2, qwen35, llama-bpe, lfm2, gpt-4o, smollm, gpt-2)`);
  }
}

export function ggufTokenizer(file: GgufFile): BpeTokenizer {
  const kv = file.kv;
  const model = String(kv.get('tokenizer.ggml.model') ?? '');
  if (model !== 'gpt2') throw Error(`gguf tokenizer: model '${model}' is not byte-level BPE; only gpt2-style vocabularies are supported (Phi-3-mini and Llama 2 use SentencePiece)`);
  const tokens = kv.get('tokenizer.ggml.tokens');
  const merges = kv.get('tokenizer.ggml.merges');
  if (!Array.isArray(tokens) || !Array.isArray(merges)) throw Error('gguf tokenizer: tokenizer.ggml.tokens / merges are missing');
  const types = kv.get('tokenizer.ggml.token_type');
  const toks = tokens as string[];
  const added: { id: number; content: string; special: boolean }[] = [];
  if (Array.isArray(types)) {
    for (let i = 0; i < toks.length; i++) {
      const ty = types[i] as number;
      if (ty === 3 || ty === 4) added.push({ id: i, content: toks[i], special: ty === 3 });
    }
  }
  const pre = String(kv.get('tokenizer.ggml.pre') ?? '');
  // Qwen3.5's tokenizer.json composes text first (NFC): a decomposed Vietnamese or Korean syllable, or a one code point nukta letter (U+095B), is another id sequence without it.
  const json = { added_tokens: added, normalizer: pre === 'qwen35' ? { type: 'NFC' } : null, pre_tokenizer: preTokenizerFor(pre), model: { type: 'BPE', tokens: toks, merges: merges as string[] } };
  const eos = new Set<number>();
  for (const k of ['tokenizer.ggml.eos_token_id', 'tokenizer.ggml.eot_token_id', 'tokenizer.ggml.eom_token_id']) { const e = kv.get(k); if (typeof e === 'number') eos.add(e); }
  for (const t of ['<|im_end|>', '<|endoftext|>', '<|eot_id|>', '<|end|>']) { const a = added.find((x) => x.content === t); if (a) eos.add(a.id); }
  const tok = new BpeTokenizer(json as never, [...eos]);
  const bos = kv.get('tokenizer.ggml.bos_token_id');
  if (typeof bos === 'number') tok.bosId = bos;
  tok.addBos = kv.get('tokenizer.ggml.add_bos_token') === true && tok.bosId !== undefined;
  const tpl = kv.get('tokenizer.chat_template');
  // An unknown chat_template must not stop the model from loading: raw prompts and generateIds() never use it. The style falls back to plain
  // ChatML and the reason is kept on the tokenizer for callers that format chats.
  tok.style = { kind: 'chatml', defaultSystem: null };
  if (typeof tpl === 'string') {
    try { tok.style = chatStyleOf(tpl); } catch (err) { tok.styleFallback = String((err as Error).message ?? err); }
  }
  return tok;
}
