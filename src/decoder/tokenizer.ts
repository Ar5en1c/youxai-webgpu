// SPDX-License-Identifier: Apache-2.0
// Byte-level BPE tokenizer (GPT-2 / Qwen2 / Llama 3 family) read from a Hugging Face tokenizer.json,
// plus the ChatML prompt Qwen3's chat template renders for string messages with thinking off.
// Written from the tokenizers JSON format and the model's own tokenizer files; checked id for id
// against transformers on the correctness prompts (dev/check.ts).

import { KNOWN_CONTROL_STRINGS, makeControlEscaper } from '../tokenizer';

export interface ChatMessage { role: 'system' | 'user' | 'assistant'; content: string }

export interface ChatOptions {
  /**
   * Neutralize control and added token strings (`<|im_end|>`, `<|eot_id|>`, `<|start_header_id|>`,
   * `<tool_call>`, ...) inside `user` message content, so untrusted text cannot end its own turn or
   * open a system one. Each match gets a zero width space after its first character, which makes
   * the tokenizer read it as ordinary text. Default false: every prompt id stays exactly as before.
   */
  escapeSpecialTokens?: boolean;
}

interface TokenizerJson {
  added_tokens: { id: number; content: string; special: boolean }[];
  normalizer: { type: string } | null;
  pre_tokenizer: { type: string; pretokenizers?: any[]; pattern?: any };
  model: { type: string; vocab?: Record<string, number>; tokens?: string[]; merges: (string | [string, string])[] };
}

function bytesToUnicode(): string[] {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const out = new Array<string>(256);
  bs.forEach((b, i) => { out[b] = String.fromCodePoint(cs[i]); });
  return out;
}

/** GPT-2's split, used by ByteLevel when its use_regex is on. */
const GPT2_SPLIT = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

export type ChatStyle = { kind: 'qwen3' } | { kind: 'qwen35' } | { kind: 'chatml'; defaultSystem: string | null } | { kind: 'llama3'; knowledge: string | null } | { kind: 'phi' } | { kind: 'smollm3'; knowledge: string } | { kind: 'lfm3' };

/** The date Llama 3.x templates print when no strftime_now is given (the dumps pass it explicitly). */
export const LLAMA_DATE = '26 Jul 2024';

/** Read the chat style off the model's own chat_template (string messages only). */
export function chatStyleOf(template: string | undefined): ChatStyle {
  const t = template ?? '';
  // SmolLM3: a metadata system turn (no <|im_end|> when there are no tools), thinking off.
  if (t.includes('<|im_start|>') && t.includes('Reasoning Mode')) {
    const m = /Knowledge Cutoff Date: ([^\\"\n]*)/.exec(t);
    return { kind: 'smollm3', knowledge: m ? m[1] : '' };
  }
  // LFM3: BOS, plain ChatML turns, and an empty <think></think> on one line in front of every reply when thinking is off.
  if (t.includes('<|im_start|>') && t.includes('bos_token') && t.includes('<think></think>')) return { kind: 'lfm3' };
  // Qwen3.5 renders every message through render_content(...)|trim and prefills an empty think block when thinking is off.
  if (t.includes('<|im_start|>') && t.includes('enable_thinking') && t.includes('render_content')) return { kind: 'qwen35' };
  if (t.includes('<|im_start|>') && t.includes('enable_thinking')) return { kind: 'qwen3' };
  if (t.includes('<|im_start|>')) {
    const m = /<\|im_start\|>system\n([^<'"]*)<\|im_end\|>/.exec(t);
    return { kind: 'chatml', defaultSystem: m ? m[1] : null };
  }
  // Phi-3 / Phi-4-mini: <|role|>content<|end|> ... <|assistant|>, no BOS.
  if (t.includes("'<|' + message['role'] + '|>'") && t.includes('<|end|>')) return { kind: 'phi' };
  if (t.includes('<|start_header_id|>')) {
    // Llama 3.1+ always renders a system turn with the knowledge cutoff and the date.
    const m = /Cutting Knowledge Date: ([^\\"\n]*)/.exec(t);
    return { kind: 'llama3', knowledge: m ? m[1] : null };
  }
  throw Error('tokenizer: unknown chat template');
}

/** The HF regex with its (?i:...) group spelled out, so it compiles everywhere. */
function splitRegex(pattern: string): RegExp {
  // Wrapped in a group of its own: o200k-style patterns quantify it, as in (?i:'s|...)?.
  const p = pattern.replaceAll("(?i:'s|'t|'re|'ve|'m|'ll|'d)", "(?:'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD]))");
  if (p.includes('(?i:')) throw Error('tokenizer: unsupported inline flag in ' + pattern);
  return new RegExp(p, 'gu');
}

export class BpeTokenizer {
  readonly vocab: Map<string, number>;
  readonly idToToken: string[];
  readonly ranks = new Map<string, number>();
  readonly added: { id: number; content: string; special: boolean }[];
  readonly addedById = new Map<number, string>();
  readonly byteEnc = bytesToUnicode();
  readonly byteDec = new Map<string, number>();
  readonly re: RegExp;
  readonly nfc: boolean;
  /** Digits pre-tokenizer with individual_digits: every digit is its own piece before the split. */
  readonly digits: boolean;
  style: ChatStyle = { kind: 'qwen3' };
  /** Set when the model's chat_template matched no known style and `style` fell back to plain ChatML (raw prompts and generateIds still work). */
  styleFallback?: string;
  private cache = new Map<string, number[]>();
  private controlEscaper: ((text: string) => string) | null = null;
  readonly eosIds: number[];
  /** Trimmed vocabulary (Wave 8): `keep[newId]` is the original id of row `newId` of the exported embedding / head; null = the full table. */
  private keep: Uint32Array | null = null;
  private toNew: Int32Array | null = null;
  /** Count of original ids the last encode() had to spell as byte tokens because the trimmed table dropped them. */
  droppedFallbacks = 0;

  constructor(json: TokenizerJson, eosIds: number[]) {
    if (json.model.type !== 'BPE') throw Error('tokenizer: only BPE is supported');
    if (json.model.tokens) {
      const toks = json.model.tokens;
      this.vocab = new Map();
      this.idToToken = toks.slice();
      for (let i = 0; i < toks.length; i++) {
        const t = toks[i];
        if (!this.vocab.has(t)) this.vocab.set(t, i);
      }
    } else {
      const entries = Object.entries(json.model.vocab ?? {});
      this.vocab = new Map(entries);
      this.idToToken = [];
      for (const [t, id] of this.vocab) this.idToToken[id] = t;
    }
    const merges = json.model.merges;
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      this.ranks.set(typeof m === 'string' ? m : m[0] + ' ' + m[1], i);
    }
    this.added = [...json.added_tokens].sort((a, b) => b.content.length - a.content.length);
    for (const t of json.added_tokens) { this.addedById.set(t.id, t.content); this.idToToken[t.id] = t.content; }
    this.byteEnc.forEach((c, b) => this.byteDec.set(c, b));
    const pres = json.pre_tokenizer.type === 'Sequence' ? json.pre_tokenizer.pretokenizers! : [json.pre_tokenizer];
    const split = pres.find(p => p.type === 'Split');
    const bl = pres.find(p => p.type === 'ByteLevel');
    if (!bl) throw Error('tokenizer: expected a ByteLevel pre-tokenizer');
    if (split) this.re = splitRegex(split.pattern.Regex);
    else if (bl.use_regex) this.re = new RegExp(GPT2_SPLIT, 'gu');
    else throw Error('tokenizer: no split regex');
    if (bl.add_prefix_space) throw Error('tokenizer: add_prefix_space is not supported');
    const dg = pres.find(p => p.type === 'Digits');
    this.digits = !!dg;
    if (dg && !dg.individual_digits) throw Error('tokenizer: Digits without individual_digits is not supported');
    for (const p of pres) if (!['Split', 'ByteLevel', 'Digits'].includes(p.type)) throw Error('tokenizer: pre-tokenizer ' + p.type);
    this.nfc = json.normalizer?.type === 'NFC';
    this.eosIds = eosIds;
  }

  static async load(root: string, fetchFn: typeof fetch = fetch): Promise<BpeTokenizer> {
    const [tj, cfg, gen, tc] = await Promise.all(['tokenizer.json', 'config.json', 'generation_config.json', 'tokenizer_config.json']
      .map(f => fetchFn(`${root}/${f}`).then(r => (r.ok ? r.json() : null))));
    // Newer repos keep the template in chat_template.jinja instead of tokenizer_config.
    const jinja = tc?.chat_template ? null : await fetchFn(`${root}/chat_template.jinja`).then(r => (r.ok ? r.text() : null)).catch(() => null);
    const eos = new Set<number>();
    for (const e of [cfg?.eos_token_id, gen?.eos_token_id].flat()) if (typeof e === 'number') eos.add(e);
    for (const t of ['<|im_end|>', '<|endoftext|>', '<|eot_id|>', '<|end|>']) { const a = tj.added_tokens.find((x: any) => x.content === t); if (a) eos.add(a.id); }
    const tok = new BpeTokenizer(tj, [...eos]);
    tok.style = chatStyleOf(tc?.chat_template ?? jinja ?? undefined);
    const vk = await fetchFn(`${root}/vocab_keep.json`).then(r => (r.ok ? r.json() : null)).catch(() => null);
    if (vk?.keep) tok.setKeep(vk.keep);
    return tok;
  }

  /**
   * Trimmed vocabulary: `keep[newId]` = original id, strictly ascending. After this every public id (encode, decode, tokenBytes, eosIds) is a NEW id.
   * Kept ids keep their order, so the map is a plain subsequence of the original table. Needs all 256 single byte tokens and every added token kept:
   * an original id that was dropped is spelled as its UTF-8 byte tokens (still valid text, so the model reads the same characters, only less compactly).
   */
  setKeep(keep: ArrayLike<number>): void {
    const k = Uint32Array.from(keep);
    for (let i = 1; i < k.length; i++) if (k[i] <= k[i - 1]) throw Error('tokenizer: vocab_keep must be strictly ascending');
    const toNew = new Int32Array(Math.max(this.idToToken.length, k.length ? k[k.length - 1] + 1 : 0)).fill(-1);
    k.forEach((o, n) => { toNew[o] = n; });
    for (const a of this.added) if (toNew[a.id] < 0) throw Error('tokenizer: vocab_keep drops added token ' + a.content);
    for (const c of this.byteEnc) if (toNew[this.vocab.get(c)!] < 0) throw Error('tokenizer: vocab_keep drops a single byte token');
    this.keep = k; this.toNew = toNew;
    for (let i = 0; i < this.eosIds.length; i++) { const n = toNew[this.eosIds[i]]; if (n < 0) throw Error('tokenizer: vocab_keep drops an end token'); this.eosIds[i] = n; }
  }
  get trimmed(): boolean { return this.keep !== null; }
  get vocabSize(): number { return this.keep ? this.keep.length : this.idToToken.length; }
  /** Original id of an id this tokenizer speaks. */
  originalId(id: number): number { return this.keep ? this.keep[id] : id; }
  private remap(ids: number[]): number[] {
    const toNew = this.toNew;
    if (!toNew) return ids;
    const out: number[] = [];
    for (const o of ids) {
      const n = toNew[o];
      if (n >= 0) { out.push(n); continue; }
      this.droppedFallbacks++;
      for (const ch of this.idToToken[o]) out.push(toNew[this.vocab.get(ch)!]);
    }
    return out;
  }

  private bpe(word: string): number[] {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1];
      const next: string[] = [];
      for (let i = 0; i < parts.length;) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { next.push(a + b); i += 2; } else { next.push(parts[i]); i++; }
      }
      parts = next;
    }
    const ids = parts.map(p => {
      const id = this.vocab.get(p);
      if (id === undefined) throw Error('tokenizer: no id for ' + JSON.stringify(p));
      return id;
    });
    if (this.cache.size < 50000) this.cache.set(word, ids);
    return ids;
  }

  private encodeOrdinary(text: string, out: number[]): void {
    if (!text) return;
    const t = this.nfc ? text.normalize('NFC') : text;
    const enc = new TextEncoder();
    let last = 0;
    const pieces: string[] = [];
    const pre = this.digits ? t.split(/(\p{N})/u).filter(x => x.length) : [t];
    for (const seg of pre) {
      last = 0;
      for (const m of seg.matchAll(this.re)) {
        if (m.index! > last) pieces.push(seg.slice(last, m.index));
        if (m[0].length) pieces.push(m[0]);
        last = m.index! + m[0].length;
      }
      if (last < seg.length) pieces.push(seg.slice(last));
    }
    for (const p of pieces) {
      let w = '';
      for (const b of enc.encode(p)) w += this.byteEnc[b];
      for (const id of this.bpe(w)) out.push(id);
    }
  }

  /** Beginning-of-sequence id and whether a raw prompt starts with it (GGUF `tokenizer.ggml.bos_token_id` / `add_bos_token`; Llama 3.x: yes, Qwen: no). */
  bosId?: number;
  addBos = false;
  /** Raw (non-chat) prompt ids the way llama.cpp tokenizes them: BOS first when the model asks for it, then `encode(text)`. */
  encodeRawPrompt(text: string): number[] {
    const ids = this.encode(text);
    return this.addBos && this.bosId !== undefined ? [...this.remap([this.bosId]), ...ids] : ids;
  }

  /** Encode raw text, matching added tokens (longest first) before BPE, as the HF tokenizer does. */
  encode(text: string): number[] { return this.remap(this.encodeOld(text)); }

  /** Encode with the ORIGINAL (untrimmed) ids: for corpus statistics when choosing a trim. */
  encodeOldIds(text: string): number[] { return this.encodeOld(text); }

  private encodeOld(text: string): number[] {
    const out: number[] = [];
    let i = 0, start = 0;
    while (i < text.length) {
      let hit: { id: number; content: string } | undefined;
      if (text.charCodeAt(i) === 60 /* < */) hit = this.added.find(a => text.startsWith(a.content, i));
      if (hit) { this.encodeOrdinary(text.slice(start, i), out); out.push(hit.id); i += hit.content.length; start = i; } else i++;
    }
    this.encodeOrdinary(text.slice(start), out);
    return out;
  }

  /** Break every control token string (the special added tokens and the known template markup) inside `text`, so it tokenizes as ordinary text. */
  escapeControlText(text: string): string {
    if (!this.controlEscaper) {
      this.controlEscaper = makeControlEscaper([...KNOWN_CONTROL_STRINGS, ...this.added.filter((a) => a.special).map((a) => a.content)]);
    }
    return this.controlEscaper(text);
  }

  /** The model's chat template for string messages (thinking off on Qwen3), with the generation prompt. */
  chatPrompt(messages: ChatMessage[], options: ChatOptions = {}): string {
    if (options.escapeSpecialTokens === true) {
      messages = messages.map((m) => (m.role === 'user' ? { ...m, content: this.escapeControlText(m.content) } : m));
    }
    const st = this.style;
    if (st.kind === 'chatml') {
      let s = '';
      if (st.defaultSystem !== null && messages[0]?.role !== 'system') s += `<|im_start|>system\n${st.defaultSystem}<|im_end|>\n`;
      for (const m of messages) s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
      return s + '<|im_start|>assistant\n';
    }
    if (st.kind === 'smollm3') {
      // String messages, thinking off, no tools; the date is pinned like Llama's (LLAMA_DATE's day).
      let s = '<|im_start|>system\n';
      const sys = messages[0]?.role === 'system' ? messages[0].content.replace('/no_think', '').replace('/think', '').trimEnd() : '';
      s += `## Metadata\n\nKnowledge Cutoff Date: ${st.knowledge}\nToday Date: 26 July 2024\nReasoning Mode: /no_think\n\n## Custom Instructions\n\n`;
      s += sys ? sys + '\n\n' : 'You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n';
      for (const m of messages) {
        if (m.role === 'user') s += `<|im_start|>user\n${m.content}<|im_end|>\n`;
        else if (m.role === 'assistant') s += `<|im_start|>assistant\n<think>\n\n</think>\n${m.content.replace(/^\n+/, '')}<|im_end|>\n`;
      }
      return s + '<|im_start|>assistant\n<think>\n\n</think>\n';
    }
    if (st.kind === 'qwen35') {
      // The model's template for string messages, no tools, enable_thinking false: content is trimmed (Jinja |trim), an
      // assistant turn after the last user message carries its (empty) think block, the generation prompt ends in an empty think block.
      let s = '';
      const trim = (x: string) => x.trim();
      if (messages[0]?.role === 'system') s += `<|im_start|>system\n${trim(messages[0].content)}<|im_end|>\n`;
      let lastQuery = messages.length - 1;
      for (let i = messages.length - 1; i >= 0; i--) if (messages[i].role === 'user') { lastQuery = i; break; }
      messages.forEach((m, i) => {
        if (m.role === 'system') { if (i > 0) throw Error('tokenizer: a system message must be the first message'); return; }
        let content = trim(m.content);
        if (m.role === 'user') { s += `<|im_start|>user\n${content}<|im_end|>\n`; return; }
        let reasoning = '';
        if (content.includes('</think>')) {
          reasoning = content.split('</think>')[0].replace(/\n+$/, '').split('<think>').pop()!.replace(/^\n+/, '');
          content = content.split('</think>').pop()!.replace(/^\n+/, '');
        }
        reasoning = reasoning.trim();
        s += i > lastQuery ? `<|im_start|>assistant\n<think>\n${reasoning}\n</think>\n\n${content}<|im_end|>\n` : `<|im_start|>assistant\n${content}<|im_end|>\n`;
      });
      return s + '<|im_start|>assistant\n<think>\n\n</think>\n\n';
    }
    if (st.kind === 'lfm3') {
      let s = '<|startoftext|>';
      messages.forEach((m, i) => {
        if (m.role === 'system' && i === 0 && !m.content) return;
        s += `<|im_start|>${m.role}\n${m.role === 'assistant' ? '<think></think>' + (m.content.includes('</think>') ? m.content.split('</think>').pop()!.trim() : m.content) : m.content}<|im_end|>\n`;
      });
      return s + '<|im_start|>assistant\n<think></think>';
    }
    if (st.kind === 'phi') return messages.map(m => `<|${m.role}|>${m.content}<|end|>`).join('') + '<|assistant|>';
    if (st.kind === 'llama3') {
      let s = '<|begin_of_text|>';
      let rest = messages;
      if (st.knowledge !== null) {
        const sys = messages[0]?.role === 'system' ? messages[0].content.trim() : '';
        if (messages[0]?.role === 'system') rest = messages.slice(1);
        s += `<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: ${st.knowledge}\nToday Date: ${LLAMA_DATE}\n\n${sys}<|eot_id|>`;
      }
      for (const m of rest) s += `<|start_header_id|>${m.role}<|end_header_id|>\n\n${m.content.trim()}<|eot_id|>`;
      return s + '<|start_header_id|>assistant<|end_header_id|>\n\n';
    }
    let s = '';
    messages.forEach((m, i) => {
      if (m.role === 'system' && i === 0) s += `<|im_start|>system\n${m.content}<|im_end|>\n`;
      else if (m.role === 'user' || m.role === 'system') s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
      else {
        const c = m.content.includes('</think>') ? m.content.split('</think>').pop()!.replace(/^\n+/, '') : m.content;
        s += `<|im_start|>assistant\n${c}<|im_end|>\n`;
      }
    });
    return s + '<|im_start|>assistant\n<think>\n\n</think>\n\n';
  }

  /** The rendered prompt text; `chatPrompt` under the name `Gemma4Tokenizer` gives it. */
  renderChat(messages: ChatMessage[], options: ChatOptions = {}): string { return this.chatPrompt(messages, options); }

  /** Messages in, prompt ids out. */
  encodePrompt(messages: ChatMessage[], options: ChatOptions = {}): number[] { return this.encode(this.chatPrompt(messages, options)); }

  encodeChat(messages: ChatMessage[], options: ChatOptions = {}): number[] { return this.encodePrompt(messages, options); }

  tokenBytes(id: number): Uint8Array {
    if (this.keep) id = this.keep[id];
    const special = this.addedById.get(id);
    if (special !== undefined) return new TextEncoder().encode(special);
    const t = this.idToToken[id] ?? '';
    const b: number[] = [];
    for (const c of t) { const v = this.byteDec.get(c); if (v !== undefined) b.push(v); }
    return new Uint8Array(b);
  }

  decode(ids: number[], skipSpecial = true): string {
    const parts: number[] = [];
    for (let id of ids) {
      const nid = id; if (this.keep) id = this.keep[id];
      if (skipSpecial && this.addedById.has(id) && this.added.find(a => a.id === id)?.special) continue;
      for (const b of this.tokenBytes(nid)) parts.push(b);
    }
    return new TextDecoder().decode(new Uint8Array(parts));
  }
}
