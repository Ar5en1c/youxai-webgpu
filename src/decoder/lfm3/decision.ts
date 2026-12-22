// SPDX-License-Identifier: Apache-2.0
// The d1 decision models' choice question: the prompt their `systemone` template writes, one single-token label per option, and the answer read from the
// label logits of the last prompt token. Checked token for token and against the probabilities of llama.cpp's /v1/systemone.
import type { BpeTokenizer } from '../tokenizer';

export interface Lfm3Question {
  /** What the question is about: text, or an object that is written as indented JSON. */
  state?: unknown;
  instructions: string;
  /** Option id and what it means (null: the id itself is the text). */
  options: readonly { key: string; description: string | null }[];
}
export interface Lfm3Answer { choice: string; probabilities: Record<string, number> }

/** Python's json.dumps(v, indent=2, ensure_ascii=False), which is what the template's tojson writes. */
const json = (v: unknown): string => JSON.stringify(v, null, 2);
/** Special token text inside a request is broken with a zero width space after its first character, so it reads as plain text. */
const plain = (s: string, tok: BpeTokenizer): string => {
  if (!s.includes('<')) return s;
  for (const a of tok.added) if (s.includes(a.content)) s = s.replaceAll(a.content, a.content[0] + '\u200b' + a.content.slice(1));
  return s;
};

/** The label of each option and the token ids it may be answered with: A to Z, then AA, AB ...; a code that is not a single unused token is replaced from a pool. */
function choiceLabels(keys: readonly string[], tok: BpeTokenizer): { code: string; ids: number[] }[] {
  const AZ = Array.from({ length: 26 }, (_, i) => String.fromCharCode(65 + i)), n = keys.length;
  const codes = keys.every((k) => /^[A-Za-z]$/.test(k)) ? [...keys] : keys.map((_, i) => (i < 26 ? AZ[i] : AZ[Math.floor((i - 26) / 26)] + AZ[(i - 26) % 26]));
  const pool = [...AZ, ...Array.from({ length: 100 }, (_, i) => String(i).padStart(2, '0')), ...AZ.map((x) => x.toLowerCase()), ...Array.from({ length: 200 }, (_, i) => '#' + i), ...AZ.flatMap((a) => AZ.map((b) => a + b))];
  const used = new Set<number>(), out: { code: string; ids: number[] }[] = [];
  const take = (code: string): boolean => {
    const t = tok.encode(code);
    if (t.length !== 1 || used.has(t[0])) return false;
    used.add(t[0]);
    const s = tok.encode(' ' + code);
    out.push({ code, ids: s.length === 1 && s[0] !== t[0] ? [t[0], s[0]] : [t[0]] });
    return true;
  };
  for (const c of codes) if (!take(c) && !pool.some(take)) throw Error(`lfm3: no single-token label left for ${n} options`);
  return out;
}

export function decisionPrompt(q: Lfm3Question, tok: BpeTokenizer): { text: string; labels: { code: string; ids: number[] }[] } {
  if (q.options.length < 2) throw Error('lfm3: a choice needs at least two options');
  const labels = choiceLabels(q.options.map((o) => o.key), tok), P = (s: string) => plain(s, tok);
  let s = '<|startoftext|><|im_start|>user\n';
  if (q.state !== undefined && q.state !== null) s += P(typeof q.state === 'string' ? q.state : json(q.state)) + '\n\n\nQUESTION:\n';
  s += P(q.instructions) + '\n\nOptions:\n' + q.options.map((o, i) => `${labels[i].code} ${P(o.description ? o.description : o.key.replaceAll('_', ' '))}`).join('\n');
  return { text: s + '\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n<think></think>', labels };
}

export function decisionAnswer(q: Lfm3Question, labels: { ids: number[] }[], logits: Float32Array, temperature: number): Lfm3Answer {
  const s = labels.map((l) => Math.max(...l.ids.map((i) => logits[i]))), mx = Math.max(...s), p = s.map((v) => Math.exp((v - mx) / temperature)), sum = p.reduce((a, b) => a + b, 0);
  return { choice: q.options[s.indexOf(mx)].key, probabilities: Object.fromEntries(q.options.map((o, i) => [o.key, p[i] / sum])) };
}
