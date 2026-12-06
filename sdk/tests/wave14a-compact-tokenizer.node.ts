// SPDX-License-Identifier: Apache-2.0
// Wave 14A: the BPE-closure compacted tokenizer (scripts/compact-tokenizer-bpe-closure.py) loads through the engine's own BpeTokenizer.load
// exactly as the shipped tokenizer.json does (vocab_keep.json applied, same end ids, same bytes for every kept id), and encodes every
// prompt that the shipped one encodes without a dropped-token byte fallback to the same ids. Prompts: a few chat prompts rendered through
// the chat template, plus plain strings. Needs weights/qwen3.5-2b-g32-d8-v64k-w8e (or QWEN35_WEIGHTS) with tokenizer.compact.json in it
// (the weights are not in git); without them every check is skipped. The larger audit is scripts/verify-compact-tokenizer.mjs.
import fs from 'node:fs';
import path from 'node:path';
import { BpeTokenizer } from '../../src/decoder/tokenizer';

let failed = 0, passed = 0, skipped = 0;
async function check(name: string, fn: () => Promise<void> | void): Promise<void> {
  try { await fn(); passed += 1; console.log(`PASS  ${name}`); } catch (e) { failed += 1; console.error(`FAIL  ${name}: ${e instanceof Error ? e.message : String(e)}`); }
}
function assert(c: unknown, m: string): asserts c { if (!c) throw new Error(m); }
const eq = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.from(a).every((v, i) => v === b[i]);

const here = process.env.SDK_TEST_DIR ?? path.resolve('sdk/tests');
const repo = path.resolve(here, '../..');
const dir = path.resolve(repo, process.env.QWEN35_WEIGHTS ?? 'weights/qwen3.5-2b-g32-d8-v64k-w8e');
const compactFile = 'tokenizer.compact.json';

/** Public chat prompts (the same kinds the demo page races). */
const CHATS = [
  { name: 'json', messages: [{ role: 'user', content: 'Extract every person from this text as a JSON array of objects with keys name, role and city. Return only JSON.\n\nAt the harbour meeting, Lena Ortiz (harbour master, Porto) opened the session. Sam Whitaker, a ferry engineer from Bristol, reported on the new engines.' }] },
  { name: 'math', messages: [{ role: 'system', content: 'You are a careful math tutor.' }, { role: 'user', content: 'Derive the formula for the sum of the first n odd numbers, then compute the sum of the first 25 odd numbers.' }] },
  { name: 'code', messages: [{ role: 'user', content: 'Refactor this to use early returns:\n```ts\nfunction f(u: any) { let r = null; if (u) { if (u.active) { r = u.roles?.[0] ?? "guest"; } } return r; }\n```' }] },
  { name: 'prose', messages: [{ role: 'user', content: 'Explain in two short paragraphs how a write-ahead log lets a database recover after a crash.' }] },
  { name: 'multi-turn', messages: [{ role: 'user', content: 'Name three WebGPU limits that matter for LLM inference.' }, { role: 'assistant', content: 'maxBufferSize, maxStorageBufferBindingSize and maxComputeWorkgroupStorageSize.' }, { role: 'user', content: 'Which one bites first on iOS?' }] },
];

const diskFetch = (tokFile: string) => (async (url: string) => {
  let f = url.slice(url.lastIndexOf('/') + 1);
  if (f === 'tokenizer.json') f = tokFile;
  const p = path.join(dir, f);
  if (!fs.existsSync(p)) return { ok: false } as Response;
  const txt = fs.readFileSync(p, 'utf8');
  return { ok: true, json: async () => JSON.parse(txt), text: async () => txt } as unknown as Response;
}) as unknown as typeof fetch;

if (!fs.existsSync(path.join(dir, compactFile)) || !fs.existsSync(path.join(dir, 'tokenizer.json'))) {
  skipped += 1;
  console.log(`SKIP  ${dir}/${compactFile} not found (run scripts/compact-tokenizer-bpe-closure.py)`);
} else {
  const shipped = await BpeTokenizer.load('http://x/w', diskFetch('tokenizer.json'));
  const compact = await BpeTokenizer.load('http://x/w', diskFetch(compactFile));

  // The kept id count comes from the folder's own vocab_keep.json (64,000 for v64k, 140,189 for v140k).
  const kept = (JSON.parse(fs.readFileSync(path.join(dir, 'vocab_keep.json'), 'utf8')) as { keep?: number[] } | number[]);
  const keptN = Array.isArray(kept) ? kept.length : (kept.keep ?? []).length;
  await check(`both load trimmed to the same ${keptN.toLocaleString('en-US')} ids, with the same end ids and chat style`, () => {
    assert(shipped.trimmed && compact.trimmed, 'vocab_keep.json not applied');
    assert(shipped.vocabSize === keptN && compact.vocabSize === keptN, `vocab ${shipped.vocabSize} / ${compact.vocabSize}, keep list ${keptN}`);
    assert(eq(shipped.eosIds, compact.eosIds), 'end ids differ');
    assert(JSON.stringify(shipped.style) === JSON.stringify(compact.style), 'chat style differs');
  });

  await check('every kept id decodes to the same bytes', () => {
    for (let id = 0; id < shipped.vocabSize; id++) if (!eq(shipped.tokenBytes(id), compact.tokenBytes(id))) throw new Error(`id ${id}`);
  });

  await check('chat prompts without a byte fallback encode to the same ids; every prompt round-trips', () => {
    let n = 0, zero = 0;
    for (const x of CHATS) {
      n++;
      shipped.droppedFallbacks = 0;
      const a = shipped.encodePrompt(x.messages), b = compact.encodePrompt(x.messages);
      if (shipped.droppedFallbacks === 0) { zero++; assert(eq(a, b), `${x.name} differs`); }
      assert(compact.decode(b, false) === shipped.chatPrompt(x.messages).normalize('NFC') || compact.decode(b, false) === shipped.chatPrompt(x.messages), `${x.name} round trip`);
    }
    assert(n > 0 && zero > 0, `no prompts (${n}, ${zero})`);
  });

  await check('plain strings: same ids when nothing is dropped, never longer, exact round trip', () => {
    const texts = ['Hello, world! The quick brown fox.', 'def f(x):\n    return x * 2  # double', '{"name": "Ada", "skills": ["WGSL", "TypeScript"]}',
      'Wrap the call in BeautifulSoup and log the _measurement field.', 'Zürich, München, São Paulo; ε > 0; 2³ = 8.', 'こんにちは世界 🚀'];
    for (const t of texts) {
      shipped.droppedFallbacks = 0;
      const a = shipped.encode(t), b = compact.encode(t);
      if (shipped.droppedFallbacks === 0) assert(eq(a, b), `"${t}" differs`);
      assert(b.length <= a.length, `"${t}": compact ${b.length} > shipped ${a.length}`);
      assert(compact.decode(b) === t || compact.decode(b) === t.normalize('NFC'), `"${t}" round trip`);
    }
  });
}

/** run-node.mjs entry: the checks above ran on import. */
export async function main(): Promise<number> {
  console.log(`\n${passed} passed, ${failed} failed, ${skipped} skipped`);
  return failed ? 1 : 0;
}
