// SPDX-License-Identifier: Apache-2.0
// Build the 12 prompt reference file (6 raw continuations, 6 chat prompts with thinking off) from a running Homebrew llama-server.
//   llama-server -m model.gguf --port 18080 -ngl 99 &   then   node scripts/make-llama-refs.mjs <out.json> [port]
import fs from 'node:fs';
const OUT = process.argv[2], PORT = process.argv[3] ?? '18080';
if (!OUT) { console.error('usage: node scripts/make-llama-refs.mjs <out.json> [port]'); process.exit(2); }
const chat = (u) => `<|im_start|>user\n${u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`;
const PROMPTS = [
  { kind: 'raw', prompt: 'The capital of France is' },
  { kind: 'raw', prompt: 'Once upon a time' },
  { kind: 'raw', prompt: 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n' },
  { kind: 'raw', prompt: 'List three primary colors:\n1.' },
  { kind: 'raw', prompt: 'In 1969, humans first walked on the Moon. The mission that achieved this was' },
  { kind: 'raw', prompt: 'Q: What is the boiling point of water at sea level in Celsius?\nA:' },
  { kind: 'chat', prompt: chat('Write one sentence about the ocean.') },
  { kind: 'chat', prompt: chat('What is 17 times 23? Answer with just the number.') },
  { kind: 'chat', prompt: chat('Translate to French: The weather is nice today.') },
  { kind: 'chat', prompt: chat('Write a Python function that reverses a string.') },
  { kind: 'chat', prompt: chat('Return a JSON object with keys name and age for a person called Ada who is 36.') },
  { kind: 'chat', prompt: chat('Name three programming languages and one strength of each.') },
];
const out = [];
for (const p of PROMPTS) {
  const r = await (await fetch(`http://127.0.0.1:${PORT}/completion`, { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ prompt: p.prompt, n_predict: 64, temperature: 0, top_k: 1, seed: 1, return_tokens: true, cache_prompt: false }) })).json();
  const pt = await (await fetch(`http://127.0.0.1:${PORT}/tokenize`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ content: p.prompt, parse_special: true }) })).json();
  out.push({ kind: p.kind, prompt: p.prompt, promptIds: pt.tokens, ids: r.tokens, text: r.content });
  console.log(p.kind, pt.tokens.length, r.tokens.length, JSON.stringify(r.content.slice(0, 50)));
}
fs.writeFileSync(OUT, JSON.stringify(out));
