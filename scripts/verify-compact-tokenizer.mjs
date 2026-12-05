#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
//
// Wave 14A: check a BPE-closure compacted tokenizer (scripts/compact-tokenizer-bpe-closure.py) against the shipped tokenizer.json, both read
// through the engine's own BpeTokenizer.load (src/decoder/tokenizer.ts) with vocab_keep.json applied, exactly as the decoder loads them.
//   * exact parity: every prompt the shipped tokenizer encodes without a dropped-token byte fallback must give the same ids, id for id;
//   * round trip: decode(encode(text)) must give the text back on every prompt (main set + CJK/emoji stress);
//   * length: total ids under each tokenizer, and under the untrimmed 248K table, for the inflation figures.
// Prompts: an optional held-out JSONL set (--eval, one {"id", "messages"} object per line; the published receipt used 426 held-out prompts
// that are not shipped here), 20 Unicode punctuation stress prompts, 5 CJK/emoji stress prompts, plus optional chat prompts rendered
// through the chat template (--chats, a JSON file shaped {"prompts": [{"name", "messages"}]}).
//
// Usage: node scripts/verify-compact-tokenizer.mjs [--dir weights/qwen3.5-2b-g32-d8-v64k-w8e] [--compact tokenizer.compact.json]
//        [--eval prompts.jsonl] [--chats prompts.json] [--out receipt.json]
import { build } from 'esbuild';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';

const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const argOf = (flag, fallback) => { const i = process.argv.indexOf(flag); return i >= 0 ? process.argv[i + 1] : fallback; };
const DIR = path.resolve(REPO, argOf('--dir', 'weights/qwen3.5-2b-g32-d8-v64k-w8e'));
const COMPACT = argOf('--compact', 'tokenizer.compact.json');
const OUT = argOf('--out', '');
const EVAL = argOf('--eval', '');
const CHATS = argOf('--chats', '');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'w14a-tok-'));
const bundle = path.join(tmp, 'tok.mjs');
await build({ entryPoints: [path.join(REPO, 'src/decoder/tokenizer.ts')], bundle: true, platform: 'node', format: 'esm', outfile: bundle, logLevel: 'warning' });
const { BpeTokenizer } = await import(pathToFileURL(bundle).href);

/** A fetch over the weights dir, with tokenizer.json optionally served from another file (how a deployment would swap it in). */
const diskFetch = (tokFile, withKeep = true) => async (url) => {
  let f = url.slice(url.lastIndexOf('/') + 1);
  if (f === 'tokenizer.json') f = tokFile;
  if (f === 'vocab_keep.json' && !withKeep) return { ok: false };
  const p = path.join(DIR, f);
  if (!fs.existsSync(p)) return { ok: false };
  const txt = fs.readFileSync(p, 'utf8');
  return { ok: true, json: async () => JSON.parse(txt), text: async () => txt };
};

const UNICODE = [
  '“Wait,” she whispered, “aren’t we forgetting the naïve café’s façade\u2014no, wait: résumé review at 3:30 p.m.?”',
  'The quarterly budget grew from €14.5M to €19.2M (±0.4%), while latency dropped: 24.3 ms → 18.7 ms (≈ 23% faster).',
  'Key engineering priorities:\n• Eliminate synchronous CPU-GPU readbacks\n• Keep memory footprint ≤ 1.0 GB\n• Verify α ≥ 0.65 across all domains',
  'Author roster: José García, François Müller, Søren Kierkegaard, Łukasz Nowak, and Zoë Brontë.',
  'Theorem: For every ε > 0 there exists δ > 0 such that |x − x₀| < δ implies |f(x) − f(x₀)| < ε (≠ 0).',
  'Compare the two pipelines: Pipeline A (4-bit GPTQ, group size 32) vs. Pipeline B (mixed 2/4/8-bit QAT + SRQ)… both stay exact.',
  '“Don’t optimize prematurely,” Knuth wrote; yet in WebGPU, dispatch overhead (≤ 0.4 ms per pass) matters immediately.',
  'Product specs: 16″ display, 68 GB/s memory bandwidth, 100% sRGB, trademarked Acme™ Core® v2.1.',
  'SQL & TypeScript note: `SELECT COALESCE(a, b) FROM metrics WHERE ratio ≥ 1.25 AND delta ≠ 0;`',
  'Conference venues: Zürich, München, Malmö, São Paulo, Montréal, and Kraków host annual systems workshops.',
  'Range checks: 0 ≤ idx < 64,000; 256 ≤ block_size ≤ 4,096; throughput ≈ 82.4 tok/s ± 1.2 tok/s.',
  'Bullets and arrows: ● Step 1 → Parse JSON ● Step 2 → Validate schema ● Step 3 ← Return diagnostics.',
  'Typography test: ‘single curly quotes’, “double curly quotes”, ellipsis…, middot · separator, and section § 4.2.',
  'Financial summary: Q1 revenue €820,450; Q2 revenue €915,200; YoY delta +11.5%; margin ≥ 42.0%.',
  'Academic prose: Prior work (Leviathan et al., 2023; Chen et al., 2023) established exact speculative sampling…',
  'Resume bullet: Led migration of 14 microservices → cut p99 latency from 340 ms to 85 ms (−75%) across 6 regions.',
  'Math identity: ∑_{i=1}^{n} i = n(n + 1)/2; also check 2³ = 8, 10⁻⁶ = 1e-6, and π ≈ 3.14159.',
  'Legal boilerplate: Copyright © 2026 Example Corp. All rights reserved. License: Apache-2.0 \u2014 see NOTICE.',
  'Technical writing: Avoid jargon like “synergy” or “paradigm”; prefer crisp, measurable claims (e.g., 1.45× speedup).',
  'Mixed punctuation: [tag: v1.2.3] {status: “ok”, latency_ms: 19.4, notes: “clean pass… zero regressions!”}',
];
const OOV = [
  'Multilingual greeting: こんにちは世界 (Japanese), 안녕하세요 (Korean), and 你好世界 (Chinese).',
  'Cyrillic and Arabic test: Привет мир and مرحبا بالعالم in one sentence.',
  'Emoji status report: Build passed 🚀 Tests green ✅ Memory low 📉 Ready to ship 🎉',
  'Greek math symbols: ∀x ∈ ℝ, ∃y ∈ ℤ such that λ·x + μ·y ≤ Ω.',
  'Mixed CJK + JSON: {"city": "東京", "note": "テスト", "ok": true}',
];

const main = [];
if (EVAL && fs.existsSync(EVAL)) for (const l of fs.readFileSync(EVAL, 'utf8').trim().split('\n')) { const r = JSON.parse(l); main.push({ id: r.id, text: r.messages.map((m) => m.content).join('\n\n') }); }
UNICODE.forEach((text, i) => main.push({ id: `unicode_${i}`, text }));
const oov = OOV.map((text, i) => ({ id: `oov_${i}`, text }));
const chats = [];
if (CHATS) for (const x of JSON.parse(fs.readFileSync(path.resolve(CHATS), 'utf8')).prompts) chats.push({ id: `${path.basename(CHATS)}:${x.name}`, messages: x.messages });

const root = 'http://local/weights';
const shipped = await BpeTokenizer.load(root, diskFetch('tokenizer.json'));
const compact = await BpeTokenizer.load(root, diskFetch(COMPACT));
const full = await BpeTokenizer.load(root, diskFetch('tokenizer.json', false));
if (!shipped.trimmed || !compact.trimmed) throw Error('vocab_keep.json was not applied');

const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const nfcEq = (d, t) => d === t || d === t.normalize('NFC');
const r = { zeroDrop: 0, zeroDropExact: 0, dropPrompts: 0, dropExact: 0, roundTrip: 0, oovRoundTrip: 0, shippedRoundTrip: 0,
  idsShipped: 0, idsCompact: 0, idsFull: 0, mismatches: [] };
for (const p of main) {
  shipped.droppedFallbacks = 0;
  const a = shipped.encode(p.text), drop = shipped.droppedFallbacks;
  const b = compact.encode(p.text);
  r.idsShipped += a.length; r.idsCompact += b.length; r.idsFull += full.encode(p.text).length;
  if (drop === 0) { r.zeroDrop++; if (eq(a, b)) r.zeroDropExact++; else r.mismatches.push(p.id); }
  else { r.dropPrompts++; if (eq(a, b)) r.dropExact++; }
  if (nfcEq(compact.decode(b), p.text)) r.roundTrip++;
  if (nfcEq(shipped.decode(a), p.text)) r.shippedRoundTrip++;
}
for (const p of oov) if (nfcEq(compact.decode(compact.encode(p.text)), p.text)) r.oovRoundTrip++;
// Chat-rendered bench prompts: the ids the decoder actually prefills.
let chatZero = 0, chatExact = 0, chatRound = 0;
for (const c of chats) {
  shipped.droppedFallbacks = 0;
  const a = shipped.encodePrompt(c.messages), drop = shipped.droppedFallbacks, b = compact.encodePrompt(c.messages);
  if (drop === 0) { chatZero++; if (eq(a, b)) chatExact++; else r.mismatches.push(c.id); }
  if (compact.decode(b, false) === shipped.chatPrompt(c.messages).normalize('NFC') || compact.decode(b, false) === shipped.chatPrompt(c.messages)) chatRound++;
}
const sameEos = eq(shipped.eosIds, compact.eosIds);
let sameDecode = 0; // every kept id decodes to the same bytes under both tables
for (let id = 0; id < shipped.vocabSize; id++) if (eq(Array.from(shipped.tokenBytes(id)), Array.from(compact.tokenBytes(id)))) sameDecode++;

const bytes = fs.readFileSync(path.join(DIR, COMPACT));
const receipt = {
  dir: path.relative(REPO, DIR), compactFile: COMPACT, compactBytes: bytes.length, compactSha256: crypto.createHash('sha256').update(bytes).digest('hex'),
  shippedBytes: fs.statSync(path.join(DIR, 'tokenizer.json')).size, vocabSize: compact.vocabSize, sameEos, sameIdDecode: `${sameDecode}/${shipped.vocabSize}`,
  mainPrompts: main.length, oovPrompts: oov.length,
  zeroDropExact: `${r.zeroDropExact}/${r.zeroDrop}`, dropPromptsExact: `${r.dropExact}/${r.dropPrompts}`,
  roundTrip: `${r.roundTrip + r.oovRoundTrip}/${main.length + oov.length}`, shippedRoundTrip: `${r.shippedRoundTrip}/${main.length}`,
  chatPromptsZeroDropExact: `${chatExact}/${chatZero}`, chatPromptsRoundTrip: `${chatRound}/${chats.length}`,
  ids: { full248k: r.idsFull, shipped64k: r.idsShipped, compact64k: r.idsCompact },
  inflationVs248kPct: { shipped: +((r.idsShipped / r.idsFull - 1) * 100).toFixed(2), compact: +((r.idsCompact / r.idsFull - 1) * 100).toFixed(2) },
  compactVsShippedPct: +((r.idsCompact / r.idsShipped - 1) * 100).toFixed(2),
  mismatches: r.mismatches,
};
console.log(JSON.stringify(receipt, null, 2));
if (OUT) fs.writeFileSync(path.resolve(REPO, OUT), JSON.stringify(receipt, null, 2) + '\n');
const ok = r.zeroDropExact === r.zeroDrop && chatExact === chatZero && r.roundTrip === main.length && r.oovRoundTrip === oov.length && sameEos && sameDecode === shipped.vocabSize;
fs.rmSync(tmp, { recursive: true, force: true });
if (!ok) { console.error('FAIL'); process.exit(1); }
console.log('PASS');
