#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Builds the public multi-model receipt from the research scoreboard build (scoreboard.json) and checks every number
// against that build's own markdown tables (scoreboard-tables.txt).
//
//   node scripts/build-multimodel-receipt.mjs <scoreboard.json> <scoreboard-tables.txt>
//
// Writes demo/public/receipts/nov18-multi-model-72cell.summary.json and demo/multimodel.ts (the same object, typed).
// The public copy keeps the measurements and drops what only made sense on the lab machines: receipt paths, local
// server URLs, worktree names and raw error stacks. Raw failures become short labels.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const [srcPath, tablesPath] = process.argv.slice(2);
if (!srcPath || !tablesPath) {
  console.error('usage: node scripts/build-multimodel-receipt.mjs <scoreboard.json> <scoreboard-tables.txt>');
  process.exit(2);
}
const root = fileURLToPath(new URL('..', import.meta.url));
const OUT_JSON = join(root, 'demo/public/receipts/nov18-multi-model-72cell.summary.json');
const OUT_TS = join(root, 'demo/multimodel.ts');

const raw = readFileSync(srcPath);
const src = JSON.parse(raw.toString('utf8'));
const problems = [];
const must = (ok, msg) => { if (!ok) problems.push(msg); };

// ------------------------------------------------------------------ static metadata
const MODELS = [
  { id: 'gemma-4-e2b', name: 'Gemma 4 E2B', family: 'Gemma 4', weights: 'Google QAT mobile checkpoint (gemma-4-E2B-it-qat-mobile-transformers)' },
  { id: 'gemma-4-e4b', name: 'Gemma 4 E4B', family: 'Gemma 4', weights: 'Google QAT checkpoint, 4-bit MLPs on all 42 layers' },
  { id: 'qwen3-0.6b', name: 'Qwen3 0.6B', family: 'Qwen3', weights: '4-bit g32 RTN' },
  { id: 'qwen3-1.7b', name: 'Qwen3 1.7B', family: 'Qwen3', weights: '4-bit g32 RTN' },
  { id: 'qwen3-4b', name: 'Qwen3 4B', family: 'Qwen3', weights: '4-bit g32 RTN' },
  { id: 'llama-3.2-1b', name: 'Llama 3.2 1B', family: 'Llama 3.2', weights: '4-bit g32 RTN' },
  { id: 'llama-3.2-3b', name: 'Llama 3.2 3B', family: 'Llama 3.2', weights: '4-bit g32 RTN' },
  { id: 'phi-4-mini', name: 'Phi-4-mini', family: 'Phi-4', weights: '4-bit g32 RTN', exactMaxTokens: 4096,
    note: 'Exact only up to 4,096 positions. Past that, transformers moves every position to the LongRoPE long factors and this engine does not, so the 8K cell is not exact.' },
  { id: 'smollm3-3b', name: 'SmolLM3-3B', family: 'SmolLM3', weights: '4-bit g32 RTN' },
];
const ENGINES = [
  { id: 'ours', name: 'YouxAI WebGPU', short: 'YouxAI' },
  { id: 'WebLLM', name: 'WebLLM', short: 'WebLLM' },
  { id: 'transformers.js', name: 'Transformers.js', short: 'Transformers.js' },
  { id: 'wllama', name: 'wllama', short: 'wllama' },
  { id: 'LiteRT-LM', name: 'LiteRT-LM', short: 'LiteRT-LM' },
  { id: 'Chrome Prompt API', name: 'Chrome Prompt API (Gemini Nano)', short: 'Chrome Nano',
    note: 'A different, closed on-device model with default sampling, listed for reference. Its text varied between sessions, so it has no exactness check.' },
];
const DEVICES = {
  m1: { label: 'Apple M1', detail: 'MacBook, 16 GB unified memory, Chrome on macOS, Metal backend' },
  rtx5070: { label: 'RTX 5070', detail: 'NVIDIA RTX 5070 on Windows, Chrome, D3D12 backend' },
};
const LENGTHS = ['256', '1K', '4K', '8K'];

// ------------------------------------------------------------------ sanitizing
function failureLabel(msg) {
  const m = String(msg);
  const after = m.match(/^after sweep-(\d+) failed/);
  if (after) return `not run, failed at ${({ 256: '256', 1024: '1K', 4096: '4K', 8192: '8K' })[after[1]] ?? after[1]}`;
  if (/OrtRun\(\)[\s\S]*bad_alloc/.test(m)) return 'OOM (OrtRun bad_alloc)';
  if (/OrtRun\(\)[\s\S]*BufferManager::Download/.test(m)) return 'GPU readback failed (OrtRun)';
  if (/valid external Instance reference no longer exists|already been disposed/.test(m)) return 'Device lost';
  if (/failed to sample a valid token/.test(m)) return 'Sampling error';
  if (/memory access out of bounds/.test(m)) return 'WASM OOB';
  if (/\(ABORT\)[\s\S]*webgpu_wait_queue/.test(m)) return 'GPU queue abort';
  problems.push(`no label for failure: ${m.slice(0, 120)}`);
  return 'failed';
}
function version(engine, v) {
  if (engine === 'ours') {
    const w = String(v).match(/weights ([^,(]+)/);
    return `consolidated engine, plain decode, weights ${w ? w[1].trim() : 'unknown'}`;
  }
  if (engine === 'Chrome Prompt API') return 'Gemini Nano, Chrome on-device model, default sampling';
  return String(v).replace(/\s*\(sha256[^)]*\)/g, '').trim();
}
const r1 = (x) => (x === null || x === undefined ? null : Math.round(x * 10) / 10);
const r2 = (x) => (x === null || x === undefined ? null : Math.round(x * 100) / 100);
const chromeOf = (r) => [...new Set((r.chrome ?? []).map((c) => c.replace(/\s*\(.*\)$/, '')))];

// ------------------------------------------------------------------ cells
const cells = [];
for (const m of MODELS) for (const dev of Object.keys(DEVICES)) for (const len of LENGTHS) {
  const c = src.cells.find((x) => x.model === m.id && x.device === dev && x.length === len);
  must(c && c.status === 'measured', `missing cell ${m.id} ${dev} ${len}`);
  if (!c) continue;
  must(c.uncheckedSessions === 0, `${m.id} ${dev} ${len}: unchecked sessions`);
  const rows = ENGINES.map((e) => c.rows.find((r) => r.engine === e.id)).filter(Boolean).map((r) => {
    const failedHard = 'failed' in r || typeof r.decodeTps !== 'number';
    const fails = failedHard ? [r.failed ?? 'failed'] : (r.failures ?? []);
    const labels = [...new Set(fails.map(failureLabel))];
    return {
      engine: r.engine,
      version: version(r.engine, r.version),
      status: failedHard ? 'fail' : fails.length ? 'partial' : 'ok',
      failure: labels.length ? labels.join('; ') : null,
      failedRuns: failedHard ? null : fails.length,
      sessions: r.sessions,
      chrome: chromeOf(r),
      promptTokens: failedHard ? null : r.promptTokens,
      ttftMs: failedHard ? null : r1(r.ttftMs),
      ttftRangeMs: failedHard ? null : r.ttftRange.map(r1),
      decodeTps: failedHard ? null : r2(r.decodeTps),
      decodeRangeTps: failedHard ? null : r.decodeRange.map(r2),
      loadMs: failedHard ? null : Math.round(r.loadMs),
      oracleMismatches: failedHard || r.engine === 'Chrome Prompt API' ? null : r.oracle?.mismatches ?? null,
    };
  });
  for (const r of c.rows) must(ENGINES.some((e) => e.id === r.engine), `unknown engine ${r.engine}`);
  const ours = rows.find((r) => r.engine === 'ours');
  must(ours && ours.status === 'ok', `${m.id} ${dev} ${len}: YouxAI row missing or failed`);
  must(ours?.oracleMismatches === 0, `${m.id} ${dev} ${len}: YouxAI oracle mismatches`);
  must(ours?.sessions === 6, `${m.id} ${dev} ${len}: YouxAI sessions ${ours?.sessions}`);
  const measured = rows.filter((r) => r.status !== 'fail');
  const fastestTtft = measured.reduce((a, b) => (b.ttftMs < a.ttftMs ? b : a)).engine;
  const fastestDecode = measured.reduce((a, b) => (b.decodeTps > a.decodeTps ? b : a)).engine;
  must(fastestTtft === c.fastestTtft, `${m.id} ${dev} ${len}: fastest TTFT ${fastestTtft} vs source ${c.fastestTtft}`);
  must(fastestDecode === c.fastestDecode, `${m.id} ${dev} ${len}: fastest decode ${fastestDecode} vs source ${c.fastestDecode}`);
  cells.push({ model: m.id, device: dev, length: len, fastestTtft, fastestDecode, rows });
}

// ------------------------------------------------------------------ tallies
const tally = {};
for (const dev of Object.keys(DEVICES)) {
  const cs = cells.filter((c) => c.device === dev);
  tally[dev] = {
    cells: cs.length,
    youxaiFastestDecode: cs.filter((c) => c.fastestDecode === 'ours').length,
    youxaiFastestTtft: cs.filter((c) => c.fastestTtft === 'ours').length,
    youxaiFailures: cs.reduce((n, c) => n + c.rows.filter((r) => r.engine === 'ours' && r.status !== 'ok').length, 0),
    rivalFailedCells: cs.reduce((n, c) => n + c.rows.filter((r) => r.engine !== 'ours' && r.status === 'fail').length, 0),
    rivalPartialCells: cs.reduce((n, c) => n + c.rows.filter((r) => r.engine !== 'ours' && r.status === 'partial').length, 0),
  };
}
const rivalWins = cells.flatMap((c) => {
  const out = [];
  const ours = c.rows.find((r) => r.engine === 'ours');
  const of = (e) => c.rows.find((r) => r.engine === e);
  if (c.fastestTtft !== 'ours') out.push({ model: c.model, device: c.device, length: c.length, metric: 'ttft', rival: c.fastestTtft, rivalValue: of(c.fastestTtft).ttftMs, youxaiValue: ours.ttftMs });
  if (c.fastestDecode !== 'ours') out.push({ model: c.model, device: c.device, length: c.length, metric: 'decode', rival: c.fastestDecode, rivalValue: of(c.fastestDecode).decodeTps, youxaiValue: ours.decodeTps });
  return out;
});

const summary = {
  schema: 'youxai.multimodel-matrix.v1',
  title: 'Multi-model browser engine matrix: 9 models, 2 GPUs, 256 to 8K prompt tokens',
  sweep: {
    dates: '2026-11-15 to 2026-11-18',
    builtAt: src.builtAt,
    sourceSha256: createHash('sha256').update(raw).digest('hex'),
    sourceCellsSha256: src.cellsSha256,
    youxai: 'YouxAI multi-model engine branch (plain decode, no speculative drafter, prefill chunk 256; source tree fb63f799, measured before this single-model public release split).',
    protocol: [
      'Greedy decoding, thinking off, 3 public prompts per length, 32 new tokens.',
      'Each rival session sits between YouxAI sessions (A, X, A brackets), so YouxAI has 6 sessions per cell and each rival 3. Odd repetitions run in reverse order, with a fresh Chrome profile per session.',
      'Values are medians over the sessions that finished.',
      'YouxAI produced identical token ids across all 6 sessions in all 72 cells (0 cross-session mismatches). Offline exactness against transformers was verified separately before the sweep.',
      'TTFT is the first generated token minus the start of the call. Decode tok/s is pooled over the generated tokens after the first.',
      'Weights are served from the same machine with caches off, so no number includes network time.',
      'Builds differ by model. On the 7 decoder models (Qwen3, Llama 3.2, Phi-4-mini, SmolLM3) every engine runs a 4-bit build. On Gemma 4 E2B and E4B, YouxAI runs Google\'s mixed-precision QAT checkpoints (the E2B mobile checkpoint mixes 2, 4 and 8 bit weights), not a 4-bit build of its own. LiteRT-LM runs Google\'s .litertlm web builds, and WebLLM, Transformers.js and wllama run their own 4-bit builds. Prompt token counts differ slightly by tokenizer.',
    ],
    reproducibility: [
      'The sweep ran Nov 15 to 18, 2026 on a pre-release multi-model branch of the engine (source tree fb63f799), before this single-model public release split.',
      'Weights for 7 of the 9 models (the Qwen3, Llama 3.2, Phi-4-mini and SmolLM3 g32 exports) are not hosted yet, so the 72-cell matrix cannot be rerun from this public repo today. The two Gemma 4 checkpoints are Google\'s own public files.',
    ],
    honesty: [
      'Where a rival is faster, the cell is kept and marked. See rivalWins.',
      'A rival marked fail produced no number at that length. A rival marked partial lost some runs and its median comes from the runs that finished.',
      'Phi-4-mini is exact only up to 4,096 positions (LongRoPE), so its 8K cell is not exact.',
      'Chrome Prompt API runs Gemini Nano, a different closed model, with default sampling. It is listed for reference only and was not run at 8K.',
    ],
  },
  devices: DEVICES,
  lengths: LENGTHS,
  engines: ENGINES,
  models: MODELS,
  tally,
  rivalWins,
  cells,
};

// ------------------------------------------------------------------ check against the markdown tables
const NAME = { 'Gemma 4 E2B it': 'gemma-4-e2b', 'Gemma 4 E4B it': 'gemma-4-e4b', 'Qwen3-1.7B': 'qwen3-1.7b', 'Qwen3 0.6B': 'qwen3-0.6b', 'Qwen3 4B': 'qwen3-4b', 'Llama 3.2 1B Instruct': 'llama-3.2-1b', 'Llama 3.2 3B Instruct': 'llama-3.2-3b', 'Phi-4-mini-instruct': 'phi-4-mini', 'SmolLM3-3B': 'smollm3-3b' };
let model = null, device = null, checked = 0, checkedFails = 0;
for (const line of readFileSync(tablesPath, 'utf8').split('\n')) {
  const h = line.match(/^### (.+), (m1|rtx5070)$/);
  if (h) { model = NAME[h[1]] ?? null; device = h[2]; must(model, `tables: unknown model ${h[1]}`); continue; }
  if (!model || !line.startsWith('| ') || line.startsWith('| length') ) continue;
  const col = line.split('|').slice(1, -1).map((s) => s.trim());
  const [len, engineCell, , ttftCell, , decodeCell] = col;
  if (!LENGTHS.includes(len)) continue;
  const engine = engineCell.replace(/\s*\(failed in.*$/, '');
  const cell = cells.find((c) => c.model === model && c.device === device && c.length === len);
  const row = cell?.rows.find((r) => r.engine === engine);
  if (!row) { problems.push(`tables: ${model} ${device} ${len} ${engine} not in receipt`); continue; }
  if (ttftCell.startsWith('fails:')) { must(row.status === 'fail', `tables: ${model} ${device} ${len} ${engine} fails in tables, ${row.status} in receipt`); checkedFails++; continue; }
  const ttft = Number(ttftCell.replace(/,/g, '')), dec = Number(decodeCell);
  must(Math.round(row.ttftMs) === ttft || Math.abs(row.ttftMs - ttft) <= 0.5 + 1e-9, `tables: ${model} ${device} ${len} ${engine} TTFT ${row.ttftMs} vs ${ttft}`);
  must(Math.abs(row.decodeTps - dec) <= 0.05 + 1e-9, `tables: ${model} ${device} ${len} ${engine} decode ${row.decodeTps} vs ${dec}`);
  must(/\(failed in/.test(engineCell) === (row.status === 'partial'), `tables: ${model} ${device} ${len} ${engine} partial flag disagrees`);
  checked++;
}
const totalRows = cells.reduce((n, c) => n + c.rows.length, 0);
must(checked + checkedFails === totalRows, `tables cover ${checked + checkedFails} rows, receipt has ${totalRows}`);

// ------------------------------------------------------------------ leak and dash scan
const text = JSON.stringify(summary);
for (const [name, re] of [
  ['home path', /\/Users\/|\/home\/|[A-Z]:\\\\/], ['lab path', /lab-results|purrview|scratchpad|worktree/i], ['build path', /\/mnt\//],
  ['local URL', /127\.0\.0\.1|localhost|https?:\/\//], ['email', /[\w.+-]+@[\w-]+\.[\w.]+/], ['em or en dash', /[\u2013\u2014]/], ['ellipsis', /\u2026/],
]) must(!re.test(text), `receipt leaks ${name}: ${text.match(re)?.[0]}`);

if (problems.length) {
  console.error(`build-multimodel-receipt: ${problems.length} problem(s)\n  ${problems.join('\n  ')}`);
  process.exit(1);
}
writeFileSync(OUT_JSON, `${JSON.stringify(summary, null, 1)}\n`);
// The page gets a compact subset (what the table and facts read); check-demo-facts proves it is a subset of the JSON.
const compact = {
  schema: summary.schema, sweep: { dates: summary.sweep.dates, sourceSha256: summary.sweep.sourceSha256 },
  devices: summary.devices, lengths: summary.lengths, engines: summary.engines.map(({ id, name, short }) => ({ id, name, short })),
  models: summary.models.map(({ id, name, family, exactMaxTokens }) => ({ id, name, family, ...(exactMaxTokens ? { exactMaxTokens } : {}) })), tally: summary.tally, rivalWins: summary.rivalWins,
  cells: summary.cells.map((c) => ({ model: c.model, device: c.device, length: c.length, fastestTtft: c.fastestTtft, fastestDecode: c.fastestDecode,
    rows: c.rows.map((r) => ({ engine: r.engine, status: r.status, failure: r.failure, ttftMs: r.ttftMs, decodeTps: r.decodeTps })) })),
};
writeFileSync(OUT_TS, `// SPDX-License-Identifier: Apache-2.0
// Generated by scripts/build-multimodel-receipt.mjs from the Nov 15 to 18 multi-model scoreboard build. Do not edit by
// hand. A compact subset of public/receipts/nov18-multi-model-72cell.summary.json; check-demo-facts compares the two.
export const MATRIX = ${JSON.stringify(compact)} as const;
`);
console.log(`build-multimodel-receipt: ${cells.length} cells, ${totalRows} rows (${checked} measured and ${checkedFails} failed rows match the tables)`);
for (const [dev, t] of Object.entries(tally)) console.log(`  ${dev}: decode ${t.youxaiFastestDecode}/${t.cells}, TTFT ${t.youxaiFastestTtft}/${t.cells}, YouxAI failures ${t.youxaiFailures}, rival fail ${t.rivalFailedCells}, partial ${t.rivalPartialCells}`);
for (const w of rivalWins) console.log(`  rival win: ${w.device} ${w.model} ${w.length} ${w.metric} ${w.rival} ${w.rivalValue} vs ${w.youxaiValue}`);
