// SPDX-License-Identifier: Apache-2.0
// The fact registry: the only way a number reaches the page. Every entry is computed from a committed receipt
// (public/receipts/, scoreboard.json, research/quant-drift/receipts) or from MODEL_CONFIG, never typed into a
// template. index.html prints them through {{key}} placeholders, filled at build time, and data-fact spans, which
// main.ts turns into receipt chips. scripts/check-demo-facts.mjs fails the build if a typed number slips back in.
import board from './scoreboard.json';
import { ENGINES, SHOOTOUT_META as M } from './shootout';
import { MODEL_CONFIG, downloadBytes, bytes } from './model';

export type Fact = {
  value: number | string;
  unit?: string;
  /** The value as printed, without its unit. */
  display: string;
  /** Path under demo/public/ (served next to the page) or the repo research folder. */
  source: string;
  machine?: string; browser?: string; date?: string; runs?: string; exact?: string;
};

/** Fixed-decimal rounding with a 1e-9 nudge, so a half like 76.05 rounds up as written in the receipt. */
export const num = (x: number | null | undefined, d = 1): string =>
  (x !== null && x !== undefined && Number.isFinite(x) ? (x + Math.sign(x) * 1e-9).toFixed(d) : '');
const int = (x: number) => Math.round(x).toLocaleString('en-US');

export const SHOOT_RECEIPT = 'receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json';
const SCOREBOARD = 'scoreboard.json';
const MODEL = 'model.ts';
const DRIFT_DIR = 'research/quant-drift/receipts';

// The hero opens on the fastest verified row measured on the weights this page ships. Rows on earlier weights
// stay on the scoreboard with a tag and never feed the hero.
type Row = (typeof board.rows)[number];
export const isCurrent = (r: Row) => r.modelId === MODEL_CONFIG.repo;
export const REST_ROW: Row = [...board.rows].filter(isCurrent).sort((a, b) => b.turboToks - a.turboToks)[0]!;
const restPrompts = Object.values(REST_ROW.perPrompt).map((p) => p.turboToks).filter((v): v is number => typeof v === 'number');

const shoot = { source: SHOOT_RECEIPT, machine: M.hw, browser: M.chrome.replace('Google ', ''), date: M.date, runs: `4 prompts, ${M.rounds} rounds`, exact: `${M.exactMatches} of ${M.exactPairs}` };
const T = ENGINES.turbo, B = ENGINES.base, J = ENGINES.tjs, W = ENGINES.webllm;
const runtimeBytes = (e: { jsBytes: number; wasmBytes: number; otherRuntimeBytes: number }) => e.jsBytes + e.wasmBytes + e.otherRuntimeBytes;
const medLoad = [...B.loadMs].sort((a, b) => a - b)[1]!;
const kb = (b: number) => String(Math.floor(b / 1e3));

const f = (value: number | string, display: string, unit: string | undefined, meta: Omit<Fact, 'value' | 'display' | 'unit'>): Fact => ({ value, display, unit, ...meta });

export const FACTS: Record<string, Fact> = {
  // Hero rest state: the verified row above.
  'rest.turbo': f(REST_ROW.turboToks, num(REST_ROW.turboToks), 'tok/s', { source: SCOREBOARD, machine: REST_ROW.gpu, browser: REST_ROW.browser, date: M.date, runs: '4-prompt mean', exact: shoot.exact }),
  'rest.lo': f(Math.min(...restPrompts), num(Math.min(...restPrompts)), 'tok/s', { source: SCOREBOARD, machine: REST_ROW.gpu, runs: 'slowest prompt' }),
  'rest.hi': f(Math.max(...restPrompts), num(Math.max(...restPrompts)), 'tok/s', { source: SCOREBOARD, machine: REST_ROW.gpu, runs: 'fastest prompt' }),
  'rest.machine': f(REST_ROW.gpu, REST_ROW.gpu, undefined, { source: SCOREBOARD, browser: REST_ROW.browser }),
  'rest.date': f(M.date, M.date, undefined, shoot),

  // Lane 17A same-session shootout, Apple M1.
  'm1.turbo.mean': f(T.meanTokS, num(T.meanTokS), 'tok/s', shoot),
  'm1.plain.mean': f(B.meanTokS, num(B.meanTokS), 'tok/s', shoot),
  'm1.speedup': f(M.speedupTurboVsBase, num(M.speedupTurboVsBase, 2), 'x', shoot),
  'm1.ttft': f(T.meanTtftMs, int(T.meanTtftMs), 'ms', { ...shoot, runs: 'Turbo, 4-prompt mean' }),
  'm1.ram.peak': f(T.ramPeakMB, num(T.ramPeakMB / 1000, 2), 'GB', { ...shoot, runs: 'Chrome footprint, peak of 3 rounds' }),
  'm1.exact': f(M.exactMatches, `${M.exactMatches} of ${M.exactPairs}`, undefined, shoot),
  'm1.load': f(medLoad, num(medLoad / 1000, 1), 's', { ...shoot, runs: 'median of 3, local server' }),
  'tjs.mean': f(J.meanTokS, num(J.meanTokS), 'tok/s', shoot),
  'webllm.mean': f(W.meanTokS, num(W.meanTokS), 'tok/s', shoot),
  'ratio.plain.tjs': f(M.speedupBaseVsTjs, num(M.speedupBaseVsTjs, 2), 'x', shoot),
  'ratio.plain.webllm': f(M.speedupBaseVsWebllm, num(M.speedupBaseVsWebllm, 2), 'x', shoot),
  'ratio.turbo.tjs': f(M.speedupTurboVsTjs, num(M.speedupTurboVsTjs, 2), 'x', shoot),
  'ratio.turbo.webllm': f(M.speedupTurboVsWebllm, num(M.speedupTurboVsWebllm, 2), 'x', shoot),
  'quality.json': f(M.quality.youxai.json, M.quality.youxai.json, undefined, { ...shoot, runs: 'four people extracted exactly' }),
  'quality.code': f(M.quality.youxai.code, M.quality.youxai.code, undefined, { ...shoot, runs: '7 inputs against the original function' }),
  'runtime.kb': f(runtimeBytes(B), kb(runtimeBytes(B)), 'KB', { ...shoot, runs: 'page JS, minified' }),
  'runtime.wasm': f(B.wasmBytes, String(B.wasmBytes), 'B', shoot),
  'probe.download': f(0, '0', 'MB', { source: 'gpuProbe.ts', runs: 'the 10 s test fills its weights on the GPU' }),
  'runtime.deps': f(0, '0', undefined, { source: 'package.json', runs: 'runtime npm dependencies' }),

  // What the page downloads, from MODEL_CONFIG.
  'download.total': f(downloadBytes(), bytes(downloadBytes()).split(' ')[0]!, 'GB', { source: MODEL, runs: 'weights + tokenizer + drafter' }),
  'download.weights': f(MODEL_CONFIG.weightsBytes, bytes(MODEL_CONFIG.weightsBytes).split(' ')[0]!, 'GB', { source: MODEL }),
  'download.tokenizer': f(MODEL_CONFIG.tokenizerBytes, bytes(MODEL_CONFIG.tokenizerBytes).split(' ')[0]!, 'MB', { source: MODEL }),
  'download.drafter': f(MODEL_CONFIG.drafterBytes, bytes(MODEL_CONFIG.drafterBytes).split(' ')[0]!, 'MB', { source: MODEL }),
  'vocab.kept': f(MODEL_CONFIG.vocabKept, int(MODEL_CONFIG.vocabKept), undefined, { source: MODEL }),
  'vocab.full': f(MODEL_CONFIG.vocabFull, int(MODEL_CONFIG.vocabFull), undefined, { source: MODEL }),
  'drafter.sha': f(MODEL_CONFIG.drafterSha256, MODEL_CONFIG.drafterSha256.slice(0, 8), undefined, { source: MODEL }),
  'weights.sha': f(MODEL_CONFIG.weightsSha256, MODEL_CONFIG.weightsSha256.slice(0, 8), undefined, { source: MODEL }),
  'drafter.k': f(MODEL_CONFIG.K, String(MODEL_CONFIG.K), undefined, { source: MODEL }),

  // Rewind explainer, Apple M1 stage profile (qwen35-2b-w14a-m1-stage-profile.json) and README.
  'stage.draft': f(0.885, '0.885', 'ms', { source: `${DRIFT_DIR}/qwen35-2b-w14a-m1-stage-profile.json`, machine: 'Apple M1', browser: 'Chrome 158', runs: 'one K=2 drafter call' }),
  'stage.verify': f(21.856, '21.9', 'ms', { source: `${DRIFT_DIR}/qwen35-2b-w14a-m1-stage-profile.json`, machine: 'Apple M1', browser: 'Chrome 158', runs: 'one 3-column verify pass' }),
  'stage.commit': f(0.71, '0.71', 'ms', { source: 'README.md', machine: 'Apple M1', runs: 'full accept' }),
  'stage.replay': f('1.01 to 1.41', '1.01 to 1.41', 'ms', { source: 'README.md', machine: 'Apple M1', runs: 'partial accept' }),
  'stage.side': f(18.9, '18.9', 'MB', { source: 'README.md', runs: 'S+1, S+2 candidate states' }),
  'stage.proj': f(4.7, '4.7', 'MB', { source: 'README.md', runs: 'q, k, v, gates per column' }),
};

/** Printed text for a fact: value and unit, the way a sentence wants it ("76.1 tok/s", "2.03x", "12 of 12"). */
export function factText(key: string): string {
  const x = FACTS[key];
  if (!x) throw new Error(`unknown fact ${key}`);
  if (!x.unit) return x.display;
  return x.unit === 'x' ? `${x.display}x` : `${x.display} ${x.unit}`;
}

/** The {placeholder} values the copy deck uses, bound to facts. */
export const COPY = {
  download: factText('download.total'),
  weights: factText('download.weights'),
  tokenizer: factText('download.tokenizer'),
  drafter: factText('download.drafter'),
};

// ------------------------------------------------------------------------------ explainers
// Numbers for the quant-drift explainer. Each one is copied from a receipt in research/quant-drift/receipts.
export const STAGE = {
  draftMs: FACTS['stage.draft']!.value as number,
  verifyMs: FACTS['stage.verify']!.value as number,
  commitMs: FACTS['stage.commit']!.value as number,
  sideBufferMB: FACTS['stage.side']!.value as number,
  projBufferMB: FACTS['stage.proj']!.value as number,
} as const;

export type DriftDot = { label: string; detail: string; cos: number; argmax: number; tone: 'ref' | 'ptq' | 'cliff' };

export const DRIFT: Record<'qwen' | 'gemma', {
  name: string; arch: string; positions: string; source: string; dots: DriftDot[]; note: string;
}> = {
  // qwen35-2b-sim4-vs-fp32-confound.json
  qwen: {
    name: 'Qwen3.5-2B',
    arch: 'hybrid Gated DeltaNet + attention',
    positions: '5,128 identical-prefix positions, 30 prompts, CPU fp32 reference',
    source: `${DRIFT_DIR}/qwen35-2b-sim4-vs-fp32-confound.json`,
    dots: [
      { label: 'bf16', detail: 'bf16 vs fp32', cos: 0.9997, argmax: 98.81, tone: 'ref' },
      { label: '4-bit', detail: 'GPTQ 4-bit g32, the engine weights', cos: 0.8667, argmax: 75.99, tone: 'ptq' },
    ],
    note: 'bf16 barely moves the hidden states. The 4-bit weights the browser runs move them a lot, so the EAGL1 drafter was retrained on the 4-bit engine\'s own features.',
  },
  // gemma4-e2b-drift.json
  gemma: {
    name: 'Gemma 4 E2B',
    arch: 'Transformer with per-layer embeddings',
    positions: '6,797 positions, 33 prompts, TF32 off',
    source: `${DRIFT_DIR}/gemma4-e2b-drift.json`,
    dots: [
      { label: 'bf16', detail: 'bf16 vs fp32', cos: 0.9998, argmax: 99.21, tone: 'ref' },
      { label: '4-bit', detail: 'plain 4-bit g32 PTQ', cos: 0.9008, argmax: 82.42, tone: 'ptq' },
      { label: 'QAT', detail: 'Google\'s shipped 2/4/8-bit QAT checkpoint', cos: 0.4896, argmax: 78.28, tone: 'cliff' },
    ],
    note: 'The QAT checkpoint keeps most argmax decisions but turns the final-norm feature space a long way. A drafter trained on bf16 features falls off that cliff.',
  },
};

// gemma4-e2b-w13b-train-v8k.json, offline replay on 8 held-out domains.
export const RECOVERY = {
  before: { label: 'bf16-trained drafter', tau: 1.252, alpha1: 0.2002 },
  after: { label: 'QAT-trained v8k drafter', tau: 2.048, alpha1: 0.5738 },
  domainsUp: '8 of 8',
  liveExact: '84/84',
  source: `${DRIFT_DIR}/gemma4-e2b-w13b-train-v8k.json`,
} as const;
