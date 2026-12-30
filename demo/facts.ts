// SPDX-License-Identifier: Apache-2.0
// The fact registry: the only way a number reaches the page. Every entry is computed from a committed receipt
// (public/receipts/, scoreboard.json, research/quant-drift/receipts) or from MODEL_CONFIG, never typed into a
// template. index.html prints them through {{key}} placeholders, filled at build time, and data-fact spans, which
// main.ts turns into receipt chips. scripts/check-demo-facts.mjs fails the build if a typed number slips back in.
import board from './scoreboard.json';
import mtpReceipt from './public/receipts/lane50a-m1-native-mtp-16k.summary.json';
import rtxMtpReceipt from './public/receipts/lane50b-rtx5070-native-mtp-16k.summary.json';
import { ENGINES, SHOOTOUT_META as M } from './shootout';
import { MODEL_CONFIG, downloadBytes, bytes } from './model';
import { MATRIX } from './multimodel';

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

export const SHOOT_RECEIPT = 'receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json';
export const RTX_SHOOT_RECEIPT = 'receipts/lane50b-rtx5070-native-mtp-16k.summary.json';
export const RTX_PROBE_RECEIPT = 'receipts/rtx5070_probe_receipt.json';
export const MTP_RECEIPT = 'receipts/lane50a-m1-native-mtp-16k.summary.json';
const SCOREBOARD = 'scoreboard.json';
const MODEL = 'model.ts';
const DRIFT_DIR = 'research/quant-drift/receipts';

// The hero opens on the fastest verified row measured on the weights this page ships. Rows on earlier weights
// stay on the scoreboard with a tag and never feed the hero.
type Row = (typeof board.rows)[number];
export const isCurrent = (r: Row) => r.modelId === MODEL_CONFIG.repo;
export const REST_ROW: Row = [...board.rows].filter(isCurrent).sort((a, b) => b.turboToks - a.turboToks)[0]!;
const restPrompts = Object.values(REST_ROW.perPrompt).map((p) => p.turboToks).filter((v): v is number => typeof v === 'number');
const RTX_ROW: Row = board.rows.find((r) => r.id === 'nvidia-rtx-5070-chrome158-windows' && isCurrent(r))!;
// Native MTP head on the RTX 5070 (Lane 50B): plain, EAGL1 and native MTP in one session.
const RR = rtxMtpReceipt.summary, RE = RR.engines;
const RTX_T = RE['youxai/mtp2g2d2'], RTX_P = RE['youxai/d0'], RTX_E = RE['youxai/eagle2g2d2'];
const rtxMeta = { source: RTX_SHOOT_RECEIPT, machine: RTX_ROW.gpu, browser: RTX_ROW.browser, date: rtxMtpReceipt.finishedAt.slice(0, 10),
  runs: `4 prompts, ${rtxMtpReceipt.config.rounds} rounds`, exact: `${RR.exactness.mtpVsD0.sha256Matches} of ${RR.exactness.mtpVsD0.pairs}` };
const rtxProbeMeta = { source: RTX_PROBE_RECEIPT, machine: RTX_ROW.gpu, browser: RTX_ROW.browser, date: RTX_ROW.probe.date, runs: '3 reps, 256 MiB buffer', exact: '16 of 16 known-answer rows (3/3 reps)' };

const shoot = { source: SHOOT_RECEIPT, machine: M.hw, browser: M.chrome.replace('Google ', ''), date: M.date, runs: `4 prompts, ${M.rounds} rounds`, exact: `${M.exactMatches} of ${M.exactPairs}` };
const T = ENGINES.turbo, B = ENGINES.base, J = ENGINES.tjs, W = ENGINES.webllm;
const runtimeBytes = (e: { jsBytes: number; wasmBytes: number; otherRuntimeBytes: number }) => e.jsBytes + e.wasmBytes + e.otherRuntimeBytes;
const medLoad = [...B.loadMs].sort((a, b) => a - b)[1]!;
const kb = (b: number) => String(Math.floor(b / 1e3));

const f = (value: number | string, display: string, unit: string | undefined, meta: Omit<Fact, 'value' | 'display' | 'unit'>): Fact => ({ value, display, unit, ...meta });

// Native MTP head (Lane 50A): plain, EAGL1 and native MTP in one session on the Apple M1, plus the long-prompt and chat parity runs.
export { mtpReceipt as MTP };
const MR = mtpReceipt.summary, ME = MR.engines;
const MTP_T = ME['youxai/mtp2g2d2'], MTP_P = ME['youxai/d0'], MTP_E = ME['youxai/eagle2g2d2'];
const mtpMeta = { source: MTP_RECEIPT, machine: 'Apple M1', browser: mtpReceipt.chrome.replace('Google ', '').replace(/\.\d+\.\d+\.\d+$/, ''), date: mtpReceipt.finishedAt.slice(0, 10),
  runs: `4 prompts, ${mtpReceipt.config.rounds} rounds`, exact: `${MR.exactness.mtpVsD0.sha256Matches} of ${MR.exactness.mtpVsD0.pairs}` };
const mtpLongMax = Math.max(...mtpReceipt.extra.long.map((l) => l.promptTokens));
const mtpExtra = mtpReceipt.extra.exactStreams;
// The hero's rest row carries the date and exactness of its own receipt.
const restMeta = REST_ROW.id === RTX_ROW.id ? rtxMeta : REST_ROW.id === 'apple-m1-chrome158-macos' ? mtpMeta : shoot;

// Multi-model matrix counts, all from the generated subset of the public receipt.
export { MATRIX };
export const MATRIX_RECEIPT = 'receipts/nov18-multi-model-72cell.summary.json';
const MX = MATRIX;
type MxDevice = keyof typeof MX.devices;
const mxDevices = Object.keys(MX.devices) as MxDevice[];
const mxFamilies = new Set(MX.models.map((m) => m.family)).size;
const mxCount = (d: MxDevice) => MX.cells.filter((c) => c.device === d).length;
const mxWins = (d: MxDevice, k: 'fastestDecode' | 'fastestTtft') => MX.cells.filter((c) => c.device === d && c[k] === 'ours').length;
const mxRows = (engine: string, status: string) => MX.cells.reduce((n, c) => n + c.rows.filter((r) => r.engine === engine && r.status === status).length, 0);
const mxRivalFails = MX.cells.reduce((n, c) => n + c.rows.filter((r) => r.engine !== 'ours' && r.status === 'fail').length, 0);
const mx = { source: MATRIX_RECEIPT, machine: mxDevices.map((d) => MX.devices[d].label).join(' and '), date: MX.sweep.dates, runs: '3 sessions per rival, 6 YouxAI sessions per cell', exact: 'Identical token ids across all 6 YouxAI sessions in every cell' };

export const FACTS: Record<string, Fact> = {
  // Native MTP head, Apple M1, same session as plain and EAGL1 (Lane 50A).
  'mtp.m1.turbo': f(MTP_T.meanTokPerSec, num(MTP_T.meanTokPerSec), 'tok/s', mtpMeta),
  'mtp.m1.plain': f(MTP_P.meanTokPerSec, num(MTP_P.meanTokPerSec), 'tok/s', mtpMeta),
  'mtp.m1.eagle': f(MTP_E.meanTokPerSec, num(MTP_E.meanTokPerSec), 'tok/s', { ...mtpMeta, runs: 'EAGL1 K=2, same session' }),
  'mtp.m1.speedup': f(MR.ratios.mtpVsPlain, num(MR.ratios.mtpVsPlain, 2), 'x', mtpMeta),
  'mtp.m1.vs.eagle': f(MR.ratios.mtpVsEagle, num(MR.ratios.mtpVsEagle, 2), 'x', { ...mtpMeta, runs: 'native MTP over EAGL1, same session' }),
  'mtp.m1.gain': f(MR.ratios.mtpVsEagle, `+${num((MR.ratios.mtpVsEagle - 1) * 100, 1)}%`, undefined, { ...mtpMeta, runs: 'native MTP over EAGL1, same session' }),
  'mtp.m1.tau': f(MTP_T.meanTau, num(MTP_T.meanTau, 2), undefined, { ...mtpMeta, runs: 'tokens per verify round, 4-prompt mean' }),
  'mtp.m1.ttft': f(MTP_T.meanTtftMs, int(MTP_T.meanTtftMs), 'ms', { ...mtpMeta, runs: 'native MTP, 4-prompt mean' }),
  'mtp.m1.exact': f(MR.exactness.mtpVsD0.sha256Matches, `${MR.exactness.mtpVsD0.sha256Matches} of ${MR.exactness.mtpVsD0.pairs}`, undefined, mtpMeta),
  'mtp.long.tokens': f(mtpLongMax, int(mtpLongMax), undefined, { ...mtpMeta, runs: 'longest prompt, prefilled in 512-token chunks' }),
  'mtp.extra.exact': f(mtpExtra.sha256Matches, `${mtpExtra.sha256Matches} of ${mtpExtra.checked}`, undefined, { ...mtpMeta, runs: 'long prompts, 3-turn chats, prefix reuse', exact: `${mtpExtra.sha256Matches} of ${mtpExtra.checked}` }),
  'mtp.hot': f(MODEL_CONFIG.mtpHot, int(MODEL_CONFIG.mtpHot), undefined, { source: MODEL, runs: 'hot vocabulary rows gathered from the tied table' }),

  // Hero rest state: the verified row above.
  'rest.turbo': f(REST_ROW.turboToks, num(REST_ROW.turboToks), 'tok/s', { source: SCOREBOARD, machine: REST_ROW.gpu, browser: REST_ROW.browser, date: restMeta.date, runs: '4-prompt mean', exact: restMeta.exact }),
  'rest.lo': f(Math.min(...restPrompts), num(Math.min(...restPrompts)), 'tok/s', { source: SCOREBOARD, machine: REST_ROW.gpu, runs: 'slowest prompt' }),
  'rest.hi': f(Math.max(...restPrompts), num(Math.max(...restPrompts)), 'tok/s', { source: SCOREBOARD, machine: REST_ROW.gpu, runs: 'fastest prompt' }),
  'rest.machine': f(REST_ROW.gpu, REST_ROW.gpu, undefined, { source: SCOREBOARD, browser: REST_ROW.browser }),
  'rest.date': f(restMeta.date, restMeta.date, undefined, { source: SCOREBOARD, machine: REST_ROW.gpu, browser: REST_ROW.browser }),
  'rest.exact': f(Number(restMeta.exact.split(' of ')[0]), restMeta.exact, undefined, restMeta),

  // Native MTP head, NVIDIA GeForce RTX 5070, same session as plain and EAGL1 (Lane 50B). The scoreboard row is this receipt.
  'rtx.turbo.mean': f(RTX_T.meanTokPerSec, num(RTX_T.meanTokPerSec, 2), 'tok/s', rtxMeta),
  'rtx.plain.mean': f(RTX_P.meanTokPerSec, num(RTX_P.meanTokPerSec, 2), 'tok/s', rtxMeta),
  'rtx.eagle': f(RTX_E.meanTokPerSec, num(RTX_E.meanTokPerSec, 2), 'tok/s', { ...rtxMeta, runs: 'EAGL1 K=2, same session' }),
  'rtx.speedup': f(RR.ratios.mtpVsPlain, num(RR.ratios.mtpVsPlain, 2), 'x', rtxMeta),
  'rtx.vs.eagle': f(RR.ratios.mtpVsEagle, num(RR.ratios.mtpVsEagle, 2), 'x', { ...rtxMeta, runs: 'native MTP over EAGL1, same session' }),
  'rtx.gain': f(RR.ratios.mtpVsEagle, `+${num((RTX_T.meanTokPerSec / RTX_E.meanTokPerSec - 1) * 100, 1)}%`, undefined, { ...rtxMeta, runs: 'native MTP over EAGL1, same session' }),
  'rtx.ttft': f(RTX_T.meanTtftMs, int(RTX_T.meanTtftMs), 'ms', { ...rtxMeta, runs: 'native MTP, 4-prompt mean' }),
  'rtx.math.turbo': f(RTX_T.perPrompt.math.tokPerSec, num(RTX_T.perPrompt.math.tokPerSec, 2), 'tok/s', { ...rtxMeta, runs: 'Math derivation, 3 rounds' }),
  'rtx.exact': f(RR.exactness.mtpVsD0.sha256Matches, `${RR.exactness.mtpVsD0.sha256Matches} of ${RR.exactness.mtpVsD0.pairs}`, undefined, rtxMeta),
  'rtx.extra.exact': f(rtxMtpReceipt.extra.exactStreams.sha256Matches, `${rtxMtpReceipt.extra.exactStreams.sha256Matches} of ${rtxMtpReceipt.extra.exactStreams.checked}`, undefined, { ...rtxMeta, runs: 'long prompts, 3-turn chats, prefix reuse' }),
  'rtx.probe.gbs': f(RTX_ROW.probe.streamGBs, num(RTX_ROW.probe.streamGBs, 2), 'GB/s', rtxProbeMeta),
  'rtx.probe.gflops': f(RTX_ROW.probe.computeGFlops, int(RTX_ROW.probe.computeGFlops), 'GFLOPS', rtxProbeMeta),

  // Wave 0 same-session shootout, Apple M1 (w19a-bal drafter).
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
  'download.drafter': f(MODEL_CONFIG.drafterBytes, bytes(MODEL_CONFIG.drafterBytes).split(' ')[0]!, 'MB', { source: MODEL, runs: 'native MTP head' }),
  'download.eagle': f(MODEL_CONFIG.eagleBytes, bytes(MODEL_CONFIG.eagleBytes).split(' ')[0]!, 'MB', { source: MODEL, runs: 'trained EAGL1 drafter, ?drafter=' }),
  'vocab.kept': f(MODEL_CONFIG.vocabKept, int(MODEL_CONFIG.vocabKept), undefined, { source: MODEL }),
  'vocab.full': f(MODEL_CONFIG.vocabFull, int(MODEL_CONFIG.vocabFull), undefined, { source: MODEL }),
  'drafter.sha': f(MODEL_CONFIG.drafterSha256, MODEL_CONFIG.drafterSha256.slice(0, 8), undefined, { source: MODEL }),
  'eagle.sha': f(MODEL_CONFIG.eagleSha256, MODEL_CONFIG.eagleSha256.slice(0, 8), undefined, { source: MODEL }),
  'weights.sha': f(MODEL_CONFIG.weightsSha256, MODEL_CONFIG.weightsSha256.slice(0, 8), undefined, { source: MODEL }),
  'drafter.k': f(MODEL_CONFIG.K, String(MODEL_CONFIG.K), undefined, { source: MODEL }),

  // Rewind explainer, Apple M1 stage profile (qwen35-2b-w14a-m1-stage-profile.json) and docs/DETAILS.md.
  'stage.draft': f(0.885, '0.885', 'ms', { source: `${DRIFT_DIR}/qwen35-2b-w14a-m1-stage-profile.json`, machine: 'Apple M1', browser: 'Chrome 158', runs: 'one K=2 drafter call' }),
  'stage.verify': f(21.856, '21.9', 'ms', { source: `${DRIFT_DIR}/qwen35-2b-w14a-m1-stage-profile.json`, machine: 'Apple M1', browser: 'Chrome 158', runs: 'one 3-column verify pass' }),
  'stage.commit': f(0.71, '0.71', 'ms', { source: 'docs/DETAILS.md', machine: 'Apple M1', runs: 'full accept' }),
  'stage.replay': f('1.01 to 1.41', '1.01 to 1.41', 'ms', { source: 'docs/DETAILS.md', machine: 'Apple M1', runs: 'partial accept' }),
  'stage.side': f(18.9, '18.9', 'MB', { source: 'docs/DETAILS.md', runs: 'S+1, S+2 candidate states' }),
  'stage.proj': f(4.7, '4.7', 'MB', { source: 'docs/DETAILS.md', runs: 'q, k, v, gates per column' }),

  // Nov 15 to 18 multi-model matrix, plain decode, both GPUs. Every count is computed from the receipt's cells.
  'matrix.models': f(MX.models.length, String(MX.models.length), undefined, mx),
  'matrix.families': f(mxFamilies, String(mxFamilies), undefined, mx),
  'matrix.cells': f(MX.cells.length, String(MX.cells.length), undefined, mx),
  'matrix.gpus': f(mxDevices.length, String(mxDevices.length), undefined, mx),
  'matrix.ctx.min': f(MX.lengths[0]!, MX.lengths[0]!, undefined, mx),
  'matrix.ctx.max': f(MX.lengths[MX.lengths.length - 1]!, MX.lengths[MX.lengths.length - 1]!, undefined, mx),
  'matrix.m1.decode': f(mxWins('m1', 'fastestDecode'), `${mxWins('m1', 'fastestDecode')} of ${mxCount('m1')}`, undefined, { ...mx, machine: MX.devices.m1.label, runs: 'cells where YouxAI has the fastest decode' }),
  'matrix.m1.ttft': f(mxWins('m1', 'fastestTtft'), `${mxWins('m1', 'fastestTtft')} of ${mxCount('m1')}`, undefined, { ...mx, machine: MX.devices.m1.label, runs: 'cells where YouxAI has the fastest first token' }),
  'matrix.rtx.decode': f(mxWins('rtx5070', 'fastestDecode'), `${mxWins('rtx5070', 'fastestDecode')} of ${mxCount('rtx5070')}`, undefined, { ...mx, machine: MX.devices.rtx5070.label, runs: 'cells where YouxAI has the fastest decode' }),
  'matrix.rtx.ttft': f(mxWins('rtx5070', 'fastestTtft'), `${mxWins('rtx5070', 'fastestTtft')} of ${mxCount('rtx5070')}`, undefined, { ...mx, machine: MX.devices.rtx5070.label, runs: 'cells where YouxAI has the fastest first token' }),
  'matrix.ours.fail': f(mxRows('ours', 'fail'), String(mxRows('ours', 'fail')), undefined, { ...mx, runs: 'YouxAI cells with no number' }),
  'matrix.rival.fail': f(mxRivalFails, String(mxRivalFails), undefined, { ...mx, runs: 'rival rows with no number' }),
  'matrix.rival.wins': f(MX.rivalWins.length, String(MX.rivalWins.length), undefined, { ...mx, runs: 'cell and metric pairs where a rival is fastest' }),
};

/** Printed text for a fact: value and unit, the way a sentence wants it ("76.1 tok/s", "2.03x", "12 of 12"). */
export function factText(key: string): string {
  const x = FACTS[key];
  if (!x) throw new Error(`unknown fact ${key}`);
  if (!x.unit) return x.display;
  return x.unit === 'x' ? `${x.display}x` : `${x.display} ${x.unit}`;
}

/** A fact as a receipt chip, for HTML built in TypeScript. */
export const chip = (key: string): string => `<span class="rc" data-fact="${key}">${factText(key)}</span>`;

const mxModel = (id: string) => MX.models.find((m) => m.id === id)?.name ?? id;
const mxEngine = (id: string) => MX.engines.find((e) => e.id === id)?.short ?? id;
const andList = (xs: string[]) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);

/**
 * The two-line honest summary under the matrix, built from the counts above and the receipt's rivalWins list:
 * where YouxAI is fastest, how often each side failed, and every cell where a rival leads.
 */
export function matrixSummary(): { wins: string; leads: string } {
  const failBy = new Map<string, number>();
  for (const c of MX.cells) for (const r of c.rows) if (r.engine !== 'ours' && r.status === 'fail') failBy.set(r.engine, (failBy.get(r.engine) ?? 0) + 1);
  const fails = [...failBy].sort((a, b) => b[1] - a[1]).map(([e, n]) => `${mxEngine(e)} ${n}`);
  const wins = `On the ${MX.devices.m1.label}, YouxAI has the fastest decode in ${chip('matrix.m1.decode')} cells and the fastest first token in ${chip('matrix.m1.ttft')}. `
    + `On the ${MX.devices.rtx5070.label} it's ${chip('matrix.rtx.decode')} for decode and ${chip('matrix.rtx.ttft')} for first token. `
    + `YouxAI ran all ${chip('matrix.cells')} cells with ${chip('matrix.ours.fail')} failures. Rivals returned no number ${chip('matrix.rival.fail')} times: ${fails.join(', ')}.`;
  const groups = new Map<string, (typeof MX.rivalWins)[number][]>();
  for (const w of MX.rivalWins) groups.set(`${w.rival}|${w.device}`, [...(groups.get(`${w.rival}|${w.device}`) ?? []), w]);
  const parts = [...groups].map(([key, ws]) => {
    const [rival, device] = key.split('|') as [string, MxDevice];
    const said: string[] = [];
    for (const metric of ['ttft', 'decode'] as const) {
      const mw = ws.filter((w) => w.metric === metric);
      const byModel = new Map<string, typeof mw>();
      for (const w of mw) byModel.set(w.model, [...(byModel.get(w.model) ?? []), w]);
      const every = [...byModel].filter(([, xs]) => xs.length === MX.lengths.length).map(([m]) => mxModel(m));
      const word = metric === 'ttft' ? 'first token' : 'decode';
      if (every.length) said.push(`the faster ${word} on ${andList(every)} at every length`);
      for (const [m, xs] of byModel) if (xs.length < MX.lengths.length) for (const w of xs) {
        const v = (x: number) => (metric === 'ttft' ? `${Math.round(x)}` : num(x));
        said.push(`the faster ${word} on ${mxModel(m)} at ${w.length} (${v(w.rivalValue)} vs ${v(w.youxaiValue)} ${metric === 'ttft' ? 'ms' : 'tok/s'})`);
      }
    }
    return `On the ${MX.devices[device].label}, ${mxEngine(rival)} has ${andList(said)}.`;
  });
  return { wins, leads: `A rival is faster in ${chip('matrix.rival.wins')} places. ${parts.join(' ')}` };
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
  // qwen35-2b-v140k-broad-drift-public-prompts.json and qwen35-2b-v64k-w8e-drift-public-prompts.json: one CPU session,
  // the same 24 public prompts and the same script for both builds. The older 0.8667 figure (5,128 positions, a larger
  // prompt set that isn't shipped) was measured on the v64k-w8e fine-tuned build, so the page no longer quotes it.
  qwen: {
    name: 'Qwen3.5-2B',
    arch: 'hybrid Gated DeltaNet + attention',
    positions: '2,021 identical-prefix positions, 24 public prompts, CPU fp32 reference',
    source: `${DRIFT_DIR}/qwen35-2b-v140k-broad-drift-public-prompts.json`,
    dots: [
      { label: 'bf16', detail: 'bf16 vs fp32', cos: 0.9992, argmax: 98.17, tone: 'ref' },
      { label: '4-bit', detail: 'GPTQ 4-bit g32, v140k-broad, the shipped weights', cos: 0.8463, argmax: 83.18, tone: 'ptq' },
      { label: '4-bit + LoRA', detail: 'v64k-w8e, an earlier build with a fine-tune merged', cos: 0.7967, argmax: 77.24, tone: 'ptq' },
    ],
    note: 'bf16 barely moves the hidden states. The 4-bit weights the browser runs move them a lot, so the EAGL1 drafter was retrained on the 4-bit engine\'s own features. The earlier fine-tuned build moves them further still. Qwen3.5\'s own MTP head, exported to the same 4-bit layout, reads those 4-bit features with no training and now drafts by default.',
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
