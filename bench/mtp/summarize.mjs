#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Turn the raw bench/mtp receipts (scoreboard + extra suites, which hold local paths) into the public summary the demo reads:
//   node bench/mtp/summarize.mjs --scoreboard bench/mtp/receipts/m1-mtp-scoreboard.json --extra bench/mtp/receipts/m1-mtp-extra.json \
//     --out demo/public/receipts/lane50a-m1-native-mtp-16k.summary.json --hw "Apple M1 (8-core GPU, 16 GB)" --os macOS
// Every Turbo stream must match plain greedy by SHA-256, and every plain scoreboard stream must match the committed Wave 0 hashes.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const argOf = (f, d) => { const i = process.argv.indexOf(f); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
const SB = argOf('--scoreboard'), EX = argOf('--extra'), OUT = argOf('--out');
const HW = argOf('--hw', 'Apple M1 (8-core GPU, 16 GB)'), OS = argOf('--os', 'macOS'), LANE = argOf('--lane', '50A');
if (!SB || !OUT) throw Error('--scoreboard and --out are required');
const sb = JSON.parse(fs.readFileSync(SB, 'utf8'));
const ex = EX ? JSON.parse(fs.readFileSync(EX, 'utf8')) : null;
const wave0 = JSON.parse(fs.readFileSync(path.join(ROOT, 'demo/public/receipts/wave0-rtx5070-v140k-broad-w19abal.summary.json'), 'utf8')).summary.outputSha256PerPrompt;

const PROMPTS = ['json', 'math', 'code', 'prose'];
const MODE = { d0: 'youxai/d0', eagle: 'youxai/eagle2g2d2', mtp: 'youxai/mtp2g2d2' };
const r2 = (x) => Math.round(x * 100) / 100, r1 = (x) => Math.round(x * 10) / 10, r4 = (x) => Math.round(x * 1e4) / 1e4;
const groupBy = (xs, f) => xs.reduce((o, x) => ((o[f(x)] ??= []).push(x), o), {});
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const sd = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
const runs = sb.rounds.flatMap((r) => r.runs);
const fail = [];

const engines = {};
for (const [m, key] of Object.entries(MODE)) {
  const perPrompt = {};
  for (const p of PROMPTS) {
    const rs = runs.filter((x) => x.id === p && x.mode === m);
    if (!rs.length) continue;
    perPrompt[p] = { runs: rs.length, tokPerSec: r2(mean(rs.map((x) => x.tokPerSec))), tokPerSecSd: r2(sd(rs.map((x) => x.tokPerSec))), ttftMs: r1(mean(rs.map((x) => x.ttftMs))),
      nTokens: rs.map((x) => x.nTokens), ...(rs[0].tau ? { tau: r4(mean(rs.map((x) => x.tau))) } : {}), stop: [...new Set(rs.map((x) => x.stop))], sha256: [...new Set(rs.map((x) => x.idsSha256))] };
  }
  if (!Object.keys(perPrompt).length) continue;
  const pp = Object.values(perPrompt);
  engines[key] = { perPrompt, meanTokPerSec: r2(mean(pp.map((x) => x.tokPerSec))), meanTtftMs: r1(mean(pp.map((x) => x.ttftMs))), ...(pp[0].tau ? { meanTau: r4(mean(pp.map((x) => x.tau))) } : {}) };
}
const exact = (m) => {
  let pairs = 0, ok = 0; const mismatches = [];
  for (const r of sb.rounds) for (const p of PROMPTS) {
    const a = r.runs.find((x) => x.id === p && x.mode === 'd0'), b = r.runs.find((x) => x.id === p && x.mode === m);
    if (!a || !b) continue;
    pairs++; if (a.idsSha256 === b.idsSha256) ok++; else mismatches.push({ round: r.round, prompt: p });
  }
  return { pairs, sha256Matches: ok, mismatches };
};
const exactness = { mtpVsD0: exact('mtp'), eagleVsD0: exact('eagle') };
let w0 = 0;
for (const p of PROMPTS) { const s = engines['youxai/d0']?.perPrompt[p]?.sha256 ?? []; if (s.length === 1 && s[0] === wave0[p].d0) w0++; else fail.push(`plain ${p} does not match Wave 0 (${s.join(',')})`); }
exactness.d0VsWave0 = { prompts: PROMPTS.length, sha256Matches: w0 };
for (const [k, e] of Object.entries(exactness)) if (e.pairs !== undefined && e.sha256Matches !== e.pairs) fail.push(`${k} ${e.sha256Matches}/${e.pairs}`);
const T = engines['youxai/mtp2g2d2'], E = engines['youxai/eagle2g2d2'], D = engines['youxai/d0'];
const ratios = { mtpVsPlain: r2(T.meanTokPerSec / D.meanTokPerSec), mtpVsEagle: r4(T.meanTokPerSec / E.meanTokPerSec), eagleVsPlain: r2(E.meanTokPerSec / D.meanTokPerSec) };

let extra = null;
if (ex) {
  const x = ex.rounds[0];
  const tri = (list) => {
    const by = groupBy(list, (g) => g.mode);
    const plain = by.d0?.[0];
    return { promptTokens: plain?.promptTokens, nTokens: plain?.nTokens, sha256: plain?.idsSha256,
      modes: Object.fromEntries(list.map((g) => [g.mode, { tokPerSec: r2(g.tokPerSec), ttftMs: r1(g.ttftMs), tau: g.tau, exact: g.idsSha256 === plain?.idsSha256, ...(g.mtpInfo ? { mtpInfo: g.mtpInfo } : {}) }])) };
  };
  const long = Object.values(groupBy(x.long, (g) => g.id)).map((l) => ({ id: l[0].id, ...tri(l) }));
  const chat = x.chatNoCache.d0.map((t, i) => ({ turn: t.turn, ...tri([t, x.chatNoCache.mtp[i], x.chatNoCache.eagle[i]]) }));
  const ru = x.reuse;
  const series = (list, ref) => list.map((g, i) => ({ q: g.q, mode: g.mode, promptTokens: g.promptTokens, reusedTokens: g.reusedTokens, nTokens: g.nTokens, tokPerSec: r2(g.tokPerSec), ttftMs: r1(g.ttftMs), tau: g.tau,
    exact: g.idsSha256 === ref[i].idsSha256, ...(g.mtpInfo ? { mtpInfo: g.mtpInfo } : {}) }));
  const reuse = ru ? {
    systemTokens: ru.systemTokens, snapshotAt: ru.snapshotAt,
    shared: { d0: series(ru.shared.d0, ru.shared.d0), mtp: series(ru.shared.mtp, ru.shared.d0) },
    mixed: series(ru.mixed, ru.shared.d0), plainSaved: series(ru.plainSaved, ru.shared.d0),
    continuation: { d0: ru.continuation.d0.map((g) => ({ promptTokens: g.promptTokens, reusedTokens: g.reusedTokens, nTokens: g.nTokens, sha256: g.idsSha256 })),
      mtp: ru.continuation.mtp.map((g, i) => ({ promptTokens: g.promptTokens, reusedTokens: g.reusedTokens, nTokens: g.nTokens, tokPerSec: r2(g.tokPerSec), exact: g.idsSha256 === ru.continuation.d0[i].idsSha256, ...(g.mtpInfo ? { mtpInfo: g.mtpInfo } : {}) })) },
  } : null;
  const checks = [...long.flatMap((l) => Object.values(l.modes)), ...chat.flatMap((c) => Object.values(c.modes)),
    ...(reuse ? [...reuse.shared.mtp, ...reuse.mixed, ...reuse.plainSaved, ...reuse.continuation.mtp] : [])];
  const bad = checks.filter((c) => !c.exact).length;
  if (bad) fail.push(`${bad} extra-suite stream(s) differ from plain`);
  extra = { long, chat, reuse, exactStreams: { checked: checks.length, sha256Matches: checks.length - bad } };
}

const ld = sb.rounds[0]?.load ?? {};
const summary = {
  about: `Lane ${LANE}: Qwen3.5-2B's native 1-layer MTP head (zero training, 16,384-row hot vocabulary head gathered from the tied 4-bit embedding table) as the exact speculative drafter of the youxai-webgpu engine, against plain greedy and the trained EAGL1 drafter in the same session. ${sb.rounds.length} rounds x 4 prompts in fresh headed Chrome profiles, K=2, GPU-resident 2x2, maxContext 4096, prefillChunk 512. tok/s = (n - 1) / (t_last - t_first).`,
  lane: LANE, startedAt: sb.startedAt, finishedAt: sb.finishedAt, chrome: sb.chrome, os: OS, hw: HW, power: sb.power?.split('|')[0]?.trim(),
  config: {
    rounds: sb.rounds.length, modes: Object.values(MODE), K: 2, gpuResident: 2, gpuResidentDepth: 2, maxContext: 4096, prefillChunk: 512,
    youxaiWeights: 'qwen3.5-2b-g32-d8-v140k-broad', youxaiWeightsSha256: sb.files.weightsSha256.split(' ')[0],
    mtpFile: 'mtp-q4-hot16k.safetensors', mtpSha256: sb.files.mtpSha256, mtpBytes: sb.files.mtpBytes, mtpHot: ld.mtp?.hotN ?? null, mtpVramBytes: ld.mtp?.vramBytes ?? null,
    youxaiEagle: 'qwen35-2b-w19a-bal-v8k.eagl1', youxaiEagleSha256: sb.files.eagleSha256,
  },
  adapter: sb.rounds[0]?.adapter ? { vendor: sb.rounds[0].adapter.vendor, architecture: sb.rounds[0].adapter.architecture } : null,
  summary: { engines, ratios, exactness, outputSha256PerPrompt: Object.fromEntries(PROMPTS.map((p) => [p, { d0: D.perPrompt[p].sha256[0], mtp: T.perPrompt[p].sha256[0], wave0: wave0[p].d0 }])) },
  extra,
};
const text = JSON.stringify(summary, null, 1);
for (const [name, re] of [['home path', /\/Users\/|\/home\/|[A-Z]:\\\\/], ['local URL', /127\.0\.0\.1|localhost|https?:\/\//], ['email', /[\w.+-]+@[\w-]+\.[\w.]+/], ['em or en dash', /[\u2013\u2014]/]]) {
  if (re.test(text)) fail.push(`summary leaks ${name}`);
}
fs.writeFileSync(OUT, text + '\n');

// --board demo/scoreboard.json [--row apple-m1-chrome158-macos]: write this receipt into that scoreboard row (drafter 'mtp'); other rows untouched.
const BOARD = argOf('--board'), ROW = argOf('--row', 'apple-m1-chrome158-macos');
if (BOARD && !fail.length) {
  const board = JSON.parse(fs.readFileSync(BOARD, 'utf8'));
  const row = board.rows.find((r) => r.id === ROW);
  if (!row) throw Error(`no scoreboard row ${ROW}`);
  const rel = path.relative(path.join(ROOT, 'demo/public'), OUT).split(path.sep).join('/');
  Object.assign(row, {
    plainToks: D.meanTokPerSec, turboToks: T.meanTokPerSec, speedup: r2(T.meanTokPerSec / D.meanTokPerSec), ttftMs: T.meanTtftMs, drafter: 'mtp',
    source: `Lane ${LANE} same-session receipt, v140k-broad weights (zero LoRA), native Qwen3.5 MTP head mtp-q4-hot16k.safetensors (zero training, 16K hot vocabulary), K=2, GPU-resident 2x2, 4 prompts x ${sb.rounds.length} rounds, ${exactness.mtpVsD0.sha256Matches}/${exactness.mtpVsD0.pairs} same-session pairs SHA-256 exact, plain streams equal Wave 0 on 4/4 prompts. Same session: EAGL1 ${E.meanTokPerSec} tok/s.`,
    note: `${sb.power?.includes('AC Power') ? 'AC power' : 'Battery power'}, GPU-resident 2x2${sb.loadAvgStart ? `, machine load average ${sb.loadAvgStart[0]} at start` : ''}. ${rel}`,
    perPrompt: Object.fromEntries(PROMPTS.map((p) => [p, { plainToks: D.perPrompt[p].tokPerSec, turboToks: T.perPrompt[p].tokPerSec, ttftMs: T.perPrompt[p].ttftMs }])),
  });
  for (const r of board.rows) if (!r.drafter) r.drafter = 'eagl1';
  board.updated = (sb.finishedAt ?? new Date().toISOString()).slice(0, 10);
  fs.writeFileSync(BOARD, JSON.stringify(board, null, 2) + '\n');
  console.log(`updated ${path.relative(ROOT, BOARD)} row ${ROW}`);
}
console.log(`wrote ${path.relative(ROOT, OUT)}: MTP ${T.meanTokPerSec} tok/s, EAGL1 ${E.meanTokPerSec}, plain ${D.meanTokPerSec}; MTP/EAGL1 ${ratios.mtpVsEagle}; exact ${exactness.mtpVsD0.sha256Matches}/${exactness.mtpVsD0.pairs}, Wave 0 ${w0}/4${extra ? `, extra ${extra.exactStreams.sha256Matches}/${extra.exactStreams.checked}` : ''}`);
if (fail.length) { console.error('FAIL\n  ' + fail.join('\n  ')); process.exit(1); }
