#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Anti-drift check for the demo. Fails when:
//   1. any fact in demo/facts.ts disagrees with its committed receipt, config or geometry source (100% coverage, 0 fallbacks),
//   2. any drift dot or recovery metric disagrees with its receipt (or an extra/stale dot like 0.8667 slips in),
//   3. demo/index.html or a demo .ts template carries a typed number next to tok/s, GB, MB, KB, ms or x,
//   4. index.html names a fact that doesn't exist.
// Run: node scripts/check-demo-facts.mjs
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { loadFacts, loadModelConfig } from './demo-facts-lib.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const demo = join(root, 'demo');

/** Load all committed receipts and source files that back demo/facts.ts. */
export async function loadReceipts() {
  const readJson = (p) => JSON.parse(readFileSync(p, 'utf8'));
  const shootPath = join(demo, 'public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json');
  const rtxShootPath = join(demo, 'public/receipts/wave0-rtx5070-v140k-broad-w19abal.summary.json');
  const rtxProbePath = join(demo, 'public/receipts/rtx5070_probe_receipt.json');
  const mxPath = join(demo, 'public/receipts/nov18-multi-model-72cell.summary.json');
  const mtpPath = join(demo, 'public/receipts/lane50a-m1-native-mtp-16k.summary.json');
  const rtxMtpPath = join(demo, 'public/receipts/lane50b-rtx5070-native-mtp-16k.summary.json');
  const driftDir = join(root, 'research/quant-drift/receipts');
  const { MODEL_CONFIG } = await loadModelConfig();
  const mxRaw = readFileSync(mxPath, 'utf8');
  const rtxShootRaw = readFileSync(rtxShootPath, 'utf8');
  const rtxProbeRaw = readFileSync(rtxProbePath, 'utf8');
  const mtpRaw = readFileSync(mtpPath, 'utf8');
  const rtxMtpRaw = readFileSync(rtxMtpPath, 'utf8');
  return {
    rtxMtp: JSON.parse(rtxMtpRaw),
    rtxMtpRaw,
    mtp: JSON.parse(mtpRaw),
    mtpRaw,
    shootFull: readJson(shootPath),
    rtxShootFull: JSON.parse(rtxShootRaw),
    rtxShootRaw,
    rtxProbe: JSON.parse(rtxProbeRaw),
    rtxProbeRaw,
    board: readJson(join(demo, 'scoreboard.json')),
    mx: JSON.parse(mxRaw),
    mxRaw,
    pkg: readJson(join(root, 'package.json')),
    modelConfig: MODEL_CONFIG,
    stageProfile: readJson(join(driftDir, 'qwen35-2b-w14a-m1-stage-profile.json')),
    compactTok: readJson(join(driftDir, 'qwen35-2b-w14a-compact-tokenizer-verify.json')),
    qwenShipDrift: readJson(join(driftDir, 'qwen35-2b-v140k-broad-drift-public-prompts.json')),
    qwenOldDrift: readJson(join(driftDir, 'qwen35-2b-v64k-w8e-drift-public-prompts.json')),
    gemmaDrift: readJson(join(driftDir, 'gemma4-e2b-drift.json')),
    gemmaTrain: readJson(join(driftDir, 'gemma4-e2b-w13b-train-v8k.json')),
    gemmaLive: readJson(join(driftDir, 'gemma4-e2b-w13b-m1-live-webgpu.json')),
    readmeText: readFileSync(join(root, 'README.md'), 'utf8'),
    detailsText: readFileSync(join(root, 'docs/DETAILS.md'), 'utf8'),
    gpuProbeSrc: readFileSync(join(demo, 'gpuProbe.ts'), 'utf8'),
  };
}

/** Pure fact checker: compares every fact, drift point, recovery figure and matrix cell against committed receipts. */
export function checkFacts(factsModule, receipts) {
  const fail = [];
  const { FACTS, REST_ROW, DRIFT, RECOVERY, MATRIX } = factsModule;
  const {
    shootFull, rtxShootFull, rtxShootRaw, rtxProbe, rtxProbeRaw, board, mx, mxRaw, pkg, modelConfig, stageProfile, compactTok,
    qwenShipDrift, qwenOldDrift, gemmaDrift, gemmaTrain, gemmaLive, readmeText, detailsText, gpuProbeSrc, mtp, mtpRaw, rtxMtp, rtxMtpRaw,
  } = receipts;
  const docText = detailsText ?? readmeText;

  const shoot = shootFull.summary;
  const shootCfg = shootFull.config;
  const E = shoot.engines;
  const rtxShoot = rtxShootFull.summary;
  const rtxCfg = rtxShootFull.config;
  // The RTX 5070 facts and scoreboard row come from the Lane 50B native MTP receipt; the Wave 0 RTX receipt stays as the
  // cross-platform text parity check.
  const RS = rtxMtp.summary, RX = RS.engines;
  const RT = RX['youxai/mtp2g2d2'], RP = RX['youxai/d0'], REA = RX['youxai/eagle2g2d2'];
  const checked = new Set();

  const same = (key, want, tol = 1e-9) => {
    checked.add(key);
    if (want === undefined || want === null || (typeof want === 'number' && !Number.isFinite(want))) {
      fail.push(`fact ${key}: missing or invalid receipt value (${want})`);
      return;
    }
    const got = FACTS[key]?.value;
    if (typeof want === 'number' ? !(Math.abs(Number(got) - want) <= tol) : got !== want) {
      fail.push(`fact ${key} = ${got}, receipt says ${want}`);
    }
  };

  // ------------------------------------------------------------------ 1. Hero rest state (5 facts)
  const current = board.rows.filter((r) => r.modelId === REST_ROW.modelId).sort((a, b) => b.turboToks - a.turboToks)[0];
  if (!current) {
    fail.push(`scoreboard.json has no row for modelId ${REST_ROW.modelId}`);
  } else {
    const restPromptVals = Object.values(current.perPrompt).map((p) => p.turboToks).filter((v) => typeof v === 'number');
    same('rest.turbo', current.turboToks);
    if (current.id === 'apple-m1-chrome158-macos') same('rest.turbo', E['youxai/eagle2g2d2'].meanTokPerSec);
    if (current.id === 'nvidia-rtx-5070-chrome158-windows') same('rest.turbo', RT.meanTokPerSec);
    same('rest.lo', Math.min(...restPromptVals));
    same('rest.hi', Math.max(...restPromptVals));
    same('rest.machine', current.gpu);
    const restReceipt = current.id === 'nvidia-rtx-5070-chrome158-windows' ? rtxMtp : current.id === 'apple-m1-chrome158-macos' ? mtp : null;
    same('rest.date', (restReceipt ?? shootFull).finishedAt?.slice(0, 10));
    same('rest.exact', restReceipt ? restReceipt.summary.exactness.mtpVsD0.sha256Matches : shoot.exactness.youxaiEagleVsD0.sha256Matches);
  }

  // ------------------------------------------------------------------ 1b. RTX 5070 native MTP (Lane 50B) & 2-point probe (12 facts)
  {
    const r2 = (x) => Math.round(x * 100) / 100;
    const meanOf = (e) => Object.values(e.perPrompt).reduce((a, p) => a + p.tokPerSec, 0) / Object.keys(e.perPrompt).length;
    for (const [name, e] of [['mtp', RT], ['plain', RP], ['eagle', REA]]) {
      if (Object.keys(e.perPrompt).length !== 4) fail.push(`RTX MTP receipt ${name}: expected 4 prompts`);
      if (Math.abs(r2(meanOf(e)) - e.meanTokPerSec) > 0.011) fail.push(`RTX MTP receipt ${name} mean ${e.meanTokPerSec} != mean of its prompts`);
      for (const p of Object.values(e.perPrompt)) if (p.runs !== rtxMtp.config.rounds) fail.push(`RTX MTP receipt ${name}: a prompt has ${p.runs} runs, not ${rtxMtp.config.rounds}`);
    }
    if (Math.abs(RS.ratios.mtpVsPlain - r2(RT.meanTokPerSec / RP.meanTokPerSec)) > 1e-9) fail.push('RTX MTP receipt ratios.mtpVsPlain disagrees with its means');
    if (Math.abs(RS.ratios.mtpVsEagle - Math.round((RT.meanTokPerSec / REA.meanTokPerSec) * 1e4) / 1e4) > 1e-9) fail.push('RTX MTP receipt ratios.mtpVsEagle disagrees with its means');
    same('rtx.turbo.mean', RT.meanTokPerSec);
    same('rtx.plain.mean', RP.meanTokPerSec);
    same('rtx.eagle', REA.meanTokPerSec);
    same('rtx.speedup', RS.ratios.mtpVsPlain);
    same('rtx.vs.eagle', RS.ratios.mtpVsEagle);
    same('rtx.gain', RS.ratios.mtpVsEagle);
    if (FACTS['rtx.gain']?.display !== `+${(Math.round((RT.meanTokPerSec / REA.meanTokPerSec - 1) * 1000) / 10).toFixed(1)}%`) fail.push(`fact rtx.gain display ${FACTS['rtx.gain']?.display} disagrees with the receipt means`);
    same('rtx.ttft', RT.meanTtftMs);
    same('rtx.math.turbo', RT.perPrompt.math.tokPerSec);
    const ex = RS.exactness;
    same('rtx.exact', ex.mtpVsD0.sha256Matches);
    if (ex.mtpVsD0.sha256Matches !== ex.mtpVsD0.pairs || ex.mtpVsD0.pairs !== 4 * rtxMtp.config.rounds) fail.push(`RTX MTP receipt exactness ${ex.mtpVsD0.sha256Matches}/${ex.mtpVsD0.pairs}, expected all of ${4 * rtxMtp.config.rounds}`);
    if (ex.eagleVsD0.sha256Matches !== ex.eagleVsD0.pairs) fail.push('RTX MTP receipt: EAGL1 pairs not all exact');
    if (ex.d0VsWave0.sha256Matches !== 4) fail.push(`RTX MTP receipt plain streams match Wave 0 on ${ex.d0VsWave0.sha256Matches} of 4 prompts`);
    for (const [pid, h] of Object.entries(RS.outputSha256PerPrompt)) {
      if (h.d0 !== h.mtp || h.d0 !== h.wave0 || h.wave0 !== rtxShoot.outputSha256PerPrompt?.[pid]?.d0 || h.d0 !== mtp.summary.outputSha256PerPrompt?.[pid]?.d0) {
        fail.push(`RTX MTP receipt ${pid}: plain, MTP, Wave 0 and Apple M1 hashes differ`);
      }
    }
    const streams = [...rtxMtp.extra.long.flatMap((l) => Object.values(l.modes)), ...rtxMtp.extra.chat.flatMap((c) => Object.values(c.modes)),
      ...rtxMtp.extra.reuse.shared.mtp, ...rtxMtp.extra.reuse.mixed, ...rtxMtp.extra.reuse.plainSaved, ...rtxMtp.extra.reuse.continuation.mtp];
    const ok = streams.filter((x) => x.exact === true).length;
    if (streams.length !== rtxMtp.extra.exactStreams.checked || ok !== rtxMtp.extra.exactStreams.sha256Matches) fail.push(`RTX MTP receipt extra.exactStreams ${JSON.stringify(rtxMtp.extra.exactStreams)} disagrees with its streams (${ok}/${streams.length})`);
    if (ok !== streams.length) fail.push(`RTX MTP receipt: ${streams.length - ok} extra stream(s) differ from plain`);
    same('rtx.extra.exact', ok);
    const rc = rtxMtp.config;
    if (rc.youxaiWeightsSha256 !== modelConfig.weightsSha256) fail.push(`RTX MTP receipt weights ${rc.youxaiWeightsSha256} != model.ts ${modelConfig.weightsSha256}`);
    if (rc.mtpSha256 !== modelConfig.drafterSha256) fail.push(`RTX MTP receipt head ${rc.mtpSha256} != model.ts drafterSha256 ${modelConfig.drafterSha256}`);
    if (rc.mtpSha256 !== mtp.config.mtpSha256 || rc.mtpHot !== mtp.config.mtpHot) fail.push('RTX and M1 MTP receipts ran different MTP heads');
    if (rc.youxaiEagleSha256 !== modelConfig.eagleSha256) fail.push(`RTX MTP receipt EAGL1 ${rc.youxaiEagleSha256} != model.ts eagleSha256 ${modelConfig.eagleSha256}`);
  }
  same('rtx.probe.gbs', rtxProbe.streamGBs);
  same('rtx.probe.gflops', rtxProbe.computeGFlops);

  if (rtxCfg.youxaiWeightsSha256 !== modelConfig.weightsSha256) {
    fail.push(`RTX Wave 0 receipt weights ${rtxCfg.youxaiWeightsSha256} != model.ts ${modelConfig.weightsSha256}`);
  }
  if (rtxShoot.exactness.youxaiEagleVsD0.sha256Matches !== rtxShoot.exactness.youxaiEagleVsD0.pairs || rtxShoot.exactness.youxaiEagleVsD0.pairs !== 12) {
    fail.push(`RTX Wave 0 receipt exactness expected 12/12, got ${rtxShoot.exactness.youxaiEagleVsD0.sha256Matches}/${rtxShoot.exactness.youxaiEagleVsD0.pairs}`);
  }
  for (const pid of ['json', 'math', 'code', 'prose']) {
    if (rtxShoot.sampleOutputs['youxai/d0'][pid] !== shoot.sampleOutputs['youxai/d0'][pid]
      || rtxShoot.sampleOutputs['youxai/eagle2g2d2'][pid] !== shoot.sampleOutputs['youxai/eagle2g2d2'][pid]) {
      fail.push(`RTX and M1 sampleOutputs differ on prompt ${pid}`);
    }
  }
  if (!rtxProbe.knownAnswer?.pass || rtxProbe.knownAnswer?.rows !== 16) {
    fail.push(`RTX probe knownAnswer expected 16 pass, got ${JSON.stringify(rtxProbe.knownAnswer)}`);
  }
  const rtxRow = board.rows.find((r) => r.id === 'nvidia-rtx-5070-chrome158-windows');
  if (!rtxRow || rtxRow.modelId !== modelConfig.repo) {
    fail.push(`scoreboard.json missing current-weights RTX 5070 row for ${modelConfig.repo}`);
  } else {
    if (rtxRow.plainToks !== RP.meanTokPerSec) fail.push(`scoreboard RTX plainToks ${rtxRow.plainToks} != receipt ${RP.meanTokPerSec}`);
    if (rtxRow.turboToks !== RT.meanTokPerSec) fail.push(`scoreboard RTX turboToks ${rtxRow.turboToks} != receipt ${RT.meanTokPerSec}`);
    if (rtxRow.ttftMs !== RT.meanTtftMs) fail.push(`scoreboard RTX ttftMs ${rtxRow.ttftMs} != receipt ${RT.meanTtftMs}`);
    if (rtxRow.speedup !== Math.round((RT.meanTokPerSec / RP.meanTokPerSec) * 100) / 100) fail.push(`scoreboard RTX speedup ${rtxRow.speedup} disagrees with the receipt means`);
    for (const pid of ['json', 'math', 'code', 'prose']) {
      const pp = rtxRow.perPrompt?.[pid];
      if (pp?.plainToks !== RP.perPrompt[pid].tokPerSec
        || pp?.turboToks !== RT.perPrompt[pid].tokPerSec
        || pp?.ttftMs !== RT.perPrompt[pid].ttftMs) {
        fail.push(`scoreboard RTX perPrompt.${pid} disagrees with receipt`);
      }
    }
    if (rtxRow.probe?.streamGBs !== rtxProbe.streamGBs || rtxRow.probe?.computeGFlops !== rtxProbe.computeGFlops) {
      fail.push(`scoreboard RTX probe disagrees with rtx5070_probe_receipt.json`);
    }
  }
  const calibrated = board.rows.filter((r) => r.modelId === modelConfig.repo && typeof r.plainToks === 'number' && Number.isFinite(r.probe?.streamGBs) && r.probe.streamGBs > 0);
  if (calibrated.length < 2) {
    fail.push(`scoreboard.json has ${calibrated.length} calibrated machine(s), expected at least 2`);
  }
  for (const [label, raw] of [['RTX shootout receipt', rtxShootRaw], ['RTX MTP receipt', rtxMtpRaw], ['RTX probe receipt', rtxProbeRaw]]) {
    for (const [name, re] of [['home path', /\/Users\/|\/home\/|[A-Z]:\\\\/], ['lab path', /lab-results|purrview|scratchpad|worktree/i], ['build path', /\/mnt\//],
      ['local URL', /127\.0\.0\.1|localhost|https?:\/\//], ['email', /[\w.+-]+@[\w-]+\.[\w.]+/], ['em or en dash', /[\u2013\u2014]/]]) {
      if (re.test(raw)) fail.push(`${label} leaks ${name}`);
    }
  }
  for (const needle of [
    String(RP.meanTokPerSec),
    String(RT.meanTokPerSec),
    String(REA.meanTokPerSec),
    String(RT.perPrompt.math.tokPerSec.toFixed(2)),
    `${rtxProbe.streamGBs} GB/s`,
  ]) {
    if (!docText.includes(needle)) fail.push(`docs/DETAILS.md missing RTX 5070 receipt value "${needle}"`);
  }

  // ------------------------------------------------------------------ 2. Wave 0 shootout (20 facts)
  same('m1.turbo.mean', E['youxai/eagle2g2d2'].meanTokPerSec);
  same('m1.plain.mean', E['youxai/d0'].meanTokPerSec);
  same('m1.speedup', shoot.ratios.turboVsPlain.youxaiEagle_vs_youxaiD0);
  same('m1.ttft', E['youxai/eagle2g2d2'].meanTtftMs);
  same('m1.ram.peak', Math.max(...shoot.memory.youxai.map((m) => m.physFootprintPeakMB)));
  same('m1.exact', shoot.exactness.youxaiEagleVsD0.sha256Matches);
  if (shoot.exactness.youxaiEagleVsD0.sha256Matches !== shoot.exactness.youxaiEagleVsD0.pairs) {
    fail.push('receipt exactness is not all pairs; the page claims every pair matched');
  }
  const sortedLoad = [...(shoot.load?.youxai ?? [])].sort((a, b) => a - b);
  same('m1.load', sortedLoad[Math.floor(sortedLoad.length / 2)]);
  same('tjs.mean', E.tjs.meanTokPerSec);
  same('webllm.mean', E.webllm.meanTokPerSec);
  same('ratio.plain.tjs', shoot.ratios.plainVsPlain.youxaiD0_vs_tjs);
  same('ratio.plain.webllm', shoot.ratios.plainVsPlain.youxaiD0_vs_webllm);
  same('ratio.turbo.tjs', shoot.ratios.turboVsPlain.youxaiEagle_vs_tjs);
  same('ratio.turbo.webllm', shoot.ratios.turboVsPlain.youxaiEagle_vs_webllm);

  // Quality facts: assert directly against both youxai/eagle2g2d2 and youxai/d0 with ZERO fallback.
  const qTurboJson = shoot.quality['youxai/eagle2g2d2']?.json?.first?.exactPeople;
  const qPlainJson = shoot.quality['youxai/d0']?.json?.first?.exactPeople;
  if (qTurboJson !== qPlainJson) fail.push(`receipt quality.json differs between eagle (${qTurboJson}) and d0 (${qPlainJson})`);
  same('quality.json', qTurboJson);

  const qTurboCode = shoot.quality['youxai/eagle2g2d2']?.codeTsStripped?.first?.behaviourMatches;
  const qPlainCode = shoot.quality['youxai/d0']?.codeTsStripped?.first?.behaviourMatches;
  if (qTurboCode !== qPlainCode) fail.push(`receipt quality.code differs between eagle (${qTurboCode}) and d0 (${qPlainCode})`);
  same('quality.code', qTurboCode);

  const netYouxai = shoot.network.youxai;
  same('runtime.kb', netYouxai.pageJs + (netYouxai.wasm ?? 0) + (netYouxai.otherRuntime ?? 0));
  const wasmD0 = shoot.table['youxai/d0']?.runtimeWasmBytes;
  const wasmEagle = shoot.table['youxai/eagle2g2d2']?.runtimeWasmBytes;
  if (wasmD0 !== wasmEagle || wasmD0 !== (netYouxai.wasm ?? 0)) {
    fail.push(`receipt wasm bytes inconsistent: d0=${wasmD0}, eagle=${wasmEagle}, net=${netYouxai.wasm ?? 0}`);
  }
  same('runtime.wasm', wasmD0);

  // Probe downloads 0 bytes: verify gpuProbe.ts performs no network fetch/XHR calls.
  const probeCode = gpuProbeSrc.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
  if (/\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b/.test(probeCode)) {
    fail.push('demo/gpuProbe.ts contains network APIs; probe.download cannot claim 0 MB');
  }
  same('probe.download', 0);
  same('runtime.deps', Object.keys(pkg.dependencies ?? {}).length);

  // ------------------------------------------------------------------ 3. Model & download facts (11 facts)
  // The page's drafter is the native MTP head (Lane 50A receipt); the Wave 0 receipts above were measured with the EAGL1 drafter.
  if (modelConfig.eagleSha256 !== shootCfg.youxaiEagleSha256) {
    fail.push(`model.ts eagleSha256 ${modelConfig.eagleSha256} is not the Wave 0 receipt's drafter ${shootCfg.youxaiEagleSha256}`);
  }
  if (modelConfig.drafterSha256 !== mtp.config.mtpSha256) fail.push(`model.ts drafter ${modelConfig.drafterSha256} is not the MTP receipt's head ${mtp.config.mtpSha256}`);
  if (modelConfig.drafterKind !== 'mtp') fail.push(`model.ts drafterKind ${modelConfig.drafterKind}, the MTP receipt measured 'mtp'`);
  if (modelConfig.weightsSha256 !== shootCfg.youxaiWeightsSha256) {
    fail.push(`model.ts weights ${modelConfig.weightsSha256} are not the receipt's weights ${shootCfg.youxaiWeightsSha256}`);
  }
  same('drafter.sha', mtp.config.mtpSha256);
  same('eagle.sha', shootCfg.youxaiEagleSha256);
  same('weights.sha', shootCfg.youxaiWeightsSha256);

  if (modelConfig.weightsBytes !== shootCfg.youxaiWeightsBytes) {
    fail.push(`model.ts weightsBytes ${modelConfig.weightsBytes} != receipt ${shootCfg.youxaiWeightsBytes}`);
  }
  if (modelConfig.tokenizerBytes !== compactTok.shippedBytes) {
    fail.push(`model.ts tokenizerBytes ${modelConfig.tokenizerBytes} != receipt ${compactTok.shippedBytes}`);
  }
  if (modelConfig.eagleBytes !== stageProfile.eagleBytes) {
    fail.push(`model.ts eagleBytes ${modelConfig.eagleBytes} != receipt ${stageProfile.eagleBytes}`);
  }
  if (modelConfig.drafterBytes !== mtp.config.mtpBytes) fail.push(`model.ts drafterBytes ${modelConfig.drafterBytes} != MTP receipt ${mtp.config.mtpBytes}`);
  same('download.weights', shootCfg.youxaiWeightsBytes);
  same('download.tokenizer', compactTok.shippedBytes);
  same('download.drafter', mtp.config.mtpBytes);
  same('download.eagle', stageProfile.eagleBytes);
  same('download.total', shootCfg.youxaiWeightsBytes + compactTok.shippedBytes + mtp.config.mtpBytes);

  const aboutVocab = /(\d[\d,]*)\s+of\s+(\d[\d,]*)\s+vocab rows/.exec(shootFull.about ?? '');
  const receiptVocabKept = aboutVocab ? Number(aboutVocab[1].replace(/,/g, '')) : NaN;
  const receiptVocabFull = stageProfile.decode?.attach?.config?.vocabSize;
  const aboutVocabFull = aboutVocab ? Number(aboutVocab[2].replace(/,/g, '')) : NaN;
  if (receiptVocabFull !== aboutVocabFull) fail.push(`receipt vocabFull mismatch: stageProfile=${receiptVocabFull}, about=${aboutVocabFull}`);
  if (modelConfig.vocabKept !== receiptVocabKept) fail.push(`model.ts vocabKept ${modelConfig.vocabKept} != receipt ${receiptVocabKept}`);
  if (modelConfig.vocabFull !== receiptVocabFull) fail.push(`model.ts vocabFull ${modelConfig.vocabFull} != receipt ${receiptVocabFull}`);
  same('vocab.kept', receiptVocabKept);
  same('vocab.full', receiptVocabFull);

  const kMatch = Object.keys(E).map((k) => /^youxai\/eagle(\d+)/.exec(k)).find(Boolean);
  const receiptK = kMatch ? Number(kMatch[1]) : NaN;
  if (modelConfig.K !== receiptK) fail.push(`model.ts K=${modelConfig.K} != receipt K=${receiptK}`);
  same('drafter.k', receiptK);

  // ------------------------------------------------------------------ 3b. Native MTP head, Apple M1 (Lane 50A receipt, 12 facts)
  {
    const S = mtp.summary, ME = S.engines, T = ME['youxai/mtp2g2d2'], P = ME['youxai/d0'], EA = ME['youxai/eagle2g2d2'];
    const r2 = (x) => Math.round(x * 100) / 100;
    const meanOf = (e, k) => Object.values(e.perPrompt).reduce((a, p) => a + p[k], 0) / Object.keys(e.perPrompt).length;
    for (const [name, e] of [['mtp', T], ['plain', P], ['eagle', EA]]) {
      if (Object.keys(e.perPrompt).length !== 4) fail.push(`MTP receipt ${name}: expected 4 prompts`);
      if (Math.abs(r2(meanOf(e, 'tokPerSec')) - e.meanTokPerSec) > 0.011) fail.push(`MTP receipt ${name} mean ${e.meanTokPerSec} != mean of its prompts`);
      for (const p of Object.values(e.perPrompt)) if (p.runs !== mtp.config.rounds) fail.push(`MTP receipt ${name}: a prompt has ${p.runs} runs, not ${mtp.config.rounds}`);
    }
    same('mtp.m1.turbo', T.meanTokPerSec);
    same('mtp.m1.plain', P.meanTokPerSec);
    same('mtp.m1.eagle', EA.meanTokPerSec);
    same('mtp.m1.speedup', S.ratios.mtpVsPlain);
    if (Math.abs(S.ratios.mtpVsPlain - r2(T.meanTokPerSec / P.meanTokPerSec)) > 1e-9) fail.push('MTP receipt ratios.mtpVsPlain disagrees with its means');
    if (Math.abs(S.ratios.mtpVsEagle - Math.round((T.meanTokPerSec / EA.meanTokPerSec) * 1e4) / 1e4) > 1e-9) fail.push('MTP receipt ratios.mtpVsEagle disagrees with its means');
    same('mtp.m1.vs.eagle', S.ratios.mtpVsEagle);
    same('mtp.m1.gain', S.ratios.mtpVsEagle);
    same('mtp.m1.tau', T.meanTau);
    same('mtp.m1.ttft', T.meanTtftMs);
    const ex = S.exactness;
    same('mtp.m1.exact', ex.mtpVsD0.sha256Matches);
    if (ex.mtpVsD0.sha256Matches !== ex.mtpVsD0.pairs || ex.mtpVsD0.pairs !== 4 * mtp.config.rounds) fail.push(`MTP receipt exactness ${ex.mtpVsD0.sha256Matches}/${ex.mtpVsD0.pairs}, expected all of ${4 * mtp.config.rounds}`);
    if (ex.eagleVsD0.sha256Matches !== ex.eagleVsD0.pairs) fail.push('MTP receipt: EAGL1 pairs not all exact');
    if (ex.d0VsWave0.sha256Matches !== 4) fail.push(`MTP receipt plain streams match Wave 0 on ${ex.d0VsWave0.sha256Matches} of 4 prompts`);
    for (const [pid, h] of Object.entries(S.outputSha256PerPrompt)) {
      if (h.d0 !== h.mtp || h.d0 !== h.wave0 || h.wave0 !== rtxShoot.outputSha256PerPrompt?.[pid]?.d0) fail.push(`MTP receipt ${pid}: plain, MTP and Wave 0 hashes differ`);
    }
    const longMax = Math.max(...mtp.extra.long.map((l) => l.promptTokens));
    same('mtp.long.tokens', longMax);
    if (longMax <= 512) fail.push('MTP receipt: no long prompt past one 512-token prefill chunk');
    const streams = [...mtp.extra.long.flatMap((l) => Object.values(l.modes)), ...mtp.extra.chat.flatMap((c) => Object.values(c.modes)),
      ...mtp.extra.reuse.shared.mtp, ...mtp.extra.reuse.mixed, ...mtp.extra.reuse.plainSaved, ...mtp.extra.reuse.continuation.mtp];
    const ok = streams.filter((x) => x.exact === true).length;
    if (streams.length !== mtp.extra.exactStreams.checked || ok !== mtp.extra.exactStreams.sha256Matches) fail.push(`MTP receipt extra.exactStreams ${JSON.stringify(mtp.extra.exactStreams)} disagrees with its streams (${ok}/${streams.length})`);
    if (ok !== streams.length) fail.push(`MTP receipt: ${streams.length - ok} extra stream(s) differ from plain`);
    same('mtp.extra.exact', ok);
    if (mtp.extra.chat.length !== 3) fail.push(`MTP receipt: chat has ${mtp.extra.chat.length} turns, expected 3`);
    same('mtp.hot', mtp.config.mtpHot);
    if (modelConfig.mtpHot !== mtp.config.mtpHot) fail.push(`model.ts mtpHot ${modelConfig.mtpHot} != MTP receipt ${mtp.config.mtpHot}`);
    if (mtp.config.youxaiWeightsSha256 !== modelConfig.weightsSha256) fail.push('MTP receipt weights are not the shipped weights');
    if (mtp.config.youxaiEagleSha256 !== modelConfig.eagleSha256) fail.push('MTP receipt EAGL1 is not model.ts eagleSha256');
    // Both current scoreboard rows are native MTP receipts (Lane 50A on the M1, Lane 50B on the RTX 5070), labelled by their drafter field.
    const m1 = board.rows.find((r) => r.id === 'apple-m1-chrome158-macos');
    if (!m1) fail.push('scoreboard.json has no Apple M1 row');
    else {
      if (m1.drafter !== 'mtp') fail.push(`scoreboard M1 drafter ${m1.drafter}, expected mtp`);
      if (m1.plainToks !== P.meanTokPerSec || m1.turboToks !== T.meanTokPerSec || m1.ttftMs !== T.meanTtftMs) fail.push('scoreboard M1 row disagrees with the MTP receipt means');
      if (m1.speedup !== r2(T.meanTokPerSec / P.meanTokPerSec)) fail.push(`scoreboard M1 speedup ${m1.speedup} != ${r2(T.meanTokPerSec / P.meanTokPerSec)}`);
      for (const pid of ['json', 'math', 'code', 'prose']) {
        const pp = m1.perPrompt?.[pid];
        if (pp?.plainToks !== P.perPrompt[pid].tokPerSec || pp?.turboToks !== T.perPrompt[pid].tokPerSec || pp?.ttftMs !== T.perPrompt[pid].ttftMs) fail.push(`scoreboard M1 perPrompt.${pid} disagrees with the MTP receipt`);
      }
    }
    if (rtxRow && rtxRow.drafter !== 'mtp') fail.push(`scoreboard RTX drafter ${rtxRow.drafter}, its receipt is native MTP`);
    for (const r of board.rows) if (!['mtp', 'eagl1'].includes(r.drafter)) fail.push(`scoreboard row ${r.id} has no drafter label`);
    for (const needle of [String(T.meanTokPerSec), String(EA.meanTokPerSec), mtp.config.mtpSha256]) if (!docText.includes(needle)) fail.push(`docs/DETAILS.md missing MTP receipt value "${needle}"`);
    for (const [name, re] of [['home path', /\/Users\/|\/home\/|[A-Z]:\\\\/], ['lab path', /lab-results|purrview|scratchpad|worktree/i], ['build path', /\/mnt\//],
      ['local URL', /127\.0\.0\.1|localhost|https?:\/\//], ['email', /[\w.+-]+@[\w-]+\.[\w.]+/], ['em or en dash', /[\u2013\u2014]/]]) {
      if (re.test(mtpRaw)) fail.push(`MTP receipt leaks ${name}`);
    }
  }

  // ------------------------------------------------------------------ 4. Rewind stage profile & DeltaNet buffers (6 facts)
  same('stage.draft', stageProfile.decode?.profile?.draft);
  same('stage.verify', stageProfile.decode?.profile?.verify);

  // Qwen3.5-2B DeltaNet verify side buffer (18 layers * 16 heads * 128 * 128 * 4 B = 18.874 MB -> 18.9 MB)
  // and 8-column saved projection buffer (18 layers * 8 cols * 8224 * 4 B = 4.737 MB -> 4.7 MB).
  const geomSideMB = Number(((18 * 16 * 128 * 128 * 4) / 1e6).toFixed(1));
  const geomProjMB = Number(((18 * 8 * 8224 * 4) / 1e6).toFixed(1));
  const readmeSide = /an\s+([\d.]+)\s+MB\s+side buffer/.exec(docText);
  const readmeProj = /a\s+([\d.]+)\s+MB\s+projection buffer/.exec(docText);
  const readmeCommit = /\(([\d.]+)\s+ms\s+to commit a full accept/.exec(docText);
  const readmeReplay = /([\d.]+\s+to\s+[\d.]+)\s+ms\s+to replay a partial one/.exec(docText);
  if (!readmeSide || Number(readmeSide[1]) !== geomSideMB) {
    fail.push(`docs/DETAILS.md side buffer (${readmeSide?.[1]}) disagrees with DeltaNet geometry (${geomSideMB} MB)`);
  }
  if (!readmeProj || Number(readmeProj[1]) !== geomProjMB) {
    fail.push(`docs/DETAILS.md projection buffer (${readmeProj?.[1]}) disagrees with DeltaNet geometry (${geomProjMB} MB)`);
  }
  same('stage.side', geomSideMB);
  same('stage.proj', geomProjMB);
  same('stage.commit', readmeCommit ? Number(readmeCommit[1]) : NaN);
  same('stage.replay', readmeReplay ? readmeReplay[1] : undefined);

  // ------------------------------------------------------------------ 5. Drift panel points & RECOVERY against receipts
  {
    const ship = qwenShipDrift.splits.all;
    const old = qwenOldDrift.splits.all;
    const wantQwen = [
      ['bf16', ship.bf16_vs_fp32],
      ['4-bit', ship.sim4_vs_fp32],
      ['4-bit + LoRA', old.sim4_vs_fp32],
    ];
    const qDots = DRIFT?.qwen?.dots ?? [];
    if (qDots.length !== wantQwen.length) {
      fail.push(`drift.qwen.dots length is ${qDots.length}, expected ${wantQwen.length}`);
    }
    for (let i = 0; i < wantQwen.length; i++) {
      const [label, pair] = wantQwen[i];
      const d = qDots[i];
      if (!d || d.label !== label) {
        fail.push(`drift.qwen.dots[${i}] expected label "${label}", got "${d?.label}"`);
        continue;
      }
      if (d.cos.toFixed(4) !== pair.mean_cosine.toFixed(4) || d.argmax.toFixed(2) !== (pair.argmax_agreement * 100).toFixed(2)) {
        fail.push(`drift qwen "${label}": page ${d.cos}/${d.argmax}, receipt ${pair.mean_cosine}/${pair.argmax_agreement}`);
      }
    }

    const gAll = gemmaDrift.splits.all;
    const wantGemma = [
      ['bf16', gAll.bf16_vs_fp32],
      ['4-bit', gAll.ptq_sim4_vs_fp32],
      ['QAT', gAll.qat_mobile_vs_fp32],
    ];
    const gDots = DRIFT?.gemma?.dots ?? [];
    if (gDots.length !== wantGemma.length) {
      fail.push(`drift.gemma.dots length is ${gDots.length}, expected ${wantGemma.length}`);
    }
    for (let i = 0; i < wantGemma.length; i++) {
      const [label, pair] = wantGemma[i];
      const d = gDots[i];
      if (!d || d.label !== label) {
        fail.push(`drift.gemma.dots[${i}] expected label "${label}", got "${d?.label}"`);
        continue;
      }
      if (d.cos.toFixed(4) !== pair.mean_cosine.toFixed(4) || d.argmax.toFixed(2) !== (pair.argmax_agreement * 100).toFixed(2)) {
        fail.push(`drift gemma "${label}": page ${d.cos}/${d.argmax}, receipt ${pair.mean_cosine}/${pair.argmax_agreement}`);
      }
    }

    // Explicit guard against the withdrawn v64k-w8e 0.8667 figure slipping back into any drift dot.
    for (const [model, group] of Object.entries(DRIFT ?? {})) {
      for (const d of group?.dots ?? []) {
        if (Number(d.cos).toFixed(4) === '0.8667') {
          fail.push(`drift.${model} dot "${d.label}" contains withdrawn figure 0.8667`);
        }
      }
    }

    // Gemma drafter recovery receipt (gemma4-e2b-w13b-train-v8k.json + gemma4-e2b-w13b-m1-live-webgpu.json).
    const beforeK4 = gemmaTrain.replay?.wave4_q4?.qat?.w12a_test?.K4;
    const afterK4 = gemmaTrain.replay?.w13b_q4?.qat?.w12a_test?.K4;
    const beforeK1 = gemmaTrain.replay?.wave4_q4?.qat?.w12a_test?.K1?.all;
    const afterK1 = gemmaTrain.replay?.w13b_q4?.qat?.w12a_test?.K1?.all;
    const domKeys = Object.keys(afterK4 ?? {}).filter((k) => k !== 'all');
    const domUp = domKeys.filter((k) => afterK4[k].tau > beforeK4[k].tau).length;
    const liveExactWant = `${gemmaLive.totals.totalRuns - gemmaLive.totals.sha256Mismatches}/${gemmaLive.totals.totalRuns}`;

    if (!RECOVERY) {
      fail.push('RECOVERY object missing from demo/facts.ts');
    } else {
      if (Number(RECOVERY.before?.tau).toFixed(3) !== Number(beforeK4?.all?.tau).toFixed(3)) {
        fail.push(`RECOVERY.before.tau = ${RECOVERY.before?.tau}, receipt says ${beforeK4?.all?.tau}`);
      }
      if (Number(RECOVERY.before?.alpha1).toFixed(4) !== Number(beforeK1?.alpha?.[0]).toFixed(4)) {
        fail.push(`RECOVERY.before.alpha1 = ${RECOVERY.before?.alpha1}, receipt says ${beforeK1?.alpha?.[0]}`);
      }
      if (Number(RECOVERY.after?.tau).toFixed(3) !== Number(afterK4?.all?.tau).toFixed(3)) {
        fail.push(`RECOVERY.after.tau = ${RECOVERY.after?.tau}, receipt says ${afterK4?.all?.tau}`);
      }
      if (Number(RECOVERY.after?.alpha1).toFixed(4) !== Number(afterK1?.alpha?.[0]).toFixed(4)) {
        fail.push(`RECOVERY.after.alpha1 = ${RECOVERY.after?.alpha1}, receipt says ${afterK1?.alpha?.[0]}`);
      }
      if (RECOVERY.domainsUp !== `${domUp} of ${domKeys.length}`) {
        fail.push(`RECOVERY.domainsUp = ${RECOVERY.domainsUp}, receipt says ${domUp} of ${domKeys.length}`);
      }
      if (RECOVERY.liveExact !== liveExactWant) {
        fail.push(`RECOVERY.liveExact = ${RECOVERY.liveExact}, receipt says ${liveExactWant}`);
      }
    }
  }

  // ------------------------------------------------------------------ 6. Multi-model matrix (13 facts)
  const subset = (a, b, path = 'MATRIX') => {
    if (a === null || typeof a !== 'object') { if (a !== b) fail.push(`${path}: page has ${a}, receipt has ${b}`); return; }
    if (b === null || typeof b !== 'object') { fail.push(`${path}: missing in receipt`); return; }
    if (Array.isArray(a) && (!Array.isArray(b) || a.length !== b.length)) { fail.push(`${path}: array length differs`); return; }
    for (const k of Object.keys(a)) subset(a[k], b[k], `${path}.${k}`);
  };
  subset(MATRIX, mx);
  const mxCells = mx.cells;
  const best = (c, k, better) => c.rows.filter((r) => r.status !== 'fail').reduce((x, y) => (better(y[k], x[k]) ? y : x)).engine;
  const recount = {};
  for (const dev of Object.keys(mx.devices)) {
    const cs = mxCells.filter((c) => c.device === dev);
    recount[dev] = {
      cells: cs.length,
      decode: cs.filter((c) => best(c, 'decodeTps', (a, b) => a > b) === 'ours').length,
      ttft: cs.filter((c) => best(c, 'ttftMs', (a, b) => a < b) === 'ours').length,
    };
    for (const c of cs) {
      if (best(c, 'decodeTps', (a, b) => a > b) !== c.fastestDecode) fail.push(`receipt ${c.model} ${dev} ${c.length}: fastestDecode disagrees with its rows`);
      if (best(c, 'ttftMs', (a, b) => a < b) !== c.fastestTtft) fail.push(`receipt ${c.model} ${dev} ${c.length}: fastestTtft disagrees with its rows`);
    }
    if (mx.tally[dev].youxaiFastestDecode !== recount[dev].decode || mx.tally[dev].youxaiFastestTtft !== recount[dev].ttft) {
      fail.push(`receipt tally for ${dev} disagrees with its rows`);
    }
  }
  const allRows = mxCells.flatMap((c) => c.rows);
  const ours = allRows.filter((r) => r.engine === 'ours');
  same('matrix.models', mx.models.length);
  same('matrix.families', new Set(mx.models.map((m) => m.family)).size);
  same('matrix.cells', mxCells.length);
  same('matrix.gpus', Object.keys(mx.devices).length);
  same('matrix.ctx.min', mx.lengths[0]);
  same('matrix.ctx.max', mx.lengths[mx.lengths.length - 1]);
  same('matrix.m1.decode', recount.m1.decode);
  same('matrix.m1.ttft', recount.m1.ttft);
  same('matrix.rtx.decode', recount.rtx5070.decode);
  same('matrix.rtx.ttft', recount.rtx5070.ttft);
  same('matrix.ours.fail', ours.filter((r) => r.status !== 'ok').length);
  same('matrix.rival.fail', allRows.filter((r) => r.engine !== 'ours' && r.status === 'fail').length);
  same('matrix.rival.wins', mxCells.reduce((n, c) => n + (c.fastestTtft !== 'ours') + (c.fastestDecode !== 'ours'), 0));

  const expectedRivalWins = mxCells.flatMap((c) => {
    const out = [];
    const oursRow = c.rows.find((r) => r.engine === 'ours');
    const of = (e) => c.rows.find((r) => r.engine === e);
    if (c.fastestTtft !== 'ours') out.push({ model: c.model, device: c.device, length: c.length, metric: 'ttft', rival: c.fastestTtft, rivalValue: of(c.fastestTtft).ttftMs, youxaiValue: oursRow.ttftMs });
    if (c.fastestDecode !== 'ours') out.push({ model: c.model, device: c.device, length: c.length, metric: 'decode', rival: c.fastestDecode, rivalValue: of(c.fastestDecode).decodeTps, youxaiValue: oursRow.decodeTps });
    return out;
  });
  if (JSON.stringify(mx.rivalWins) !== JSON.stringify(expectedRivalWins)) fail.push('receipt rivalWins disagrees with its cell rows');
  if (FACTS['matrix.m1.decode'].display !== `${recount.m1.decode} of ${recount.m1.cells}`) fail.push('matrix.m1.decode display disagrees with the receipt');
  if (FACTS['matrix.rtx.decode'].display !== `${recount.rtx5070.decode} of ${recount.rtx5070.cells}`) fail.push('matrix.rtx.decode display disagrees with the receipt');
  if (ours.some((r) => r.sessions !== 6 || r.oracleMismatches !== 0)) fail.push('receipt: a YouxAI row is not 6 sessions with 0 cross-session mismatches');
  if (allRows.some((r) => r.engine !== 'ours' && r.status === 'ok' && r.sessions !== 3)) fail.push('receipt: a clean rival row is not 3 sessions');
  for (const [name, re] of [['home path', /\/Users\/|\/home\/|[A-Z]:\\\\/], ['lab path', /lab-results|purrview|scratchpad|worktree/i], ['build path', /\/mnt\//],
    ['local URL', /127\.0\.0\.1|localhost|https?:\/\//], ['email', /[\w.+-]+@[\w-]+\.[\w.]+/], ['em or en dash', /[\u2013\u2014]/]]) {
    if (re.test(mxRaw)) fail.push(`multi-model receipt leaks ${name}`);
  }

  // ------------------------------------------------------------------ 6b. Short README speed table must match docs/DETAILS.md
  if (detailsText && readmeText) {
    const tableLines = readmeText.split('\n').filter((l) => /^\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*$/.test(l));
    const dataRows = tableLines.slice(2);
    if (dataRows.length === 0) {
      fail.push('README.md speed table not found for DETAILS.md cross-check');
    }
    for (const row of dataRows) {
      const cells = row.split('|').slice(1, -1).map((c) => c.trim());
      for (const cell of cells.slice(2)) {
        if (!cell) continue;
        // Strip leading "about " so e.g. "about 43" matches "about 9 and 43" in DETAILS.md while verifying exact numbers/ranges.
        const core = cell.replace(/^about\s+/i, '');
        if (!detailsText.includes(core)) {
          fail.push(`README.md speed table value "${cell}" (core "${core}") is missing from docs/DETAILS.md`);
        }
      }
    }
  }

  // ------------------------------------------------------------------ 7. Completeness invariant (0 blind spots)
  const unchecked = Object.keys(FACTS).filter((k) => !checked.has(k));
  if (unchecked.length) fail.push(`unchecked fact(s) in demo/facts.ts (${unchecked.length}): ${unchecked.join(', ')}`);

  return fail;
}

/** Scan demo/index.html and demo/*.ts for typed numbers or unknown fact placeholders. */
export function checkTemplates(FACTS) {
  const fail = [];
  const NUM = /(?<![\w#.\-/])\d[\d,]*(?:\.\d+)?(?:\s?(?:tok\/s|GB|MB|KB|ms)\b|x(?![\w]))/g;
  function scan(file, text) {
    text.split('\n').forEach((line, i) => {
      if (line.includes('fact-ok')) return;
      for (const m of line.matchAll(NUM)) fail.push(`${file}:${i + 1} typed number "${m[0]}" (use a fact): ${line.trim().slice(0, 120)}`);
    });
  }

  const html = readFileSync(join(demo, 'index.html'), 'utf8');
  for (const m of html.matchAll(/\{\{([a-z0-9.]+)(?:\|v)?\}\}|data-fact(?:-v)?="([^"]+)"/gi)) {
    const k = m[1] ?? m[2];
    if (!FACTS[k]) fail.push(`index.html names an unknown fact: ${k}`);
  }
  const htmlText = html
    .replace(/\{\{[^}]+\}\}/g, '')
    .replace(/<script[\s\S]*?<\/script>/g, (s) => s.replace(/[^\n]/g, ' '))
    .replace(/<svg[\s\S]*?<\/svg>/g, (s) => s.replace(/[^\n]/g, ' '))
    .replace(/\s(?:d|viewBox|href|width|height|points|rx|cx|cy|r|x|y|x1|x2|y1|y2|stroke-width)="[^"]*"/g, (s) => s.replace(/[^\n]/g, ' '));
  scan('demo/index.html', htmlText);

  const GENERATED = new Set(['facts.ts', 'model.ts', 'shootout.ts', 'receipts.ts', 'multimodel.ts']);
  for (const name of readdirSync(demo).filter((n) => n.endsWith('.ts') && !GENERATED.has(n))) {
    const src = readFileSync(join(demo, name), 'utf8');
    // Comments out, then keep only string literal bodies with their ${} expressions removed, line positions intact.
    const noComments = src.replace(/\/\*[\s\S]*?\*\//g, (s) => s.replace(/[^\n]/g, ' ')).replace(/(^|[^:'"`\\])\/\/.*$/gm, '$1');
    let strings = noComments.replace(/[^\n]/g, ' ');
    for (const m of noComments.matchAll(/'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*"|`(?:[^`\\]|\\.)*`/g)) {
      const body = m[0].replace(/\$\{(?:[^{}]|\{[^{}]*\})*\}/g, (s) => s.replace(/[^\n]/g, ' '));
      strings = strings.slice(0, m.index) + body + strings.slice(m.index + body.length);
    }
    const lines = src.split('\n');
    strings.split('\n').forEach((line, i) => {
      if (lines[i]?.includes('fact-ok')) return;
      for (const m of line.matchAll(NUM)) fail.push(`demo/${name}:${i + 1} typed number "${m[0]}" (use a fact): ${lines[i].trim().slice(0, 120)}`);
    });
  }
  return fail;
}

const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const [factsModule, receipts] = await Promise.all([loadFacts(), loadReceipts()]);
  const fail = [...checkFacts(factsModule, receipts), ...checkTemplates(factsModule.FACTS)];
  if (fail.length) {
    console.error(`check-demo-facts: ${fail.length} problem(s)\n  ${fail.join('\n  ')}`);
    process.exit(1);
  }
  console.log(`check-demo-facts: ok (${Object.keys(factsModule.FACTS).length}/${Object.keys(factsModule.FACTS).length} facts, 6/6 drift dots, recovery, receipts agree, no typed numbers)`);
}
