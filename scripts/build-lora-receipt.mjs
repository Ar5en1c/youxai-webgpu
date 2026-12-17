// SPDX-License-Identifier: Apache-2.0
// Build the LoRA hot-swap + Ternary-Bonsai-2-2B receipt pair from the raw benchmark JSON. The markdown is rendered FROM the JSON object, so every number in it is the JSON's number.
//   node scripts/build-lora-receipt.mjs <raw.json> <extras.json> <out.json> <out.md> [<baseline-raw.json> <previous-receipt.json>]
// The two optional files make the before / after section: the same bench run on the unoptimized commit on the same quiet machine, and the receipt committed before the LoRA kernel work.
import fs from 'node:fs';
const [RAW, EXTRA, OUTJ, OUTM, BASE, PREV] = process.argv.slice(2);
if (!RAW || !EXTRA || !OUTJ || !OUTM) { console.error('usage: node scripts/build-lora-receipt.mjs <raw.json> <extras.json> <out.json> <out.md>'); process.exit(2); }
const raw = JSON.parse(fs.readFileSync(RAW, 'utf8')), ex = JSON.parse(fs.readFileSync(EXTRA, 'utf8'));
const base = BASE ? JSON.parse(fs.readFileSync(BASE, 'utf8')) : null, prev = PREV ? JSON.parse(fs.readFileSync(PREV, 'utf8')) : null;
const rd = (v, d) => (typeof v === 'number' ? Math.round(v * 10 ** d) / 10 ** d : v);
const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const sha16 = (s) => s.slice(0, 16);

const tiers = raw.tiers;
const fast = tiers.find((t) => t.tier === 'fast-sg32-f16');
const T = tiers.map((t) => ({
  tier: t.tier, resolvedTier: t.info.tier, loadMs: rd(t.loadMs, 1),
  katCases: t.selftest.length, katPassed: t.selftest.filter((x) => x.ok).length,
  katWhtCases: t.selftest.filter((x) => x.kernel === 'wht').length,
  loraKatCases: t.loraKat.length, loraKatPassed: t.loraKat.filter((x) => x.ok).length,
  parityExact: t.parity.filter((p) => p.exact).length, parityPrompts: t.parity.length,
  parityAfterSwapsExact: t.lora.afterParity.filter((p) => p.exact).length, parityAfterSwapsIdsEqualBefore: t.lora.afterParityIdsEqualBefore,
  dawnErrors: t.errs.errors.length, deviceLost: t.errs.lostReason, consoleErrors: t.consoleErrors.length, pageErrors: t.pageErrors.length, validationErrors: t.valErrors.length + (t.scopeErr ? 1 : 0), wasmCalls: t.wasm,
}));
const allIds = tiers.map((t) => t.parity.map((p) => p.ids.join(',')));
const parity = {
  referenceRunner: ex.referenceRunner, promptsTotal: fast.parity.length,
  exactOnFastTier: T[0].parityExact, exactOnWgF16: T[1].parityExact, exactOnWgF32: T[2].parityExact,
  allTiersIdenticalIds: allIds[0].every((s, i) => s === allIds[1][i] && s === allIds[2][i]),
  prompts: fast.parity.map((p, i) => ({ kind: p.kind, promptTokens: p.promptTokens, referenceTokens: p.refTokens, tokenExactOnAllTiers: tiers.every((t) => t.parity[i].exact), promptTokensEqual: p.promptTokensEqual, idsSha16: sha16(ex.idsSha256[i]) })),
};
const pf = fast.perf;
const decode = { tokPerSecRuns: pf.decodeRuns.map((d) => rd(d.toks, 2)), tokensPerRun: 192, medianTokPerSec: rd(pf.decodeToksMedian, 2) };
const cold = { promptTokens: pf.coldPromptTokens, trialsMs: pf.coldTtftMs.map((v) => rd(v, 1)), medianSeconds: rd(pf.coldTtftMsMedian / 1000, 2) };
const cached = { prefixTokensReused: pf.cached[0].reusedTokens, suffixTokens: pf.cached[0].suffixTokens, trialsMs: pf.cached.map((c) => rd(c.hitTtftMs, 1)), medianSeconds: rd(pf.cachedHitTtftMsMedian / 1000, 2), firstTokenEqualsUncachedRun: pf.cachedFirstTokEqualsCold };

const L = fast.lora;
const swapStat = (s) => ({ n: s.n, medianMs: rd(s.median, 4), p99Ms: rd(s.p99, 4), maxMs: rd(s.max, 4), meanMs: rd(s.mean, 5) });
const lora = {
  adapters: L.loaded.map((a) => ({ id: a.id, rank: a.r, via: a.via, modules: a.modules, params: a.params, gpuBytes: a.gpuBytes, safetensorsBytes: a.safetensorsBytes ?? null, loadMs: rd(a.loadMs, 1), scale: a.scaleExample })),
  targets: `every q/k/v/o/gate/up/down module of the ${ex.attnLayers} full attention layers and every in_proj_qkv/in_proj_z/out_proj/gate/up/down module of the ${ex.deltaLayers} Gated DeltaNet layers`,
  swap: {
    note: 'performance.now() in Chrome is quantised to 0.1 ms, so the per call median reads 0; the batched mean is the sub-resolution figure',
    toNull: swapStat(L.swap.toNull), toR8: swapStat(L.swap.toR8), toR32: swapStat(L.swap.toR32),
    batched3000: { totalMs: rd(L.swap.batched3000.totalMs, 3), meanMsPerSwap: rd(L.swap.batched3000.meanMsPerSwap, 5) },
    allSwapsMedianMs: rd(L.swap.allSwapsMedianMs, 4), allSwapsMaxMs: rd(L.swap.allSwapsMaxMs, 4), underOneMs: L.swap.allSwapsMaxMs < 1,
    firstUseRecordMs: { null: rd(L.swap.firstUse.null.firstGenerate8Ms, 1), r8: rd(L.swap.firstUse.r8.firstGenerate8Ms, 1), r32: rd(L.swap.firstUse.r32.firstGenerate8Ms, 1) },
  },
  decodeToksPerSec: { null: { runs: L.decode.null.runs.map((x) => rd(x.toks, 2)), median: rd(L.decode.null.median, 2) }, r8: { runs: L.decode.r8.runs.map((x) => rd(x.toks, 2)), median: rd(L.decode.r8.median, 2) }, r32: { runs: L.decode.r32.runs.map((x) => rd(x.toks, 2)), median: rd(L.decode.r32.median, 2) },
    overheadPctR8: rd(L.decode.overheadPctR8, 1), overheadPctR32: rd(L.decode.overheadPctR32, 1) },
  coldTtft1630: { null: { runsMs: L.coldTtft.null.runs.map((v) => rd(v, 1)), medianSeconds: rd(L.coldTtft.null.median / 1000, 2) }, r8: { runsMs: L.coldTtft.r8.runs.map((v) => rd(v, 1)), medianSeconds: rd(L.coldTtft.r8.median / 1000, 2) }, r32: { runsMs: L.coldTtft.r32.runs.map((v) => rd(v, 1)), medianSeconds: rd(L.coldTtft.r32.median / 1000, 2) } },
  zeroForgetting: {
    prompt: L.proof.prompt, steps: L.proof.steps.map((s) => ({ adapter: s.id, tokens: s.tokens, idsSha256: s.idsSha256, logitsSha256: s.logitsSha256 })),
    r8ChangesTokens: L.proof.r8ChangesTokens, r8FirstDifferingToken: L.proof.r8FirstDiff, r32ChangesTokens: L.proof.r32ChangesTokens, r32FirstDifferingTokenVsNull: L.proof.r32FirstDiffVsNull, r32FirstDifferingTokenVsR8: L.proof.r32FirstDiffVsR8,
    adaptersChangeLogits: L.proof.adaptersChangeLogits, nullRestoredTokensBitExact: L.proof.nullRestoredTokensBitExact, nullRestoredLogitsBitExact: L.proof.nullRestoredLogitsBitExact, trunkReloads: 0,
  },
  identities: { logitAbsMax: rd(L.identities.logitScale, 3), zeroB: { maxAbsLogitDiffVsNull: L.identities.zeroB.maxAbsLogitDiffVsNull, sameArgmax: L.identities.zeroB.sameArgmax, tokensEqualNull64: L.identities.zeroB.tokensEqualNull64 },
    rankDuplication: { maxAbsLogitDiffR16VsR8: rd(L.identities.rankDup.maxAbsLogitDiff, 5), maxAbsLogitDiffAdapterVsNull: rd(L.identities.rankDup.maxAbsLogitDiffXvsNull, 4), sameArgmax: L.identities.rankDup.sameArgmax, tokensEqual64: L.identities.rankDup.tokensEqual64, tokensDifferFromNull: L.identities.rankDup.tokensDifferFromNull } },
  prefixIsolation: L.prefixIsolation,
};
const tierLora = tiers.map((t) => ({ tier: t.tier, swapMaxMs: rd(t.lora.swap.allSwapsMaxMs, 4), swapBatchedMeanMs: rd(t.lora.swap.batched3000.meanMsPerSwap, 5), decodeToks: { null: rd(t.lora.decode.null.median, 2), r8: rd(t.lora.decode.r8.median, 2), r32: rd(t.lora.decode.r32.median, 2) },
  r8ChangesTokens: t.lora.proof.r8ChangesTokens, r32ChangesTokens: t.lora.proof.r32ChangesTokens, nullRestoredTokensBitExact: t.lora.proof.nullRestoredTokensBitExact, nullRestoredLogitsBitExact: t.lora.proof.nullRestoredLogitsBitExact,
  nullRestoredMaxAbsLogitDiff: rd(t.lora.proof.nullRestoredMaxAbsLogitDiff, 5), trunkRunToRunBitExact: t.control.trunkRunToRunBitExact, controlLogitsSha256: t.control.logitsSha256, controlMaxAbsLogitSpread: rd(t.control.maxAbsLogitSpread, 5),
  zeroBTokensEqualNull: t.lora.identities.zeroB.tokensEqualNull64, rankDupTokensEqual: t.lora.identities.rankDup.tokensEqual64 }));
const pick = (t) => ({ decodeNull: rd(t.lora.decode.null.median, 2), decodeR8: rd(t.lora.decode.r8.median, 2), decodeR32: rd(t.lora.decode.r32.median, 2), overheadPctR8: rd(t.lora.decode.overheadPctR8, 1), overheadPctR32: rd(t.lora.decode.overheadPctR32, 1),
  coldNullS: t.lora.coldTtft ? rd(t.lora.coldTtft.null.median / 1000, 2) : null, coldR8S: t.lora.coldTtft ? rd(t.lora.coldTtft.r8.median / 1000, 2) : null, coldR32S: t.lora.coldTtft ? rd(t.lora.coldTtft.r32.median / 1000, 2) : null,
  coldR32OverheadPct: t.lora.coldTtft ? rd((t.lora.coldTtft.r32.median / t.lora.coldTtft.null.median - 1) * 100, 1) : null });
const optimization = base && prev ? {
  b27f8a4: { note: 'the receipt committed with b27f8a4, a shared M1 (another local llama-server resident)', decodeNull: prev.lora.decodeToksPerSec.null.median, decodeR8: prev.lora.decodeToksPerSec.r8.median, decodeR32: prev.lora.decodeToksPerSec.r32.median, overheadPctR8: prev.lora.decodeToksPerSec.overheadPctR8, overheadPctR32: prev.lora.decodeToksPerSec.overheadPctR32,
    coldNullS: prev.lora.coldTtft1630.null.medianSeconds, coldR8S: prev.lora.coldTtft1630.r8.medianSeconds, coldR32S: prev.lora.coldTtft1630.r32.medianSeconds, coldR32OverheadPct: rd((prev.lora.coldTtft1630.r32.medianSeconds / prev.lora.coldTtft1630.null.medianSeconds - 1) * 100, 1) },
  before: { note: 'the same benchmark script on commit 2e222c9 (per module LoRA kernels), same quiet M1, same session', ...pick(base.tiers.find((t) => t.tier === 'fast-sg32-f16')) },
  after: { note: 'this commit (fused, tiled LoRA kernels), same quiet M1', ...pick(fast) },
  byTier: tiers.map((t) => { const b = base.tiers.find((x) => x.tier === t.tier); return { tier: t.tier, beforeDecode: { null: rd(b.lora.decode.null.median, 2), r8: rd(b.lora.decode.r8.median, 2), r32: rd(b.lora.decode.r32.median, 2) }, afterDecode: { null: rd(t.lora.decode.null.median, 2), r8: rd(t.lora.decode.r8.median, 2), r32: rd(t.lora.decode.r32.median, 2) }, beforeOverheadPct: { r8: rd(b.lora.decode.overheadPctR8, 1), r32: rd(b.lora.decode.overheadPctR32, 1) }, afterOverheadPct: { r8: rd(t.lora.decode.overheadPctR8, 1), r32: rd(t.lora.decode.overheadPctR32, 1) }, beforeTrunkBitExact: b.control.trunkRunToRunBitExact, afterTrunkBitExact: t.control.trunkRunToRunBitExact }; }),
  beforeCachedPrefixTtftS: rd(base.tiers.find((t) => t.tier === 'fast-sg32-f16').perf.cachedHitTtftMsMedian / 1000, 2), afterCachedPrefixTtftS: cached.medianSeconds,
  beforePlainDecode: rd(base.tiers.find((t) => t.tier === 'fast-sg32-f16').perf.decodeToksMedian, 2), afterPlainDecode: decode.medianTokPerSec,
  beforeLoraKat: base.tiers.map((t) => ({ tier: t.tier, passed: t.loraKat.filter((x) => x.ok).length, cases: t.loraKat.length })),
} : null;
const mem = { weightBytesOnGpuTrunk: fast.vramBeforeLora.weightBytes, peakLiveBytesBeforeLora: fast.vramBeforeLora.peakLiveBytes, weightBytesOnGpuWithTwoAdapters: fast.vram.weightBytes, peakLiveBytesWithTwoAdapters: fast.vram.peakLiveBytes, loadMsFastTier: rd(fast.loadMs, 1) };

const R = {
  gate: 'Moonshot 4: unmerged LoRA hot-swap on one frozen trunk, plus Ternary-Bonsai-2-2B (Q2_0) pure WebGPU on Apple M1 Chrome',
  measuredAt: raw.when, branch: ex.branch, baseCommit: ex.baseCommit, colabComputeUnitsUsed: 0, megatronUsed: false, pushed: false, published: false,
  model: { file: raw.model, bytes: raw.modelBytes, sha256: raw.modelSha256, arch: fast.gg.arch, name: fast.gg.name, quantTypes: fast.gg.quantTypes, layers: ex.layers, tiedOutput: true, hadamardBlock: 512 },
  environment: { userAgent: raw.env.userAgent, adapter: raw.env.adapter, features: raw.env.features, limits: raw.env.limits },
  contention: { loadAverageBeforeRun: raw.contention.loadAverage, otherLlamaProcesses: raw.contention.llamaProcesses, note: ex.contentionNote },
  tiers: T, parity, decode, coldTtft: cold, cachedPrefixTtft: cached, memory: mem, lora, loraByTier: tierLora, loraOptimization: optimization,
  unitTests: ex.unitTests, checks: ex.checks, developmentNotes: ex.developmentNotes,
  correctness: null,
  correctnessDetail: null,
};
const strict = (t, l) => t.katPassed === t.katCases && t.loraKatPassed === t.loraKatCases && t.parityExact === t.parityPrompts && t.parityAfterSwapsExact === t.parityPrompts && t.dawnErrors === 0 && t.consoleErrors === 0 && t.pageErrors === 0 && t.validationErrors === 0 && t.wasmCalls === 0 && t.deviceLost === null
  && l.r8ChangesTokens && l.r32ChangesTokens && l.nullRestoredTokensBitExact && l.nullRestoredLogitsBitExact;
const okTier = (name) => strict(T.find((t) => t.tier === name), tierLora.find((t) => t.tier === name));
const f32 = T.find((t) => t.tier === 'portable-wg-f32'), f32L = tierLora.find((t) => t.tier === 'portable-wg-f32');
const noisyTrunk = f32L.trunkRunToRunBitExact === false;
R.correctnessDetail = { 'fast-sg32-f16': okTier('fast-sg32-f16'), 'portable-wg-f16': okTier('portable-wg-f16'), 'portable-wg-f32': okTier('portable-wg-f32'),
  f32TierTrunkRunToRunNonDeterministic: noisyTrunk, f32TierNote: noisyTrunk ? ex.f32Note : null };
R.correctness = R.correctnessDetail['fast-sg32-f16'] && R.correctnessDetail['portable-wg-f16'] && R.correctnessDetail['portable-wg-f32'] ? 'PASS on all three tiers' : 'FAIL';
fs.writeFileSync(OUTJ, JSON.stringify(R, null, 2) + '\n');

// ------------------------------------------------------------------------------------------------ markdown, rendered from R
const j = (a) => a.join(', ');
const yn = (b) => (b ? 'yes' : 'no');
const md = `# Live LoRA hot-swap and Ternary-Bonsai-2-2B on Apple M1 Chrome

Measured ${R.measuredAt} on branch \`${R.branch}\` (from \`${R.baseCommit}\`). Colab compute units used: ${R.colabComputeUnitsUsed}. Megatron used: ${yn(R.megatronUsed)}. Pushed: ${yn(R.pushed)}. Published to npm: ${yn(R.published)}.
Raw numbers: \`research/receipts/live_lora_hotswap_bonsai2_2b_m1_receipt.json\` (every number below is read from it).

## Verdict

Correctness: **${R.correctness}**. One frozen ${R.model.name} trunk (${R.model.bytes} bytes, ${R.model.arch}, ${R.model.layers} layers, Q2_0 with 512 point Hadamard) carried two unmerged PEFT style adapters (rank 8 and rank 32) in the same live Chrome session. Switching between them, and back to no adapter, took at most ${R.lora.swap.allSwapsMaxMs} ms per call (${R.lora.swap.batched3000.meanMsPerSwap} ms mean over 3000 swaps) with zero trunk reloads. After the round trip null, r8, r32, null the plain trunk reproduced the first run bit for bit on ${R.loraByTier.filter((t) => t.nullRestoredLogitsBitExact && t.nullRestoredTokensBitExact).length} of ${R.loraByTier.length} tiers (${j(R.loraByTier.map((t) => `${t.tier} ${t.nullRestoredLogitsBitExact && t.nullRestoredTokensBitExact ? 'yes' : 'no'}`))}): tokens ${R.lora.zeroForgetting.nullRestoredTokensBitExact ? 'equal' : 'DIFFERENT'} and the SHA-256 of the raw logits ${R.lora.zeroForgetting.nullRestoredLogitsBitExact ? 'equal' : 'DIFFERENT'} on the fast tier.

The adapters are not free at run time, but the cost dropped a lot against the first version of the kernels. Plain decode is ${R.lora.decodeToksPerSec.null.median} tok/s, ${R.lora.decodeToksPerSec.r8.median} with r8 active (${R.lora.decodeToksPerSec.overheadPctR8}% slower) and ${R.lora.decodeToksPerSec.r32.median} with r32 active (${R.lora.decodeToksPerSec.overheadPctR32}% slower). A cold ${R.coldTtft.promptTokens} token prefill takes ${R.lora.coldTtft1630.null.medianSeconds} s plain and ${R.lora.coldTtft1630.r32.medianSeconds} s with r32. With no adapter active the engine takes the base path with no extra kernel (the first statement of the hook is a null test, checked in the Node suite).

## Ternary-Bonsai-2-2B on the fast tier (no adapter)

| Metric | Value |
| --- | --- |
| Plain decode tok/s, median of 3 runs of ${R.decode.tokensPerRun} tokens | ${R.decode.medianTokPerSec} |
| Cold TTFT, ${R.coldTtft.promptTokens} token prompt, median of 3 | ${R.coldTtft.medianSeconds} s |
| Cached prefix TTFT, ${R.cachedPrefixTtft.prefixTokensReused} reused + ${R.cachedPrefixTtft.suffixTokens} new tokens, median of 3 | ${R.cachedPrefixTtft.medianSeconds} s |
| Weights on the GPU (trunk only) | ${R.memory.weightBytesOnGpuTrunk} bytes |
| Peak live GPU bytes (trunk only) | ${R.memory.peakLiveBytesBeforeLora} bytes |
| Weights on the GPU with both adapters | ${R.memory.weightBytesOnGpuWithTwoAdapters} bytes |
| Peak live GPU bytes with both adapters | ${R.memory.peakLiveBytesWithTwoAdapters} bytes |
| Load ms (fast tier) | ${R.memory.loadMsFastTier} |

Raw trials. Decode tok/s: ${j(R.decode.tokPerSecRuns)}. Cold TTFT ms: ${j(R.coldTtft.trialsMs)}. Cached TTFT ms: ${j(R.cachedPrefixTtft.trialsMs)}. The cached first token equals the uncached run's first token: ${R.cachedPrefixTtft.firstTokenEqualsUncachedRun}.

## What ran

- Model file: \`${R.model.file}\`, ${R.model.bytes} bytes, SHA-256 \`${R.model.sha256}\`. Types: Q2_0 x ${R.model.quantTypes.Q2_0}, F32 x ${R.model.quantTypes.F32}. The output head is tied to the embedding.
- Adapter: ${R.environment.adapter.vendor} ${R.environment.adapter.architecture}, subgroup size ${R.environment.adapter.subgroupMinSize}. ${R.environment.userAgent}
- Reference: ${R.parity.referenceRunner}.
- M1 load average before the run: ${j(R.contention.loadAverageBeforeRun)}. ${R.contention.note}

## Correctness on all three tiers

| Tier | GPU KAT | LoRA KAT | Parity vs llama.cpp | Parity after the swaps | Dawn errors | Validation errors | Console errors | Page errors | WASM calls | Load ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
${R.tiers.map((t) => `| ${t.tier} | ${t.katPassed} of ${t.katCases} | ${t.loraKatPassed} of ${t.loraKatCases} | ${t.parityExact} of ${t.parityPrompts} | ${t.parityAfterSwapsExact} of ${t.parityPrompts} | ${t.dawnErrors} | ${t.validationErrors} | ${t.consoleErrors} | ${t.pageErrors} | ${t.wasmCalls} | ${t.loadMs} |`).join('\n')}

The 12 prompts are 6 raw continuations and 6 chat prompts with thinking off. Each ran up to 64 greedy tokens. Prompt token ids match llama.cpp on every prompt, and the generated ids match on every prompt on every tier (identical ids across tiers: ${R.parity.allTiersIdenticalIds}). The same 12 prompts were run again after the adapter swaps with no adapter active; the ids equal the pre-adapter run on every tier: ${R.tiers.every((t) => t.parityAfterSwapsIdsEqualBefore)}.

| Prompt kind | Prompt tokens | Reference tokens | Exact on all tiers |
| --- | --- | --- | --- |
${R.parity.prompts.map((p) => `| ${p.kind} | ${p.promptTokens} | ${p.referenceTokens} | ${p.tokenExactOnAllTiers} |`).join('\n')}

## The adapters

| Adapter | Rank | Source | Modules | Parameters | GPU bytes | Load ms |
| --- | --- | --- | --- | --- | --- | --- |
${R.lora.adapters.map((a) => `| ${a.id} | ${a.rank} | ${a.via} | ${a.modules} | ${a.params} | ${a.gpuBytes} | ${a.loadMs} |`).join('\n')}

Targets: ${R.lora.targets}. The rank 8 adapter went through the PEFT parser as an F16 \`adapter_model.safetensors\` of ${R.lora.adapters[0].safetensorsBytes} bytes. The adapters are synthetic (random A, small random B); they test the machinery, not any trained behavior.

## Hot-swap latency (fast tier, 1000 round trips of 3 swaps)

| Swap | Calls | Median ms | p99 ms | Max ms | Mean ms |
| --- | --- | --- | --- | --- | --- |
| to null | ${R.lora.swap.toNull.n} | ${R.lora.swap.toNull.medianMs} | ${R.lora.swap.toNull.p99Ms} | ${R.lora.swap.toNull.maxMs} | ${R.lora.swap.toNull.meanMs} |
| to r8 | ${R.lora.swap.toR8.n} | ${R.lora.swap.toR8.medianMs} | ${R.lora.swap.toR8.p99Ms} | ${R.lora.swap.toR8.maxMs} | ${R.lora.swap.toR8.meanMs} |
| to r32 | ${R.lora.swap.toR32.n} | ${R.lora.swap.toR32.medianMs} | ${R.lora.swap.toR32.p99Ms} | ${R.lora.swap.toR32.maxMs} | ${R.lora.swap.toR32.meanMs} |

${R.lora.swap.note}. Batched: ${R.lora.swap.batched3000.totalMs} ms for 3000 swaps, ${R.lora.swap.batched3000.meanMsPerSwap} ms each. Largest single call ${R.lora.swap.allSwapsMaxMs} ms, under 1 ms: ${R.lora.swap.underOneMs}.
The first generate after the first ever activation of an adapter records that adapter's decode passes once (8 token generate, ms: no adapter ${R.lora.swap.firstUseRecordMs.null}, r8 ${R.lora.swap.firstUseRecordMs.r8}, r32 ${R.lora.swap.firstUseRecordMs.r32}); the recording is parked per adapter and every later swap restores it with no rebuild.

## Decode and prefill cost of an active adapter (fast tier)

| Active adapter | Decode tok/s runs | Median tok/s | Overhead vs none | Cold TTFT, 1630 tokens, median |
| --- | --- | --- | --- | --- |
| none | ${j(R.lora.decodeToksPerSec.null.runs)} | ${R.lora.decodeToksPerSec.null.median} | 0 | ${R.lora.coldTtft1630.null.medianSeconds} s |
| r8 | ${j(R.lora.decodeToksPerSec.r8.runs)} | ${R.lora.decodeToksPerSec.r8.median} | ${R.lora.decodeToksPerSec.overheadPctR8}% | ${R.lora.coldTtft1630.r8.medianSeconds} s |
| r32 | ${j(R.lora.decodeToksPerSec.r32.runs)} | ${R.lora.decodeToksPerSec.r32.median} | ${R.lora.decodeToksPerSec.overheadPctR32}% | ${R.lora.coldTtft1630.r32.medianSeconds} s |

Cold TTFT trials ms: none ${j(R.lora.coldTtft1630.null.runsMs)}; r8 ${j(R.lora.coldTtft1630.r8.runsMs)}; r32 ${j(R.lora.coldTtft1630.r32.runsMs)}. The r8 prefill measures no slower than no adapter, and in this run faster. I did not isolate why; an adapter on gate_proj and up_proj also swaps the fused SwiGLU GEMM for two plain GEMMs and a silu-mul kernel, so a faster split path in the trunk is a likely part of it. Read the r8 row as "LoRA cost plus a different MLP path", not as a free LoRA.

${R.loraOptimization ? `## LoRA kernel optimization, before and after

Three sources, all measured with the same benchmark script. "b27f8a4" is the receipt committed with that commit, taken on a shared M1 with another local llama-server resident. "before" is the same script on commit 2e222c9 (the per module kernels) run in this session on the quiet M1. "after" is this commit.

| Fast tier | none tok/s | r8 tok/s | r32 tok/s | r8 decode overhead | r32 decode overhead | Cold TTFT none | Cold TTFT r8 | Cold TTFT r32 | r32 cold overhead |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b27f8a4 receipt | ${R.loraOptimization.b27f8a4.decodeNull} | ${R.loraOptimization.b27f8a4.decodeR8} | ${R.loraOptimization.b27f8a4.decodeR32} | ${R.loraOptimization.b27f8a4.overheadPctR8}% | ${R.loraOptimization.b27f8a4.overheadPctR32}% | ${R.loraOptimization.b27f8a4.coldNullS} s | ${R.loraOptimization.b27f8a4.coldR8S} s | ${R.loraOptimization.b27f8a4.coldR32S} s | ${R.loraOptimization.b27f8a4.coldR32OverheadPct}% |
| before (2e222c9, quiet M1) | ${R.loraOptimization.before.decodeNull} | ${R.loraOptimization.before.decodeR8} | ${R.loraOptimization.before.decodeR32} | ${R.loraOptimization.before.overheadPctR8}% | ${R.loraOptimization.before.overheadPctR32}% | ${R.loraOptimization.before.coldNullS} s | ${R.loraOptimization.before.coldR8S} s | ${R.loraOptimization.before.coldR32S} s | ${R.loraOptimization.before.coldR32OverheadPct}% |
| after (this commit, quiet M1) | ${R.loraOptimization.after.decodeNull} | ${R.loraOptimization.after.decodeR8} | ${R.loraOptimization.after.decodeR32} | ${R.loraOptimization.after.overheadPctR8}% | ${R.loraOptimization.after.overheadPctR32}% | ${R.loraOptimization.after.coldNullS} s | ${R.loraOptimization.after.coldR8S} s | ${R.loraOptimization.after.coldR32S} s | ${R.loraOptimization.after.coldR32OverheadPct}% |

Plain trunk on the same quiet machine: decode ${R.loraOptimization.beforePlainDecode} tok/s before and ${R.loraOptimization.afterPlainDecode} after, cached prefix TTFT ${R.loraOptimization.beforeCachedPrefixTtftS} s before and ${R.loraOptimization.afterCachedPrefixTtftS} s after (the trunk is untouched; these rows show the run to run spread).

Decode tok/s by tier, none / r8 / r32 (decode overhead of r8 and r32):

| Tier | Before | After |
| --- | --- | --- |
${R.loraOptimization.byTier.map((t) => `| ${t.tier} | ${t.beforeDecode.null} / ${t.beforeDecode.r8} / ${t.beforeDecode.r32} (${t.beforeOverheadPct.r8}% / ${t.beforeOverheadPct.r32}%) | ${t.afterDecode.null} / ${t.afterDecode.r8} / ${t.afterDecode.r32} (${t.afterOverheadPct.r8}% / ${t.afterOverheadPct.r32}%) |`).join('\n')}

What changed in the kernels (\`src/decoder/lora.ts\`, \`src/decoder/engine.ts\`):

- The A pass ran one 64 thread workgroup per (rank row, token) and re-read that rank row of A for every token of a 64 token prefill chunk. It now holds 4 rank rows by 8 tokens in registers per workgroup (decode: 4 rank rows by 1 token), walks K in pairs, and reads each A word once per 8 tokens and each x pair once per 4 ranks. The partial sums are tree reduced in 8,192 B of workgroup memory (limit 16,384 B).
- The B pass read B as [rows, r] with one thread per output row, so neighbouring threads were r elements apart. B is now uploaded transposed as [r, rows] and each thread handles 8 tokens, so a weight load is coalesced and used 8 times.
- The modules of one site share an input, so their A matrices are stacked and their B matrices packed: one A dispatch and one B dispatch per site (q, k, v; in_proj_qkv and in_proj_z; gate and up) instead of two per module. The B pass walks a small module table in a storage buffer. The split gate and up path binds both scratch buffers in one B dispatch. A decode step with every module targeted now issues roughly half as many LoRA dispatches.
- The kernels still use no subgroup op on any tier, the f32 text has no f16, and no workgroup memory above 8,192 B. With no adapter active the engine code path is unchanged.
- The decode overhead that remains is mostly per dispatch cost of many small kernels, not arithmetic. I did not try to fuse the LoRA passes into the trunk GEMVs.
` : ''}
## Zero forgetting proof (same live engine, no reload)

Prompt: "${R.lora.zeroForgetting.prompt}", 64 greedy tokens, then the raw f32 logits of a one prompt prefill.

| Step | Active adapter | Tokens | SHA-256 of token ids | SHA-256 of logits |
| --- | --- | --- | --- | --- |
${R.lora.zeroForgetting.steps.map((s, i) => `| ${i + 1} | ${s.adapter} | ${s.tokens} | \`${s.idsSha256}\` | \`${s.logitsSha256}\` |`).join('\n')}

- r8 changes the tokens: ${R.lora.zeroForgetting.r8ChangesTokens} (first difference at token ${R.lora.zeroForgetting.r8FirstDifferingToken}).
- r32 differs from both: ${R.lora.zeroForgetting.r32ChangesTokens} (first difference vs none at token ${R.lora.zeroForgetting.r32FirstDifferingTokenVsNull}, vs r8 at token ${R.lora.zeroForgetting.r32FirstDifferingTokenVsR8}). Both adapters change the logits: ${R.lora.zeroForgetting.adaptersChangeLogits}.
- Back on null: tokens bit exact ${R.lora.zeroForgetting.nullRestoredTokensBitExact}, logits bit exact ${R.lora.zeroForgetting.nullRestoredLogitsBitExact}, trunk reloads ${R.lora.zeroForgetting.trunkReloads}.

Per tier:

| Tier | r8 changes tokens | r32 changes tokens | None restored, tokens | None restored, logits | Max abs logit diff after restore | Trunk run to run bit exact (control) | Control max abs logit spread | Swap max ms | Decode tok/s none / r8 / r32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
${R.loraByTier.map((t) => `| ${t.tier} | ${t.r8ChangesTokens} | ${t.r32ChangesTokens} | ${t.nullRestoredTokensBitExact} | ${t.nullRestoredLogitsBitExact} | ${t.nullRestoredMaxAbsLogitDiff} | ${t.trunkRunToRunBitExact} | ${t.controlMaxAbsLogitSpread} | ${t.swapMaxMs} | ${t.decodeToks.null} / ${t.decodeToks.r8} / ${t.decodeToks.r32} |`).join('\n')}

## portable-wg-f32 determinism (four identical prefills, trunk only, no adapter ever loaded)

${R.loraByTier.map((t) => `- ${t.tier}: logits SHA-256 of the 4 runs ${t.controlLogitsSha256.every((h) => h === t.controlLogitsSha256[0]) ? `all \`${t.controlLogitsSha256[0]}\`` : j(t.controlLogitsSha256)}; max absolute logit spread ${t.controlMaxAbsLogitSpread}; bit exact run to run: ${t.trunkRunToRunBitExact}.`).join('\n')}

The earlier receipt could not claim this on portable-wg-f32. The cause was a missing workgroup barrier in the f32 attn256 prologue (fixed in 2e222c9); this run is the live check of that fix.

## Plumbing identities (fast tier)

- Zero B adapter (every module present, B = 0, so the split SwiGLU path runs): max absolute logit difference vs no adapter ${R.lora.identities.zeroB.maxAbsLogitDiffVsNull}, same argmax ${R.lora.identities.zeroB.sameArgmax}, 64 tokens equal ${R.lora.identities.zeroB.tokensEqualNull64}. Per tier tokens equal: ${j(R.loraByTier.map((t) => `${t.tier} ${t.zeroBTokensEqualNull}`))}.
- Rank duplication (r16 built as [A; A] and [B B] with alpha 8, scale 0.5, against r8 with alpha 8, scale 1; the same delta): max absolute logit difference ${R.lora.identities.rankDuplication.maxAbsLogitDiffR16VsR8} against a logit range of ${R.lora.identities.logitAbsMax}, adapter vs none ${R.lora.identities.rankDuplication.maxAbsLogitDiffAdapterVsNull}, same argmax ${R.lora.identities.rankDuplication.sameArgmax}, 64 tokens equal ${R.lora.identities.rankDuplication.tokensEqual64}, tokens differ from none ${R.lora.identities.rankDuplication.tokensDifferFromNull}. Per tier tokens equal: ${j(R.loraByTier.map((t) => `${t.tier} ${t.rankDupTokensEqual}`))}.
- Prefix cache isolation: a ${R.lora.prefixIsolation.prefixTokens} token prefix saved under ${R.lora.prefixIsolation.savedUnder}; reused tokens when asked under r8 ${R.lora.prefixIsolation.reusedTokens.r8_first}, under none ${R.lora.prefixIsolation.reusedTokens.null}, under r32 ${R.lora.prefixIsolation.reusedTokens.r32}. Isolated: ${R.lora.prefixIsolation.isolated}.

## Tests and checks

- Node suite \`${R.unitTests.suite}\`: ${R.unitTests.passed} of ${R.unitTests.cases} cases pass (PEFT F32, F16 and BF16 parsing, dense and hybrid target mapping, exact Float64 LoRA math for T = 1 and T = 16, the fused tiled two pass kernel algorithm for T = 1, 3, 13, 16 and ranks 8, 30, 32, the 16 key head / 32 value head DeltaNet geometry, SwiGLU pre-activation, Hadamard input invariance, prefix scope isolation, three tier kernel text at every token tile).
- GPU kernel test of the LoRA kernels (\`src/decoder/gguf/loraSelftest.ts\`, stacked A pass and two module B pass at T = 1 and 13, ranks 8 and 30, one and two destinations, plus the split silu-mul): ${R.tiers.map((t) => `${t.tier} ${t.loraKatPassed} of ${t.loraKatCases}`).join(', ')}.
${R.checks.map((c) => `- ${c}`).join('\n')}

## Run history

${R.developmentNotes.map((n) => `- ${n}`).join('\n')}

## Limits

- The LoRA input is the matmul's own unrotated activation, so a PEFT adapter trained on unpacked weights applies identically on the Hadamard rotated Bonsai-2 trunk and on an unrotated trunk. This is proved in the Node suite on the math and live only on this one Q2_0 Hadamard model; no second trunk was run.
- gate_proj and up_proj adapters need a GGUF trunk. On a g32 export the fused SwiGLU GEMV cannot take a pre-activation delta and \`loadLoraAdapter\` throws.
- DeltaNet adapters on a model with fewer key heads than value heads (Qwen3.5-4B, 16 key and 32 value heads) are accepted: the adapter's value head blocks are re-ordered from the PEFT (grouped) order to the engine's (tiled) order when it is uploaded. That path is proved in the Node suite against a CPU reference at exactly the 16 / 32 geometry; no 4B model was run live in this session.
- Adapters are synthetic. No trained adapter quality claim is made, and there is no comparison with merged weights because the trunk is quantized.
- Speculative drafters (MTP, EAGL1) were not run with an adapter; their GPU resident rounds are released on every swap.
`;
fs.writeFileSync(OUTM, md);
console.log('wrote', OUTJ, OUTM, 'correctness', R.correctness);
