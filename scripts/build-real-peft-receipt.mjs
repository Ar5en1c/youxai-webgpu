// SPDX-License-Identifier: Apache-2.0
// Renders REAL_TRAINED_PEFT_LORA_LIVE_CHROME_RECEIPT.md from research/receipts/real_trained_peft_lora_m1_chrome_receipt.json (every number comes straight from the JSON).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const J = path.join(REPO, 'research/receipts/real_trained_peft_lora_m1_chrome_receipt.json');
const raw = fs.readFileSync(J, 'utf8').replace(/[\u2013\u2014]/g, '[dash]');
fs.writeFileSync(J, raw);
const R = JSON.parse(raw);
const f = (v, d = 1) => (typeof v === 'number' ? v.toFixed(d) : String(v));
const snip = (t, n = 220) => '`' + t.replace(/\s+/g, ' ').replace(/`/g, "'").slice(0, n) + '`';
const COLAB_ORDER = ['resume_tailoring', 'anti_hallucination', 'recruiter_outreach', 'jd_gap_json', 'screening_qa', 'ats_form_json', 'general_strict_json', 'general_code_python', 'general_math_gsm', 'general_ifeval'];
const L = [];
L.push('# Real Colab-trained PEFT LoRA adapters, live in Apple M1 Chrome WebGPU', '');
L.push(`Run: ${R.when}. Tier: ${R.tierName}. Chrome: ${R.env.userAgent}. GPU: ${R.env.adapter.vendor} ${R.env.adapter.architecture} (${R.env.adapter.description || R.env.adapter.device}). Features: ${R.env.features.join(', ')}.`);
L.push(`M1 load average at start: ${R.contention.loadAverage.join(' ')}. Local only, 0 Colab CUs.`, '');
L.push('Method: the real PEFT `adapter_config.json` + `adapter_model.safetensors` from the Colab run are served from disk and loaded by `engine.loadLoraAdapter` (adapterConfigUrl + safetensorsUrl), no conversion, no WASM. Same 22 locked prompts (first 3 of each of the 6 YouxAI categories, first 1 of each of the 4 general categories of `youxai_apply_bench.jsonl`), greedy, chat template from the engine, output graded by the locked `score_bench.grade` (called unchanged through `scripts/grade-youxai-bench.py`). Order per trunk: `setActiveLora(null)` run, `setActiveLora(apply_r32)` run, back to `null` for the restore proof.', '');
L.push('## Summary', '', '| Trunk | Adapter | YouxAI base | YouxAI apply_r32 | General base | General apply_r32 | decode tok/s median base / adapter | peak GPU bytes | restore bit exact |', '|---|---|---|---|---|---|---|---|---|');
for (const t of R.tests) L.push(`| ${t.gguf} (${t.ggufBytes} B) | ${t.label}_apply_r32 (${t.adapterBytes} B) | ${t.baseline.youxaiHits}/${t.baseline.youxaiTotal} (${t.baseline.youxaiPct}%) | ${t.tuned.youxaiHits}/${t.tuned.youxaiTotal} (${t.tuned.youxaiPct}%) | ${t.baseline.generalHits}/${t.baseline.generalTotal} | ${t.tuned.generalHits}/${t.tuned.generalTotal} | ${f(t.decode.base.medianToks)} / ${f(t.decode.tuned.medianToks)} | ${t.vram.peakLiveBytes} | ${t.proof.allRestoredBitExact} |`);
L.push('');
for (const t of R.tests) {
  L.push(`## ${t.label}: ${t.gguf} + ${t.label}_apply_r32`, '');
  L.push(`- Trunk: ${t.ggufBytes} bytes, SHA-256 \`${t.ggufSha256}\`. Loaded once in ${f(t.loadMs, 0)} ms (0 WASM calls: ${t.errors.wasmCalls}).`);
  L.push(`- Adapter: \`${t.adapterDir}\`, ${t.adapterBytes} bytes, SHA-256 \`${t.adapterSha256}\`, config SHA-256 \`${t.adapterConfigSha256}\`. Loaded straight from the PEFT files in ${f(t.loraLoadMs, 0)} ms: rank ${t.loaded.r}, ${t.loaded.modules} modules, ${t.loaded.params} params, ${t.loaded.gpuBytes} GPU bytes.`);
  L.push(`- Hot swap: first \`null\` to \`apply_r32\` ${f(t.swap.toApplyMs, 4)} ms, back to \`null\` ${f(t.swap.backToNullMs, 4)} ms (Chrome rounds performance.now to 0.1 ms). 2000 timed swaps: median ${f(t.swap.steady.median, 4)} ms, p99 ${f(t.swap.steady.p99, 4)} ms, max ${f(t.swap.steady.max, 4)} ms, mean ${f(t.swap.steady.mean, 5)} ms. Batched 3000 swaps: ${f(t.swap.steady.batched3000?.meanMsPerSwap, 5)} ms mean per swap. Trunk reloads: 0.`);
  L.push(`- First activation of each state also records its decode passes once: ${Object.entries(t.swap.firstUse).map(([k, v]) => `${k} swap ${f(v.swapMs, 4)} ms, first 8 token generate ${f(v.firstGenerate8Ms, 0)} ms`).join('; ')}.`);
  L.push(`- Decode tok/s (per prompt, ${t.decode.base.totalNewTokens} / ${t.decode.tuned.totalNewTokens} new tokens): base median ${f(t.decode.base.medianToks, 2)} mean ${f(t.decode.base.meanToks, 2)}; apply_r32 median ${f(t.decode.tuned.medianToks, 2)} mean ${f(t.decode.tuned.meanToks, 2)}.`);
  L.push(`- GPU bytes: weights ${t.vram.end.weightBytes}, KV ${t.vram.end.kvBytes}, activations ${t.vram.end.activationBytes}, peak live ${t.vram.peakLiveBytes}.`);
  L.push(`- Errors: Dawn uncaptured ${t.errors.dawnValidation.length}, device errors ${JSON.stringify(t.errors.deviceErrors.errors)} (lost: ${t.errors.deviceErrors.lostReason}), page ${t.errors.page.length}, console ${t.errors.console.length}${t.errors.failedRequests?.length ? ` (HTTP failures: ${JSON.stringify(t.errors.failedRequests)})` : ''}, WASM calls ${t.errors.wasmCalls}. Active adapter at end: ${t.activeAtEnd}.`, '');
  L.push('### Pass rates by category (live Chrome, 3 prompts per YouxAI category, 1 per general category)', '', '| Category | base null | apply_r32 | Colab PyTorch fp16 apply_r32, full 20 per category |', '|---|---|---|---|');
  for (const c of COLAB_ORDER) { const b = t.baseline.byCategory[c], a = t.tuned.byCategory[c], co = t.colabGate1.v1_fp16.byCategory[c]; L.push(`| ${c} | ${b.hits}/${b.total} | ${a.hits}/${a.total} | ${co.hits}/${co.total} (${co.pct}%) |`); }
  L.push('', `YouxAI total: base ${t.baseline.youxaiHits}/${t.baseline.youxaiTotal} (${t.baseline.youxaiPct}%), apply_r32 ${t.tuned.youxaiHits}/${t.tuned.youxaiTotal} (${t.tuned.youxaiPct}%). Colab PyTorch YouxAI pass rate on the full 120 items: ${t.colabGate1.v1_fp16.youxaiHits}/${t.colabGate1.v1_fp16.youxaiTotal} (${t.colabGate1.v1_fp16.youxaiPct}%), general ${t.colabGate1.v1_fp16.generalPct}%. The live run is a 22 prompt stratified sample, so its rates are a sanity check against Colab's, not a replacement; per item Colab predictions are not stored in gate1_summary.json.`);
  L.push('', `Fail to pass: ${t.flips.failToPass.join(', ') || 'none'}. Pass to fail: ${t.flips.passToFail.join(', ') || 'none'}.`, '');
  L.push('### SHA-256 zero forgetting proof (null, apply_r32, null; 64 greedy tokens and raw prefill logits)', '');
  for (const p of t.proof.prompts) L.push(`- ${p.id}: null tokens \`${p.nullTokensSha256}\`, adapter tokens \`${p.adapterTokensSha256}\`, restored tokens \`${p.restoredTokensSha256}\` (bit exact ${p.restoredTokensBitExact}); null logits \`${p.nullLogitsSha256}\`, adapter logits \`${p.adapterLogitsSha256}\`, restored logits \`${p.restoredLogitsSha256}\` (bit exact ${p.restoredLogitsBitExact}, max abs diff ${p.restoredMaxAbsLogitDiff}); adapter changes tokens ${p.adapterChangesTokens}, logits ${p.adapterChangesLogits}.`);
  L.push('', '### Real before and after examples (grader reasons from score_bench)', '');
  const ex = t.rows.filter((r) => !r.base.passed && r.tuned.passed).slice(0, 4);
  for (const r of ex) L.push(`- ${r.id}: base FAIL [${r.base.reasons.join(', ')}] ${snip(r.base.text)}`, `  - apply_r32 PASS ${snip(r.tuned.text)}`);
  L.push('', '### Per prompt results', '', '| id | prompt tokens | base | base new tokens | apply_r32 | apply_r32 new tokens | base reasons | apply_r32 reasons |', '|---|---|---|---|---|---|---|---|');
  for (const r of t.rows) L.push(`| ${r.id} | ${r.promptTokens} | ${r.base.passed ? 'pass' : 'fail'} | ${r.base.newTokens} (${r.base.stop}) | ${r.tuned.passed ? 'pass' : 'fail'} | ${r.tuned.newTokens} (${r.tuned.stop}) | ${r.base.reasons.join(', ')} | ${r.tuned.reasons.join(', ')} |`);
  L.push('');
}
L.push('Raw numbers: `research/receipts/real_trained_peft_lora_m1_chrome_receipt.json`. Re-run: `node scripts/verify-real-peft-chrome.mjs <2B.gguf> <4B.gguf>` then `node scripts/build-real-peft-receipt.mjs`.', '');
const md = L.join('\n').replace(/[\u2013\u2014]/g, '[dash]');
fs.writeFileSync(path.join(REPO, 'REAL_TRAINED_PEFT_LORA_LIVE_CHROME_RECEIPT.md'), md);
console.log('wrote', md.length, 'chars');
