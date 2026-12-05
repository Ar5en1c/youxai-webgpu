// SPDX-License-Identifier: Apache-2.0
// Offline tests for Wave 11A: the EAGL1 vocabulary remap onto a trimmed engine vocabulary (remapEagleVocab), and the decoder config of the
// Qwen3.5-0.8B 16 layer cut (hidden 1024, MLP 3584, 12 DeltaNet + 4 gated attention layers). The GPU side (drafting speed and exactness) is
// measured live on the M1 (research/quant-drift/README.md).
import { remapEagleVocab } from '../../src/decoder/engine';
import { readConfig } from '../../src/decoder/config';
import { buildSyntheticEagleModel, eagleTargetToDraft, eagleEmbedRow, validateEagleModel } from '../../src/neuralDraft';

let failed = 0, passed = 0;
function check(name: string, fn: () => void): void {
  try { fn(); passed += 1; console.log(`PASS  ${name}`); } catch (e) { failed += 1; console.error(`FAIL  ${name}: ${e instanceof Error ? e.message : String(e)}`); }
}
function assert(c: unknown, m: string): asserts c { if (!c) throw new Error(m); }

export async function main(_args: string[] = []): Promise<number> {
const small = () => {
  const m = buildSyntheticEagleModel({ hiddenSize: 64, intermediateSize: 64, vocabSize: 1000, draftVocabSize: 8, groupSize: 32, hasFcFusion: true, seed: 3 });
  m.draftToTarget = Uint32Array.from([5, 17, 900, 2, 640, 33, 999, 100]);
  return m;
};

check('remap: trimmed vocab maps kept ids to new ids and dropped ids to vocab', () => {
  const keep = [0, 2, 5, 17, 33, 100, 640]; // new ids 0..6; 900 and 999 are dropped
  const r = remapEagleVocab(small(), keep.length, keep);
  assert(JSON.stringify(Array.from(r.draftToTarget!)) === JSON.stringify([2, 3, 7, 1, 6, 4, 7, 5]), 'lut ' + Array.from(r.draftToTarget!));
  assert(r.config.vocabSize === 9, 'vocabSize ' + r.config.vocabSize); // max(7, draftVocabSize 8) + 1
  validateEagleModel(r);
});
check('remap: untrimmed vocab keeps ids below vocab, maps the rest to vocab', () => {
  const r = remapEagleVocab(small(), 640, null);
  assert(JSON.stringify(Array.from(r.draftToTarget!)) === JSON.stringify([5, 17, 640, 2, 640, 33, 640, 100]), 'lut ' + Array.from(r.draftToTarget!));
  validateEagleModel(r);
});
check('remap: the embed row of a token follows the remap (new id -> same draft row)', () => {
  const keep = [0, 2, 5, 17, 33, 100, 640];
  const m = small(), r = remapEagleVocab(m, keep.length, keep);
  const inv0 = eagleTargetToDraft(m), inv1 = eagleTargetToDraft(r);
  for (const [newId, orig] of keep.entries()) assert(eagleEmbedRow(r, newId, inv1) === eagleEmbedRow(m, orig, inv0), `row of ${orig}`);
});
check('remap: the source model is not modified', () => {
  const m = small(); const before = Array.from(m.draftToTarget!);
  remapEagleVocab(m, 7, [0, 2, 5, 17, 33, 100, 640]);
  assert(JSON.stringify(Array.from(m.draftToTarget!)) === JSON.stringify(before), 'source changed');
});

// Qwen/Qwen3.5-0.8B text_config cut to its first 16 layers (a small hybrid config for the config reader).
const Q08 = {
  model_type: 'qwen3_5', text_config: {
    model_type: 'qwen3_5_text', hidden_size: 1024, intermediate_size: 3584, num_hidden_layers: 16, num_attention_heads: 8, num_key_value_heads: 2,
    head_dim: 256, vocab_size: 64000, rms_norm_eps: 1e-6, tie_word_embeddings: true, attn_output_gate: true, hidden_act: 'silu',
    linear_conv_kernel_dim: 4, linear_key_head_dim: 128, linear_value_head_dim: 128, linear_num_key_heads: 16, linear_num_value_heads: 16,
    rope_parameters: { rope_type: 'default', rope_theta: 10000000, partial_rotary_factor: 0.25 },
    layer_types: Array.from({ length: 16 }, (_, i) => ((i + 1) % 4 === 0 ? 'full_attention' : 'linear_attention')),
  },
};
check('config: Qwen3.5-0.8B 16 layer cut reads as a hybrid with hidden 1024', () => {
  const c = readConfig(Q08);
  assert(c.hidden === 1024 && c.intermediate === 3584 && c.layers === 16 && c.vocab === 64000, JSON.stringify({ h: c.hidden, i: c.intermediate, l: c.layers }));
  assert(c.hybrid && c.hybrid.deltaHeads === 16, 'hybrid');
  assert(c.hybrid!.layerTypes.filter((t) => t === 'delta').length === 12 && c.hybrid!.layerTypes.filter((t) => t === 'attn').length === 4, 'layer types');
  assert(c.heads === 8 && c.kvHeads === 2 && c.headDim === 256 && c.rotaryDim === 64 && c.tied, 'attention geometry');
});
check('config: the 2B config still reads the same', () => {
  const c = readConfig({ ...Q08, text_config: { ...Q08.text_config, hidden_size: 2048, intermediate_size: 6144, num_hidden_layers: 24,
    layer_types: Array.from({ length: 24 }, (_, i) => ((i + 1) % 4 === 0 ? 'full_attention' : 'linear_attention')) } });
  assert(c.hidden === 2048 && c.intermediate === 6144 && c.layers === 24 && c.hybrid!.layerTypes.length === 24, '2B');
});

console.log(`\nwave11a-eagle-q08: ${passed} passed, ${failed} failed`);
return failed ? 1 : 0;
}
