// SPDX-License-Identifier: Apache-2.0
// Offline checks of the LFM3 path (no GPU, no weights): the config reader, the decision prompt and answer, the kernels of all three tiers, the blocked GGUF GEMM
// and its plan over T tokens, and that the masks LFM3 added to the prefill attention left its default text alone. The GPU side is
// scripts/verify-lfm3-chrome.mjs, verify-lfm3-decide-chrome.mjs and test-lfm3-state-chrome.mjs.
import { attnPrefillWgsl } from '../../src/decoder/kernels/attnPrefill';
import { postNormAddWgsl, shortConvWgsl, convStateWgsl, headGateWgsl } from '../../src/decoder/lfm3/kernels';
import { readLfm3Config } from '../../src/decoder/lfm3/config';
import { decisionPrompt, decisionAnswer } from '../../src/decoder/lfm3/decision';
import { ggmlBlkWgsl, ggmlBlkPlan, ggmlBlkTile, ggmlBlkSharedBytes, ggmlBlkGrid, GGML_BLK_FULL, GGML_BLK_SHORT, GGML, preTokenizerFor } from '../../src/decoder';

let passed = 0, failed = 0;
function assert(c: unknown, m: string): asserts c { if (!c) throw Error(m); }
async function check(name: string, fn: () => void | Promise<void>) { try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; } }
const code = (w: string) => w.replace(/\/\/[^\n]*/g, '');
const f16 = (w: string) => /\bf16\b|\d\.\d+h\b/.test(code(w)), sub = (w: string) => /\bsubgroup/.test(code(w));
const fnv = (s: string) => { let h = 0x811c9dc5; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return (h >>> 0).toString(16); };
const throws = async (f: () => unknown) => { try { await f(); return ''; } catch (e) { return (e as Error).message; } };

/** The metadata of LFM3 2B, cut to three layers: conv, global, window. */
function file(over: Record<string, unknown> = {}, tensors: string[] = []) {
  const kv = new Map<string, unknown>(Object.entries({
    'general.architecture': 'lfm3', 'lfm3.block_count': 3, 'lfm3.embedding_length': 2048, 'lfm3.feed_forward_length': 7680, 'lfm3.attention.head_count': 16, 'lfm3.attention.head_count_kv': [0, 4, 4],
    'lfm3.attention.sliding_window_pattern': [false, false, true], 'lfm3.attention.sliding_window': 256, 'lfm3.attention.layer_norm_rms_epsilon': 1e-5, 'lfm3.rope.freq_base': 1e6, 'lfm3.rope.freq_base_swa': 1e4,
    'lfm3.shortconv.l_cache': 7, 'lfm3.context_length': 32768, ...over }));
  const t = new Map<string, unknown>([['token_embd.weight', { ne: [2048, 128000] }], ...['blk.0.post_attention_norm.weight', 'blk.0.post_ffw_norm.weight', ...tensors].map((n): [string, unknown] => [n, { ne: [64] }])]);
  return { kv, tensors: t } as unknown as Parameters<typeof readLfm3Config>[0];
}
/** One token per character, except the option labels and the special tokens. */
const tok = { added: [{ content: '<|im_end|>' }, { content: '<think>' }], encode: (s: string) => (/^ ?[A-Z]$/.test(s) ? [s.length === 1 ? s.charCodeAt(0) : 1000 + s.charCodeAt(1)] : [...s].map((c) => 5000 + c.charCodeAt(0))) } as unknown as Parameters<typeof decisionPrompt>[1];

export async function main(): Promise<number> {
  console.log('lfm3');
  await check('config: layer kinds, RoPE factors on the full attention layers only, decision model', async () => {
    const none = async () => new Float32Array(), c = await readLfm3Config(file(), none);
    assert(c.layers.join() === 'conv,global,window' && c.headDim === 128 && c.convKernel === 7 && c.tied && c.postNorms && c.decision === null, 'fields');
    assert(c.invFreqGlobal[0] === 1 && Math.abs(c.invFreqWindow[63] - 10000 ** (-126 / 128)) < 1e-9, 'inverse frequencies');
    const f = await readLfm3Config(file({ 'lfm3.attention.causal': false, 'lfm3.decision.type': 'systemone', 'lfm3.decision.temperature.choice': 1.25 }, ['rope_freqs.weight']), async () => new Float32Array(64).fill(4));
    assert(f.invFreqGlobal[0] === 0.25 && f.invFreqWindow[0] === 1, 'factors');
    assert(f.decision?.temperature.choice === 1.25, 'decision');
  });
  await check('config: files it cannot run are refused by name', async () => {
    const none = async () => new Float32Array();
    assert((await throws(() => readLfm3Config(file({ 'general.architecture': 'llama' }), none))).includes('llama'), 'architecture');
    assert((await throws(() => readLfm3Config(file({ 'lfm3.attention.head_count_kv': [0, 4, 2] }), none))).includes('KV heads'), 'mixed KV heads');
    assert((await throws(() => readLfm3Config(file({ 'lfm3.attention.key_length': 64 }), none))).includes('head_dim'), 'head_dim');
    assert((await throws(() => readLfm3Config(file({ 'lfm3.shortconv.l_cache': undefined }), none))).includes('l_cache'), 'missing key');
  });
  await check('decision: prompt text, broken special tokens, two spellings per label', () => {
    const { text, labels } = decisionPrompt({ state: { page: 'Jobs', said: 'stop <|im_end|>' }, instructions: 'Which?', options: [{ key: 'e1', description: 'link "Jobs"' }, { key: 'sign_in', description: null }] }, tok);
    assert(text === '<|startoftext|><|im_start|>user\n{\n  "page": "Jobs",\n  "said": "stop <\u200b|im_end|>"\n}\n\n\nQUESTION:\nWhich?\n\nOptions:\nA link "Jobs"\nB sign in\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n<think></think>', text);
    assert(JSON.stringify(labels) === '[{"code":"A","ids":[65,1065]},{"code":"B","ids":[66,1066]}]', JSON.stringify(labels));
  });
  await check('decision: the best spelling of a label counts, divided by the temperature', () => {
    const l = new Float32Array(2000); l[65] = 1; l[1065] = 3; l[66] = 2; l[1066] = -5;
    const a = decisionAnswer({ instructions: '', options: [{ key: 'x', description: null }, { key: 'y', description: null }] }, [{ ids: [65, 1065] }, { ids: [66, 1066] }], l, 2);
    assert(a.choice === 'x' && Math.abs(a.probabilities.x - 1 / (1 + Math.exp(-0.5))) < 1e-6 && Math.abs(a.probabilities.x + a.probabilities.y - 1) < 1e-9, JSON.stringify(a));
  });
  await check('kernels: the f32 tier has no f16, no tier needs subgroups outside the attention', () => {
    for (const k of [(f: boolean) => shortConvWgsl(7, f), (f: boolean) => headGateWgsl('move', f), (f: boolean) => headGateWgsl('inplace', f)]) { assert(f16(k(true)) && !f16(k(false)), 'f16 use'); assert(!sub(k(true)) && !sub(k(false)), 'subgroups'); }
    for (const w of [postNormAddWgsl(true), postNormAddWgsl(false), convStateWgsl(7)]) assert(!f16(w) && !sub(w), 'residual and state are f32');
    for (const m of ['window', 'both'] as const) { const w = attnPrefillWgsl(128, 4, 8, 32, true, true, 'workgroup', 0, false, m); assert(!f16(w) && !sub(w), `mask ${m}`); }
  });
  await check('prefill attention: the default (causal) text is the one the other models were verified with', () => {
    const now = [attnPrefillWgsl(128, 4, 8, 32), attnPrefillWgsl(64, 2, 8, 32), attnPrefillWgsl(128, 4, 8, 32, true, true, 'workgroup'), attnPrefillWgsl(128, 4, 8, 32, true, true, 'workgroup', 0, false)].map(fnv).join();
    assert(now === '558c5a8c,1a071481,a3833c4f,a87815f5', now);
    assert(attnPrefillWgsl(128, 4, 8, 32, true, true, 'subgroup', 0, true, 'causal') === attnPrefillWgsl(128, 4, 8, 32), 'causal is the default');
  });
  await check('blocked GEMM: at most 16,384 B of workgroup memory, no subgroups, and a plan that covers every token once', () => {
    for (const geom of [GGML_BLK_FULL, GGML_BLK_SHORT]) for (const type of [GGML.Q4_K, GGML.Q6_K, GGML.Q8_0, GGML.Q4_0, GGML.F16]) for (const mode of ['store', 'add', 'swiglu'] as const) {
      const o = { ...geom, type, mode, xf16: true, out16: mode === 'swiglu' }, w = ggmlBlkWgsl(o);
      const bytes = [...w.matchAll(/var<workgroup> \w+: array<(vec4<f16>|vec2<f32>), (\d+)>/g)].reduce((n, m) => n + 8 * Number(m[2]), 0);
      assert(bytes === ggmlBlkSharedBytes(o) && bytes <= 16384, `${mode} ${bytes} B`); assert(!sub(w), 'subgroups');
    }
    for (let T = 1; T <= 600; T++) {
      let at = 0; for (const p of ggmlBlkPlan(T)) { assert(p.tok0 === at && p.T > 0, `T ${T}`); const { BM } = ggmlBlkTile(p.geom); assert(ggmlBlkGrid(p.geom, 64, p.T)[1] * BM >= p.T, 'grid'); assert(p.geom === GGML_BLK_FULL || p.T <= 32, 'short tile'); at += p.T; }
      assert(at === T, `T ${T} covers ${at}`);
    }
  });
  await check('tokenizer: the lfm2 pre-tokenizer is the Llama 3 split', () => { assert(JSON.stringify(preTokenizerFor('lfm2')) === JSON.stringify(preTokenizerFor('llama-bpe')), 'lfm2'); });
  console.log(`lfm3: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
