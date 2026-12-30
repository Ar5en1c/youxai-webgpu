// SPDX-License-Identifier: Apache-2.0
//
// Wave 7B (Qwen/Qwen3.5-2B on the decoder engine): the `qwen3_5_text` path. Offline: no GPU, no network. A fake WebGPU device really moves bytes
// on copyBufferToBuffer and clearBuffer, and a fake purrview-g32 file lets the real Qwen3Engine load the hybrid (Gated DeltaNet + gated attention)
// model, so the snapshot machinery (the DeltaNet state and conv ring, the f16 KV of the attention layers, exact positions) is exercised for real; the
// WGSL itself runs on the M1 (scripts/bench-wave7b-qwen35.mjs: kernel numerics on the real weights, engine against the HF reference fixture).
//
//   node sdk/tests/run-node.mjs wave7b-qwen35-engine
//
// What it proves:
//  1. readConfig on the real Qwen3.5-2B config.json: geometry (24 layers = 18 DeltaNet + 6 attention, 8 / 2 heads of 256, partial rotary 0.25 =
//     64 dims, theta 1e7, tied 248,320 vocab), the rope table, the validation errors, and that no other family changed (head_dim 256 is still refused).
//  2. Byte geometry: scratch, the DeltaNet state, and the prefix snapshot sizes of the Wave 7A receipts (990 tokens = 32,366,592 B, 1,024 = 32,784,384,
//     4,096 = 70,533,120), the 6 layer KV layout, the head major copy plan of a snapshot.
//  3. The Qwen3.5 chat template (thinking off): trimmed content, the empty think block, assistant turns, and the Qwen3 template unchanged. With a local
//     export and the committed HF fixture: every fixture prompt tokenizes to exactly the HF ids.
//  4. The HF reference fixture is self consistent (argmax = first top 5 entry, 0 think tokens), and a local export has the layout the loader expects.
//  5. The prefix cache's exactSlots mode (a recurrent state cannot be cut back) and that the default mode is unchanged.
//  6. The real engine on the fake device: load validation, VRAM and KV bytes, no drafting, rewind refused, snapshots taken at exactly the planned
//     position with the right conv ring, restored byte for byte, never partially reused or reused by a shorter or equal prompt, never superseded, freed
//     on eviction and clear, live state reuse only when the state sits exactly at the reused prefix.
import fs from 'node:fs';
import path from 'node:path';
import { Qwen3Engine, planPrefillSubmits, decoderActivationBytes, decoderScratchBytes, hybridScratchBytes, hybridSnapshotStateBytes, deltaLayerStateBytes, kvLayersOf, decoderKvRowBytes, createDecoderPrefixCopyBackend } from '../../src/decoder/engine';
import { readConfig } from '../../src/decoder/config';
import { BpeTokenizer, chatStyleOf } from '../../src/decoder/tokenizer';
import { PrefixKvCache, createPrefixKvLayout, prefixSnapshotBytes, type PrefixKvCopyBackend } from '../../src/prefixCache';
import { subgroupSelfTestExpected, tierSelfTestExpected } from '../../src/decoder/engine';

const results: { name: string; ok: boolean; detail?: string }[] = [];
async function check(name: string, body: () => void | Promise<void>): Promise<void> {
  try { await body(); results.push({ name, ok: true }); console.log(`  ok   ${name}`); } catch (e) {
    const detail = e instanceof Error ? (e.stack ?? e.message) : String(e);
    results.push({ name, ok: false, detail });
    console.log(`  FAIL ${name}\n       ${detail.split('\n').slice(0, 6).join('\n       ')}`);
  }
}
function assert(cond: unknown, msg: string): asserts cond { if (!cond) throw new Error('assertion failed: ' + msg); }
function equal(a: unknown, b: unknown, msg: string): void { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${msg}: ${JSON.stringify(a)} !== ${JSON.stringify(b)}`); }
function throwsSync(fn: () => unknown, re: RegExp, msg: string): void {
  try { fn(); } catch (e) { if (!re.test(String((e as Error).message))) throw new Error(`${msg}: wrong error ${(e as Error).message}`); return; }
  throw new Error(`${msg}: did not throw`);
}
async function rejects(p: Promise<unknown>, re: RegExp, msg: string): Promise<void> {
  try { await p; } catch (e) { if (!re.test(String((e as Error).message))) throw new Error(`${msg}: wrong error ${(e as Error).message}`); return; }
  throw new Error(`${msg}: did not reject`);
}

// The public config.json of Qwen/Qwen3.5-2B (Apache 2.0), text_config as shipped.
const QWEN35_CONFIG = {
  architectures: ['Qwen3_5ForConditionalGeneration'], model_type: 'qwen3_5', tie_word_embeddings: true,
  text_config: {
    attention_bias: false, attn_output_gate: true, eos_token_id: 248044, full_attention_interval: 4, head_dim: 256, hidden_act: 'silu', hidden_size: 2048, intermediate_size: 6144,
    layer_types: Array.from({ length: 24 }, (_, i) => ((i + 1) % 4 === 0 ? 'full_attention' : 'linear_attention')),
    linear_conv_kernel_dim: 4, linear_key_head_dim: 128, linear_num_key_heads: 16, linear_num_value_heads: 16, linear_value_head_dim: 128, max_position_embeddings: 262144,
    model_type: 'qwen3_5_text', num_attention_heads: 8, num_hidden_layers: 24, num_key_value_heads: 2, rms_norm_eps: 1e-06, tie_word_embeddings: true, vocab_size: 248320,
    rope_parameters: { mrope_interleaved: true, mrope_section: [11, 11, 10], rope_type: 'default', rope_theta: 10000000, partial_rotary_factor: 0.25 },
  },
};
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));
const f32 = Math.fround;

// ------------------------------------------------------------------------------------ fake WebGPU
const USAGE = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
class FakeBuffer {
  data: ArrayBuffer; label: string; size: number; usage: number; destroyed = false;
  constructor(d: { size: number; usage: number; label?: string }) { this.size = d.size; this.label = d.label ?? ''; this.usage = d.usage; this.data = new ArrayBuffer(d.size); }
  async mapAsync(): Promise<void> {
    // The device's subgroup & tier self tests read their output back: answer them as a conforming 32-wide GPU would.
    if (this.label === 'subgroup-selftest:staging') { const f = new Float32Array(this.data); for (let i = 0; i < f.length / 4; i++) for (let k = 0; k < 4; k++) f[i * 4 + k] = subgroupSelfTestExpected(i, k); }
    if (this.label === 'tier-selftest:staging') { const f = new Float32Array(this.data); const [s, k] = tierSelfTestExpected(); f[0] = s; f[1] = k; }
  }
  getMappedRange() { return this.data; }
  unmap() {}
  destroy() { this.destroyed = true; }
  bytes(): Uint8Array { return new Uint8Array(this.data); }
}
interface FakeDevice { device: any; buffers: FakeBuffer[]; clears: string[]; adapter: any }
function makeFakeDevice(): FakeDevice {
  const f: FakeDevice = { device: null, buffers: [], clears: [], adapter: null };
  const limits = { maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256, maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30, maxStorageBuffersPerShaderStage: 8 };
  f.device = {
    features: new Set(['shader-f16', 'subgroups']), limits, lost: new Promise(() => {}), addEventListener() {}, destroy() {},
    pushErrorScope() {}, async popErrorScope() { return null; },
    createBuffer: (d: any) => { const b = new FakeBuffer(d); f.buffers.push(b); return b; },
    createShaderModule: (d: { label?: string; code: string }) => ({ label: d.label }),
    createComputePipeline: (d: any) => ({ label: d.label ?? d.compute.module.label, getBindGroupLayout: () => ({}) }),
    createBindGroup: (d: any) => ({ entries: d.entries }),
    createCommandEncoder: () => {
      const ops: (() => void)[] = [];
      return {
        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        copyBufferToBuffer: (src: FakeBuffer, so: number, dst: FakeBuffer, dof: number, n: number) => {
          if (so + n > src.size || dof + n > dst.size) throw new Error(`copy out of range: ${src.label}[${so}+${n}] -> ${dst.label}[${dof}+${n}] (sizes ${src.size}, ${dst.size})`);
          ops.push(() => { new Uint8Array(dst.data).set(new Uint8Array(src.data, so, n), dof); });
        },
        clearBuffer: (b: FakeBuffer) => { ops.push(() => { new Uint8Array(b.data).fill(0); f.clears.push(b.label); }); },
        finish: () => ops,
      };
    },
    queue: {
      writeBuffer(buf: FakeBuffer, off: number, data: ArrayBufferView | ArrayBuffer) {
        const view = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
        if (off + view.length <= buf.size) new Uint8Array(buf.data).set(view, off);
      },
      submit: (cbs: (() => void)[][]) => { for (const c of cbs) for (const op of c) op(); },
    },
  };
  f.adapter = { features: new Set(['shader-f16', 'subgroups']), limits: { ...limits }, info: { vendor: 'fake', architecture: 'fake-arch', device: 'fake', description: 'fake gpu', subgroupMinSize: 32, subgroupMaxSize: 32 }, requestDevice: async () => f.device };
  return f;
}
const current: { adapter: any } = { adapter: null };
function installGlobals() {
  const g = globalThis as any;
  const saved = { navigator: Object.getOwnPropertyDescriptor(g, 'navigator'), GPUBuffer: g.GPUBuffer, GPUBufferUsage: g.GPUBufferUsage, GPUMapMode: g.GPUMapMode };
  Object.defineProperty(g, 'navigator', { value: { gpu: { requestAdapter: async () => current.adapter } }, configurable: true, writable: true });
  g.GPUBuffer = FakeBuffer; g.GPUBufferUsage = USAGE; g.GPUMapMode = { READ: 1, WRITE: 2 };
  return () => {
    if (saved.navigator) Object.defineProperty(g, 'navigator', saved.navigator); else delete g.navigator;
    g.GPUBuffer = saved.GPUBuffer; g.GPUBufferUsage = saved.GPUBufferUsage; g.GPUMapMode = saved.GPUMapMode;
  };
}

// A tiny hybrid model: 4 layers (3 DeltaNet, 1 attention), 1 DeltaNet head, 4 attention heads over 1 KV head of 256, tied head.
const TINY = {
  architectures: ['Qwen3_5ForConditionalGeneration'], model_type: 'qwen3_5', tie_word_embeddings: true,
  text_config: {
    attn_output_gate: true, head_dim: 256, hidden_act: 'silu', hidden_size: 64, intermediate_size: 128, layer_types: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
    linear_conv_kernel_dim: 4, linear_key_head_dim: 128, linear_num_key_heads: 1, linear_num_value_heads: 1, linear_value_head_dim: 128, model_type: 'qwen3_5_text', num_attention_heads: 4,
    num_hidden_layers: 4, num_key_value_heads: 1, rms_norm_eps: 1e-06, tie_word_embeddings: true, vocab_size: 100, eos_token_id: 7,
    rope_parameters: { rope_type: 'default', rope_theta: 10000000, partial_rotary_factor: 0.25 },
  },
};
const TINY_JINJA = "{%- macro render_content(c) %}{{- c }}{%- endmacro %}{%- if enable_thinking is defined and enable_thinking is true %}<|im_start|>assistant\n<think>\n{%- endif %}<|im_start|>";
function fakeModelFiles(cfg: unknown = TINY, arch = 'qwen3_5_text'): typeof fetch {
  const tc: any = (cfg as any).text_config;
  const tensors: [string, number][] = [['embed.qweight', 64], ['embed.scales', 64], ['final_norm', 256]];
  for (let i = 0; i < tc.num_hidden_layers; i++) {
    const p = `layers.${i}.`;
    const names = tc.layer_types[i] === 'linear_attention' ? ['proj', 'o', 'gate_up', 'down'] : ['qkv', 'o', 'gate_up', 'down'];
    for (const n of names) tensors.push([p + n + '.qweight', 64], [p + n + '.scales', 64]);
    tensors.push([p + 'input_norm', 256], [p + 'post_norm', 256]);
    if (tc.layer_types[i] === 'linear_attention') tensors.push([p + 'conv_w', 64], [p + 'dn_gp', 8], [p + 'dn_norm', 512]);
    else tensors.push([p + 'q_norm', 1024], [p + 'k_norm', 1024]);
  }
  const header: Record<string, unknown> = { __metadata__: { format: 'purrview-g32', arch } };
  let off = 0;
  for (const [n, sz] of tensors) { header[n] = { dtype: 'U8', shape: [sz], data_offsets: [off, off + sz] }; off += sz; }
  const headJson = new TextEncoder().encode(JSON.stringify(header));
  const file = new Uint8Array(8 + headJson.length + off);
  new DataView(file.buffer).setBigUint64(0, BigInt(headJson.length), true);
  file.set(headJson, 8);
  const tokenizer = { added_tokens: [{ id: 7, content: '<|im_end|>', special: true }], normalizer: null, pre_tokenizer: { type: 'ByteLevel', use_regex: true, add_prefix_space: false },
    model: { type: 'BPE', vocab: Object.fromEntries(Array.from({ length: 7 }, (_, i) => [String.fromCharCode(97 + i), i])), merges: [] } };
  const json = (v: unknown) => new Response(JSON.stringify(v), { status: 200 });
  return (async (input: any, init?: any) => {
    const url = String(input);
    if (url.endsWith('/config.json')) return json(cfg);
    if (url.endsWith('/tokenizer.json')) return json(tokenizer);
    if (url.endsWith('/tokenizer_config.json')) return json({});
    if (url.endsWith('/chat_template.jinja')) return new Response(TINY_JINJA, { status: 200 });
    if (url.endsWith('/model.safetensors')) {
      const m = /bytes=(\d+)-(\d+)/.exec(init?.headers?.Range ?? '')!;
      return new Response(file.slice(+m[1], +m[2] + 1), { status: 206 });
    }
    return new Response('', { status: 404 });
  }) as unknown as typeof fetch;
}
const MAX_CONTEXT = 128;
async function loadEngine(opts: Record<string, unknown> = {}, cfg?: unknown, arch?: string): Promise<{ eng: Qwen3Engine; fake: FakeDevice }> {
  const fake = makeFakeDevice();
  current.adapter = fake.adapter;
  const eng = await Qwen3Engine.load('https://fake/model', { maxContext: MAX_CONTEXT, prefillChunk: 16, fetch: fakeModelFiles(cfg, arch), ...opts } as any);
  return { eng, fake };
}
type Priv = { hl: any[]; convPar: number; deltaPos: number; deltaSnaps: Map<number, FakeBuffer>; prefixCache: PrefixKvCache<FakeBuffer> | null; pos: number; cached: number[] };
const priv = (e: Qwen3Engine) => e as unknown as Priv;
const drain = async (g: AsyncGenerator<unknown>) => { const out: unknown[] = []; for await (const v of g) out.push(v); return out; };
const range = (n: number, from = 10) => Array.from({ length: n }, (_, i) => from + i);
const seed = (b: FakeBuffer, v: number) => { new Uint8Array(b.data).fill(v); };
const allSame = (b: FakeBuffer, v: number) => new Uint8Array(b.data).every((x) => x === v);

// ------------------------------------------------------------------------------------ the tests
export async function main(): Promise<number> {
  const restoreGlobals = installGlobals();
  try { return await run_(); } finally { restoreGlobals(); }
}

async function run_(): Promise<number> {
  // ============================================================ 1. config
  await check('readConfig: Qwen3.5-2B geometry, layer mix, partial rotary, rope table', () => {
    const c = readConfig(clone(QWEN35_CONFIG));
    equal([c.family, c.hidden, c.intermediate, c.layers, c.heads, c.kvHeads, c.headDim, c.vocab, c.tied], ['qwen3_5_text', 2048, 6144, 24, 8, 2, 256, 248320, true], 'geometry');
    equal([c.rotaryDim, c.ropeTheta, c.eps, c.qkNorm], [64, 10000000, 1e-6, true], 'rotary 0.25 of 256 = 64, theta 1e7, eps 1e-6');
    assert(c.hybrid, 'hybrid block');
    equal([c.hybrid.deltaHeads, c.hybrid.convKernel, c.hybrid.attnOutputGate], [16, 4, true], 'delta geometry');
    equal(c.hybrid.layerTypes.filter((t) => t === 'attn').length, 6, '6 attention layers');
    equal(c.hybrid.layerTypes.filter((t) => t === 'delta').length, 18, '18 DeltaNet layers');
    for (let i = 0; i < 24; i++) assert(c.hybrid.layerTypes[i] === ((i + 1) % 4 === 0 ? 'attn' : 'delta'), `layer ${i} type`);
    equal(kvLayersOf(c), [3, 7, 11, 15, 19, 23], 'the layers that keep a KV cache');
    // inv_freq = 1 / theta^(2i / 64) over 32 pairs, f32 as transformers computes it
    equal(c.invFreq.length, 32, 'rope pairs');
    assert(c.invFreq[0] === 1 && c.invFreq[31] === f32(1 / f32(Math.pow(10000000, f32(f32(62) / 64)))), 'inv_freq ends');
    for (let i = 1; i < 32; i++) assert(c.invFreq[i] < c.invFreq[i - 1], 'decreasing');
    // a config.json read as the flat text config (no text_config wrapper) reads the same
    const flat = readConfig(clone(QWEN35_CONFIG.text_config));
    equal([flat.layers, flat.rotaryDim, flat.hybrid?.layerTypes.join('')], [24, 64, c.hybrid.layerTypes.join('')], 'flat config');
  });

  await check('readConfig: Qwen3.5 validation, and no other family changes (head_dim 256 is still refused there)', () => {
    const bad = (mut: (t: any) => void) => { const c = clone(QWEN35_CONFIG); mut(c.text_config); return () => readConfig(c); };
    throwsSync(bad((t) => { t.attn_output_gate = false; }), /attn_output_gate/, 'no output gate');
    throwsSync(bad((t) => { t.layer_types.pop(); }), /layer_types/, 'short layer_types');
    throwsSync(bad((t) => { t.layer_types[0] = 'sliding_attention'; }), /layer_types/, 'unknown layer type');
    throwsSync(bad((t) => { t.linear_num_key_heads = 5; }), /whole multiple of the key head count/, 'value heads not a multiple of the key heads');
    throwsSync(bad((t) => { t.linear_key_head_dim = 64; }), /head_dim 128/, 'DeltaNet head dim');
    { const c8 = clone(QWEN35_CONFIG); c8.text_config.linear_num_key_heads = 8; const h = readConfig(c8).hybrid!; equal([h.deltaHeads, h.keyHeads], [16, 8], 'fewer key heads than value heads is accepted (Qwen3.5-4B shape)'); }
    throwsSync(bad((t) => { t.linear_conv_kernel_dim = 5; }), /conv kernel 4/, 'conv kernel');
    throwsSync(bad((t) => { t.rope_parameters.partial_rotary_factor = 0.5; }), /64 rotary dims/, 'rotary dims');
    throwsSync(bad((t) => { t.num_attention_heads = 4; }), /4 query heads per KV head/, 'GQA group');
    throwsSync(bad((t) => { t.hidden_act = 'gelu'; }), /hidden_act/, 'activation');
    // Qwen3 with head_dim 256 keeps its old error; a Qwen3 config has no hybrid block
    const q3 = { model_type: 'qwen3', architectures: ['Qwen3ForCausalLM'], hidden_size: 2048, intermediate_size: 6144, num_hidden_layers: 28, num_attention_heads: 16, num_key_value_heads: 8, head_dim: 128, vocab_size: 151936, rope_theta: 1000000, rms_norm_eps: 1e-6, tie_word_embeddings: true };
    const c3 = readConfig(clone(q3));
    equal([c3.hybrid, c3.rotaryDim, c3.qkNorm], [undefined, 128, true], 'qwen3 unchanged');
    throwsSync(() => readConfig({ ...clone(q3), head_dim: 256 }), /head_dim 64 or 128/, 'qwen3 head_dim 256');
    // partial_rotary_factor inside rope_parameters is Qwen3.5 only: another family ignores it, as before
    const phi = readConfig({ ...clone(q3), model_type: 'phi3', rope_parameters: { rope_theta: 10000, partial_rotary_factor: 0.5 } });
    equal(phi.rotaryDim, 128, 'only qwen3_5_text reads rope_parameters.partial_rotary_factor');
  });

  // ============================================================ 2. byte geometry
  const cfg35 = readConfig(clone(QWEN35_CONFIG));
  await check('byte geometry: DeltaNet state, scratch, and the snapshot sizes of the Wave 7A receipts', () => {
    equal(deltaLayerStateBytes(cfg35), { state: 1048576, conv: 73728 }, 'per layer state 16 x 128 x 128 f32, conv ring 3 x 6144 f32');
    equal(hybridSnapshotStateBytes(cfg35), 18 * (1048576 + 73728), '18 layers');
    equal(hybridSnapshotStateBytes(cfg35), 20201472, 'the 20.2 MB state part');
    const layout = createPrefixKvLayout(4160, kvLayersOf(cfg35).map(() => decoderKvRowBytes(cfg35, 'f16')));
    equal(layout.rowBytes, [1024, 1024, 1024, 1024, 1024, 1024], '2 KV heads x 256 x f16 per position');
    const snap = (n: number) => prefixSnapshotBytes(layout, n) + hybridSnapshotStateBytes(cfg35);
    equal([snap(990), snap(1024), snap(4096)], [32366592, 32784384, 70533120], 'Wave 7A: 30.9 / 31.3 / 67.3 MB at 990 / 1,024 / 4,096 tokens');
    // scratch at chunk 512: decoderScratchBytes and decoderActivationBytes dispatch to the hybrid sizes
    const s = hybridScratchBytes(cfg35, 4160, 512);
    equal(s, decoderScratchBytes(cfg35, 4160, 512), 'dispatch');
    equal([s.x, s.proj, s.cv, s.gb, s.oraw, s.q, s.gate, s.a16, s.x16, s.h16], [512 * 2048 * 4, 512 * 8224 * 4, 512 * 6144 * 4, 512 * 32 * 4, 512 * 2048 * 4, 512 * 2048 * 4, 512 * 2048 * 4, 512 * 2048 * 2, 512 * 6144 * 2, 512 * 6144 * 2], 'per token buffers');
    equal([s.logits, s.part, s.ids], [248320 * 4, 8 * Math.ceil(4160 / 64) * 65 * 16, 2048], 'logits, flash-decode partials, ids');
    assert(decoderActivationBytes(cfg35, 4160, 512) > Object.values(s).reduce((a, b) => a + b, 0), 'activation bytes add the rope table and readbacks');
    // the Llama form is untouched: a Qwen3-1.7B config gives the pre-Wave-7B sizes
    const q3 = readConfig({ model_type: 'qwen3', hidden_size: 2048, intermediate_size: 6144, num_hidden_layers: 28, num_attention_heads: 16, num_key_value_heads: 8, head_dim: 128, vocab_size: 151936, rope_theta: 1000000, tie_word_embeddings: true });
    const q = decoderScratchBytes(q3, 4096, 256);
    equal([q.x, q.qkv, q.q, q.attn, q.h, q.logits, q.ids], [256 * 2048 * 4, 256 * 4096 * 4, 256 * 2048 * 4, 256 * 2048 * 4, 256 * 6144 * 4, 8 * 151936 * 4, 1024], 'qwen3 scratch');
  });

  await check('snapshot copy plan: the 6 attention layers, head major, compact K then V (the layout the prefix cache copies)', () => {
    const kvLayers = kvLayersOf(cfg35), MAXC = 4160, n = 990, kvHeads = 2, row = 1024, headRow = 512;
    const sizes = new Map<unknown, number>(), made: string[] = [], copies: { src: string; so: number; dst: string; dof: number; n: number }[] = [];
    const dev = { createBuffer: (d: any) => { const b = { label: d.label, size: d.size, destroy() {} }; sizes.set(b, d.size); made.push(`${d.label}:${d.size}`); return b; },
      createCommandEncoder: () => ({ copyBufferToBuffer: (s: any, so: number, d: any, dof: number, k: number) => copies.push({ src: s.label ?? s.size, so, dst: d.label ?? d.size, dof, n: k }), finish: () => ({}) }), queue: { submit() {} } };
    const live = kvLayers.map((l) => ({ k: { label: `L${l}.k`, size: kvHeads * MAXC * headRow, destroy() {} }, v: { label: `L${l}.v`, size: kvHeads * MAXC * headRow, destroy() {} } }));
    const layout = createPrefixKvLayout(MAXC, kvLayers.map(() => row));
    const backend = createDecoderPrefixCopyBackend<any>(dev as any, layout, (i) => live[i], undefined, kvHeads);
    const cache = new PrefixKvCache<any>(layout, backend as PrefixKvCopyBackend<any>, { exactSlots: true });
    const r = cache.savePrefix(range(n));
    assert(r.saved && r.bytes === 12165120, 'KV bytes of 990 tokens over 6 layers');
    equal(made.length, 6, 'one snapshot buffer per attention layer');
    assert(made.every((m) => m.endsWith(`:${2 * n * row}`)), 'each 2 x 990 x 1024');
    // per layer: K head h of the live buffer (stride MAXC rows) to snapshot offset h * (n * headRow); V likewise in the second half
    const l0 = copies.filter((c) => c.dst === made[0].split(':')[0]);
    equal(l0.map((c) => [c.src, c.so, c.dof, c.n]), [['L3.k', 0, 0, n * headRow], ['L3.k', MAXC * headRow, n * headRow, n * headRow], ['L3.v', 0, n * row, n * headRow], ['L3.v', MAXC * headRow, n * row + n * headRow, n * headRow]], 'layer 3 copies');
  });

  // ============================================================ 3. chat template and tokenizer
  const fixture = JSON.parse(fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? '.', 'fixtures', 'qwen35-2b-hf-reference.json'), 'utf8'));
  const stubTok = (style: string) => {
    const t = new BpeTokenizer({ added_tokens: [], normalizer: null, pre_tokenizer: { type: 'ByteLevel', use_regex: true } as any, model: { type: 'BPE', vocab: {}, merges: [] } }, []);
    t.style = chatStyleOf(style);
    return t;
  };
  const Q35_TEMPLATE = "{%- macro render_content(content) %}{{ content }}{%- endmacro %}<|im_start|>{%- if enable_thinking is defined and enable_thinking is true %}<think>{%- endif %}";
  const Q3_TEMPLATE = "<|im_start|>{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}";
  await check('chat template (thinking off): Qwen3.5 trims every message and prefills the empty think block; the Qwen3 template is unchanged', () => {
    equal(chatStyleOf(Q35_TEMPLATE), { kind: 'qwen35' }, 'style');
    equal(chatStyleOf(Q3_TEMPLATE), { kind: 'qwen3' }, 'qwen3 style');
    const t = stubTok(Q35_TEMPLATE);
    equal(t.chatPrompt([{ role: 'system', content: '  be brief \n' }, { role: 'user', content: '\n hi there\n\n' }]),
      '<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi there<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'system + user');
    // no system turn, and two user turns in a row (some clients send [system, user, user])
    equal(t.chatPrompt([{ role: 'user', content: 'a' }]), '<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'user only');
    equal(t.chatPrompt([{ role: 'system', content: 's' }, { role: 'user', content: 'Context' }, { role: 'user', content: 'Question' }]),
      '<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nContext<|im_end|>\n<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'two users');
    // an assistant turn before the last user turn is plain; one after it carries its think block
    equal(t.chatPrompt([{ role: 'user', content: 'q1' }, { role: 'assistant', content: '<think>\nhm\n</think>\n\nA1' }, { role: 'user', content: 'q2' }]),
      '<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'assistant before the last user');
    equal(t.chatPrompt([{ role: 'user', content: 'q1' }, { role: 'assistant', content: 'A1' }]),
      '<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nA1<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'assistant after the last user');
    throwsSync(() => t.chatPrompt([{ role: 'user', content: 'x' }, { role: 'system', content: 'late' }]), /system message must be the first/, 'late system');
    // Qwen3: content is NOT trimmed and there is no think block rendered by the style (byte identical to before)
    const t3 = stubTok(Q3_TEMPLATE);
    equal(t3.chatPrompt([{ role: 'system', content: ' s ' }, { role: 'user', content: ' u ' }]), '<|im_start|>system\n s <|im_end|>\n<|im_start|>user\n u <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'qwen3 prompt');
  });

  const REAL = path.resolve(process.env.SDK_TEST_DIR ?? '.', '..', '..', 'weights', 'qwen3.5-2b-g32');
  const haveReal = fs.existsSync(path.join(REAL, 'model.safetensors')) && fs.existsSync(path.join(REAL, 'tokenizer.json'));
  await check(haveReal ? 'tokenizer parity: every fixture prompt (chat template + BPE) encodes to exactly the HF ids' : 'tokenizer parity: skipped (no local weights/qwen3.5-2b-g32)', async () => {
    if (!haveReal) return;
    const get = (async (u: string) => { const f = path.join(REAL, new URL(u, 'http://x/').pathname.split('/').pop()!); return fs.existsSync(f) ? new Response(fs.readFileSync(f)) : new Response('', { status: 404 }); }) as unknown as typeof fetch;
    const tok = await BpeTokenizer.load('http://x/m', get);
    equal(tok.style, { kind: 'qwen35' }, 'real chat template is the qwen35 style');
    assert(tok.eosIds.includes(248044) && tok.eosIds.includes(248046), 'eos ids: <|endoftext|> and <|im_end|>');
    for (const c of fixture.cases) {
      assert(tok.chatPrompt(c.messages) === c.text, `${c.name}: rendered text`);
      equal(tok.encodeChat(c.messages), c.ids, `${c.name}: ids`);
    }
    // decode: thinking markup is never emitted, special tokens are skipped
    assert(tok.decode(tok.encode('<|im_start|>hello<|im_end|>')) === 'hello', 'decode skips special tokens');
  });

  // ============================================================ 4. HF fixture and export layout
  await check('HF reference fixture: 3 prompts x 10 steps, argmax = top 5 head, sorted logits, 0 think tokens, thinking-off prompts', () => {
    equal([fixture.model, fixture.steps, fixture.enable_thinking, fixture.cases.length], ['Qwen/Qwen3.5-2B', 10, false, 3], 'header');
    for (const c of fixture.cases) { assert(c.text.endsWith('<|im_start|>assistant\n<think>\n\n</think>\n\n'), `${c.name}: empty think block`); assert(c.ids.length === c.ids.filter((x: number) => x >= 0 && x < 248320).length, 'ids in vocab'); }
    equal(fixture.cases.map((c: any) => c.ids.length), [38, 187, 1621], 'prompt lengths (the long one crosses three 512 chunks)');
    for (const key of ['bf16', 'sim4']) {
      for (const r of fixture[key]) {
        equal([r.next_ids.length, r.top5.length, r.think_tokens], [10, 10, 0], `${key} ${r.name}`);
        for (let j = 0; j < 10; j++) {
          assert(r.top5[j][0][0] === r.next_ids[j], `${key} ${r.name} step ${j}: greedy token is the top logit`);
          for (let k = 1; k < 5; k++) assert(r.top5[j][k - 1][1] >= r.top5[j][k][1], 'sorted');
        }
      }
    }
    // The fixture was regenerated against the GPTQ g32 export (Wave 7C). That 4-bit path shares the first greedy
    // token with BF16 on every prompt and then drifts: first divergence at steps 4, 1 and 4. The engine is held
    // to the sim4 path, not to BF16. This drift is what research/quant-drift measures at scale.
    const firstDiff = fixture.bf16.map((r: any, i: number) => r.next_ids.findIndex((t: number, j: number) => t !== fixture.sim4[i].next_ids[j]));
    equal(firstDiff, [4, 1, 4], 'first step where sim4 leaves bf16, per prompt');
    assert(/^[0-9a-f]{64}$/.test(fixture.exportSha256), 'export hash');
  });

  await check(haveReal ? 'local export layout: 309 tensors, g32 quantized matrices, exact f32 auxiliaries, vision and mtp stripped' : 'local export layout: skipped (no local weights/qwen3.5-2b-g32)', () => {
    if (!haveReal) return;
    const fd = fs.openSync(path.join(REAL, 'model.safetensors'), 'r');
    const lenBuf = Buffer.alloc(8); fs.readSync(fd, lenBuf, 0, 8, 0);
    const hb = Buffer.alloc(Number(lenBuf.readBigUInt64LE(0))); fs.readSync(fd, hb, 0, hb.length, 8); fs.closeSync(fd);
    const h = JSON.parse(hb.toString('utf8')); const meta = h.__metadata__; delete h.__metadata__;
    equal([meta.format, meta.group_size, meta.arch], ['purrview-g32', '32', 'qwen3_5_text'], 'metadata');
    equal(Object.keys(h).length, 309, 'tensor count');
    assert(!Object.keys(h).some((k) => /visual|mtp|lm_head/.test(k)), 'vision tower, mtp head and a separate lm_head are gone (the head is the tied table)');
    const shape = (n: string) => h[n].shape.join('x'), dt = (n: string) => h[n].dtype;
    equal([shape('embed.qweight'), shape('embed.scales'), dt('embed.scales')], ['248320x256', '248320x64', 'F16'], 'embed 4-bit g32: 8 codes a word, one scale per 32');
    for (let i = 0; i < 24; i++) {
      const p = `layers.${i}.`;
      equal([shape(p + 'gate_up.qweight'), shape(p + 'down.qweight'), dt(p + 'input_norm'), shape(p + 'input_norm'), shape(p + 'post_norm')], ['12288x256', '2048x768', 'F32', '2048', '2048'], `${p} mlp and norms`);
      if (cfg35.hybrid!.layerTypes[i] === 'delta') {
        equal([shape(p + 'proj.qweight'), shape(p + 'proj.scales'), shape(p + 'o.qweight'), shape(p + 'conv_w'), dt(p + 'conv_w'), shape(p + 'dn_gp'), dt(p + 'dn_gp'), shape(p + 'dn_norm')],
          ['8224x256', '8224x64', '2048x256', '6144x4', 'F32', '32', 'F32', '128'], `${p} DeltaNet`);
      } else {
        equal([shape(p + 'qkv.qweight'), shape(p + 'qkv.scales'), shape(p + 'o.qweight'), shape(p + 'q_norm'), shape(p + 'k_norm'), dt(p + 'q_norm')], ['5120x256', '5120x64', '2048x256', '256', '256', 'F32'], `${p} attention`);
      }
    }
    assert(shape('final_norm') === '2048' && dt('final_norm') === 'F32', 'final norm');
  });

  // ============================================================ 5. exact slots
  const mkBackend = () => {
    const freed: string[] = []; let n = 0;
    const backend: PrefixKvCopyBackend<{ id: number; bytes: number }> = {
      allocate: (_l, bytes) => ({ id: n++, bytes }), destroy: (b) => { freed.push(String(b.id)); }, copyFromLive: () => {}, copyToLive: () => {},
    };
    return { backend, freed };
  };
  await check('prefix cache exactSlots: a slot matches only as a whole, never superseded, covered only by an equal slot; the default mode is unchanged', () => {
    const layout = createPrefixKvLayout(256, [64, 64]);
    const mk = (exactSlots: boolean) => new PrefixKvCache<{ id: number; bytes: number }>(layout, mkBackend().backend, { minPrefixTokens: 4, maxSlots: 4, exactSlots });
    const A = range(20), B = range(30);
    // exact
    const e = mk(true);
    assert(e.savePrefix(A).saved && e.savePrefix(B).saved, 'both lengths saved (B extends A, and is not a supersede)');
    equal(e.stats().slotCount, 2, 'A is not superseded by B');
    assert(!e.savePrefix(A).saved && (e.savePrefix(A) as any).reason === 'covered', 'an equal slot covers');
    assert(!(e.savePrefix(range(25)) as any).reason, 'a length no slot has is saved (B does not cover 25: exact lengths only)');
    equal(e.matchPrefix(range(40))?.reuseTokens, 30, 'the longest whole slot');
    equal(e.matchPrefix(range(40).concat([1]).slice(0, 29))?.reuseTokens, 25, 'a shorter prompt takes the longest slot that fits whole (25, not a cut of 30)');
    equal(e.matchPrefix(range(10)), null, 'a prompt shorter than every slot reuses nothing');
    equal(e.matchPrefix(range(20), { peek: true })?.reuseTokens, undefined, 'a prompt equal to a slot leaves no token to prefill: not reused');
    equal(e.matchPrefix(range(21))?.reuseTokens, 20, 'one token more: the 20 slot, whole');
    equal(e.matchPrefix(range(18).concat([99, 98, 97, 96, 95, 94]) ), null, 'a diverging prompt reuses no part of a slot');
    // default: the old behaviour (partial reuse, supersede, covered by a longer slot)
    const d = mk(false);
    assert(d.savePrefix(A).saved && d.savePrefix(B).saved, 'saved');
    equal(d.stats().slotCount, 1, 'default mode supersedes A with B');
    equal(d.matchPrefix(range(18).concat([99, 98, 97, 96, 95, 94]))?.reuseTokens, 18, 'default mode reuses a partial prefix');
    assert((d.savePrefix(A) as any).reason === 'covered', 'default mode: a longer slot covers a shorter prefix');
  });

  // ============================================================ 6. the real engine on the fake device
  await check('load: a qwen3_5_text config needs a qwen3_5_text export and an f16 KV cache; supports all 3 tiers; VRAM and KV bytes', async () => {
    await rejects(loadEngine({}, TINY, 'something-else'), /needs a qwen3_5_text export/, 'wrong export arch');
    await rejects(loadEngine({ kvQuant: 'q8_0' }), /lossless f16 KV cache/, 'q8_0 KV');
    const wg = await loadEngine({ reduce: 'workgroup' });
    equal([wg.eng.reducePolicy(), wg.eng.adapterInfo.tier, wg.eng.adapterInfo.precision], ['workgroup', 'portable-wg-f16', 'f16'], 'portable-wg-f16 tier');
    wg.eng.dispose();
    const f32 = await loadEngine({ precision: 'f32' });
    equal([f32.eng.reducePolicy(), f32.eng.adapterInfo.tier, f32.eng.adapterInfo.precision, f32.eng.adapterInfo.portablePrefillSubmitChunk], ['workgroup', 'portable-wg-f32', 'f32', '64'], 'portable-wg-f32 tier');
    f32.eng.dispose();

    // WDDM 2s TDR prefill splitting: fast-sg32-f16 submits 1 command buffer; portable tiers split per <= portablePrefillSubmitChunk tokens.
    const countSubmits = async (opts: Record<string, unknown>, nTok: number) => {
      const { eng: e, fake } = await loadEngine({ prefillChunk: 128, maxContext: 256, ...opts });
      let submits = 0;
      const origSubmit = fake.device.queue.submit;
      fake.device.queue.submit = (cbs: any[]) => { submits += 1; return origSubmit(cbs); };
      await e.prefill(range(nTok));
      e.dispose();
      return submits;
    };
    equal(await countSubmits({}, 100), 1, 'fast-sg32-f16 keeps single-submit prefill untouched');
    equal(await countSubmits({ reduce: 'workgroup', portablePrefillSubmitChunk: 32 }, 100), 4, 'portable-wg-f16 splits 100 tokens into 4 x <=32-token submits');
    equal(await countSubmits({ precision: 'f32' }, 100), 2, 'portable-wg-f32 defaults to 64-token submits (100 -> 2 submits)');

    // Timed submits (EngineOptions.maxSubmitMs): the same dispatches in the same order on every tier, only cut into more submits, between layers.
    equal(planPrefillSubmits(512, 16, Infinity), { tokens: 512, layers: 16 }, 'not timed: one submit');
    equal(planPrefillSubmits(512, 16, 512 * 5 + 3), { tokens: 512, layers: 5 }, 'whole chunk, five layers a submit');
    equal(planPrefillSubmits(512, 16, 300), { tokens: 256, layers: 1 }, 'one layer over 512 tokens is too slow: the largest power of two that fits');
    equal(planPrefillSubmits(512, 16, 1), { tokens: 8, layers: 1 }, 'never below 8 tokens');
    const trace = async (opts: Record<string, unknown>, budget: number, nTok: number) => {
      const { eng: e, fake } = await loadEngine({ prefillChunk: 128, maxContext: 256, ...opts });
      (e as any).submitBudget = budget;
      const perSubmit: number[] = [], grids: string[] = [];
      const dispatch = (e as any).dispatch.bind(e);
      let open = 0;
      (e as any).dispatch = (pass: any, pipe: any, binds: any, grid: any) => { open += 1; grids.push(`${pipe.label ?? ''}:${grid.join('x')}`); return dispatch(pass, pipe, binds, grid); };
      const submit = fake.device.queue.submit;
      fake.device.queue.submit = (cbs: any[]) => { perSubmit.push(open); open = 0; return submit(cbs); };
      await e.prefill(range(nTok));
      const state = [(e as any).convPar, (e as any).deltaPos, (e as any).pos];
      e.dispose();
      return { perSubmit, grids, state };
    };
    for (const opts of [{}, { reduce: 'workgroup' }, { precision: 'f32' }]) {
      const whole = await trace({ ...opts, portablePrefillSubmitChunk: 128 }, Infinity, 200);
      const cut = await trace(opts, 128 * 2, 200); // 4 layers, 128 + 72 tokens, two layers of a full chunk a submit
      equal(cut.grids, whole.grids, `${JSON.stringify(opts)}: the same dispatches in the same order`);
      equal(cut.state, whole.state, `${JSON.stringify(opts)}: the same conv ring half and position after it`);
      assert(cut.perSubmit.length === 4 && Math.max(...cut.perSubmit) < Math.max(...whole.perSubmit), `${JSON.stringify(opts)}: more, smaller submits (${cut.perSubmit})`);
    }

    // warmup() on a GPU nothing is known about: its first prefill (20 tokens) never goes out as one submit.
    const start = await trace({}, 8 * 4, 20);
    assert(start.perSubmit.length >= 3, `the unmeasured budget cuts 20 tokens into small submits (${start.perSubmit})`);

    const { eng } = await loadEngine({});
    const c = eng.cfg;
    equal([c.family, eng.reducePolicy(), eng.adapterInfo.tier, c.hybrid?.layerTypes.join(',')], ['qwen3_5_text', 'subgroup', 'fast-sg32-f16', 'delta,delta,delta,attn'], 'engine');
    const v = eng.vramReport();
    const delta = deltaLayerStateBytes(c);
    // one attention layer: K and V of 1 KV head x 128 positions x 256 x f16; three DeltaNet layers: state + 2 conv rings
    const attnKv = 2 * 1 * MAX_CONTEXT * 256 * 2, dnState = 3 * (delta.state + 2 * delta.conv);
    equal(v.kvBytes, attnKv + dnState, 'kv bytes = attention f16 KV + DeltaNet state and rings');
    equal(eng.bufferStats().kvBytes, attnKv + dnState, 'bufferStats agrees');
    assert(v.activationBytes > 0 && v.totalLiveBytes === v.weightBytes + v.kvBytes + v.activationBytes, 'total is the sum');
    eng.dispose();
  });

  await check('decode surface: drafting (Wave 10C rewindable verify) gives the draft 0 ids, rewind only to the write position, the DeltaNet state is zero after reset', async () => {
    const { eng, fake } = await loadEngine({ draft: 3 });
    const p = priv(eng);
    const plain = await drain(eng.generateIds(range(20), { maxNewTokens: 4, draft: 0 }));
    equal(eng.lastStats, null, 'draft 0: the plain decode loop');
    const out = await drain(eng.generateIds(range(20), { maxNewTokens: 4, draft: 5 }));
    equal(out.length, 4, 'four tokens');
    equal(JSON.stringify(out.map((c: any) => c.token)), JSON.stringify(plain.map((c: any) => c.token)), 'drafted ids equal the draft 0 ids');
    assert(eng.lastStats !== null, 'draft 5 runs the drafting loop on a hybrid model');
    assert(eng.position > 0, 'positions advanced');
    throwsSync(() => eng.rewind(3), /DeltaNet state cannot be cut back/, 'rewind to an earlier position');
    eng.rewind(eng.position); // a no-op is fine
    // seed the state, reset zeroes it once and only when it is not already zero
    for (const L of p.hl) if (L.kind === 'delta') { seed(L.S, 7); seed(L.conv[0], 7); seed(L.conv[1], 7); }
    const before = fake.clears.length;
    eng.reset();
    equal(fake.clears.length - before, 9, '3 DeltaNet layers x (state + 2 ring buffers) cleared');
    for (const L of p.hl) if (L.kind === 'delta') assert(allSame(L.S, 0) && allSame(L.conv[0], 0) && allSame(L.conv[1], 0), 'zeroed');
    eng.reset();
    equal(fake.clears.length - before, 9, 'a second reset has nothing to clear');
    equal([p.deltaPos, p.convPar], [0, 0], 'host state');
    eng.dispose();
  });

  await check('snapshots: taken at exactly savePrefixTokens with the CURRENT conv ring, restored byte for byte, exact positions only', async () => {
    const { eng, fake } = await loadEngine({ prefixCache: { maxSlots: 3, maxBytes: 64 * 1024 * 1024, minPrefixTokens: 4 } });
    const p = priv(eng), D = deltaLayerStateBytes(eng.cfg);
    const deltaLayers = p.hl.filter((L) => L.kind === 'delta');
    const mark = (tag: number) => deltaLayers.forEach((L, i) => { seed(L.S, 10 * tag + i); seed(L.conv[0], 20 * tag + i); seed(L.conv[1], 30 * tag + i); });
    mark(1);
    const prompt = range(40, 11);
    // prefill chunks of 16: the prefill is cut at 24 (savePrefixTokens), so [0..16) [16..24) | snapshot | [24..40). After 2 chunks the current ring is conv[0] again.
    await drain(eng.generateIds(prompt, { maxNewTokens: 2, savePrefixTokens: 24, prefixCacheTag: 'u1' }));
    const st = eng.prefixCacheStats()!;
    equal([st.slotCount, st.saves], [1, 1], 'one slot');
    const [slotId, snap] = [...p.deltaSnaps.entries()][0];
    equal(snap.size, hybridSnapshotStateBytes(eng.cfg), 'recurrent half size');
    const kvBytes = prefixSnapshotBytes(createPrefixKvLayout(MAX_CONTEXT, [512]), 24); // 1 attention layer, 1 KV head x 256 x f16 = 512 B a position
    equal(st.bytesUsed, kvBytes + snap.size, 'reported bytes: KV half + recurrent half');
    // the copy happened at 24 tokens = chunks 16 + 8 = two passes: ring parity back to 0, so conv[0] (seed 20 + i) is the saved ring, conv[1] is not
    const sb = snap.bytes();
    deltaLayers.forEach((L, i) => {
      const off = i * (D.state + D.conv);
      assert(sb.slice(off, off + D.state).every((x) => x === 10 + i), `layer ${i} state`);
      assert(sb.slice(off + D.state, off + D.state + D.conv).every((x) => x === 20 + i), `layer ${i} conv ring is the current one (slot 0 after an even number of passes)`);
    });
    // overwrite the live state, then restore: a prompt that shares the 24 tokens
    mark(2);
    eng.reset(); mark(2);
    const out = await drain(eng.generateIds(prompt.slice(0, 24).concat(range(10, 70)), { maxNewTokens: 2, savePrefix: false }));
    equal([out.length, eng.lastReusedTokens], [2, 24], 'restored the 24 token snapshot');
    // the restore ran before the tail's prefill: with no compute in the fake, the state IS the snapshot now
    deltaLayers.forEach((L, i) => { assert(allSame(L.S, 10 + i), `layer ${i} state restored`); assert(allSame(L.conv[0], 20 + i), `layer ${i} ring restored into slot 0`); });
    // a prompt equal to the snapshot, shorter than it, or diverging inside it: no reuse, the state starts from zero
    for (const [name, ids] of [['equal', prompt.slice(0, 24)], ['shorter', prompt.slice(0, 20)], ['diverging', prompt.slice(0, 15).concat(range(20, 80))]] as const) {
      eng.reset(); mark(3);
      await drain(eng.generateIds(ids as number[], { maxNewTokens: 1, savePrefix: false }));
      equal(eng.lastReusedTokens, 0, `${name}: a recurrent state cannot be cut, so nothing is reused`);
    }
    // a second snapshot of the same user at another length does not supersede the first
    eng.reset();
    await drain(eng.generateIds(prompt, { maxNewTokens: 1, savePrefixTokens: 32, prefixCacheTag: 'u1' }));
    equal([eng.prefixCacheStats()!.slotCount, p.deltaSnaps.size], [2, 2], 'two slots, two recurrent halves');
    // ... and a prompt that shares 32 tokens takes the longest whole slot
    eng.reset();
    await drain(eng.generateIds(prompt.slice(0, 32).concat([5, 6, 7, 8]), { maxNewTokens: 1, savePrefix: false }));
    equal(eng.lastReusedTokens, 32, 'the longest whole slot');
    // savePrefix false, 0 and a position inside the restored prefix save nothing
    const slots = eng.prefixCacheStats()!.slotCount;
    for (const o of [{ savePrefix: false }, { savePrefixTokens: 0 }, { savePrefixTokens: 3 }]) { eng.reset(); await drain(eng.generateIds(range(30, 90), { maxNewTokens: 1, ...o })); }
    equal(eng.prefixCacheStats()!.slotCount, slots, 'nothing saved');
    equal(p.deltaSnaps.size, slots, 'no stray recurrent halves');
    // a clamp: savePrefixTokens beyond the prompt is the whole prompt
    eng.reset();
    await drain(eng.generateIds(range(30, 120), { maxNewTokens: 1, savePrefixTokens: 999 }));
    equal([...p.deltaSnaps.values()].some((b) => b.size === hybridSnapshotStateBytes(eng.cfg)), true, 'saved');
    equal(eng.prefixCacheStats()!.slotCount, slots + 1, 'whole prompt saved');
    // clear frees every recurrent half and the counters follow
    const bufs = [...p.deltaSnaps.values()];
    eng.clearPrefixCache();
    equal([p.deltaSnaps.size, bufs.every((b) => b.destroyed), eng.prefixCacheStats()!.slotCount, eng.vramReport().prefixCacheBytes], [0, true, 0, 0], 'cleared and freed');
    void fake;
    eng.dispose();
  });

  await check('snapshots: LRU eviction frees the evicted slot\'s recurrent half; tags invalidate; the budget holds back the recurrent halves', async () => {
    const budget = 3 * hybridSnapshotStateBytes(readConfig(clone(TINY))) + 1024 * 1024;
    const { eng } = await loadEngine({ prefixCache: { maxSlots: 2, maxBytes: budget, minPrefixTokens: 4 } });
    const p = priv(eng);
    const run = async (ids: number[], tag: string) => { eng.reset(); await drain(eng.generateIds(ids, { maxNewTokens: 1, prefixCacheTag: tag })); };
    await run(range(20, 11), 'a'); const idA = [...p.deltaSnaps.keys()][0], bufA = p.deltaSnaps.get(idA)!;
    await run(range(20, 31), 'b');
    equal(p.deltaSnaps.size, 2, 'two slots');
    await run(range(20, 51), 'c');
    equal([p.deltaSnaps.size, eng.prefixCacheStats()!.slotCount, eng.prefixCacheStats()!.evictions], [2, 2, 1], 'one evicted');
    assert(bufA.destroyed && !p.deltaSnaps.has(idA), 'the evicted slot\'s recurrent half is destroyed');
    const reported = eng.prefixCacheStats()!;
    assert(reported.bytesUsed <= reported.maxBytes && reported.maxBytes === budget, 'reported bytes stay under the user budget');
    equal(eng.invalidatePrefixTag('b'), 1, 'one slot by tag');
    equal(p.deltaSnaps.size, 1, 'and its recurrent half');
    eng.dispose();
    equal(eng.vramReport().totalLiveBytes, 0, 'all bytes returned');
  });

  await check('live state reuse: only when the DeltaNet state sits exactly at the end of the reused tokens', async () => {
    const { eng } = await loadEngine({ prefixCache: { maxSlots: 2, maxBytes: 64 * 1024 * 1024, minPrefixTokens: 4 } });
    const p = priv(eng);
    for (const L of p.hl) if (L.kind === 'delta') seed(L.S, 9);
    // prefillPrompt then a longer prompt extending it: the live state at 20 is reused (not cleared)
    const base = range(20, 11);
    await eng.prefillPrompt(base, { savePrefix: false });
    equal([p.deltaPos, eng.position], [20, 20], 'state at the write position');
    await eng.prefillPrompt(base.concat(range(6, 70)), { savePrefix: false });
    equal(eng.lastReusedTokens, 20, 'live reuse');
    for (const L of p.hl) if (L.kind === 'delta') assert(allSame(L.S, 9), 'the state was not cleared');
    // the caller promises the cache holds 20 tokens but the state is at 26: refused, the state restarts from zero
    p.cached.length = 0; (eng as any).pos = 20;
    await eng.prefillPrompt(base.concat(range(6, 70), range(4, 90)), { savePrefix: false });
    equal(eng.lastReusedTokens, 0, 'a state that is not at the promised position is not reused');
    for (const L of p.hl) if (L.kind === 'delta') assert(allSame(L.S, 0), 'the restart zeroed the state');
    // generate(): the full-length run leaves the state exactly at its cached tokens, so the next turn continues it
    eng.reset();
    const prompt = range(18, 11); const outs: number[] = [];
    for await (const ch of eng.generateIds(prompt, { maxNewTokens: 4, savePrefix: false })) outs.push(ch.token);
    equal(p.deltaPos, p.cached.length, 'no wasted decode step after a run to the token budget');
    const next = prompt.concat(outs.slice(0, -1), range(3, 100));
    await drain(eng.generateIds(next, { maxNewTokens: 1, savePrefix: false }));
    equal(eng.lastReusedTokens, prompt.length + outs.length - 1, 'the next turn continues the live state');
    // an early stop on EOS wastes one decode step (the state advanced past the cached tokens): the next prompt starts from zero
    eng.reset();
    const stopper = range(16, 30).concat([7], range(3, 60)); // the fake echoes the final prefill chunk's first token (position 16 at chunk 16): 7 is the stop token
    for await (const _ of eng.generateIds(stopper.slice(0), { maxNewTokens: 6, savePrefix: false })) { void _; }
    assert(eng.lastStopReason === 'eos' || eng.lastStopReason === 'length', 'stopped');
    if (eng.lastStopReason === 'eos') {
      assert(p.deltaPos > p.cached.length, 'the wasted step moved the state past the cached tokens');
      await drain(eng.generateIds(stopper.concat(range(5, 60)), { maxNewTokens: 1, savePrefix: false }));
      equal(eng.lastReusedTokens, 0, 'so the state is not reusable');
    }
    eng.dispose();
  });

  await check('public surface: the hybrid helpers and the Wave 7B options are exported, and a hybrid prefill refuses a state that is not at the write position', async () => {
    const { eng } = await loadEngine({});
    for (const L of priv(eng).hl) if (L.kind === 'delta') seed(L.S, 1);
    await eng.prefill(range(8, 11));
    (eng as any).pos = 3; // somebody moved the write position
    await rejects(eng.prefill(range(4, 50)), /DeltaNet state holds 8 tokens but the write position is 3/, 'stale state');
    eng.reset();
    await eng.prefill(range(8, 11));
    eng.dispose();
  });

  const failed = results.filter((r) => !r.ok);
  console.log(`\nwave7b-qwen35-engine: ${results.length - failed.length}/${results.length} passed`);
  return failed.length === 0 ? 0 : 1;
}
