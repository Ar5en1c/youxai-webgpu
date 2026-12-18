// SPDX-License-Identifier: Apache-2.0
// Offline verification of the Step 2B / audit-fix work on the GGUF path (Node, no GPU; a recording mock device stands in where the engine needs one):
//   1. the tiled GGML prefill GEMM: text per tier (no subgroup* anywhere, no f16 on portable-wg-f32), workgroup memory <= 16,384 B for every
//      type and mode, grid and params, prefill chunking (GEMM chunks of opts.prefillChunk, pinned to 64 here while the engine default is 256, with <= 8 token remainders through the GEMV columns);
//   2. Q5_0 and IQ4_XS: hand computed blocks against the ggml-order dequantizer, GPU layout (22 -> 24 B, 136 B as stored);
//   3. mixed gate / up GGML types: second row stride in the params, a second type's functions in the kernel text;
//   4. audit fixes: short Range reads, an unknown chat_template that must not stop the load, verifyGgmlKernels buffer cleanup;
//   5. qwen2 attention bias tensors reach the engine ([q | k | v] f32 rows) and the bias kernel adds them per row;
//   6. a synthetic `qwen35` GGUF is wired into the hybrid layers (tensor names, row order, A_log from ssm_a, norms, mixed quant types).
import { Qwen3Engine } from '../../src/decoder/engine';
import {
  parseGguf, bytesSource, GGML, GPU_QUANTS, dequantTensor, repackForGpu, ggufF32ToF16, loadGgufModel, ggufTokenizer, randomBlocks, verifyGgmlKernels, gpuQuant,
} from '../../src/decoder';
import { ggmlGemvWgsl, ggmlGemvParams, ggmlGemvName, ggmlBiasWgsl, typeFns, type GgmlMode } from '../../src/decoder/gguf/wgsl';
import { ggmlGemmWgsl, ggmlGemmGrid, ggmlGemmSharedBytes, ggmlGemmTile, ggmlGemmName } from '../../src/decoder/gguf/gemm';
import { KVALUES_IQ4NL } from '../../src/decoder/gguf/dequant';
import { writeGguf, f32Bytes, tinyVocab, type KV } from './fixtures/gguf-writer';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const strip = (w: string) => w.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
const hasSubgroup = (w: string) => { const s = strip(w); return /\benable\s+subgroups\b/.test(s) || /\bsubgroup[A-Z]\w*/.test(s) || /\bsubgroup_/.test(s); };
const hasF16 = (w: string) => { const s = strip(w); return /\benable\s+f16\b/.test(s) || /\bf16\b/.test(s) || /\d+\.\d+h\b/.test(s); };
function workgroupBytes(wgsl: string): number {
  const size: Record<string, number> = { f32: 4, u32: 4, f16: 2, 'vec4<f32>': 16, 'vec4<u32>': 16, 'vec4<f16>': 8 };
  let total = 0;
  for (const m of strip(wgsl).matchAll(/var<workgroup>\s+\w+\s*:\s*array<\s*([^,>]+(?:<[^>]*>)?)\s*,\s*(\d+)\s*>/g)) {
    const t = m[1].trim();
    if (!(t in size)) throw new Error('unknown workgroup element type ' + t);
    total += size[t] * Number(m[2]);
  }
  return total;
}
const ALL_TYPES = [GGML.Q1_0, GGML.Q4_0, GGML.Q5_0, GGML.Q8_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.IQ4_XS, GGML.F16, GGML.F32];
const h16 = (v: number) => { const h = ggufF32ToF16(v); return [h & 255, h >> 8]; };

// ------------------------------------------------------------------------------------------------ recording mock device
interface MockBuf { label: string; size: number; data: Uint8Array }
function mockEngine(cfg: any, extra: Record<string, unknown> = {}): { e: any; bufs: MockBuf[]; dispatches: { name: string; grid: number[] }[] } {
  (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
  const bufs: MockBuf[] = [];
  const dispatches: { name: string; grid: number[] }[] = [];
  const device = {
    createBuffer: (d: { label?: string; size: number }) => { const b: MockBuf = { label: d.label ?? '', size: d.size, data: new Uint8Array(d.size) }; bufs.push(b); return b; },
    queue: { writeBuffer: (b: MockBuf, off: number, data: ArrayBufferView | ArrayBuffer) => {
      const u8 = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
      b.data.set(u8, off);
    } },
  };
  const e: any = Object.create(Qwen3Engine.prototype);
  Object.assign(e, { device, opts: {}, maxContext: 64, vram: { add() {}, sub() {} }, cfg, layers: [], hl: [], ggml: new Map(), bytesLoaded: 0, ...extra });
  return { e, bufs, dispatches };
}
const f32of = (b: MockBuf, n: number) => new Float32Array(b.data.buffer.slice(b.data.byteOffset, b.data.byteOffset + n * 4));

export async function main(): Promise<number> {
  // ---------------------------------------------------------------------------------------- 1. GEMM kernel text per tier
  await check('GGML GEMM: every type and mode builds on all 3 tiers, zero subgroup tokens, portable-wg-f32 has zero f16 tokens, <= 16,384 B workgroup memory', () => {
    let n = 0;
    for (const type of ALL_TYPES) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) for (const xf16 of [true, false]) {
      const w = ggmlGemmWgsl({ type, mode, xf16, out16: xf16 && mode === 'swiglu' });
      const name = `${GPU_QUANTS[type].name} ${mode} ${xf16 ? 'f16' : 'f32'}`;
      assert(!hasSubgroup(w), `${name} has a subgroup token`);
      if (!xf16) assert(!hasF16(w), `${name} has an f16 token on the f32 tier`);
      else assert(/enable f16;/.test(w), `${name} lost its f16 enable`);
      assert(/@workgroup_size\(256\)/.test(w), `${name} workgroup size`);
      assert(workgroupBytes(w) === ggmlGemmSharedBytes({ mode, xf16 }), `${name}: declared ${workgroupBytes(w)} B vs model ${ggmlGemmSharedBytes({ mode, xf16 })} B`);
      assert(workgroupBytes(w) <= 16384, `${name} uses ${workgroupBytes(w)} B`);
      n++;
    }
    assert(n === 10 * 3 * 2, 'swept ' + n);
    assert(ggmlGemmSharedBytes({ mode: 'swiglu', xf16: true }) === 13824 && ggmlGemmSharedBytes({ mode: 'swiglu', xf16: false }) === 13824, 'swiglu tile is 13,824 B on both tile sizes');
    let threw = false; try { ggmlGemmWgsl({ type: GGML.Q4_K, mode: 'store', xf16: false, out16: true }); } catch { threw = true; }
    assert(threw, 'an f16 output on the f32 tier is refused');
  });

  await check('GGML GEMM: tile geometry, grid and params (T rows of activations, mixed row stride, 2D free)', () => {
    assert(JSON.stringify(ggmlGemmTile(true)) === '{"BM":64,"BN":64}' && JSON.stringify(ggmlGemmTile(false)) === '{"BM":32,"BN":32}', 'tiles');
    assert(ggmlGemmGrid(3584, 141, true).join() === '56,3,1' && ggmlGemmGrid(16, 141, true).join() === '1,3,1' && ggmlGemmGrid(100, 8, false).join() === '4,1,1', 'grids');
    const p = new Uint32Array(ggmlGemvParams({ rows: 2560, K: 960, type: GGML.Q5_0, xStride: 960, dstStride: 2560, T: 64 }));
    assert(p.length === 12 && p[0] === 2560 && p[1] === 30 && p[2] === 30 * 6 && p[3] === 240 && p[8] === 30 * 6 && p[9] === 64, 'params ' + Array.from(p).join());
    assert(ggmlGemmName({ type: GGML.Q4_K, type2: GGML.F16, mode: 'swiglu', xf16: true }) !== ggmlGemmName({ type: GGML.Q4_K, mode: 'swiglu', xf16: true }), 'mixed pipelines are keyed apart');
  });

  // ---------------------------------------------------------------------------------------- 2. Q5_0 / IQ4_XS
  await check('Q5_0 dequantizer: hand computed block (5th bits from qh, low nibbles weights 0..15, high nibbles 16..31, minus 16, times d)', () => {
    const b = new Uint8Array(22); b.set(h16(0.5), 0);
    const qh = (1 << 3) | (1 << 17) | (1 << 31); b.set([qh & 255, (qh >>> 8) & 255, (qh >>> 16) & 255, (qh >>> 24) & 255], 2);
    for (let j = 0; j < 16; j++) b[6 + j] = j | ((15 - j) << 4);
    const y = dequantTensor(GGML.Q5_0, b, 32);
    for (let j = 0; j < 16; j++) {
      const lo = j + (j === 3 ? 16 : 0) - 16, hi = 15 - j + (j + 16 === 17 || j + 16 === 31 ? 16 : 0) - 16;
      assert(y[j] === 0.5 * lo, `q5_0 low ${j}: ${y[j]} vs ${0.5 * lo}`);
      assert(y[16 + j] === 0.5 * hi, `q5_0 high ${j}: ${y[16 + j]} vs ${0.5 * hi}`);
    }
    const q = GPU_QUANTS[GGML.Q5_0]; assert(q.fileBytes === 22 && q.gpuWords === 6 && q.blockElems === 32, 'Q5_0 geometry');
    const rp = repackForGpu(GGML.Q5_0, b);
    assert(rp.length === 24 && rp[0] === b[0] && rp[4] === b[2] && rp[7] === b[5] && rp[8] === b[6] && rp[23] === b[21], 'Q5_0 repack puts qh at byte 4 and qs at byte 8');
  });

  await check('IQ4_XS dequantizer: hand computed block (6-bit scales from scales_l / scales_h, non-linear kvalues, low nibbles first)', () => {
    const b = new Uint8Array(136); b.set(h16(0.25), 0);
    // sub-block 1: ls = 5 | (2 << 4) = 37 -> scale 0.25 * (37 - 32); sub-block 0: ls = 0 -> scale 0.25 * -32
    const sh = (0 << 0) | (2 << 2); b[2] = sh & 255; b[3] = sh >> 8;
    b[4] = (5 << 4) | 0; // scales_l[0]: low nibble sub-block 0 = 0, high nibble sub-block 1 = 5
    for (let i = 0; i < 16; i++) b[8 + 16 * 1 + i] = i | ((15 - i) << 4); // sub-block 1 qs
    const y = dequantTensor(GGML.IQ4_XS, b, 256);
    for (let i = 0; i < 16; i++) {
      assert(y[32 + i] === Math.fround(Math.fround(0.25 * 5) * KVALUES_IQ4NL[i]), `iq4_xs low ${i}: ${y[32 + i]}`);
      assert(y[32 + 16 + i] === Math.fround(Math.fround(0.25 * 5) * KVALUES_IQ4NL[15 - i]), `iq4_xs high ${i}`);
    }
    assert(y[0] === Math.fround(Math.fround(0.25 * -32) * KVALUES_IQ4NL[0]), `sub-block 0 has ls = 0, scale d * -32: ${y[0]}`);
  });

  await check('Q5_0 and IQ4_XS kernel text: both are accepted by the GEMV, the GEMM and the embedding kernel; IQ4_XS carries its codebook', () => {
    const emb = typeFns(GGML.IQ4_XS, '', 'wq');
    assert(/KV: array<f32, 16>/.test(emb) && KVALUES_IQ4NL.every((v) => emb.includes(`${v}.0`)), 'IQ4_XS table is in the shader text');
    assert(!/KVU/.test(ggmlGemvWgsl({ type: GGML.Q4_K, type2: GGML.Q4_K, C: 1, mode: 'swiglu', xf16: true, out16: true, reduce: 'workgroup' })), 'no table for a K-quant');
    const mixed = ggmlGemvWgsl({ type: GGML.IQ4_XS, C: 1, mode: 'swiglu', xf16: true, out16: true, reduce: 'workgroup' });
    assert(/KV:/.test(mixed) && /KVU:/.test(mixed), 'a swiglu of two IQ4_XS matrices declares one table per matrix');
  });

  // ---------------------------------------------------------------------------------------- 3. mixed gate / up
  await check('mixed gate / up types: the up matrix has its own row stride, sub-block index and decoder functions (all block-size mixes including 32-elem gate + 256-elem up)', () => {
    for (const [gate, up] of [[GGML.Q4_K, GGML.F16], [GGML.Q4_K, GGML.Q6_K], [GGML.Q5_0, GGML.Q8_0], [GGML.IQ4_XS, GGML.Q4_K], [GGML.Q5_0, GGML.Q6_K], [GGML.F16, GGML.Q4_K], [GGML.Q1_0, GGML.Q4_K], [GGML.Q4_0, GGML.Q1_0], [GGML.Q1_0, GGML.F16]] as const) {
      const K = 512;
      const p = new Uint32Array(ggmlGemvParams({ rows: 64, K, type: gate, type2: up, xStride: K, dstStride: 64, rowOff0: 0, rowOff1: 0 }));
      const rw = (t: number) => (K / GPU_QUANTS[t].blockElems) * GPU_QUANTS[t].gpuWords;
      assert(p[2] === rw(gate) && p[8] === rw(up) && p[2] !== p[8], `${GPU_QUANTS[gate].name}+${GPU_QUANTS[up].name} row words ${p[2]} / ${p[8]}`);
      const same = new Uint32Array(ggmlGemvParams({ rows: 64, K, type: gate, xStride: K, dstStride: 64 }));
      assert(same[8] === same[2], 'without type2 the up stride equals the gate stride');
      const o = { type: gate, type2: up, C: 2, mode: 'swiglu' as const, xf16: true, out16: true, reduce: 'workgroup' as const };
      const w = ggmlGemvWgsl(o), g = ggmlGemmWgsl({ type: gate, type2: up, mode: 'swiglu', xf16: true, out16: true });
      for (const text of [w, g]) {
        assert(/rbU|ubU/.test(text) && text.includes(`${gpuQuant(up).gpuWords}u`), 'the up decoder uses its own block words');
        assert(text.includes('let jU = unitSubU(u);') && text.includes('uScaleU(ubU, jU)') && text.includes('uCodesU(ubU, jU, w)'), 'the up decoder uses unitSubU(u) instead of gate unitSub(u)');
        assert(!hasSubgroup(text) || /enable subgroups/.test(text) === false, 'no subgroup in the workgroup build');
      }
      assert(w.includes('params.rowWords2') && g.includes('params.rowWords2'), 'row offset of the up matrix uses rowWords2');
      assert(ggmlGemvName(o) !== ggmlGemvName({ ...o, type2: undefined }), 'pipeline key includes the second type');
    }
  });

  // ---------------------------------------------------------------------------------------- 4. audit fixes
  const hidden = 256, inter = 512, heads = 4, kvh = 2, hd = 64, vocab = tinyVocab(), Vpad = 32;
  const llamaTensors = (extra: { name: string; ne: number[]; type: number; data: Uint8Array }[] = []) => {
    const t: { name: string; ne: number[]; type: number; data: Uint8Array }[] = [];
    t.push({ name: 'token_embd.weight', ne: [hidden, Vpad], type: GGML.Q6_K, data: randomBlocks(GGML.Q6_K, Vpad * hidden, 1) });
    t.push({ name: 'output_norm.weight', ne: [hidden], type: GGML.F32, data: f32Bytes(new Array(hidden).fill(1)) });
    const p = 'blk.0.';
    t.push({ name: p + 'attn_norm.weight', ne: [hidden], type: GGML.F32, data: f32Bytes(new Array(hidden).fill(1)) });
    t.push({ name: p + 'attn_q.weight', ne: [hidden, heads * hd], type: GGML.Q4_K, data: randomBlocks(GGML.Q4_K, heads * hd * hidden, 10) });
    t.push({ name: p + 'attn_k.weight', ne: [hidden, kvh * hd], type: GGML.Q4_K, data: randomBlocks(GGML.Q4_K, kvh * hd * hidden, 20) });
    t.push({ name: p + 'attn_v.weight', ne: [hidden, kvh * hd], type: GGML.Q6_K, data: randomBlocks(GGML.Q6_K, kvh * hd * hidden, 30) });
    t.push({ name: p + 'attn_output.weight', ne: [heads * hd, hidden], type: GGML.Q8_0, data: randomBlocks(GGML.Q8_0, hidden * heads * hd, 40) });
    t.push({ name: p + 'ffn_norm.weight', ne: [hidden], type: GGML.F32, data: f32Bytes(new Array(hidden).fill(1)) });
    t.push({ name: p + 'ffn_gate.weight', ne: [hidden, inter], type: GGML.Q4_K, data: randomBlocks(GGML.Q4_K, inter * hidden, 50) });
    t.push({ name: p + 'ffn_up.weight', ne: [hidden, inter], type: GGML.F16, data: randomBlocks(GGML.F16, inter * hidden, 60) });
    t.push({ name: p + 'ffn_down.weight', ne: [inter, hidden], type: GGML.Q6_K, data: randomBlocks(GGML.Q6_K, hidden * inter, 70) });
    return [...t, ...extra];
  };
  const arch = (a: string, layers: number, kvExtra: KV = [], template?: string): KV => [
    ['general.architecture', a], [`${a}.block_count`, layers], [`${a}.embedding_length`, hidden], [`${a}.feed_forward_length`, inter], [`${a}.attention.head_count`, heads],
    [`${a}.attention.head_count_kv`, kvh], [`${a}.attention.layer_norm_rms_epsilon`, 1e-5, 'f32'], [`${a}.rope.freq_base`, 1000000, 'f32'], [`${a}.rope.dimension_count`, hd],
    ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen2'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'], ['tokenizer.ggml.token_type', vocab.types, 'arrI32'],
    ['tokenizer.ggml.merges', vocab.merges, 'arrStr'], ['tokenizer.ggml.eos_token_id', vocab.tokens.indexOf('<|im_end|>')],
    ...(template ? [['tokenizer.chat_template', template] as KV[number]] : []), ...kvExtra,
  ];

  await check('audit P2: a Range reply shorter than asked for is read to the end; an empty reply is a short read error', async () => {
    const bytes = writeGguf(arch('llama', 1), llamaTensors());
    const dribble = (cap: number, label = 'dribble') => ({ label, size: bytes.length, read: async (o: number, n: number) => bytes.subarray(o, Math.min(bytes.length, o + Math.min(n, cap))) });
    const full = await loadGgufModel(bytes);
    const slow = await loadGgufModel(dribble(777));
    for (const name of ['token_embd.weight', 'blk.0.attn_q.weight', 'blk.0.ffn_up.weight']) {
      const a = await full.readRaw(full.file.tensors.get(name)!), b = await slow.readRaw(slow.file.tensors.get(name)!);
      assert(a.length === b.length && Buffer.compare(Buffer.from(a), Buffer.from(b)) === 0, `${name}: a 777 byte per reply source gives the same bytes`);
    }
    const cut = { label: 'cut', size: bytes.length, read: async (o: number, n: number) => bytes.subarray(Math.min(o, bytes.length - 5000), Math.min(bytes.length - 5000, o + n)) };
    const m = await loadGgufModel(cut);
    let msg = ''; try { await m.readRaw(m.file.tensors.get('blk.0.ffn_down.weight')!); } catch (e) { msg = String(e); }
    assert(/short read of blk\.0\.ffn_down\.weight/.test(msg), 'a source that stops early fails with a short read error: ' + msg);
  });

  await check('audit P2: an unknown chat_template does not stop the load; raw ids work and the chat style falls back to ChatML with the reason recorded', async () => {
    const bytes = writeGguf(arch('llama', 1, [], "{% some made up template with no known markers %}"), llamaTensors());
    const m = await loadGgufModel(bytes);
    assert(m.tok.style.kind === 'chatml' && /unknown chat template/.test(m.tok.styleFallback ?? ''), `fallback style ${JSON.stringify(m.tok.style)} / ${m.tok.styleFallback}`);
    const ids = m.tok.encode('hello'); assert(ids.length >= 1 && m.tok.decode(ids) === 'hello', 'encode / decode');
    assert(m.tok.chatPrompt([{ role: 'user', content: 'hi' }]).includes('<|im_start|>user\nhi<|im_end|>'), 'ChatML chat prompt');
    const known = ggufTokenizer(await parseGguf(bytesSource(writeGguf(arch('llama', 1, [], '<|im_start|> enable_thinking'), llamaTensors()))));
    assert(known.style.kind === 'qwen3' && known.styleFallback === undefined, 'a known template still picks its style');
  });

  await check('raw prompts: encodeRawPrompt puts BOS first only when the GGUF says add_bos_token (Llama 3.x does, Qwen does not), as llama.cpp does', async () => {
    const bos = vocab.tokens.indexOf('<|im_start|>');
    const withBos = await loadGgufModel(writeGguf(arch('llama', 1, [['tokenizer.ggml.bos_token_id', bos], ['tokenizer.ggml.add_bos_token', true]]), llamaTensors()));
    const without = await loadGgufModel(writeGguf(arch('llama', 1, [['tokenizer.ggml.bos_token_id', bos]]), llamaTensors()));
    const a = withBos.tok.encodeRawPrompt('hello'), b = without.tok.encodeRawPrompt('hello');
    assert(withBos.tok.addBos && a[0] === bos && a.slice(1).join() === withBos.tok.encode('hello').join(), 'BOS first: ' + a.join());
    assert(!without.tok.addBos && b.join() === without.tok.encode('hello').join(), 'no add_bos_token, no BOS');
  });

  await check('audit P2: verifyGgmlKernels destroys every buffer even when a case throws (try / finally)', async () => {
    (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
    (globalThis as any).GPUMapMode ??= { READ: 1 };
    let created = 0, destroyed = 0;
    const mk = () => { created++; return { destroy() { destroyed++; }, mapAsync: async () => { throw new Error('map failed'); }, getMappedRange: () => new ArrayBuffer(0), unmap() {} }; };
    const dev = {
      createBuffer: mk, createShaderModule: () => ({}), createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }), createBindGroup: () => ({}),
      createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }), copyBufferToBuffer() {}, finish: () => ({}) }),
      queue: { writeBuffer() {}, submit() {} },
    };
    let threw = false;
    try { await verifyGgmlKernels(dev as any, { xf16: true, reduce: 'workgroup', types: [GGML.Q4_K], mixed: [] }); } catch (e) { threw = /map failed/.test(String(e)); }
    assert(threw, 'the failing read is propagated');
    assert(created > 0 && created === destroyed, `created ${created} buffers, destroyed ${destroyed}`);
  });

  // ---------------------------------------------------------------------------------------- 5. prefill dispatch + attention bias
  await check('GGUF prefill: GEMM chunks of opts.prefillChunk (64 pinned here) with the GEMV columns only for a remainder of <= 8 tokens; ggmlPrefillGemm false keeps 8 token GEMV passes', () => {
    const run = (n: number, opts: Record<string, unknown>, reduce: 'subgroup' | 'workgroup' = 'subgroup') => {
      const chunks: string[] = [];
      const mkEnc = () => ({ copyBufferToBuffer() {}, finish: () => ({}) });
      (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
      const dev = { createBuffer: () => ({ getMappedRange: () => new ArrayBuffer(4096), unmap() {} }), createCommandEncoder: mkEnc, queue: { submit() {} } };
      const e: any = Object.create(Qwen3Engine.prototype);
      Object.assign(e, { device: dev, reduce, hasF16: true, opts, cfg: { hybrid: undefined }, bufs: { ids: {} }, ggml: new Map([[{}, {}]]), pos: 0, uniUsed: 0 });
      e.encodeGemmColumns = (_x: unknown, T: number) => { chunks.push('gemm' + T); };
      e.encodeGemvColumns = (_x: unknown, T: number) => { chunks.push('gemv' + T); };
      e.encodePrefill(mkEnc(), Array.from({ length: n }, (_, i) => i));
      return chunks.join();
    };
    assert(run(141, { prefillChunk: 64 }) === 'gemm64,gemm64,gemm13', run(141, { prefillChunk: 64 }));
    assert(run(135, { prefillChunk: 64 }) === 'gemm64,gemm64,gemv7', run(135, { prefillChunk: 64 }));
    assert(run(141, { prefillChunk: 64 }, 'workgroup') === 'gemm64,gemm64,gemm13', 'portable tiers cut at 64 as well');
    assert(run(20, {}) === 'gemv8,gemv8,gemv4', run(20, {}));
  });

  const bias = (n: number, seed: number) => Array.from({ length: n }, (_, i) => Math.fround(Math.sin(seed + i) * 3));
  const qwen2Tensors = (fused: boolean, partial = false) => {
    const b = [bias(heads * hd, 1), bias(kvh * hd, 2), bias(kvh * hd, 3)];
    const t = llamaTensors();
    if (fused) t.push({ name: 'blk.0.attn_qkv.bias', ne: [(heads + 2 * kvh) * hd], type: GGML.F32, data: f32Bytes([...b[0], ...b[1], ...b[2]]) });
    else {
      t.push({ name: 'blk.0.attn_q.bias', ne: [heads * hd], type: GGML.F32, data: f32Bytes(b[0]) });
      if (!partial) t.push({ name: 'blk.0.attn_k.bias', ne: [kvh * hd], type: GGML.F32, data: f32Bytes(b[1]) }, { name: 'blk.0.attn_v.bias', ne: [kvh * hd], type: GGML.F32, data: f32Bytes(b[2]) });
    }
    return { t, b };
  };
  await check('qwen2 attention bias: attn_{q,k,v}.bias (or a fused attn_qkv.bias) is uploaded as one f32 [q | k | v] row; a layer without bias has none; a partial set is refused', async () => {
    for (const fused of [false, true]) {
      const { t, b } = qwen2Tensors(fused);
      const model = await loadGgufModel(writeGguf(arch('qwen2', 1), t));
      const { e, bufs } = mockEngine(model.cfg);
      await e.loadGgufWeights(model);
      const L = e.layers[0];
      assert(L.qkvBias, `fused=${fused}: the layer has a bias buffer`);
      const got = f32of(L.qkvBias, (heads + 2 * kvh) * hd), want = [...b[0], ...b[1], ...b[2]];
      assert(got.length === want.length && want.every((v, i) => got[i] === v), `fused=${fused}: bias row is q | k | v`);
      assert(bufs.length > 0, 'buffers were created');
    }
    const none = await loadGgufModel(writeGguf(arch('qwen2', 1), llamaTensors()));
    const m1 = mockEngine(none.cfg); await m1.e.loadGgufWeights(none);
    assert(m1.e.layers[0].qkvBias === undefined, 'no bias tensors, no bias buffer');
    const part = await loadGgufModel(writeGguf(arch('qwen2', 1), qwen2Tensors(false, true).t));
    let msg = ''; try { await mockEngine(part.cfg).e.loadGgufWeights(part); } catch (e) { msg = String(e); }
    assert(/some of attn_q \/ attn_k \/ attn_v bias but not all three/.test(msg), 'partial bias: ' + msg);
  });

  await check('qwen2 attention bias kernel: one add per (token, row), bias indexed by row, f32 only (no f16, no subgroup), correct on a CPU mirror', () => {
    const w = ggmlBiasWgsl();
    assert(!hasF16(w) && !hasSubgroup(w) && /bias\[i % params\.rows\]/.test(w) && /i >= params\.rows \* params\.T/.test(w), 'kernel text');
    const rows = 7, T = 5, y = new Float32Array(rows * T).map((_, i) => i), bi = new Float32Array(rows).map((_, i) => 100 * i);
    const out = y.map((v, i) => v + bi[i % rows]);
    for (let t = 0; t < T; t++) for (let r = 0; r < rows; r++) assert(out[t * rows + r] === t * rows + r + 100 * r, 'mirror');
    // addQkvBias dispatches only for a layer with a bias
    const calls: unknown[] = [];
    const e: any = Object.create(Qwen3Engine.prototype);
    Object.assign(e, { bufs: { qkv: {} }, rec: null, uniform: () => ({}), pipe: (n: string) => n, dispatch: (_p: unknown, name: string, entries: unknown[], grid: number[]) => calls.push([name, entries.length, grid]) });
    e.addQkvBias(null, {}, 512, 3); e.addQkvBias(null, { qkvBias: {} }, 512, 3);
    assert(calls.length === 1 && (calls[0] as any)[0] === 'ggml-qkv-bias' && (calls[0] as any)[2].join() === '6,1,1', 'one dispatch for a biased layer: ' + JSON.stringify(calls));
  });

  // ---------------------------------------------------------------------------------------- 6. qwen35 GGUF
  await check('qwen35 GGUF: ssm_* / gated attn_qkv / attn_gate / post_attention_norm tensors are wired into the hybrid layers (this.hl)', async () => {
    const hid = 256, H = 2, HD = H * 128, layers = 4, heads35 = 4, kv35 = 1, hd35 = 256, ff = 512;
    const T: { name: string; ne: number[]; type: number; data: Uint8Array }[] = [];
    const add = (name: string, ne: number[], type: number, seed: number) => T.push({ name, ne, type, data: randomBlocks(type, ne.reduce((a, b) => a * b, 1), seed) });
    const vecT = (name: string, vals: number[]) => T.push({ name, ne: [vals.length], type: GGML.F32, data: f32Bytes(vals) });
    add('token_embd.weight', [hid, 32], GGML.Q6_K, 1);
    vecT('output_norm.weight', new Array(hid).fill(1.5));
    const aLog = [0.3, -0.7], ssmA = aLog.map((v) => -Math.exp(v)), dtb = [0.25, 0.75];
    for (let i = 0; i < layers; i++) {
      const p = `blk.${i}.`;
      vecT(p + 'attn_norm.weight', new Array(hid).fill(1 + i)); vecT(p + 'post_attention_norm.weight', new Array(hid).fill(2 + i));
      add(p + 'ffn_gate.weight', [hid, ff], GGML.Q4_K, 100 + i); add(p + 'ffn_up.weight', [hid, ff], GGML.F16, 200 + i); add(p + 'ffn_down.weight', [ff, hid], GGML.Q6_K, 300 + i);
      if (i % 4 !== 3) {
        add(p + 'attn_qkv.weight', [hid, 3 * HD], GGML.Q5_K, 400 + i); add(p + 'attn_gate.weight', [hid, HD], GGML.Q4_K, 500 + i);
        add(p + 'ssm_beta.weight', [hid, H], GGML.Q8_0, 600 + i); add(p + 'ssm_alpha.weight', [hid, H], GGML.Q8_0, 700 + i);
        T.push({ name: p + 'ssm_conv1d.weight', ne: [4, 3 * HD], type: GGML.F32, data: f32Bytes(Array.from({ length: 4 * 3 * HD }, (_, k) => (k % 11) / 10)) });
        vecT(p + 'ssm_a', ssmA); vecT(p + 'ssm_dt.bias', dtb); vecT(p + 'ssm_norm.weight', new Array(128).fill(0.5));
        add(p + 'ssm_out.weight', [HD, hid], GGML.Q5_K, 800 + i);
      } else {
        add(p + 'attn_q.weight', [hid, 2 * heads35 * hd35], GGML.Q4_K, 900 + i); add(p + 'attn_k.weight', [hid, kv35 * hd35], GGML.Q4_K, 910 + i);
        add(p + 'attn_v.weight', [hid, kv35 * hd35], GGML.Q6_K, 920 + i); add(p + 'attn_output.weight', [heads35 * hd35, hid], GGML.Q4_K, 930 + i);
        vecT(p + 'attn_q_norm.weight', new Array(hd35).fill(3)); vecT(p + 'attn_k_norm.weight', new Array(hd35).fill(4));
      }
    }
    const kv: KV = [
      ['general.architecture', 'qwen35'], ['qwen35.block_count', layers], ['qwen35.embedding_length', hid], ['qwen35.feed_forward_length', ff], ['qwen35.attention.head_count', heads35],
      ['qwen35.attention.head_count_kv', kv35], ['qwen35.attention.key_length', hd35], ['qwen35.attention.layer_norm_rms_epsilon', 1e-6, 'f32'], ['qwen35.rope.freq_base', 10000000, 'f32'],
      ['qwen35.rope.dimension_count', 64], ['qwen35.full_attention_interval', 4], ['qwen35.ssm.inner_size', HD], ['qwen35.ssm.time_step_rank', H], ['qwen35.ssm.state_size', 128],
      ['qwen35.ssm.group_count', H], ['qwen35.ssm.conv_kernel', 4], ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen35'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'],
      ['tokenizer.ggml.token_type', vocab.types, 'arrI32'], ['tokenizer.ggml.merges', vocab.merges, 'arrStr'], ['tokenizer.ggml.eos_token_id', vocab.tokens.indexOf('<|im_end|>')],
    ];
    const model = await loadGgufModel(writeGguf(kv, T));
    assert(model.cfg.hybrid && model.cfg.hybrid.layerTypes.join() === 'delta,delta,delta,attn' && model.cfg.hybrid.deltaHeads === H, 'hybrid config');
    const { e } = mockEngine(model.cfg);
    await e.loadGgufWeights(model);
    assert(e.hl.length === layers && e.layers.length === 0, `hl ${e.hl.length}`);
    assert(e.hl.map((l: any) => l.kind).join() === 'delta,delta,delta,attn', 'layer kinds');
    const d: any = e.hl[0], a: any = e.hl[3];
    const proj = e.ggml.get(d.proj[0]);
    assert(proj.kind === 'qkv3' && proj.parts.map((m: any) => `${m.rows}:${GPU_QUANTS[m.type].name}`).join() === `${3 * HD}:Q5_K,${HD}:Q4_K,${H}:Q8_0,${H}:Q8_0`, 'proj rows q|k|v, z, b, a with their own types: ' + proj.parts.map((m: any) => m.rows));
    assert(proj.parts.reduce((s: number, m: any) => s + m.rows, 0) === 4 * HD + 2 * H, 'proj has 4 * H * 128 + 2 * H rows');
    // beta (b) must come before alpha (a): the GPU copy of each part is the bytes of its own tensor
    for (const [idx, tn] of [[0, 'attn_qkv'], [1, 'attn_gate'], [2, 'ssm_beta'], [3, 'ssm_alpha']] as const) {
      const part = proj.parts[idx], t = model.file.tensors.get(`blk.0.${tn}.weight`)!;
      const want = repackForGpu(t.type, await model.readRaw(t));
      assert(Buffer.compare(Buffer.from(part.buf.data.subarray(0, want.length)), Buffer.from(want)) === 0, `proj part ${idx} holds ${tn}`);
    }
    const gp = f32of(d.gp, 2 * H);
    for (let k = 0; k < H; k++) { assert(Math.abs(gp[k] - aLog[k]) < 1e-6, `A_log[${k}] = ln(-ssm_a) = ${gp[k]} vs ${aLog[k]}`); assert(gp[H + k] === dtb[k], 'dt_bias'); }
    assert(f32of(d.gnw, 128).every((v) => v === 0.5) && f32of(d.convW, 4 * 3 * HD)[5] === 0.5 && f32of(d.convW, 4 * 3 * HD)[11] === 0, 'ssm_norm and ssm_conv1d [channels][4] are copied as stored');
    assert(f32of(d.inNorm, hid)[0] === 1 && f32of(d.postNorm, hid)[0] === 2 && f32of(e.hl[2].inNorm, hid)[0] === 3 && f32of(e.hl[2].postNorm, hid)[0] === 4, 'attn_norm -> inNorm, post_attention_norm -> postNorm');
    const o = e.ggml.get(d.o[0]); assert(o.kind === 'mat' && o.m.K === HD && o.m.rows === hid, 'ssm_out is the DeltaNet output projection');
    const gu = e.ggml.get(d.gateUp[0]); assert(gu.kind === 'gu2' && gu.gate.type === GGML.Q4_K && gu.up.type === GGML.F16, 'mixed gate / up entry (Q4_K + F16)');
    const qkv = e.ggml.get(a.qkv[0]);
    assert(qkv.kind === 'qkv3' && qkv.parts.map((m: any) => m.rows).join() === `${2 * heads35 * hd35},${kv35 * hd35},${kv35 * hd35}`, 'attention qkv rows: [q | gate] per head, k, v');
    const qn = f32of(a.qkNorm, 2 * hd35); assert(qn[0] === 3 && qn[hd35 - 1] === 3 && qn[hd35] === 4 && qn[2 * hd35 - 1] === 4, 'q_norm | k_norm are copied as stored (the GGUF already holds 1 + w)');
    assert(d.S.size > 0 && d.conv.length === 2 && a.k.size === kv35 * 64 * hd35 * 2, 'recurrent state, conv ring and the f16 KV buffers exist');
    // a missing SSM tensor is a named error
    const bad = T.filter((t) => t.name !== 'blk.1.ssm_alpha.weight');
    const mb = await loadGgufModel(writeGguf(kv, bad));
    let msg = ''; try { await mockEngine(mb.cfg).e.loadGgufWeights(mb); } catch (err) { msg = String(err); }
    assert(/blk\.1\.ssm_alpha\.weight is missing/.test(msg), 'missing tensor: ' + msg);
    // ssm_a must be negative (-exp(A_log)); a positive value means a file this loader does not understand
    const pos = T.map((t) => (t.name === 'blk.0.ssm_a' ? { ...t, data: f32Bytes([0.5, 0.5]) } : t));
    const mp = await loadGgufModel(writeGguf(kv, pos));
    msg = ''; try { await mockEngine(mp.cfg).e.loadGgufWeights(mp); } catch (err) { msg = String(err); }
    assert(/ssm_a\[0\] = 0.5 is not negative/.test(msg), 'ssm_a sign check: ' + msg);
  });

  console.log(`\nggml-gemm-bias-qwen35: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
