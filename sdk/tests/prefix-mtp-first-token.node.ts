// SPDX-License-Identifier: Apache-2.0
// The first token of a request that saves its prompt prefix and drafts with MTP in the same call (fixed in 0.5.7).
//
// The prefill's argmax leaves token 0 in the `ids` buffer. Filling the prompt's MTP rows loads prompt ids into that same buffer, and a request that saves its
// prefix fills them in the prefill's own submission. 0.5.3 and 0.5.6 copied ids[0] out after that, so the reply started with a token of the prompt and the
// rest of it followed from there, with no error. Since 0.5.7 token 0 is copied out first.
//
// The real engine runs here on a fake WebGPU device (no GPU, no network). Copies and queue writes move real bytes in submission order. The kernels in
// KERNELS have JavaScript stand-ins, every other dispatch does nothing. The stand-in model reads its whole history back out of the K cache, so one wrong
// token, or one wrong row restored from a saved prefix, changes every token after it.
//
//   node sdk/tests/run-node.mjs prefix-mtp-first-token
import { Qwen3Engine, subgroupSelfTestExpected } from '../../src/decoder/engine';
import { GGML, randomBlocks } from '../../src/decoder';
import { SPEC, specAcceptRef, specIdsRef, specSlots, type SpecConfig } from '../../src/decoder/kernels/specResident';
import { writeGguf, f32Bytes, tinyVocab, type KV } from './fixtures/gguf-writer';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): asserts cond { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const same = (a: readonly number[], b: readonly number[]) => a.length === b.length && a.every((v, i) => v === b[i]);

// ------------------------------------------------------------------------------------------------ the stand-in model
const hash = (h: readonly number[]) => { let x = 2166136261; for (const t of h) x = Math.imul(x ^ t, 16777619) >>> 0; return x >>> 8; };
/** The next token depends on every token before it. Always a printable byte, so never an end id. */
const next = (h: readonly number[]) => 33 + (hash(h) % 90);
/** The MTP layer's guess: right about three times in four, so rounds end both in a commit and in a rollback. */
const draftOf = (h: readonly number[]) => (hash(h) % 4 ? next(h) : 33 + ((next(h) - 32) % 90));
const greedy = (prompt: readonly number[], n: number) => { const h = prompt.slice(); while (h.length < prompt.length + n) h.push(next(h)); return h.slice(prompt.length); };

// ------------------------------------------------------------------------------------------------ the fake device
class FakeBuffer {
  data: ArrayBuffer; label: string; size: number;
  constructor(d: { size: number; label?: string }) { this.size = d.size; this.label = d.label ?? ''; this.data = new ArrayBuffer(Math.ceil(d.size / 4) * 4); }
  async mapAsync() { if (this.label === 'subgroup-selftest:staging') new Float32Array(this.data).forEach((_, i, f) => { f[i] = subgroupSelfTestExpected(i >> 2, i & 3); }); }
  getMappedRange() { return this.data; }
  unmap() {}
  destroy() {}
}
interface Bound { label: string; w: Uint32Array }
const ROW = 128; // u32 words of one K row: one KV head x 256 x f16
/** What the last pass embedded, the K rows it wrote, and `last`: the newest row of the trunk when a round starts drafting. */
const gpu = { ids: [] as number[], row: 0, cols: 0, last: 0, trunkK: new Uint32Array(), k: new Uint32Array(), mtp: false, trace: [] as string[], submits: 0, readLate: false };
const rows = (k: Uint32Array, from: number, to: number) => Array.from({ length: to - from }, (_, i) => k[(from + i) * ROW] - 1);
const specCfg = (label: string): SpecConfig => { const [, c, v, e, h] = /-c(\d+)-v(\d+)-e([\d.]+)-h(\d+)/.exec(label)!; return { C: +c, K: +c - 1, vocab: +v, eos: e.split('.').map(Number), hidden: +h }; };
const KERNELS: [RegExp, (b: Bound[], grid: number[], label: string) => void][] = [
  [/^ggml-embed-/, (b) => { gpu.ids = [...b[1].w.subarray(0, b[3].w[1])]; }],
  // stores one K row per column, at the row its uniform names (0 = never written, so ids are kept as id + 1)
  [/^a256-prologue/, (b, grid) => {
    Object.assign(gpu, { row: b[7].w[2], cols: grid[1], k: b[3].w, mtp: b[3].label.startsWith('mtp.') });
    if (!gpu.mtp) gpu.trunkK = gpu.k;
    for (let t = 0; t < gpu.cols; t++) gpu.k[(gpu.row + t) * ROW] = gpu.ids[t] + 1;
  }],
  [/^mtp-pickcol-/, (b) => { gpu.row += b[0].w[SPEC.FEAT]; gpu.last = gpu.row; }],
  // The trunk's argmax after each of its last `cols` columns, or one draft: the MTP layer sees the trunk's state at `last` and its own rows from there on
  // (MTP row r holds the token at r + 1).
  [/^argmax-final/, (b) => {
    const cols = b[2].w[1], end = gpu.row + gpu.cols - cols + 1;
    if (gpu.mtp) b[1].w[0] = draftOf([...rows(gpu.trunkK, 0, gpu.last + 1), ...rows(gpu.k, gpu.last, gpu.row + 1)]);
    else for (let c = 0; c < cols; c++) b[1].w[c] = next(rows(gpu.trunkK, 0, end + c));
  }],
  [/^mtp-map/, (b) => { const t = b[1].w[b[0].w[0]]; b[2].w[b[4].w[0]] = t; b[3].w[0] = t; }],
  // the position words the recorded passes read (mtpPosWgsl, specBeginWgsl)
  [/^mtp-pos-k/, (b, _, label) => {
    const [, K, CS] = /-k(\d)(?:s(\d))?/.exec(label)!, pos = b[0].w[SPEC.POS], cs = +(CS ?? +K + 1);
    b[1].w[2] = b[0].w[SPEC.EOS] >= 2 ? pos : pos - b[0].w[SPEC.FEAT] - 1;
    for (let s = 1; s < +K; s++) b[1].w[(cs + 2 * s - 1) * 64 + 2] = pos + s - 1;
  }],
  [/^spec-begin-/, (b, _, label) => { b[5].w[specSlots(specCfg(label).C).PRO * 64 + 2] = b[0].w[SPEC.POS]; }],
  [/^spec-ids-/, (b, _, label) => { b[2].w.set(specIdsRef(specCfg(label), b[0].w, b[1].w)); }],
  [/^spec-accept-/, (b, _, label) => { specAcceptRef(specCfg(label), b[0].w, b[1].w); }],
];
const bytes = (d: ArrayBufferView | ArrayBuffer) => (ArrayBuffer.isView(d) ? new Uint8Array(d.buffer, d.byteOffset, d.byteLength) : new Uint8Array(d));
function fakeDevice(): any {
  const copy = (s: FakeBuffer, so: number, d: FakeBuffer, off: number, n: number) => {
    assert(so + n <= s.size && off + n <= d.size, `copy out of range: ${s.label}[${so}+${n}] to ${d.label}[${off}+${n}]`);
    new Uint8Array(d.data).set(new Uint8Array(s.data, so, n), off);
    if (s.label === 'mtp.promptTok' && d.label === 'ids') gpu.trace.push('prompt ids into ids');
    if (s.label === 'ids') gpu.trace.push('token out');
  };
  return {
    features: new Set(['shader-f16', 'subgroups']), lost: new Promise(() => {}), addEventListener() {}, destroy() {}, pushErrorScope() {}, popErrorScope: async () => null,
    limits: { maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256, maxStorageBufferBindingSize: 1 << 28, maxBufferSize: 1 << 28, maxStorageBuffersPerShaderStage: 8, minStorageBufferOffsetAlignment: 256 },
    createBuffer: (d: any) => new FakeBuffer(d), createShaderModule: () => ({}), createComputePipeline: (d: any) => ({ label: d.label, getBindGroupLayout: () => ({}) }),
    createBindGroup: (d: any): Bound[] => d.entries.map(({ resource: r }: any) => ({ label: r.buffer.label, w: new Uint32Array(r.buffer.data, r.offset ?? 0) })),
    createCommandEncoder: () => {
      const ops: { run: () => void; read?: boolean }[] = [], op = (run: () => void, read = false) => { ops.push({ run, read }); };
      const beginComputePass = () => {
        let label = '', bound: Bound[] = [];
        return { setPipeline(p: any) { label = p.label; }, setBindGroup(_: number, b: Bound[]) { bound = b; }, end() {},
          dispatchWorkgroups(...grid: number[]) { const run = KERNELS.find(([re]) => re.test(label))?.[1], l = label, b = bound; if (run) op(() => run(b, grid, l)); } };
      };
      return { beginComputePass, copyBufferToBuffer: (...a: Parameters<typeof copy>) => op(() => copy(...a), a[0].label === 'ids'), clearBuffer: (b: FakeBuffer) => op(() => { new Uint8Array(b.data).fill(0); }), finish: () => ops };
    },
    queue: {
      writeBuffer: (b: FakeBuffer, off: number, d: ArrayBufferView | ArrayBuffer, from = 0, n?: number) => { // from and n count elements, as WebGPU does
        const u = bytes(d), k = (d as Uint32Array).BYTES_PER_ELEMENT ?? 1; new Uint8Array(b.data).set(u.subarray(from * k, n === undefined ? undefined : (from + n) * k), off);
      },
      submit: (lists: { run: () => void; read?: boolean }[][]) => {
        assert(++gpu.submits < 50000, 'the decode loop does not end');
        for (const ops of lists) { gpu.trace.push('submit'); for (const o of gpu.readLate ? [...ops.filter((x) => !x.read), ...ops.filter((x) => x.read)] : ops) o.run(); }
      },
      onSubmittedWorkDone: async () => {},
    },
  };
}

// ------------------------------------------------------------------------------------------------ the engine
/** A tiny qwen35 GGUF with its own MTP layer, in the quant mix of OCC-4B-IQ4_XS: three DeltaNet layers, one attention layer, one MTP layer. */
function tinyGguf(): Uint8Array {
  const hid = 256, H = 2, HD = H * 128, heads = 4, hd = 256, ff = 512, layers = 4, vocab = tinyVocab(), T: { name: string; ne: number[]; type: number; data: Uint8Array }[] = [];
  const add = (name: string, ne: number[], type: number = GGML.IQ4_XS) => T.push({ name, ne, type, data: randomBlocks(type, ne.reduce((a, b) => a * b, 1), T.length + 1) });
  const vec = (name: string, n: number, v = 1.5) => T.push({ name, ne: [n], type: GGML.F32, data: f32Bytes(new Array(n).fill(v)) });
  add('token_embd.weight', [hid, 512], GGML.Q6_K); vec('output_norm.weight', hid);
  for (let i = 0; i <= layers; i++) {
    const p = `blk.${i}.`; vec(p + 'attn_norm.weight', hid); vec(p + 'post_attention_norm.weight', hid);
    add(p + 'ffn_gate.weight', [hid, ff]); add(p + 'ffn_up.weight', [hid, ff]); add(p + 'ffn_down.weight', [ff, hid]);
    if (i >= layers - 1) { add(p + 'attn_q.weight', [hid, 2 * heads * hd]); add(p + 'attn_k.weight', [hid, hd]); add(p + 'attn_v.weight', [hid, hd], GGML.Q5_K); add(p + 'attn_output.weight', [heads * hd, hid]); vec(p + 'attn_q_norm.weight', hd); vec(p + 'attn_k_norm.weight', hd); continue; }
    add(p + 'attn_qkv.weight', [hid, 3 * HD]); add(p + 'attn_gate.weight', [hid, HD]); add(p + 'ssm_beta.weight', [hid, H], GGML.F32); add(p + 'ssm_alpha.weight', [hid, H], GGML.F32); add(p + 'ssm_out.weight', [HD, hid]);
    T.push({ name: p + 'ssm_conv1d.weight', ne: [4, 3 * HD], type: GGML.F32, data: f32Bytes(new Array(12 * HD).fill(0.25)) }); vec(p + 'ssm_a', H, -1); vec(p + 'ssm_dt.bias', H, 0.5); vec(p + 'ssm_norm.weight', 128);
  }
  const n = `blk.${layers}.nextn.`; add(n + 'eh_proj.weight', [2 * hid, hid]); for (const k of ['enorm', 'hnorm', 'shared_head_norm']) vec(`${n}${k}.weight`, hid);
  const A = (k: string) => `qwen35.${k}`;
  const kv: KV = [['general.architecture', 'qwen35'], [A('block_count'), layers + 1], [A('embedding_length'), hid], [A('feed_forward_length'), ff], [A('attention.head_count'), heads], [A('attention.head_count_kv'), 1], [A('attention.key_length'), hd],
    [A('attention.layer_norm_rms_epsilon'), 1e-6, 'f32'], [A('rope.freq_base'), 1e7, 'f32'], [A('rope.dimension_count'), 64], [A('full_attention_interval'), 4], [A('ssm.inner_size'), HD], [A('ssm.time_step_rank'), H], [A('ssm.state_size'), 128], [A('ssm.group_count'), H], [A('ssm.conv_kernel'), 4], [A('nextn_predict_layers'), 1],
    ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen35'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'], ['tokenizer.ggml.token_type', vocab.types, 'arrI32'], ['tokenizer.ggml.merges', vocab.merges, 'arrStr'], ['tokenizer.ggml.eos_token_id', vocab.tokens.indexOf('<|im_end|>')]];
  return writeGguf(kv, T);
}
const CHUNK = 32, N = 24;
async function loadEngine(): Promise<any> {
  const g = globalThis as any, device = fakeDevice();
  const adapter = { features: device.features, limits: device.limits, info: { vendor: 'apple', device: 'apple m1', architecture: '', description: '', subgroupMinSize: 32, subgroupMaxSize: 32 }, requestDevice: async () => device };
  Object.defineProperty(g, 'navigator', { value: { gpu: { requestAdapter: async () => adapter } }, configurable: true, writable: true });
  g.GPUBuffer = FakeBuffer; g.GPUMapMode = { READ: 1, WRITE: 2 }; g.GPUBufferUsage = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
  // skipSelfTest: the fast kernels' known-answer checks need a GPU. ggufMtpMinAcc 0: no request is switched to plain decoding for a low acceptance rate.
  return Qwen3Engine.loadGguf(tinyGguf(), { maxContext: 256, prefillChunk: CHUNK, skipSelfTest: true, ggufMtpMinAcc: 0, prefixCache: { maxSlots: 4, maxBytes: 64 << 20, minPrefixTokens: 4 } } as any);
}
const cold = (e: any) => { e.clearPrefixCache(); e.reset(); };
/** One request: its tokens, and what the engine says it did. */
async function ask(e: any, ids: number[], o: { draft?: boolean; save?: boolean | number; n?: number }) {
  const from = gpu.trace.length, tokens: number[] = [];
  const save = typeof o.save === 'number' ? { savePrefixTokens: o.save } : o.save === undefined ? {} : { savePrefix: o.save }; // absent: the default, saved
  for await (const c of e.generateIds(ids, { maxNewTokens: o.n ?? N, ...(o.draft ? { drafter: 'mtp' as const } : {}), ...save })) tokens.push(c.token);
  const trace = gpu.trace.slice(from), read = trace.indexOf('token out'), start = trace.lastIndexOf('submit', read), end = trace.indexOf('submit', read);
  return { tokens, reused: e.lastReusedTokens as number, drafted: o.draft ? (e.lastEagleStats.eagleDrafted as number) : 0, accepted: o.draft ? (e.lastEagleStats.eagleAccepted as number) : 0, fallback: o.draft ? e.lastMtpInfo.fallback : null,
    slots: e.prefixCacheStats().slotCount as number, // shared: token 0 and the prompt ids went through "ids" in one submission
    shared: trace.slice(start, end < 0 ? undefined : end).includes('prompt ids into ids') };
}
const prompt = (n: number, seed = 1) => Array.from({ length: n }, (_, i) => 33 + ((i * 37 + seed * 11 + (i * i) % 17) % 90));

export async function main(): Promise<number> {
  console.log('prefix-mtp-first-token: saving a prefix and drafting in one request');
  const e = await loadEngine();
  assert(e.verifyCols === 16 && e.mtpHead?.source === 'gguf', 'the tiny model drafts with its own MTP layer');

  for (const [what, P, at] of [['the whole prompt', 50, 50], ['the part later questions share', 77, 60]] as const) {
    await check(`eight ways of asking, saving ${what}: cold or cached, drafting or plain, saving or not`, async () => {
      for (const seed of [1, 2]) {
        const ids = prompt(P, seed), later = (s: number) => ids.slice(0, at).concat(prompt(17, s)), save = at === P ? true : at;
        const expect = async (name: string, asked: number[], o: { draft?: boolean; save: boolean | number }, reused: number, slots: number) => {
          const r = await ask(e, asked, o), want = greedy(asked, N);
          assert(same(r.tokens, want), `${name}: got ${r.tokens.slice(0, 6)}..., plain greedy decoding gives ${want.slice(0, 6)}...`);
          assert(r.reused === reused && r.slots === slots, `${name}: reused ${r.reused} of ${reused} tokens, ${r.slots} of ${slots} saved prefixes`);
          assert(o.draft ? r.fallback === null && r.accepted > 0 && r.accepted < r.drafted : r.drafted === 0, `${name}: ${r.accepted} of ${r.drafted} drafts kept, ${r.fallback}`);
          // what 0.5.3 and 0.5.6 got wrong: the prompt ids and token 0 pass through "ids" in one submission
          assert(!(o.draft && o.save) || r.shared, `${name}: this request fills the MTP rows in the submission that reads token 0`);
        };
        cold(e);
        await expect('cold, drafting, saving', ids, { draft: true, save }, 0, 1);
        const mtp = [...e.mtpSnaps.values()];
        assert(mtp.length === 1 && same(rows(new Uint32Array(mtp[0].kv.data), 0, at - 1), ids.slice(1, at)), 'the saved MTP rows are the prompt\'s');
        await expect('cached, drafting, not saving', later(7), { draft: true, save: false }, at, 1);
        await expect('cached, plain, not saving', later(7), { save: false }, at, 1);
        await expect('cached, drafting, saving', later(7), { draft: true, save: true }, at, 2);
        await expect('cached, plain, saving', later(8), { save: true }, at, 3);
        cold(e); await expect('cold, plain, saving', ids, { save }, 0, 1);
        cold(e); await expect('cold, drafting, not saving', ids, { draft: true, save: false }, 0, 0);
        cold(e); await expect('cold, plain, not saving', ids, { save: false }, 0, 0);
      }
    });
  }

  await check('every prompt length from 8 to 100 tokens, saving all of it or part of it: the drafted reply is the plain one', async () => {
    let shared = 0;
    for (let P = 8; P <= 100; P++) for (const save of new Set([P, P - 1, P >> 1])) {
      cold(e);
      const r = await ask(e, prompt(P, P), { draft: true, save, n: 6 }), want = greedy(prompt(P, P), 6);
      assert(same(r.tokens, want) && r.slots === 1, `${P} tokens, saving ${save}: got ${r.tokens}, want ${want} (${r.slots} saved)`);
      if (r.shared) shared++;
    }
    assert(shared > 150, `only ${shared} requests read token 0 in the submission that fills the MTP rows`);
  });

  // Turn 1 is too short for the multi-column fill, so its token 0 was right in every version. Each later turn reuses the last one and saves itself.
  await check('a chat with the default options: every turn reuses the one before it, saves its own prompt and drafts', async () => {
    cold(e);
    for (let turn = 1, ids = prompt(9), reused = 0; turn <= 4; turn++) {
      const want = greedy(ids, 12), r = await ask(e, ids, { draft: true, n: 12 });
      assert(same(r.tokens, want), `turn ${turn}, ${r.reused} of ${ids.length} prompt tokens reused: got ${r.tokens.slice(0, 6)}..., plain greedy decoding gives ${want.slice(0, 6)}...`);
      assert(r.fallback === null && r.reused >= reused && r.slots === turn && r.shared === turn > 1, `turn ${turn}: reused ${r.reused} (at least ${reused}), ${r.slots} saved, shared ${r.shared}, ${r.fallback}`);
      reused = ids.length; ids = ids.concat(r.tokens, prompt(13, turn + 1));
    }
  });

  await check('stopping after token 0: the token is right, and the next turn continues from it', async () => {
    cold(e);
    const ids = prompt(50), one = await ask(e, ids, { draft: true, save: true, n: 1 }), turn = ids.concat(one.tokens, prompt(5, 3));
    assert(one.shared && same(one.tokens, greedy(ids, 1)), `got ${one.tokens}, want ${greedy(ids, 1)}`);
    const two = await ask(e, turn, { draft: true, save: false });
    assert(two.reused === 50 && two.fallback === null && same(two.tokens, greedy(turn, N)), `reused ${two.reused}, got ${two.tokens.slice(0, 6)}`);
  });

  await check('control: reading token 0 at the end of that submission, as 0.5.3 and 0.5.6 did, gives a prompt id and a different reply', async () => {
    cold(e);
    const ids = prompt(50), want = greedy(ids, N);
    gpu.readLate = true;
    const r = await ask(e, ids, { draft: true, save: true }).finally(() => { gpu.readLate = false; });
    assert(r.tokens[0] === ids[CHUNK + 1] && r.tokens[0] !== want[0], `token 0 is ${r.tokens[0]}: expected the prompt's id ${ids[CHUNK + 1]}, not the model's ${want[0]}`);
    assert(!same(r.tokens.slice(1), want.slice(1)), 'the rest of the reply follows from the wrong token');
  });

  console.log(`\nprefix-mtp-first-token: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
