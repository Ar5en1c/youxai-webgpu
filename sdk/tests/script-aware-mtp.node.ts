// SPDX-License-Identifier: Apache-2.0
// Offline checks of the 0.5.6 script-aware MTP draft head (Node, no GPU; the kernels themselves run against the same reference in verifyDraftRows, in a browser):
//   1. kernels/draftRows.ts: the reference table (size, order, core, end ids, ties, fallback to the prefix), and a JavaScript model of the three dispatches
//      (levels per chunk, cut and chunk plan, ordered write) equal to it on random and adversarial logits;
//   2. script following: a trunk that ranks one script's words puts that script's rows in the table (Devanagari, Han, kana, Cyrillic, Arabic), code-switched
//      text gets both scripts, a script shift changes the next round's table, and the fixed prefix of 0.5.5 holds almost none of them;
//   3. the row-mapped GEMV: text unchanged without a map, every row base through the map with one, refused outside store / C = 1 / no LoRA;
//   4. engine wiring on a recording mock device: guided by default on heavy tied heads, prefix on request, on light heads and on a row-sliced table; the mapped head
//      and the three selection dispatches bind the right buffers; detachMtp() frees every byte the MTP layer took;
//   5. the qwen35 pre-tokenizer keeps combining marks inside words (Hindi, Thai, Tamil, pointed Arabic) and splits everything else as qwen2.
import fs from 'node:fs';
import path from 'node:path';
import { Qwen3Engine, DecoderVramTracker } from '../../src/decoder/engine';
import { GGML, loadGgufModel, randomBlocks } from '../../src/decoder';
import { bytesSource, parseGguf } from '../../src/decoder/gguf/reader';
import { ggufTokenizer, preTokenizerFor } from '../../src/decoder/gguf/tokenizer';
import { ggmlGemvName, ggmlGemvWgsl, type GgmlGemvOpts } from '../../src/decoder/gguf/wgsl';
import { DRAFT_ROWS, draftRowsChunks, draftRowsCutWgsl, draftRowsHistWgsl, draftRowsReference, draftRowsScratch, draftRowsWriteWgsl, type DraftRowsConfig } from '../../src/decoder/kernels/draftRows';
import { MtpAutoDraft, mtpDeviceProfile, MTP_ROUND_COST, MTP_ROUND_COST_APPLE_K, MTP_ROUND_COST_NVIDIA } from '../../src/decoder/mtpModel';
import { SPEC } from '../../src/decoder/kernels/specResident';
import { writeGguf, f32Bytes, tinyVocab, type KV } from './fixtures/gguf-writer';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const HERE = process.env.SDK_TEST_DIR ?? path.dirname(new URL(import.meta.url).pathname), REPO = path.join(HERE, '../..');
let seed = 1;
const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(6.283185 * rnd());
const argmax = (l: Float32Array) => { let b = 0; for (let i = 1; i < l.length; i++) if (l[i] > l[b]) b = i; return b; };
const same = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.from(a).every((v, i) => v === b[i]);

/** The three dispatches as sequential JavaScript, invocation by invocation (what the WGSL in kernels/draftRows.ts does). */
function kernelModel(l: Float32Array, last: number, c: DraftRowsConfig): Uint32Array {
  const L = DRAFT_ROWS.LEVELS, CH = draftRowsChunks(c), per = DRAFT_ROWS.CHUNK / 256, sz = draftRowsScratch(c);
  const hist = new Uint32Array(sz.hist / 4), plan = new Uint32Array(sz.plan / 4), rows = new Uint32Array(c.rows).fill(0xffffffff);
  const level = (i: number) => (i >= c.vocab || c.eos.includes(i) ? L : i < c.core ? 0 : Math.min(Math.floor(Math.min(Math.max(Math.fround(l[last] - l[i]), 0), (L - 1) / DRAFT_ROWS.STEPS) * DRAFT_ROWS.STEPS), L - 1));
  for (let w = 0; w < CH; w++) for (let t = 0; t < 256; t++) for (let j = 0; j < per; j++) { const q = level(w * DRAFT_ROWS.CHUNK + j * 256 + t); if (q < L) hist[w * L + q]++; }
  const tot = Array.from({ length: L }, (_, q) => { let s = 0; for (let w = 0; w < CH; w++) s += hist[w * L + q]; return s; });
  let cut = 0, room = c.rows; while (cut < L && tot[cut] <= room) room -= tot[cut++];
  plan[0] = cut;
  for (let w = 0, off = 0, left = room; w < CH; w++) { let below = 0; for (let q = 0; q < cut; q++) below += hist[w * L + q]; const take = Math.min(cut < L ? hist[w * L + cut] : 0, left); plan[1 + 2 * w] = off; plan[2 + 2 * w] = take; off += below + take; left -= take; }
  for (let w = 0; w < CH; w++) { let b = 0, a = 0; for (let i = w * DRAFT_ROWS.CHUNK; i < (w + 1) * DRAFT_ROWS.CHUNK; i++) { const q = level(i), off = plan[1 + 2 * w], quota = plan[2 + 2 * w]; if (q < cut) rows[off + b++ + Math.min(a, quota)] = i; else if (q === cut && q < L) { if (a < quota) rows[off + b + a] = i; a++; } } }
  return rows;
}

// A vocabulary laid out as Qwen3.5's is: Latin pieces first, other scripts far behind, end ids last.
const BANDS: Record<string, [number, number, RegExp]> = { Latin: [0, 60000, /\p{Script=Latin}/u], Cyrillic: [60000, 66000, /\p{Script=Cyrillic}/u], Han: [66000, 96000, /\p{Script=Han}/u], Kana: [96000, 99000, /\p{Script=Hiragana}/u], Arabic: [99000, 104000, /\p{Script=Arabic}/u], Devanagari: [104000, 104956, /\p{Script=Devanagari}/u] };
const VOCAB = 105000, EOS = [104998, 104999], CFG: DraftRowsConfig = { vocab: VOCAB, rows: 12288, core: 4096, eos: EOS };
/** Trunk logits in the middle of a reply: every id gets noise, ids of the scripts in use get `lift` more, falling off with their rank in the band by Zipf's law (2.3 a decade). */
function trunk(scripts: string[], lift = 12): Float32Array {
  const l = Float32Array.from({ length: VOCAB }, () => gauss());
  for (const s of scripts) { const [a, b] = BANDS[s]; for (let i = a; i < b; i++) l[i] += Math.max(0, lift - 2.3 * Math.log10(1 + (i - a) / 8)); }
  for (const e of EOS) l[e] = 30; // the reply is about to end: end ids at the very top must still stay out
  l[BANDS[scripts[0]][0] + 5] = 29; return l;
}
const share = (t: Uint32Array, s: string) => { const [a, b] = BANDS[s]; return t.filter((i) => i >= a && i < b).length / Math.min(b - a, t.length); };
const table = (l: Float32Array, last: number, c = CFG) => { const t = draftRowsReference(l, last, c); assert(same(t, kernelModel(l, last, c)), 'kernel model differs from the reference'); return t; };

interface MockBuf { label: string; size: number; data: Uint8Array; destroyed?: boolean; destroy(): void }
const hid = 256, H = 2, HD = H * 128, heads = 4, kvh = 1, hd = 256, ff = 512, VOC = 512;
/** A tiny qwen35 GGUF with a bundled MTP layer and a tied table of type `emb` (Q6_K is what OCC-4B-IQ4_XS ships). */
function tinyGguf(emb: number, voc = VOC): Uint8Array {
  const layers = 4, vocab = tinyVocab(), T: { name: string; ne: number[]; type: number; data: Uint8Array }[] = [];
  const add = (name: string, ne: number[], type: number, s: number) => T.push({ name, ne, type, data: randomBlocks(type, ne.reduce((a, b) => a * b, 1), s) });
  const vec = (name: string, n: number, v = 1.5) => T.push({ name, ne: [n], type: GGML.F32, data: f32Bytes(new Array(n).fill(v)) });
  const attn = (p: string, s: number) => { add(p + 'attn_q.weight', [hid, 2 * heads * hd], GGML.IQ4_XS, s); add(p + 'attn_k.weight', [hid, kvh * hd], GGML.IQ4_XS, s + 1); add(p + 'attn_v.weight', [hid, kvh * hd], GGML.Q5_K, s + 2); add(p + 'attn_output.weight', [heads * hd, hid], GGML.IQ4_XS, s + 3); vec(p + 'attn_q_norm.weight', hd); vec(p + 'attn_k_norm.weight', hd); };
  add('token_embd.weight', [hid, voc], emb, 1); vec('output_norm.weight', hid);
  for (let i = 0; i <= layers; i++) {
    const p = `blk.${i}.`; vec(p + 'attn_norm.weight', hid); vec(p + 'post_attention_norm.weight', hid);
    add(p + 'ffn_gate.weight', [hid, ff], GGML.IQ4_XS, 100 + i); add(p + 'ffn_up.weight', [hid, ff], GGML.IQ4_XS, 200 + i); add(p + 'ffn_down.weight', [ff, hid], GGML.IQ4_XS, 300 + i);
    if (i === layers || i % 4 === 3) attn(p, 900 + 10 * i);
    else { add(p + 'attn_qkv.weight', [hid, 3 * HD], GGML.IQ4_XS, 400 + i); add(p + 'attn_gate.weight', [hid, HD], GGML.IQ4_XS, 500 + i); add(p + 'ssm_beta.weight', [hid, H], GGML.F32, 600 + i); add(p + 'ssm_alpha.weight', [hid, H], GGML.F32, 700 + i);
      T.push({ name: p + 'ssm_conv1d.weight', ne: [4, 3 * HD], type: GGML.F32, data: f32Bytes(new Array(12 * HD).fill(0.25)) }); vec(p + 'ssm_a', H, -1); vec(p + 'ssm_dt.bias', H, 0.5); vec(p + 'ssm_norm.weight', 128); add(p + 'ssm_out.weight', [HD, hid], GGML.IQ4_XS, 800 + i); }
  }
  const p = `blk.${layers}.nextn.`; add(p + 'eh_proj.weight', [2 * hid, hid], GGML.IQ4_XS, 1300); vec(p + 'enorm.weight', hid); vec(p + 'hnorm.weight', hid); vec(p + 'shared_head_norm.weight', hid);
  const A = (k: string) => `qwen35.${k}`;
  const kv: KV = [['general.architecture', 'qwen35'], [A('block_count'), layers + 1], [A('embedding_length'), hid], [A('feed_forward_length'), ff], [A('attention.head_count'), heads], [A('attention.head_count_kv'), kvh], [A('attention.key_length'), hd],
    [A('attention.layer_norm_rms_epsilon'), 1e-6, 'f32'], [A('rope.freq_base'), 1e7, 'f32'], [A('rope.dimension_count'), 64], [A('full_attention_interval'), 4], [A('ssm.inner_size'), HD], [A('ssm.time_step_rank'), H], [A('ssm.state_size'), 128], [A('ssm.group_count'), H], [A('ssm.conv_kernel'), 4], [A('nextn_predict_layers'), 1],
    ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen35'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'], ['tokenizer.ggml.token_type', vocab.types, 'arrI32'], ['tokenizer.ggml.merges', vocab.merges, 'arrStr'], ['tokenizer.ggml.eos_token_id', vocab.tokens.indexOf('<|im_end|>')]];
  return writeGguf(kv, T);
}
function mockEngine(cfg: any, opts: Record<string, unknown> = {}, bind = 1 << 28): { e: any; bufs: MockBuf[]; vram: DecoderVramTracker } {
  (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
  const bufs: MockBuf[] = [], vram = new DecoderVramTracker();
  const device = { limits: { maxComputeWorkgroupStorageSize: 32768, maxStorageBufferBindingSize: bind, maxBufferSize: 1 << 28, minStorageBufferOffsetAlignment: 256 },
    createBuffer: (d: { label?: string; size: number }) => { const b: MockBuf = { label: d.label ?? '', size: d.size, data: new Uint8Array(d.size), destroy() { this.destroyed = true; } }; bufs.push(b); return b; },
    queue: { writeBuffer: (b: MockBuf, off: number, data: ArrayBufferView | ArrayBuffer) => { b.data.set(ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data), off); }, submit() {}, onSubmittedWorkDone: async () => {} } };
  const e: any = Object.create(Qwen3Engine.prototype);
  Object.assign(e, { device, opts, maxContext: 64, maxCols: 16, hasF16: true, reduce: 'subgroup', fastK: true, fastQ2: false, adapterInfo: { vendor: 'apple', device: 'apple m1' }, vram, cfg, layers: [], hl: [], ggml: new Map(), bytesLoaded: 0, featBuf: null, mtp: null, mtpDrafter: null, mtpSnaps: new Map(), pendingMtp: null, gres: null, gresPool: new Map(), mtpChain: null, mtpFill: null, mtpTrack: { invalidate() {} } });
  return { e, bufs, vram };
}
/** Record what the engine dispatches: pipeline name, bindings, grid. */
function record(e: any, fn: () => void): { name: string; bufs: any[]; grid: number[] }[] {
  const ops: { name: string; bufs: any[]; grid: number[] }[] = [];
  e.pipe = (name: string, code: () => string) => { assert(code().length > 50, `${name}: no shader`); return name; };
  e.dispatch = (_: unknown, name: string, ent: any[], grid: number[]) => { ops.push({ name, bufs: ent.map((x) => x.buffer ?? x), grid }); };
  e.uniform = (data: ArrayBuffer) => ({ uniform: new Uint32Array(data.slice(0)) });
  fn(); return ops;
}

export async function main(): Promise<number> {
  console.log('script-aware-mtp: draft rows that follow the text (0.5.6)');

  await check('draft rows: exact size, ascending and distinct, core in, end ids out, best-ranked ids in, ties and far tails by lowest id', () => {
    for (let n = 0; n < 60; n++) {
      const vocab = 300 + Math.floor(rnd() * 14000), eos = Array.from({ length: n % 5 }, () => Math.floor(rnd() * vocab)), rows = 1 + Math.floor(rnd() * (vocab - 5)), core = Math.floor(rnd() * Math.min(rows, 4096)), c = { vocab, rows, core, eos };
      const step = [0, 0.5, 4][n % 3], l = Float32Array.from({ length: vocab }, () => { const v = (n % 7 === 0 ? 40 : 3) * gauss(); return step ? Math.round(v / step) * step : v; });
      const t = draftRowsReference(l, argmax(l), c), k = kernelModel(l, argmax(l), c);
      assert(same(t, k), `case ${n}: the kernel model differs from the reference`);
      assert(t.length === rows && t.every((v, i) => i === 0 || v > t[i - 1]) && t[rows - 1] < vocab, `case ${n}: ${rows} ascending distinct ids`);
      const set = new Set(t); assert(eos.every((e) => !set.has(e)), `case ${n}: an end id is in the table`);
      for (let i = 0; i < core; i++) assert(set.has(i) || eos.includes(i) || core - eos.length > rows, `case ${n}: core id ${i} missing`);
      // no id left out ranks a whole level above one that is in (outside the core)
      const inside = [...t].filter((i) => i >= core), worst = Math.min(...inside.map((i) => l[i])); let best = -Infinity; for (let i = core; i < vocab; i++) if (!set.has(i) && !eos.includes(i)) best = Math.max(best, l[i]);
      const top = l[argmax(l)]; if (inside.length) assert(best <= worst + 1 / DRAFT_ROWS.STEPS || top - best >= (DRAFT_ROWS.LEVELS - 1) / DRAFT_ROWS.STEPS, `case ${n}: left out ${best}, kept ${worst}`);
    }
    const flat = new Float32Array(9000); assert(same(draftRowsReference(flat, 0, { vocab: 9000, rows: 512, core: 0, eos: [3] }), Array.from({ length: 513 }, (_, i) => i).filter((i) => i !== 3)), 'logits that say nothing give the prefix');
    for (const bad of [{ rows: 0, core: 0 }, { rows: 100, core: 101 }, { rows: 298, core: 0 }, { rows: 10.5, core: 0 }]) { let threw = false; try { draftRowsReference(new Float32Array(300), 0, { vocab: 300, eos: [1, 2, 4], ...bad }); } catch { threw = true; } assert(threw, `refused: ${JSON.stringify(bad)}`); }
  });

  await check('script following: each script\'s words fill the table; the 0.5.5 prefix of 32,768 ids holds none of them', () => {
    for (const s of ['Devanagari', 'Han', 'Kana', 'Cyrillic', 'Arabic']) {
      const l = trunk([s]), t = table(l, argmax(l.map((v, i) => (EOS.includes(i) ? -99 : v))));
      const [a, b] = BANDS[s]; assert(share(t, s) > (b - a > 8192 ? 0.6 : 0.95), `${s}: ${(100 * share(t, s)).toFixed(1)}% of its ids (or of the table)`);
      assert(a >= 32768, `${s} sits past the 0.5.5 prefix`); assert(t[4095] === 4095, 'the common core stays'); assert(EOS.every((e) => !t.includes(e)), 'no end id, even at the top of the ranking');
    }
  });

  await check('code-switching: Hinglish and Chinese with English code keep both scripts; a script shift changes the next table at once', () => {
    const hing = table(trunk(['Devanagari', 'Latin']), BANDS.Devanagari[0] + 5); assert(share(hing, 'Devanagari') > 0.95 && share(hing, 'Latin') > 0.8, `Hinglish: ${share(hing, 'Devanagari')}, ${share(hing, 'Latin')}`);
    const cjk = table(trunk(['Han', 'Latin']), BANDS.Han[0] + 5), inBand = (t: Uint32Array, s: string) => t.filter((i) => i >= BANDS[s][0] && i < BANDS[s][1] && i >= CFG.core).length;
    assert(inBand(cjk, 'Han') > 2500 && inBand(cjk, 'Latin') > 2500, `CJK + English: ${inBand(cjk, 'Han')} Han and ${inBand(cjk, 'Latin')} Latin rows past the core`);
    // the table is a function of the last logits alone: English, then Hindi, then English again leaves nothing behind
    const en = trunk(['Latin']), hi = trunk(['Devanagari']), t1 = table(en, 5), t2 = table(hi, BANDS.Devanagari[0] + 5), t3 = table(en, 5);
    assert(share(t1, 'Devanagari') < 0.05 && share(t2, 'Devanagari') > 0.95 && same(t1, t3), 'the shift is immediate and leaves no trace');
  });

  await check('selection kernels: portable WGSL inside the WebGPU 1.0 floor, the spec state words they read, end ids and sizes baked in', () => {
    const c: DraftRowsConfig = { vocab: 248320, rows: 12288, core: 4096, eos: [248044, 248046] }, all = [draftRowsHistWgsl(c, SPEC.FEAT, SPEC.LAST), draftRowsCutWgsl(c), draftRowsWriteWgsl(c, SPEC.FEAT, SPEC.LAST)];
    for (const w of all) { assert(!/enable |subgroup|f16/.test(w), 'no optional feature'); assert((w.match(/var<storage/g) ?? []).length <= 4 && /@workgroup_size\(256\)/.test(w), 'at most four storage buffers, 256 invocations'); }
    assert(all[0].includes(`st[${SPEC.FEAT}] * 248320u`) && all[0].includes(`st[${SPEC.LAST}]`) && all[2].includes('i == 248044u || i == 248046u') && all[1].includes('var r = 12288u;'), 'constants');
    assert(draftRowsChunks(c) === 61 && draftRowsScratch(c).hist === 61 * 1024 && draftRowsScratch(c).plan === 123 * 4, 'scratch sizes');
    // table, scratch and logits of the guided head against what 0.5.5 allocated for its 32,768 row prefix
    assert(2 * c.rows * 4 + draftRowsScratch(c).hist + draftRowsScratch(c).plan < 2 * 32768 * 4, 'less memory than the 0.5.5 head');
  });

  await check('row-mapped GEMV: every row base through the map, its own pipeline name, unchanged text without it, refused where it has no meaning', () => {
    for (const type of [GGML.PQ2_0, GGML.Q1_0, GGML.Q4_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.IQ4_XS, GGML.Q8_0, GGML.F16]) for (const reduce of ['subgroup', 'workgroup'] as const) {
      const o: GgmlGemvOpts = { type, C: 1, mode: 'store', xf16: true, reduce }, a = ggmlGemvWgsl(o), b = ggmlGemvWgsl({ ...o, rowMap: true });
      const back = b.replace(/@group\(0\) @binding\(4\) var<storage, read> rowIds: array<u32>;\n/, '').replace(/rowIds\[params\.dstOff \+ (rr|min\([^)]*\))\]/g, '$1');
      assert(!a.includes('rowIds') && back === a, `type ${type} ${reduce}: only the row bases and the declaration differ`);
      assert((b.match(/rowIds\[/g) ?? []).length === (a.match(/params\.rowOff0\) \*/g) ?? []).length, `type ${type}: every row base is mapped`);
      assert(ggmlGemvName({ ...o, rowMap: true }) === ggmlGemvName(o) + '-map', 'its own pipeline');
    }
    const o: GgmlGemvOpts = { type: GGML.Q6_K, C: 1, mode: 'store', xf16: true, reduce: 'subgroup', rowMap: true };
    for (const bad of [{ C: 2 }, { mode: 'add' as const }, { mode: 'swiglu' as const }, { lora: { nd: 1 as const } }]) { let threw = ''; try { ggmlGemvWgsl({ ...o, ...bad }); } catch (e) { threw = String(e); } assert(/row map/.test(threw), `refused: ${JSON.stringify(bad)}`); }
  });

  await check('engine: guided rows by default on a heavy tied head, the prefix on request, on a light head and on a row-sliced table', async () => {
    const heavy = await loadGgufModel(tinyGguf(GGML.Q6_K)), light = await loadGgufModel(tinyGguf(GGML.PQ2_0)), big = await loadGgufModel(tinyGguf(GGML.Q6_K, 2048));
    const load = async (m: any, opts: any, bind?: number) => { const k = mockEngine(m.cfg, opts, bind); await k.e.loadGgufWeights(m); return k; };
    const g = await load(heavy, { ggufMtpHot: 256 }); assert(g.e.mtpHead.rows === 'guided' && g.e.mtp.guide.core === 85 && g.e.mtpHead.hotN === 256, `guided: ${JSON.stringify(g.e.mtpHead)}`);
    const emb = g.e.ggml.get(g.e.embed[0]).m, h = g.e.mtp.gguf.head; assert(h.m.buf === emb.buf && h.m.rows === 256, 'the rows are read in the tied table itself, no copy');
    assert(new Uint32Array(g.e.mtp.hotRows.data.buffer).slice(0, 256).every((v, i) => v === i), 'a valid table before the first round');
    for (const [k, want] of [[await load(heavy, { ggufMtpHot: 256, ggufMtpRows: 'prefix' }), 'prefix'], [await load(light, { ggufMtpHot: 256 }), 'prefix'], [await load(light, { ggufMtpHot: 256, ggufMtpRows: 'guided' }), 'guided'], [await load(heavy, {}), 'full'], [await load(big, { ggufMtpHot: 256 }), 'guided'], [await load(big, { ggufMtpHot: 256 }, 300000), 'prefix']] as const)
      assert(k.e.mtpHead.rows === want && (want === 'guided') === !!k.e.mtp.guide, `want ${want}, got ${k.e.mtpHead.rows}`);
  });

  await check('engine: the round starts with the three selection dispatches; the head reads the tied table through the same row buffer', async () => {
    const m = await loadGgufModel(tinyGguf(GGML.Q6_K)), { e } = mockEngine(m.cfg, { ggufMtpHot: 256 }); await e.loadGgufWeights(m);
    e.vfy = { logits: { label: 'verify-logits' } }; e.bufs = { x16: { label: 'x16' } }; e.reducePolicy = () => 'subgroup';
    const g = { spec: { label: 'spec' }, cfg: { eos: [3, 9] } }, sel = record(e, () => e.encodeDraftRows(g)), t = e.mtp;
    assert(sel.map((o) => o.name.replace(/-v.*/, '')).join() === 'draft-rows-hist,draft-rows-cut,draft-rows-write' && sel.every((o, i) => i !== 1 ? o.name.endsWith('-v512-n256-c85-e3.9') : true), sel.map((o) => o.name).join());
    assert(same(sel[0].bufs, [e.vfy.logits, g.spec, t.guide.hist]) && same(sel[1].bufs, [t.guide.hist, t.guide.plan]) && same(sel[2].bufs, [e.vfy.logits, g.spec, t.guide.plan, t.hotRows]) && same(sel[0].grid, [1, 1, 1]), 'bindings: verify logits, spec state, scratch, row table');
    const head = record(e, () => e.encodeMtpDraftHead(null)); assert(head.length === 1 && /^ggml-Q6_K-kmc-store-c1.*-map$/.test(head[0].name), head.map((o) => o.name).join());
    const b = head[0].bufs; assert(b.length === 5 && b[0] === e.embed[0] && b[1] === e.bufs.x16 && b[2] === t.logits && b[3].uniform[0] === 256 && b[4] === t.hotRows, 'table, activations, logits, params, row map');
    const src = fs.readFileSync(path.join(REPO, 'src/decoder/engine.ts'), 'utf8'), chain = src.slice(src.indexOf('  private buildMtpChain('), src.indexOf('  private mtpFinalSync('));
    assert(chain.indexOf('if (m.guide) this.encodeDraftRows(g);') > 0 && chain.indexOf('this.encodeDraftRows(g)') < chain.indexOf('`mtp-pos-k'), 'selection comes first in the recorded chain');
    assert(/let seedRows = useMtp && !!this\.mtp!\.guide;/.test(src) && /if \(seedRows\) \{ e\.copyBufferToBuffer\(this\.bufs\.logits, 0, this\.vfy!\.logits, 0, this\.cfg\.vocab \* 4\); seedRows = false; \}/.test(src), 'the first round reads the prefill\'s logits');
  });

  await check('acceptance gate and auto K: break-even of the measured round costs, only K-quant trunks on Apple change', async () => {
    const k = mtpDeviceProfile('apple', 'apple m1', true); assert(k.roundCost === MTP_ROUND_COST_APPLE_K && k.minAcc === 0.2 && k.maxAuto === 3 && k.defaultDraft === 2, 'Apple K-quant profile');
    k.roundCost.forEach((c, i) => assert((c - 1) / (i + 1) < k.minAcc!, `K ${i + 1}: drafting still pays at the bar`));
    for (const [v, d] of [['apple', 'apple m1'], ['', ''], ['amd', 'radeon']]) assert(mtpDeviceProfile(v, d).roundCost === MTP_ROUND_COST && mtpDeviceProfile(v, d).minAcc === undefined, `${v || 'unknown'}: 2-bit trunks as before`);
    assert(mtpDeviceProfile('amd', 'radeon', true).roundCost === MTP_ROUND_COST && mtpDeviceProfile('nvidia', 'rtx 5070', true).roundCost === MTP_ROUND_COST_NVIDIA, 'other vendors as before');
    const a = new MtpAutoDraft(k.roundCost, 0.92, 4, 2), lo = new MtpAutoDraft(k.roundCost, 0.92, 4, 2); for (let i = 0; i < 40; i++) { a.record(3, 3); lo.record(1, i % 5 === 0 ? 1 : 0); } assert(a.next() === 3 && lo.next() === 1, 'long drafts when they land, one when they do not');
    const heavy = await loadGgufModel(tinyGguf(GGML.Q6_K)), { e } = mockEngine(heavy.cfg); await e.loadGgufWeights(heavy); assert(e.mtpProfile().minAcc === 0.2, 'an IQ4_XS trunk on Apple gets it');
    e.adapterInfo = { vendor: 'nvidia', device: 'rtx 5070' }; assert(e.mtpProfile().roundCost === MTP_ROUND_COST_NVIDIA && e.mtpProfile().minAcc === undefined, 'NVIDIA keeps its own');
  });

  await check('detachMtp(): every byte and entry of the MTP layer and its guided rows is freed; attach state returns to the trunk alone', async () => {
    const m = await loadGgufModel(tinyGguf(GGML.Q6_K)), trunk = mockEngine(m.cfg, { ggufMtp: false }); await trunk.e.loadGgufWeights(m);
    for (const opts of [{ ggufMtpHot: 256 }, { ggufMtpHot: 256, ggufMtpRows: 'prefix' }, {}]) {
      const { e, bufs, vram } = mockEngine(m.cfg, opts); await e.loadGgufWeights(m);
      const before = vram.report(), entries = e.ggml.size, mine = [...e.mtp.gguf.keys, ...e.mtp.owned.map((o: any) => o.b)] as MockBuf[]; assert(entries > trunk.e.ggml.size && before.weightBytes > trunk.vram.report().weightBytes, 'the layer is counted');
      assert(!(e.mtp.guide) || [e.mtp.guide.hist, e.mtp.guide.plan].every((b: MockBuf) => mine.includes(b)), 'the selection scratch is owned by the layer');
      e.detachMtp(); const a = vram.report(), t = trunk.vram.report();
      // featBuf (shared with every neural drafter) is the only activation a detached engine keeps
      assert(a.weightBytes === t.weightBytes && a.kvBytes === t.kvBytes && a.activationBytes === t.activationBytes + e.featBuf.size, `left over: ${a.weightBytes - t.weightBytes} weight, ${a.kvBytes - t.kvBytes} kv, ${a.activationBytes - t.activationBytes - e.featBuf.size} activation bytes`);
      assert(e.ggml.size === trunk.e.ggml.size && mine.every((b) => b.destroyed) && bufs.filter((b) => /^mtp\.|^blk\.4\./.test(b.label)).every((b) => b.destroyed) && e.mtp === null && e.mtpHead === null, 'every MTP buffer destroyed, no entry left');
      e.detachMtp(); assert(vram.report().totalLiveBytes === a.totalLiveBytes, 'a second detach frees nothing twice');
    }
  });

  await check('qwen35 tokenizer: combining marks stay inside words, text is composed first, everything else splits as qwen2', async () => {
    const splitter = (pre: string) => { const p: any = (preTokenizerFor(pre).pretokenizers as any[])[0].pattern.Regex, re = new RegExp(p.replace("(?i:'s|'t|'re|'ve|'m|'ll|'d)", "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"), 'gu'); return (s: string) => s.match(re) ?? []; };
    const q2 = splitter('qwen2'), q35 = splitter('qwen35');
    for (const w of ['हिन्दी', 'विद्यार्थियों', 'ที่นี่', 'தமிழ்', 'বাংলাদেশের', 'كِتَابٌ', 'ગુજરાતી']) assert(q35(w).length === 1 && q2(w).length > 1, `${w}: ${JSON.stringify(q35(w))} against ${JSON.stringify(q2(w))}`);
    assert(same(q35('नमस्ते दुनिया, आप कैसे हैं?'), ['नमस्ते', ' दुनिया', ',', ' आप', ' कैसे', ' हैं', '?']), JSON.stringify(q35('नमस्ते दुनिया, आप कैसे हैं?')));
    for (const s of ["It's 2026, isn't it?\n\n  Yes: x += 1; // ok", 'const a = [1, 23];\n\tif (a) { return "é"; }', '你好，世界！Hello 世界 123', 'Привет, мир! Как дела?', '東京で週末を過ごす。', '한국어 문장입니다.', 'Ünïcödé naïve café']) { assert(same(q35(s), q2(s)), `${s}: ${JSON.stringify(q35(s))}`); assert(q35(s).join('') === s, 'nothing lost'); }
    const nfc = async (pre: string) => { const v = tinyVocab(), b = writeGguf([['general.architecture', 'qwen35'], ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', pre], ['tokenizer.ggml.tokens', v.tokens, 'arrStr'], ['tokenizer.ggml.merges', v.merges, 'arrStr'], ['tokenizer.ggml.eos_token_id', 0]], []); return ggufTokenizer(await parseGguf(bytesSource(b))); };
    const q = await nfc('qwen35'), old = await nfc('qwen2'); assert(q.nfc && !old.nfc, 'text is composed first (NFC) on qwen35 only');
    for (const [a, b] of [['Ha\u0300 No\u0323\u0302i', 'Hà Nội'], ['\u095b\u0930\u093e', '\u091c\u093c\u0930\u093e'], ['\u1112\u1161\u11ab', '한']]) assert(same(q.encode(a), q.encode(b)) && !same(old.encode(a), old.encode(b)), `${b}: the same ids however it was typed`);
    for (const s of ['❤️ ok', 'नमस्ते ❤️ world', ' ्x']) assert(q35(s).join('') === s, `${s}: nothing lost`);
  });

  console.log(`\nscript-aware-mtp: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
