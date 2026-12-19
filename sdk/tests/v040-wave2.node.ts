// SPDX-License-Identifier: Apache-2.0
// v0.4 Wave 2, offline (Node, no GPU; recording mocks stand in where the engine needs a device). The live Chrome gates are
// scripts/bench-v040-wave2-chrome.mjs and research/receipts/v040_wave2_*.json.
//   1. Q4_0 oracle: a TypeScript copy of ggml's quantize_row_q4_0_ref (f32, no fused multiply-add) gives the exact bytes tools/extract_mtp.py wrote into
//      sdk/tests/fixtures/q4_0_mtp_fixture.json (Python and TypeScript encoders pinned to one byte string); the engine's Q4_0 dequant is (q - 8) * d and
//      sits within d / 2 of every input that was not clamped at nibble 15;
//   2. MTP side-load: checkMtpSideLoadFile / checkMtpSideLoadFits accept a side-load of blk.{L}.* and refuse a trunk that bundles its own layer, a
//      foreign tensor, a wrong trunk depth, a hyperparameter mismatch and nextn 2; loadGgufWeights(trunk, side) wires the side-load as the 'mtp'
//      drafter, every matrix byte equal to the bundled file's (Q8_0) or to the Q4_0 re-encoding (Q4_0), the trunk buffers identical to a plain load;
//   3. batched fork: planForkPacks (ragged lengths, column alignment, cap, tile classes, one-token and over-cap suffixes fork alone) and
//      forkColumnAlign for the 2B and 4B shapes; encodeForkPack replayed on a recording mock for the 2B and 4B shapes at N = 8 with the live suffix
//      lengths: every bound range 256 B aligned, inside its buffer and inside the WebGPU 1.0 binding floor, every stream's state written to its own
//      slot only, and the live prefix state never written (only read: copy sources, the conv ring input);
//   4. the committed M1 Chrome receipts (when present): the gates V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md states.
import fs from 'node:fs';
import path from 'node:path';
import { Qwen3Engine, generateManyBufferPlan } from '../../src/decoder/engine';
import { GGML, loadGgufModel, randomBlocks, repackForGpu, dequantTensor, ggufF32ToF16, ggufF16ToF32, parseGguf, bytesSource, loadGgufMtpSideLoad, checkMtpSideLoadFile, checkMtpSideLoadFits } from '../../src/decoder';
import { planForkPacks, forkColumnAlign } from '../../src/decoder/generateMany';
import { deltaProjStride } from '../../src/decoder/kernels/deltanet';
import { a256QkvRows } from '../../src/decoder/kernels/attn256';
import { WEBGPU_FLOOR_LIMITS } from '../../src/decoder/gguf/rowSplit';
import type { ModelConfig } from '../../src/decoder/config';
import { writeGguf, f32Bytes, tinyVocab, type KV } from './fixtures/gguf-writer';

let passed = 0, failed = 0;
const assert = (c: unknown, m: string): void => { if (!c) throw new Error(m); };
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.stack ?? e.message : String(e)}`); failed++; }
}
const throwsAsync = async (fn: () => unknown, re: RegExp, what: string) => { try { await fn(); } catch (e) { assert(re.test(String(e)), `${what}: ${String(e)}`); return; } throw Error(`${what}: did not throw`); };
const HERE = process.env.SDK_TEST_DIR ?? path.dirname(new URL(import.meta.url).pathname);
const REPO = path.join(HERE, '../..');
const hex = (s: string) => Uint8Array.from(s.match(/../g)!.map((h) => parseInt(h, 16)));
const toHex = (u: Uint8Array) => Buffer.from(u).toString('hex');

// ------------------------------------------------------------------------------------------------ Q4_0 oracle (ggml quantize_row_q4_0_ref)
const fr = Math.fround;
/** Q8_0 blocks -> f32 weights (w = q * d, exact in f32). */
function q8Dequant(raw: Uint8Array): Float32Array {
  const nb = raw.length / 34, out = new Float32Array(nb * 32), dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  for (let b = 0; b < nb; b++) { const d = ggufF16ToF32(dv.getUint16(b * 34, true)); for (let j = 0; j < 32; j++) out[b * 32 + j] = fr(dv.getInt8(b * 34 + 2 + j) * d); }
  return out;
}
/** f32 weights -> Q4_0 blocks, exactly ggml's reference: max = the first weight of largest |w|, d = max / -8, id = 1 / d, q = min(15, trunc(w * id + 8.5)). */
function q4Quant(x: Float32Array): Uint8Array {
  const nb = x.length / 32, out = new Uint8Array(nb * 18), dv = new DataView(out.buffer);
  for (let b = 0; b < nb; b++) {
    let amax = 0, max = 0;
    for (let j = 0; j < 32; j++) { const v = x[b * 32 + j]; if (amax < Math.abs(v)) { amax = Math.abs(v); max = v; } }
    const d = fr(max / -8), id = d ? fr(1 / d) : 0;
    dv.setUint16(b * 18, ggufF32ToF16(d), true);
    const q = new Array<number>(32);
    for (let j = 0; j < 32; j++) q[j] = Math.min(15, Math.trunc(fr(fr(x[b * 32 + j] * id) + 8.5)));
    for (let j = 0; j < 16; j++) out[b * 18 + 2 + j] = q[j] | (q[j + 16] << 4);
  }
  return out;
}
const q8ToQ4 = (raw: Uint8Array) => q4Quant(q8Dequant(raw));

// ------------------------------------------------------------------------------------------------ a tiny qwen35 GGUF and its MTP layer
const hid = 256, H = 2, HD = H * 128, heads = 4, kvh = 1, hd = 256, ff = 512, VOC = 512;
type TT = { name: string; ne: number[]; type: number; data: Uint8Array };
function qwen35Kv(layers: number, mtp: boolean, o: { arch?: string; tokenizer?: boolean; hidden?: number } = {}): KV {
  const arch = o.arch ?? 'qwen35', A = (k: string) => `${arch}.${k}`, vocab = tinyVocab();
  const kv: KV = [
    ['general.architecture', arch], [A('block_count'), layers + (mtp ? 1 : 0)], [A('embedding_length'), o.hidden ?? hid], [A('feed_forward_length'), ff], [A('attention.head_count'), heads],
    [A('attention.head_count_kv'), kvh], [A('attention.key_length'), hd], [A('attention.layer_norm_rms_epsilon'), 1e-6, 'f32'], [A('rope.freq_base'), 10000000, 'f32'],
    [A('rope.dimension_count'), 64], [A('full_attention_interval'), 4], [A('ssm.inner_size'), HD], [A('ssm.time_step_rank'), H], [A('ssm.state_size'), 128],
    [A('ssm.group_count'), H], [A('ssm.conv_kernel'), 4],
  ];
  if (o.tokenizer !== false) kv.push(['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen35'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'],
    ['tokenizer.ggml.token_type', vocab.types, 'arrI32'], ['tokenizer.ggml.merges', vocab.merges, 'arrStr'], ['tokenizer.ggml.eos_token_id', vocab.tokens.indexOf('<|im_end|>')]);
  if (mtp) kv.push([A('nextn_predict_layers'), 1]);
  return kv;
}
function tinyTensors(layers: number, mtp: boolean): TT[] {
  const T: TT[] = [];
  const add = (name: string, ne: number[], type: number, seed: number) => T.push({ name, ne, type, data: randomBlocks(type, ne.reduce((a, b) => a * b, 1), seed) });
  const vecT = (name: string, vals: number[]) => T.push({ name, ne: [vals.length], type: GGML.F32, data: f32Bytes(vals) });
  add('token_embd.weight', [hid, VOC], GGML.Q8_0, 1);
  vecT('output_norm.weight', new Array(hid).fill(1.5));
  const attn = (p: string, seed: number) => {
    add(p + 'attn_q.weight', [hid, 2 * heads * hd], GGML.Q8_0, seed); add(p + 'attn_k.weight', [hid, kvh * hd], GGML.Q8_0, seed + 1);
    add(p + 'attn_v.weight', [hid, kvh * hd], GGML.Q8_0, seed + 2); add(p + 'attn_output.weight', [heads * hd, hid], GGML.Q8_0, seed + 3);
    vecT(p + 'attn_q_norm.weight', Array.from({ length: hd }, (_, k) => 1 + k / 1000)); vecT(p + 'attn_k_norm.weight', Array.from({ length: hd }, (_, k) => 2 + k / 1000));
  };
  for (let i = 0; i < layers; i++) {
    const p = `blk.${i}.`;
    vecT(p + 'attn_norm.weight', new Array(hid).fill(1 + i)); vecT(p + 'post_attention_norm.weight', new Array(hid).fill(2 + i));
    add(p + 'ffn_gate.weight', [hid, ff], GGML.Q4_K, 100 + i); add(p + 'ffn_up.weight', [hid, ff], GGML.Q4_K, 200 + i); add(p + 'ffn_down.weight', [ff, hid], GGML.Q6_K, 300 + i);
    if (i % 4 !== 3) {
      add(p + 'attn_qkv.weight', [hid, 3 * HD], GGML.Q4_K, 400 + i); add(p + 'attn_gate.weight', [hid, HD], GGML.Q4_K, 500 + i);
      add(p + 'ssm_beta.weight', [hid, H], GGML.Q8_0, 600 + i); add(p + 'ssm_alpha.weight', [hid, H], GGML.Q8_0, 700 + i);
      T.push({ name: p + 'ssm_conv1d.weight', ne: [4, 3 * HD], type: GGML.F32, data: f32Bytes(new Array(4 * 3 * HD).fill(0.25)) });
      vecT(p + 'ssm_a', [-1, -2]); vecT(p + 'ssm_dt.bias', [0.25, 0.75]); vecT(p + 'ssm_norm.weight', new Array(128).fill(0.5));
      add(p + 'ssm_out.weight', [HD, hid], GGML.Q4_K, 800 + i);
    } else attn(p, 900 + i);
  }
  if (mtp) {
    const p = `blk.${layers}.`;
    vecT(p + 'attn_norm.weight', new Array(hid).fill(1.25)); vecT(p + 'post_attention_norm.weight', new Array(hid).fill(1.375));
    add(p + 'ffn_gate.weight', [hid, ff], GGML.Q8_0, 1100); add(p + 'ffn_up.weight', [hid, ff], GGML.Q8_0, 1101); add(p + 'ffn_down.weight', [ff, hid], GGML.Q8_0, 1102);
    attn(p, 1200);
    add(p + 'nextn.eh_proj.weight', [2 * hid, hid], GGML.Q8_0, 1300);
    vecT(p + 'nextn.enorm.weight', new Array(hid).fill(0.5)); vecT(p + 'nextn.hnorm.weight', new Array(hid).fill(0.75)); vecT(p + 'nextn.shared_head_norm.weight', new Array(hid).fill(3.5));
  }
  return T;
}
/** What tools/extract_mtp.py writes: the MTP layer's tensors (Q8_0 copied, or the matrices as Q4_0) and the arch keys, no tokenizer. */
function sideLoad(layers: number, quant: 'q8_0' | 'q4_0', o: { extra?: TT; nextn?: number; hidden?: number; layersKey?: number } = {}): Uint8Array {
  const p = `blk.${layers}.`;
  let T = tinyTensors(layers, true).filter((t) => t.name.startsWith(p));
  if (quant === 'q4_0') T = T.map((t) => (t.ne.length === 2 && t.type === GGML.Q8_0 ? { ...t, type: GGML.Q4_0, data: q8ToQ4(t.data) } : t));
  if (o.extra) T.push(o.extra);
  const kv = qwen35Kv(o.layersKey ?? layers, true, { tokenizer: false, hidden: o.hidden }).map((e) => (e[0] === 'qwen35.nextn_predict_layers' && o.nextn !== undefined ? [e[0], o.nextn] : e)) as KV;
  kv.push(['youxai.mtp.quant', quant.toUpperCase()], ['youxai.mtp.source.name', 'tiny-mtp.gguf']);
  return writeGguf(kv, T);
}
const trunkFile = (layers = 4, mtp = false) => writeGguf(qwen35Kv(layers, mtp), tinyTensors(layers, mtp));

interface MockBuf { label: string; size: number; data: Uint8Array; destroyed?: boolean; destroy(): void }
function mockEngine(cfg: any, opts: Record<string, unknown> = {}): { e: any; bufs: MockBuf[] } {
  (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
  const bufs: MockBuf[] = [];
  const device = {
    createBuffer: (d: { label?: string; size: number }) => { const b: MockBuf = { label: d.label ?? '', size: d.size, data: new Uint8Array(d.size), destroy() { this.destroyed = true; } }; bufs.push(b); return b; },
    queue: { writeBuffer: (b: MockBuf, off: number, data: ArrayBufferView | ArrayBuffer) => { const u8 = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data); b.data.set(u8, off); } },
  };
  const e: any = Object.create(Qwen3Engine.prototype);
  Object.assign(e, { device, opts, maxContext: 64, maxCols: 8, hasF16: true, vram: { add() {}, sub() {} }, cfg, layers: [], hl: [], ggml: new Map(), bytesLoaded: 0, featBuf: null, mtp: null, mtpDrafter: null,
    mtpSnaps: new Map(), pendingMtp: null, gres: null, mtpChain: null, mtpFill: null, mtpTrack: { invalidate() {} } });
  return { e, bufs };
}

// ------------------------------------------------------------------------------------------------ the 2B / 4B shapes (generatemany-gguf.node.ts)
const shape = (hidden: number, layers: number, hds: number, kvHeads: number, intermediate: number, deltaHeads: number, keyHeads?: number) => ({
  hidden, layers, heads: hds, kvHeads, headDim: 256, intermediate, vocab: 248_320, eps: 1e-6,
  hybrid: { deltaHeads, keyHeads, layerTypes: Array.from({ length: layers }, (_, i) => (i % 4 === 3 ? 'attn' : 'delta')) },
}) as unknown as ModelConfig;
const M2B = shape(2048, 24, 8, 2, 6144, 16);
const B4 = shape(2560, 32, 16, 4, 9216, 32, 16);
/** Suffix lengths of the 12 question prompts of the live gates (v040_generatemany_*_m1.json suffixTokens). */
const LIVE_SUFFIX = [29, 18, 23, 20, 23, 23, 24, 20, 21, 21, 20, 24];

/** Replay encodeForkPack on a recording mock: every dispatch binding and buffer copy, for the given shape, N streams and prefix length. */
function replayForkPack(c: ModelConfig, lens: number[], P: number) {
  (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
  const N = lens.length, maxCols = 256, maxContext = 2048, attnChunk = 64;
  const mk = (label: string, size: number) => ({ label, size });
  const Hh = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? Hh, qd = c.heads * c.headDim, projRows = deltaProjStride(Hh, Hk), qkvRows = a256QkvRows(c.heads, c.kvHeads);
  const B = { ids: mk('ids', maxCols * 4), x: mk('x', maxCols * c.hidden * 4), x16: mk('x16', maxCols * c.intermediate * 2), h16: mk('h16', maxCols * c.intermediate * 2), proj: mk('proj', maxCols * Math.max(projRows, qkvRows) * 4),
    cv: mk('cv', maxCols * 3 * Hh * 128 * 4), gb: mk('gb', maxCols * 2 * Hh * 4), oraw: mk('oraw', maxCols * Hh * 128 * 4), a16: mk('a16', maxCols * Math.max(Hh * 128, qd) * 2), q: mk('q', maxCols * qd * 4), gate: mk('gate', maxCols * qd * 4), part: mk('part', 1 << 20) };
  const state = Hh * 128 * 128 * 4, conv = 3 * (2 * Hk + Hh) * 128 * 4, kvB = c.kvHeads * maxContext * c.headDim * 2;
  const live = new Set<object>();
  const hl = c.hybrid!.layerTypes.map((t, i) => {
    const L: any = t === 'delta'
      ? { kind: 'delta', proj: [mk(`proj${i}`, 16), 0], o: [mk(`o${i}`, 16), 0], gateUp: [mk(`gu${i}`, 16), 0], down: [mk(`dn${i}`, 16), 0], inNorm: mk('n', 16), postNorm: mk('n', 16), convW: mk('cw', 16), gp: mk('gp', 16), gnw: mk('gnw', 16), S: mk(`S${i}`, state), conv: [mk(`c0_${i}`, conv), mk(`c1_${i}`, conv)] }
      : { kind: 'attn', qkv: [mk(`qkv${i}`, 16), 0], o: [mk(`o${i}`, 16), 0], gateUp: [mk(`gu${i}`, 16), 0], down: [mk(`dn${i}`, 16), 0], inNorm: mk('n', 16), postNorm: mk('n', 16), qkNorm: mk('qkn', 16), k: mk(`k${i}`, kvB), v: mk(`v${i}`, kvB) };
    for (const b of L.kind === 'delta' ? [L.S, L.conv[0], L.conv[1]] : [L.k, L.v]) live.add(b);
    return L;
  });
  const ctxNeed = P + Math.max(...lens) + 64 + 4, plan = generateManyBufferPlan(c, N, ctxNeed, attnChunk, 2);
  const nD = hl.filter((L: any) => L.kind === 'delta').length, nA = hl.length - nD;
  const ss: any = { n: N, ctx: plan.ctx, S: Array.from({ length: nD }, (_, i) => mk(`gmS${i}`, plan.perLayer.deltaState)), ring: Array.from({ length: nD }, (_, i) => [mk(`gmR0_${i}`, plan.perLayer.deltaRing), mk(`gmR1_${i}`, plan.perLayer.deltaRing)]),
    K: Array.from({ length: nA }, (_, i) => mk(`gmK${i}`, plan.perLayer.attnK)), V: Array.from({ length: nA }, (_, i) => mk(`gmV${i}`, plan.perLayer.attnV)), first: mk('first', 64) };
  const binds: { pipe: string; i: number; b: any }[] = [], copies: { src: any; so: number; dst: any; dO: number; n: number }[] = [];
  let curPipe = '';
  const e: any = Object.create(Qwen3Engine.prototype);
  Object.assign(e, { cfg: c, bufs: B, hl, maxContext, maxCols, attnChunk, maxChunks: maxContext / attnChunk, hasF16: true, reduce: 'subgroup', ropeOff: 0, convPar: 1, opts: { prefillChunk: 256 }, rope: mk('rope', 16),
    device: { limits: { minStorageBufferOffsetAlignment: 256 } }, forkTiles: null,
    stageIds() {}, encodeEmbed() {}, castNorm() {}, encodeHead() {}, gemm() {}, gemv() {},
    uniform: () => mk('uni', 64), attn256PrefillGeom: () => ({ BQ: 8, BK: 32 }), pipe: (name: string) => ({ name }),
    dispatch: (_pass: unknown, p: { name: string }, entries: any[]) => { curPipe = p.name; entries.forEach((b, i) => binds.push({ pipe: p.name, i, b })); } });
  const enc: any = { beginComputePass: () => ({ end() {} }), copyBufferToBuffer: (src: any, so: number, dst: any, dO: number, n: number) => copies.push({ src, so, dst, dO, n }) };
  const fp = e.forkPlan(Array.from({ length: N }, (_, i) => i), lens, true);
  const slotOf = Array.from({ length: N }, (_, i) => i);
  for (const pk of fp.packs) e.encodeForkPack(enc, ss, P, pk, (s: number) => Array.from({ length: lens[s] }, (_, k) => k + 1), slotOf);
  void curPipe;
  return { fp, binds, copies, live, ss, plan, state, conv, B };
}

export async function main(): Promise<number> {
  console.log('v040-wave2: MTP side-load (Q8_0 / Q4_0) and the batched generateMany fork');

  await check('Q4_0 oracle: the TypeScript ggml reference encoder gives the fixture bytes tools/extract_mtp.py wrote', () => {
    const fx = JSON.parse(fs.readFileSync(path.join(HERE, 'fixtures/q4_0_mtp_fixture.json'), 'utf8'));
    const q8 = hex(fx.q8_0), want = hex(fx.q4_0);
    assert(q8.length === fx.blocks * 34 && want.length === fx.blocks * 18 && fx.blocks >= 50, `fixture sizes ${q8.length} ${want.length}`);
    const got = q8ToQ4(q8);
    assert(toHex(got) === toHex(want), `Q4_0 bytes differ at block ${[...Array(fx.blocks).keys()].find((b) => toHex(got.subarray(b * 18, b * 18 + 18)) !== toHex(want.subarray(b * 18, b * 18 + 18)))}`);
    // edge cases inside the fixture: an all zero block is d = 0 / -8 = -0 (f16 0x8000, as ggml writes it) and every nibble 8; on a |w| tie the
    // first weight sets the sign of d
    const zero = got.subarray(48 * 18, 49 * 18);
    assert(zero[0] === 0 && zero[1] === 0x80 && zero.subarray(2).every((b) => b === 0x88), `all zero block ${toHex(zero)}`);
    const dv = new DataView(got.buffer), d50 = ggufF16ToF32(dv.getUint16(50 * 18, true)), d51 = ggufF16ToF32(dv.getUint16(51 * 18, true));
    assert(d50 < 0 && d51 > 0, `tie: first weight +127 gives d < 0 (${d50}), first weight -127 gives d > 0 (${d51})`);
  });

  await check('Q4_0 dequant: the engine reads (q - 8) * d, within d / 2 of every unclamped input, and Q8_0 reads q * d', () => {
    const fx = JSON.parse(fs.readFileSync(path.join(HERE, 'fixtures/q4_0_mtp_fixture.json'), 'utf8'));
    const q8 = hex(fx.q8_0), q4 = hex(fx.q4_0), n = fx.blocks * 32;
    const x = q8Dequant(q8), x8 = dequantTensor(GGML.Q8_0, q8, n), y = dequantTensor(GGML.Q4_0, q4, n);
    assert(x.every((v, i) => v === x8[i]), 'Q8_0 dequant is q * d');
    const dv = new DataView(q4.buffer, q4.byteOffset);
    let worst = 0;
    for (let b = 0; b < fx.blocks; b++) {
      const d = ggufF16ToF32(dv.getUint16(b * 18, true));
      for (let j = 0; j < 32; j++) {
        const byte = q4[b * 18 + 2 + (j % 16)], q = j < 16 ? byte & 15 : byte >> 4;
        assert(y[b * 32 + j] === fr((q - 8) * d), `block ${b} weight ${j}: ${y[b * 32 + j]} vs ${(q - 8) * d}`);
        if (q < 15) { const err = Math.abs(y[b * 32 + j] - x[b * 32 + j]); worst = Math.max(worst, err / Math.max(Math.abs(d), 1e-30)); }
      }
    }
    assert(worst <= 0.5 + 2e-3, `worst unclamped error ${worst} d (f16 rounding of d allows a hair over 0.5)`);
  });

  await check('side-load header checks: accepts blk.{L}.* alone, refuses foreign tensors, nextn 2, a bundled trunk, a wrong depth and a hyperparameter mismatch', async () => {
    const side = await parseGguf(bytesSource(sideLoad(4, 'q8_0')));
    const r = checkMtpSideLoadFile(side);
    assert(r.arch === 'qwen35' && r.trunkLayers === 4 && r.prefix === 'blk.4.', JSON.stringify(r));
    const trunk = await parseGguf(bytesSource(trunkFile()));
    checkMtpSideLoadFits(side, trunk);
    const foreign = await parseGguf(bytesSource(sideLoad(4, 'q8_0', { extra: { name: 'blk.0.attn_norm.weight', ne: [hid], type: GGML.F32, data: f32Bytes(new Array(hid).fill(1)) } })));
    await throwsAsync(() => checkMtpSideLoadFile(foreign), /blk\.0\.attn_norm\.weight is not a tensor of the MTP layer blk\.4\./, 'foreign tensor');
    await throwsAsync(async () => checkMtpSideLoadFile(await parseGguf(bytesSource(sideLoad(4, 'q8_0', { nextn: 2, layersKey: 4 })))), /2 nextn/, 'nextn 2');
    await throwsAsync(async () => checkMtpSideLoadFits(side, await parseGguf(bytesSource(trunkFile(4, true)))), /already holds its own MTP layer/, 'bundled trunk');
    await throwsAsync(async () => checkMtpSideLoadFits(side, await parseGguf(bytesSource(trunkFile(8)))), /4 layer trunk, this trunk has 8 layers/, 'wrong depth');
    const wide = await parseGguf(bytesSource(sideLoad(4, 'q8_0', { hidden: 512 })));
    await throwsAsync(() => checkMtpSideLoadFits(wide, trunk), /qwen35\.embedding_length is 512 in the side-load and 256 in the trunk/, 'hyperparameter mismatch');
    const info = (await loadGgufMtpSideLoad(sideLoad(4, 'q4_0'))).info;
    assert(info.trunkLayers === 4 && info.quant === 'Q4_0' && info.quantTypes.Q4_0 === 8 && info.quantTypes.F32 === 7 && info.sourceName === 'tiny-mtp.gguf', JSON.stringify(info));
  });

  await check('side-load loader: Q8_0 layer byte equal to the bundled one, trunk unchanged, Q4_0 layer is the Q4_0 re-encoding, mtp drafter wired', async () => {
    const bundled = await loadGgufModel(trunkFile(4, true)), plain = await loadGgufModel(trunkFile(4));
    const A = mockEngine(bundled.cfg); await A.e.loadGgufWeights(bundled);
    const P0 = mockEngine(plain.cfg); await P0.e.loadGgufWeights(plain);
    const q8bytes = sideLoad(4, 'q8_0'), q8 = await loadGgufMtpSideLoad(q8bytes);
    const S8 = mockEngine(plain.cfg); await S8.e.loadGgufWeights(plain, q8);
    const trunkOf = (bufs: MockBuf[]) => bufs.filter((b) => /^(blk\.[0-3]\.|token_embd|output_norm|hadamard)/.test(b.label)).map((b) => `${b.label}:${toHex(b.data)}`).join('|');
    assert(trunkOf(S8.bufs) === trunkOf(P0.bufs) && trunkOf(P0.bufs).length > 0, 'trunk buffers identical to a plain load');
    const mtpOf = (bufs: MockBuf[]) => bufs.filter((b) => b.label.startsWith('blk.4.')).map((b) => `${b.label}:${toHex(b.data)}`).join('|');
    assert(mtpOf(S8.bufs) === mtpOf(A.bufs) && mtpOf(A.bufs).length > 0, 'Q8_0 side-load buffers byte equal to the bundled MTP layer');
    const m = S8.e.mtp;
    assert(m && m.gguf && S8.e.mtpDrafter && S8.e.mtpHead.source === 'gguf' && m.hot[0] === S8.e.head[0], 'drafter with the tied head');
    assert(S8.e.mtpHead.fileBytes === q8bytes.length, `fileBytes ${S8.e.mtpHead.fileBytes} vs ${q8bytes.length}`);
    // Q4_0: every matrix is the Q4_0 re-encoding of the bundled Q8_0 bytes in GPU layout; norms as stored
    const q4 = await loadGgufMtpSideLoad(sideLoad(4, 'q4_0'));
    const S4 = mockEngine(plain.cfg); await S4.e.loadGgufWeights(plain, q4);
    assert(trunkOf(S4.bufs) === trunkOf(P0.bufs), 'trunk unchanged with the Q4_0 side-load');
    const T = bundled.file.tensors;
    for (const name of ['nextn.eh_proj.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight']) {
      const t = T.get('blk.4.' + name)!, want = repackForGpu(GGML.Q4_0, q8ToQ4(await bundled.readRaw(t)));
      const b = S4.bufs.find((x) => x.label === 'blk.4.' + name)!;
      assert(b && toHex(b.data.subarray(0, want.length)) === toHex(want), `${name}: Q4_0 GPU bytes`);
    }
    const ent = S4.e.ggml.get(S4.e.mtp.fc[0]);
    assert(ent.kind === 'mat' && ent.m.type === GGML.Q4_0 && !ent.m.rot, 'eh_proj runs as an unrotated Q4_0 matrix');
    for (const nm of ['attn_norm.weight', 'nextn.enorm.weight', 'nextn.shared_head_norm.weight']) assert(S4.bufs.find((x) => x.label === 'blk.4.' + nm)!.data.every((v, i) => v === S8.bufs.find((x) => x.label === 'blk.4.' + nm)!.data[i]), `${nm} as stored`);
  });

  await check('engine wiring: loadGguf opens and checks the side-load before any weight upload; ggufMtp false skips it; a bundled trunk refuses it', () => {
    const src = fs.readFileSync(path.join(REPO, 'src/decoder/engine.ts'), 'utf8');
    const lg = src.slice(src.indexOf('  static async loadGguf('), src.indexOf('  /** Wall time of loadGguf'));
    assert(/opts\.ggufMtpSource !== undefined && opts\.ggufMtp !== false/.test(lg) && lg.indexOf('checkMtpSideLoadFits(side.file, model.file)') < lg.indexOf('e.loadGgufWeights(model, side)'), 'side-load checked before the upload');
    const lw = src.slice(src.indexOf('  private async loadGgufWeights('), src.indexOf('  private async loadGgufHybridLayers('));
    assert(/if \(loadMtp\) await this\.loadGgufMtp\(m,[^\n]*\n\s*else if \(side\)/.test(lw), 'a bundled layer wins; the side-load only loads when the trunk has none');
    assert(/had && from === m && had\.weightNames\.has\(name\)/.test(lw), 'the trunk\'s Hadamard list never applies to side-load tensors');
  });

  await check('planForkPacks: ragged lengths, aligned columns, cap, one-token and over-cap suffixes alone, tile classes, deterministic', () => {
    const lens = [29, 2, 23, 1, 300, 20, 7, 24];
    const p = planForkPacks([0, 1, 2, 3, 4, 5, 6, 7], lens, { cap: 64, align: 2, classOf: () => '' });
    assert(p.solo.join(',') === '3,4', `solo ${p.solo}`);
    for (const pk of p.packs) {
      assert(pk.T <= 64, `T ${pk.T}`);
      for (const [k, it] of pk.items.entries()) {
        assert(it.col % 2 === 0 && it.n === lens[it.stream], `stream ${it.stream} col ${it.col}`);
        if (k) assert(it.col >= pk.items[k - 1].col + pk.items[k - 1].n, 'columns do not overlap');
      }
      assert(pk.T === pk.items[pk.items.length - 1].col + pk.items[pk.items.length - 1].n, 'T ends at the last item');
    }
    assert(p.packs.flatMap((x) => x.items.map((i) => i.stream)).sort().join(',') === '0,1,2,5,6,7', 'every packable stream exactly once');
    assert(JSON.stringify(planForkPacks([0, 1, 2, 3, 4, 5, 6, 7], lens, { cap: 64, align: 2, classOf: () => '' })) === JSON.stringify(p), 'deterministic');
    const live = planForkPacks([0, 1, 2, 3, 4, 5, 6, 7], LIVE_SUFFIX, { cap: 256, align: 1, classOf: () => '' });
    assert(live.packs.length === 1 && live.packs[0].T === 180 && live.solo.length === 0, `the 8 live suffixes are one 180 column pass: ${JSON.stringify(live.packs.map((x) => x.T))}`);
    // forkTile 'solo': one class per pass (a 40 token suffix takes the 64 token tile, the rest the 32 token tile)
    const cls = planForkPacks([0, 1, 2, 3], [20, 40, 25, 2], { cap: 256, align: 1, classOf: (n) => `${n <= 32 ? 's' : 'l'}${n <= 4 ? 4 : 8}` });
    assert(cls.packs.map((x) => `${x.cls}:${x.items.map((i) => i.stream).join('+')}`).join(' ') === 's8:0+2 l8:1 s4:3', JSON.stringify(cls.packs));
  });

  await check('forkColumnAlign: the 4B needs no padding column, the 2B one every other column (its 32,896 B DeltaNet projection row)', () => {
    const al = (c: ModelConfig) => { const Hh = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? Hh, qd = c.heads * c.headDim; return forkColumnAlign([deltaProjStride(Hh, Hk) * 4, a256QkvRows(c.heads, c.kvHeads) * 4, Hh * 128 * 2, qd * 2, qd * 4], 256); };
    assert(al(B4) === 1 && al(M2B) === 2, `4B ${al(B4)}, 2B ${al(M2B)}`);
    assert(forkColumnAlign([12], 256) === 64 && forkColumnAlign([256, 512], 256) === 1, 'gcd arithmetic');
  });

  for (const [name, c] of [['2B', M2B], ['4B', B4]] as const) {
    await check(`encodeForkPack replay, ${name}, N = 8, live suffix lengths, 1401 token prefix: aligned in-bounds floor bindings, own slots only, live state read only`, () => {
      const lens = LIVE_SUFFIX.slice(0, 8), P = 1401;
      const r = replayForkPack(c, lens, P);
      assert(r.fp.packs.length === 1 && r.fp.solo.length === 0, 'one pass for the eight suffixes');
      const floor = WEBGPU_FLOOR_LIMITS.maxStorageBufferBindingSize;
      for (const { pipe, i, b } of r.binds) {
        if (b && 'buffer' in b) {
          assert(b.offset % 256 === 0, `${pipe} binding ${i} on ${b.buffer.label}: offset ${b.offset} not 256 aligned`);
          assert(b.offset + b.size <= b.buffer.size, `${pipe} binding ${i} on ${b.buffer.label}: [${b.offset}, ${b.offset + b.size}) outside ${b.buffer.size}`);
          assert(b.size <= floor, `${pipe} binding ${i}: ${b.size} B over the floor binding`);
        }
        const buf = b && 'buffer' in b ? b.buffer : b;
        if (r.live.has(buf)) assert(/^delta-prep$/.test(pipe) && i === 1, `live state bound by ${pipe} at ${i} (only the prep kernel's conv ring input may read it)`);
      }
      for (const cp of r.copies) {
        assert(!r.live.has(cp.dst), `a copy writes the live ${cp.dst.label}`);
        assert(cp.so % 4 === 0 && cp.dO % 4 === 0 && cp.n % 4 === 0 && cp.so + cp.n <= cp.src.size && cp.dO + cp.n <= cp.dst.size, `copy ${cp.src.label} -> ${cp.dst.label} bounds`);
      }
      // every slot's state: its own DeltaNet state and conv ring, and K / V rows written by the prologue at slot offset s * kvHeads * ctx * 512
      const kvSlot = c.kvHeads * r.ss.ctx * c.headDim * 2;
      for (let s = 0; s < 8; s++) {
        assert(r.binds.some((x) => x.pipe === 'delta-rec' && x.i === 2 && x.b.buffer === r.ss.S[0] && x.b.offset === s * r.state && x.b.size === r.state), `slot ${s} DeltaNet state`);
        assert(r.binds.some((x) => x.pipe === 'delta-prep' && x.i === 3 && x.b.buffer === r.ss.ring[0][0] && x.b.offset === s * r.conv), `slot ${s} conv ring`);
        assert(r.binds.some((x) => x.pipe === 'a256-prologue' && x.i === 3 && x.b.buffer === r.ss.K[0] && x.b.offset === s * kvSlot), `slot ${s} K rows`);
        assert(r.copies.filter((cp) => cp.dst === r.ss.K[0] && cp.dO >= s * kvSlot && cp.dO < (s + 1) * kvSlot).every((cp) => cp.n === P * 512) && r.copies.some((cp) => cp.dst === r.ss.K[0] && cp.dO === s * kvSlot), `slot ${s}: prefix rows 0..P-1 copied`);
        assert(r.copies.some((cp) => cp.dst === r.ss.first && cp.dO === s * 4 && cp.src === r.B.ids), `slot ${s}: first token`);
      }
      // the solo prefill's kernels and nothing else (no new WGSL: device-floor's sweep covers every one of them)
      assert([...new Set(r.binds.map((x) => x.pipe))].sort().join(',') === 'a256-decode-u4,a256-merge,a256-prefill-bq8,a256-prologue,delta-gnorm,delta-prep,delta-rec', [...new Set(r.binds.map((x) => x.pipe))].join(','));
    });
  }

  await check('generateMany wiring: packs first (they only read the live prefix), then the Wave 1 per-stream fork for the rest; metrics and options', () => {
    const src = fs.readFileSync(path.join(REPO, 'src/decoder/engine.ts'), 'utf8');
    const gm = src.slice(src.indexOf('  async generateMany('), src.indexOf('  /** The prompts generateFields builds'));
    assert(gm.indexOf('for (const pk of fp.packs)') < gm.indexOf("label: 'gm-fork-save'") && /for \(const s of fp\.solo\)/.test(gm), 'packs before the per-stream fork');
    assert(/o\.batchFork !== false/.test(gm) && /o\.forkTile === 'solo'/.test(gm), 'batchFork default on, forkTile solo opt-in');
    const ep = src.slice(src.indexOf('  private encodeForkPack('), src.indexOf('  /**\n   * Record one batched decode step'));
    assert(!/L\.S,|L\.k,|L\.v,/.test(ep.replace(/enc\.copyBufferToBuffer\(L\.[kvS][^\n]*/g, '')), 'live S / K / V only as copy sources');
    assert(/finally \{ this\.forkTiles = null; \}/.test(ep), 'forkTiles always cleared');
  });

  // ---------------------------------------------------------------------------------------------- committed receipts (when present)
  const R = (n: string) => { const f = path.join(REPO, 'research/receipts', n); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, 'utf8')) : null; };
  const side = R('v040_wave2_mtp_sideload_4b_m1.json');
  if (side) await check('receipt: MTP side-load (Q8_0 and Q4_0) on the PTQ1_0 trunk, every run SHA-256 equal to the plain trunk, 0 errors', () => {
    assert(!side.failure && side.errorsTotal.device === 0 && side.errorsTotal.console === 0 && side.errorsTotal.page === 0 && side.errorsTotal.wasmCalls === 0, JSON.stringify(side.errorsTotal));
    assert(side.ab.overall.allExact && !side.ab.overall.anyGated && side.lora.overall.allExact && side.floor.q8.exact && side.floor.q4.exact && side.floor.q8.drafted && side.floor.q4.drafted, 'exactness');
    assert(side.files.mtpQ8.bytes === 128178368 && side.files.mtpQ4.bytes === 67885248 && side.files.b4.bytes === 949549920, 'file sizes');
    assert(side.engines.q8.side.quant === 'Q8_0' && side.engines.q4.side.quant === 'Q4_0' && side.engines.q4.side.trunkLayers === 32, 'side-load info');
  });
  const all = fs.existsSync(path.join(REPO, 'research/receipts')) ? fs.readdirSync(path.join(REPO, 'research/receipts')).filter((n) => /^v040_wave2_.*_m1\.json$/.test(n)) : [];
  if (all.length) await check(`receipt: no llama-server at the start or end of any of the ${all.length} Chrome runs`, () => {
    for (const n of all) { const j = R(n); assert(j.hostStart.llamaServer.length === 0 && j.hostEnd.llamaServer.length === 0, `${n}: ${JSON.stringify([j.hostStart.llamaServer, j.hostEnd.llamaServer])}`); }
  });
  const port = R('v040_wave2_mtp_sideload_portable_4b_m1.json');
  if (port) await check('receipt: both side-loads on both portable tiers load, decode plain under drafter mtp and equal the fast tier, 0 errors', () => {
    assert(!port.failure && port.errorsTotal.device === 0 && port.errorsTotal.console === 0 && port.errorsTotal.page === 0 && port.errorsTotal.wasmCalls === 0, JSON.stringify(port.errorsTotal));
    assert(Object.keys(port.portable).sort().join(',') === 'portable-wg-f16/q4,portable-wg-f16/q8,portable-wg-f32/q4,portable-wg-f32/q8' && port.portableAllExact && port.portableAllPlain, 'portable');
    assert(port.portable['portable-wg-f32/q4'].side.quant === 'Q4_0' && port.portable['portable-wg-f32/q4'].tier.tier === 'portable-wg-f32', 'portable Q4_0 side-load');
  });
  for (const n of ['v040_wave2_fork_2b_m1.json', 'v040_wave2_fork_4b_m1.json']) {
    const f = R(n);
    if (f) await check(`receipt: ${n}, every batched fork stream equals its solo run in every round, ragged 8 / 8, 0 errors`, () => {
      assert(!f.failure && f.errorsTotal.device === 0 && f.errorsTotal.console === 0 && f.errorsTotal.page === 0 && f.errorsTotal.wasmCalls === 0, JSON.stringify(f.errorsTotal));
      for (const N of ['2', '4', '8']) assert(f.byN[N].exactNewAllRounds && f.byN[N].exactOldAllRounds && f.byN[N].forkPacks === 1 && f.byN[N].forkSoloStreams === 0, `N=${N}`);
      assert(f.ragged.exactCount === '8/8', 'ragged');
    });
  }
  const mix = R('v040_wave2_fork_mixed_lora_4b_m1.json');
  if (mix) await check('receipt: mixed Base / Apply / DOM-PI batches exact with the batched fork', () => {
    assert(!mix.failure && mix.errorsTotal.device === 0 && mix.errorsTotal.wasmCalls === 0 && mix.sets.three.exactNewAllRounds && mix.sets.six.exactNewAllRounds && mix.sets.six.forkPacks === 3, 'mixed');
  });
  const flo = R('v040_wave2_fork_floor_m1.json');
  if (flo) await check('receipt: FLOOR=1 batched fork exact (natural and solo tiles), 4B N = 4 and 2B N = 8', () => {
    assert(!flo.failure && flo.errorsTotal.device === 0 && flo.b4.exactNatural && flo.b4.exactSoloTiles && flo.b4.exactOff && flo.m2b.exactNatural && flo.m2b.exactSoloTiles && flo.m2b.exactOff, 'floor');
    assert(flo.b4.tier.deviceLimits === 'floor' && Number(flo.b4.tier.maxBinding) === 134217728 && Number(flo.m2b.tier.maxBinding) === 134217728, 'floor limits');
  });
  const e2e = R('v040_wave2_e2e_apply_4b_m1.json');
  if (e2e) await check('receipt: end-to-end Apply generateFields, 6 / 6 field streams exact, the same valid object in every round', () => {
    assert(!e2e.failure && e2e.errorsTotal.device === 0 && e2e.fieldStreamExactCount === '6/6' && e2e.sameObject && e2e.rounds.every((r: any) => r.new.valid && r.old.valid), 'e2e');
  });

  console.log(`\nv040-wave2: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
