// SPDX-License-Identifier: Apache-2.0
// Offline verification of the PTQ1_0 (type 143) lossless repack into the PQ2_0 GPU block.
//   1. the digit trick of one byte (5 trits, ggml TQ1_0 / PTQ1_0): all 243 base-3 values round trip through an independent encoder;
//   2. a PTQ1_0 block encoded from known trits by an independent packer (the layout recovered from the Bonsai-2 4B files: 16 + 8 bytes of 5 trits, 2 bytes of 4 trits,
//      f16 d in bytes 26..27) decodes to exactly trit * d on the CPU, and repackForGpu emits the 36 B PQ2_0 block: d @0, zero pad @2..3, trit + 1 codes @4, 4 per byte;
//   3. every ordinary and extreme f16 scale is carried bit for bit, and a tensor that is not a whole number of blocks is rejected;
//   4. when the Ternary-Bonsai-2-4B PTQ1_0 / PQ2_0 pair is on disk (BONSAI4B_DIR, or the default path), a sample of real tensors repacks to bytes identical to the
//      PQ2_0 twin's GPU bytes (the full 201 of 201 gate is scripts/verify-ptq1-repack.mjs).
import fs from 'node:fs';
import crypto from 'node:crypto';
import { GGML, parseGguf, type ByteSource } from '../../src/decoder/gguf/reader';
import { dequantTensor, repackForGpu, GPU_QUANTS, f32ToF16 } from '../../src/decoder/gguf/dequant';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
function lcg(seed: number): () => number { let s = seed >>> 0; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }

/** gguf-py TQ1_0.quantize_blocks: digits (0..2 = trit + 1, most significant first) -> one byte, ceil(value * 256 / 243). */
const POW = [81, 27, 9, 3, 1];
function encodeByte(digits: number[]): number {
  // fewer than 5 digits are the leading ones (weights 81, 27, ...), like the qh bytes of TQ1_0
  let v = 0; digits.forEach((dg, k) => { v += dg * POW[k]; });
  return Math.floor((v * 256 + 242) / 243);
}
/** Independent PTQ1_0 packer from 128 codes (trit + 1) and a scale. */
function encodeBlock(codes: number[], h: number): Uint8Array {
  const b = new Uint8Array(28);
  for (let c = 0; c < 16; c++) b[c] = encodeByte([0, 1, 2, 3, 4].map((k) => codes[16 * k + c]));
  for (let c = 0; c < 8; c++) b[16 + c] = encodeByte([0, 1, 2, 3, 4].map((k) => codes[80 + 8 * k + c]));
  for (let c = 0; c < 2; c++) b[24 + c] = encodeByte([0, 1, 2, 3].map((k) => codes[120 + 2 * k + c]));
  b[26] = h & 255; b[27] = h >> 8;
  return b;
}
const h16 = (v: number) => f32ToF16(v);

export async function main(): Promise<number> {
await check('one byte holds 5 trits: all 243 values decode through ((b * 3^k) & 255) * 3 >> 8 (the TQ1_0 trick)', () => {
  for (let v = 0; v < 243; v++) {
    const digits = [81, 27, 9, 3, 1].map((p) => Math.floor(v / p) % 3);
    const b = encodeByte(digits);
    assert(b >= 0 && b < 256, 'byte range');
    // decode with a 1 trit block placed at weight 0..4 of a PTQ1_0 block: byte 0 holds weights 0, 16, 32, 48, 64
    const codes = new Array(128).fill(1); [0, 16, 32, 48, 64].forEach((i, k) => { codes[i] = digits[k]; });
    const blk = encodeBlock(codes, h16(1));
    const y = dequantTensor(GGML.PTQ1_0, blk, 128);
    [0, 16, 32, 48, 64].forEach((i, k) => assert(y[i] === digits[k] - 1, `value ${v} digit ${k}`));
  }
});

await check('PTQ1_0 block decodes to trit * d and repacks to the PQ2_0 GPU block (d, zero pad, trit + 1 codes, 4 per byte, lowest bits first)', () => {
  const r = lcg(7);
  for (let t = 0; t < 400; t++) {
    const codes = Array.from({ length: 128 }, () => Math.floor(r() * 3));
    const h = [h16(0.0123), h16(-0.5), 0x0001, 0x7bff, 0x8000][t % 5];
    const blk = encodeBlock(codes, h);
    const y = dequantTensor(GGML.PTQ1_0, blk, 128), gpu = repackForGpu(GGML.PTQ1_0, blk);
    const dv = dequantTensor(GGML.F16, new Uint8Array([h & 255, h >> 8]), 1)[0];
    for (let i = 0; i < 128; i++) assert(Object.is(y[i], Math.fround((codes[i] - 1) * dv)), `weight ${i} of block ${t}`);
    assert(gpu.length === 36, 'GPU block is 36 B');
    assert(gpu[0] === (h & 255) && gpu[1] === (h >> 8) && gpu[2] === 0 && gpu[3] === 0, `d / pad of block ${t}`);
    for (let i = 0; i < 128; i++) assert(((gpu[4 + (i >> 2)] >> (2 * (i & 3))) & 3) === codes[i], `code ${i} of block ${t}`);
  }
});

await check('many blocks: repackForGpu(143) equals the PQ2_0 GPU bytes built from the same weights, tensor length and shape rules hold', () => {
  const r = lcg(11), NB = 2500, codes: number[][] = [], src = new Uint8Array(NB * 28), twin = new Uint8Array(NB * 34);
  for (let b = 0; b < NB; b++) {
    const c = Array.from({ length: 128 }, () => Math.floor(r() * 3)); codes.push(c);
    const h = h16((r() - 0.5) * 0.2), e = encodeBlock(c, h);
    src.set(e, b * 28);
    // the PQ2_0 file block of the same weights: d, then 32 bytes of 4 codes each
    twin[b * 34] = h & 255; twin[b * 34 + 1] = h >> 8;
    for (let j = 0; j < 32; j++) twin[b * 34 + 2 + j] = c[4 * j] | (c[4 * j + 1] << 2) | (c[4 * j + 2] << 4) | (c[4 * j + 3] << 6);
  }
  const a = repackForGpu(GGML.PTQ1_0, src), p = repackForGpu(GGML.PQ2_0, twin);
  assert(a.length === p.length && a.length === NB * GPU_QUANTS[GGML.PTQ1_0].gpuWords * 4, 'lengths');
  assert(Buffer.compare(Buffer.from(a), Buffer.from(p)) === 0, 'PTQ1_0 repack differs from the PQ2_0 GPU bytes');
  let threw = false; try { repackForGpu(GGML.PTQ1_0, new Uint8Array(29)); } catch { threw = true; } assert(threw, 'a partial block is rejected');
});

const DIR = process.env.BONSAI4B_DIR ?? '/Users/kuldeepsingh/MyProjects/JobApplicationTracker/JobTracker-new/browser-extension/scripts/litert-experiment/.local/bonsai2/Ternary-Bonsai-2-4B-gguf';
const FA = `${DIR}/Ternary-Bonsai-2-4B-PTQ1_0.gguf`, FB = `${DIR}/Ternary-Bonsai-2-4B-PQ2_0.gguf`;
const real = fs.existsSync(FA) && fs.existsSync(FB);
await check(real ? 'real Ternary-Bonsai-2-4B tensors: PTQ1_0 repack equals the PQ2_0 twin (sample of tensors, all weights of each)' : 'real 4B pair (skipped: files not found, set BONSAI4B_DIR)', async () => {
  if (!real) return;
  const open = (f: string) => { const fd = fs.openSync(f, 'r'), size = fs.fstatSync(fd).size; const read = (o: number, n: number) => { const b = Buffer.alloc(Math.min(n, size - o)); fs.readSync(fd, b, 0, b.length, o); return b; }; const src: ByteSource = { label: f, size, read: async (o, n) => new Uint8Array(read(o, n)) }; return { read, src }; };
  const a = open(FA), b = open(FB), ga = await parseGguf(a.src), gb = await parseGguf(b.src);
  const names = [...ga.tensors.values()].filter((t) => t.type === GGML.PTQ1_0).sort((x, y) => x.byteLength - y.byteLength);
  const pick = [...names.slice(0, 6), names[Math.floor(names.length / 2)], ...names.filter((t) => /blk\.0\.ffn_up|blk\.0\.attn_qkv|output|token_embd/.test(t.name)).slice(0, 2)].filter((t, i, arr) => t.byteLength < 120e6 && arr.indexOf(t) === i);
  assert(pick.length >= 6, 'sample size');
  for (const ta of pick) {
    const tb = gb.tensors.get(ta.name)!;
    assert(tb && tb.type === GGML.PQ2_0, `${ta.name} twin`);
    const x = repackForGpu(GGML.PTQ1_0, new Uint8Array(a.read(ta.absOffset, ta.byteLength))), y = repackForGpu(GGML.PQ2_0, new Uint8Array(b.read(tb.absOffset, tb.byteLength)));
    const sx = crypto.createHash('sha256').update(x).digest('hex'), sy = crypto.createHash('sha256').update(y).digest('hex');
    assert(x.length === y.length && sx === sy, `${ta.name}: GPU bytes differ (${sx.slice(0, 12)} vs ${sy.slice(0, 12)})`);
  }
  console.log(`       ${pick.length} real tensors identical`);
});

  console.log(`\nptq1-repack: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
