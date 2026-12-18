// SPDX-License-Identifier: Apache-2.0
// Offline verification of the Ternary-Bonsai-2 (Qwen3.5 hybrid + blockwise Hadamard + Q2_0) support:
//   1. GGML_TYPE_Q2_0 (id 42, g64, 18 B) against an independent restatement of ggml-quants.c, PQ2_0 (142, g128, 34 B) geometry, the GPU repack;
//   2. the normalized Walsh-Hadamard transform: orthonormal, equal to the explicit +-1/sqrt(N) matrix, and the folded identity W x == (W D H)(H D x);
//   3. the GDN value head regrouping index and the prism.hadamard.* metadata parser with the llama.cpp validation errors;
//   4. DeltaNet with fewer key heads than value heads (Qwen3.5-4B: 16 / 32): layouts, and the three CPU recurrences agree;
//   5. kernel text per tier (no subgroup op on the workgroup tiers, no f16 on portable-wg-f32, workgroup memory <= 16,384 B);
//   6. the Q2 fast GEMV is picked for the shapes it serves.
import {
  GGML, GGML_TYPES, GPU_QUANTS, dequantTensor, repackForGpu, ggufF32ToF16, ggufF16ToF32, randomBlocks, readHadamardMeta, whtBlocksInPlace, hadamardForwardRef, hadamardInverseRef,
  gdnPermSource, hadamardWgsl, signOffset,
} from '../../src/decoder';
import { deltaConvCh, deltaProjStride, deltaForwardRef, deltaNewState, deltaTestWeights, deltaTestProj } from '../../src/decoder/kernels/deltanet';
import { ggmlGemvWgsl, ggmlGemvName, ggmlGemvRowTile, q2FastEligible, q2McEligible, typeFns } from '../../src/decoder/gguf/wgsl';
import { ggmlGemmWgsl, ggmlGemmSharedBytes } from '../../src/decoder/gguf/gemm';
import type { GgufValue } from '../../src/decoder';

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
const h16 = (v: number) => { const h = ggufF32ToF16(v); return [h & 255, h >> 8]; };
const close = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b));
function lcg(seed: number): () => number { let s = seed >>> 0; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }

/** Independent restatement of ggml-quants.c dequantize_row_q2_0: a loop over bytes and 2-bit fields, weight = (code - 1) * d. */
function refDequantQ2_0(b: Uint8Array, nBlocks: number): Float32Array {
  const y = new Float32Array(nBlocks * 64);
  for (let i = 0; i < nBlocks; i++) {
    const d = ggufF16ToF32(b[i * 18] | (b[i * 18 + 1] << 8));
    for (let byte = 0; byte < 16; byte++) for (let f = 0; f < 4; f++) y[i * 64 + byte * 4 + f] = (((b[i * 18 + 2 + byte] >> (2 * f)) & 3) - 1) * d;
  }
  return y;
}

export async function main(): Promise<number> {
await check('Q2_0 geometry: id 42, 64 weights, 18 B file, 20 B GPU', () => {
  assert(GGML.Q2_0 === 42 && GGML.PQ2_0 === 142 && GGML.PTQ1_0 === 143, 'type ids');
  assert(GGML_TYPES[42].blockSize === 64 && GGML_TYPES[42].typeSize === 18, 'reader table Q2_0');
  assert(GGML_TYPES[142].blockSize === 128 && GGML_TYPES[142].typeSize === 34, 'reader table PQ2_0');
  assert(GPU_QUANTS[GGML.Q2_0].gpuWords === 5 && GPU_QUANTS[GGML.PQ2_0].gpuWords === 9, 'gpu words');
});

await check('Q2_0 dequant: codes 00 01 10 11 are -d 0 +d +2d, low bits first', () => {
  const b = new Uint8Array(18); b.set(h16(0.5), 0);
  b[2] = 0b11100100; // codes 0,1,2,3 -> -d, 0, +d, +2d
  b[3] = 0b00000010; // first field is code 2
  const w = dequantTensor(GGML.Q2_0, b, 64);
  assert(w[0] === -0.5 && w[1] === 0 && w[2] === 0.5 && w[3] === 1.0, 'first byte ' + Array.from(w.subarray(0, 4)).join());
  assert(w[4] === 0.5 && w[5] === -0.5, 'second byte');
  const rnd = randomBlocks(GGML.Q2_0, 64 * 9, 5);
  const got = dequantTensor(GGML.Q2_0, rnd, 64 * 9), want = refDequantQ2_0(rnd, 9);
  for (let i = 0; i < got.length; i++) assert(got[i] === want[i], 'random block mismatch at ' + i);
});

await check('PQ2_0 is the same codec at group 128', () => {
  const raw = randomBlocks(GGML.PQ2_0, 128 * 3, 9);
  assert(raw.length === 3 * 34, 'bytes');
  const w = dequantTensor(GGML.PQ2_0, raw, 128 * 3);
  const d = ggufF16ToF32(raw[34] | (raw[35] << 8));
  for (let j = 0; j < 128; j++) assert(w[128 + j] === (((raw[34 + 2 + (j >> 2)] >> ((j & 3) * 2)) & 3) - 1) * d, 'pq2_0 weight ' + j);
});

await check('Q2_0 repack puts the f16 scale in word 0 and the 16 code bytes in words 1..4 (18 -> 20 B)', () => {
  const raw = randomBlocks(GGML.Q2_0, 64 * 4, 3), g = repackForGpu(GGML.Q2_0, raw);
  assert(g.length === 4 * 20, 'padded size ' + g.length);
  for (let b = 0; b < 4; b++) {
    assert(g[b * 20] === raw[b * 18] && g[b * 20 + 1] === raw[b * 18 + 1] && g[b * 20 + 2] === 0 && g[b * 20 + 3] === 0, 'scale then two pad bytes');
    for (let i = 0; i < 16; i++) assert(g[b * 20 + 4 + i] === raw[b * 18 + 2 + i], 'codes');
  }
});

await check('WHT is orthonormal (applied twice it is the identity) and matches the explicit matrix', () => {
  for (const N of [8, 64, 512]) {
    const r = lcg(N), x = Float32Array.from({ length: 2 * N }, () => r() - 0.5), y = x.slice();
    whtBlocksInPlace(y, N);
    let nx = 0, ny = 0; for (let i = 0; i < x.length; i++) { nx += x[i] * x[i]; ny += y[i] * y[i]; }
    assert(close(nx, ny, 1e-5), `norm ${N}`);
    for (let c = 0; c < 2; c++) for (const row of [0, 1, 5, N - 1]) {
      let a = 0; for (let k = 0; k < N; k++) { let pc = row & k, par = 0; while (pc) { par ^= pc & 1; pc >>= 1; } a += (par ? -1 : 1) * x[c * N + k]; }
      assert(close(a / Math.sqrt(N), y[c * N + row], 1e-5), `explicit matrix N=${N} row ${row}`);
    }
    whtBlocksInPlace(y, N);
    for (let i = 0; i < x.length; i++) assert(close(x[i], y[i], 1e-5), 'involution');
  }
});

await check('Folded weights: W x == (W D H)(H D x) and the latent embedding row inverts', () => {
  const N = 16, R = 5, r = lcg(21);
  const D = Float32Array.from({ length: N }, () => (r() < 0.5 ? -1 : 1)), W = Float32Array.from({ length: R * N }, () => r() - 0.5), x = Float32Array.from({ length: N }, () => r() - 0.5);
  const Wf = new Float32Array(R * N);
  for (let i = 0; i < R; i++) { const row = W.slice(i * N, (i + 1) * N); for (let k = 0; k < N; k++) row[k] *= D[k]; whtBlocksInPlace(row, N); Wf.set(row, i * N); }
  const xr = hadamardForwardRef(x, N, D);
  for (let i = 0; i < R; i++) { let a = 0, b = 0; for (let k = 0; k < N; k++) { a += W[i * N + k] * x[k]; b += Wf[i * N + k] * xr[k]; } assert(close(a, b, 1e-5), 'row ' + i); }
  // embedding: the stored latent row z = H(D e); the lookup returns D (H z) == e
  const z = hadamardForwardRef(x, N, D), back = hadamardInverseRef(z, N, D);
  for (let k = 0; k < N; k++) assert(close(back[k], x[k], 1e-5), 'inverse ' + k);
});

await check('GDN regroup index: grouped (h, r, k) reads tiled h + hd * (k + nk * r), a bijection', () => {
  const p = { hd: 128, nk: 16, rep: 2 }, n = p.hd * p.nk * p.rep, seen = new Uint8Array(n);
  for (let i = 0; i < n; i++) seen[gdnPermSource(p, i)]++;
  assert(seen.every((v) => v === 1), 'bijection');
  const h = 3, rr = 1, k = 9;
  assert(gdnPermSource(p, h + p.hd * (rr + p.rep * k)) === h + p.hd * (k + p.nk * rr), 'index');
});

const kvOk = (): Map<string, GgufValue> => new Map<string, GgufValue>([
  ['prism.hadamard.version', 2], ['prism.hadamard.tied_output', true], ['prism.hadamard.block_size', 8], ['prism.hadamard.transform', 'normalized-sylvester-walsh-hadamard'],
  ['prism.hadamard.axis', 'input-last-dimension'], ['prism.hadamard.sign_mode', 'explicit'], ['prism.hadamard.sign_widths', [8, 16]],
  ['prism.hadamard.sign_values', [...Array(24)].map((_, i) => (i % 3 ? 1 : -1))], ['prism.hadamard.weight_names', ['blk.0.ffn_down.weight']],
  ['prism.hadamard.inverse_weight_names', ['token_embd.weight']], ['prism.hadamard.gdn_v_grouped', true],
] as [string, GgufValue][]);
await check('prism.hadamard.* parses; token_embd joins the folded set; sign vectors are located by width', () => {
  assert(readHadamardMeta(new Map()) === null, 'plain GGUF has no metadata');
  const m = readHadamardMeta(kvOk())!;
  assert(m.version === 2 && m.blockSize === 8 && m.tiedOutput && m.gdnVGrouped, 'fields');
  assert(m.weightNames.has('token_embd.weight') && m.weightNames.has('blk.0.ffn_down.weight'), 'weight set');
  assert(signOffset(m, 8) === 0 && signOffset(m, 16) === 8 && 'sign offsets');
  let threw = false; try { signOffset(m, 32); } catch { threw = true; }
  assert(threw, 'a width without a vector is an error');
});
await check('prism.hadamard.* validation rejects what llama.cpp rejects', () => {
  const bad = (mut: (k: Map<string, GgufValue>) => void, re: RegExp) => { const k = kvOk(); mut(k); let msg = ''; try { readHadamardMeta(k); } catch (e) { msg = String(e); } assert(re.test(msg), `expected ${re}, got '${msg}'`); };
  bad((k) => k.set('prism.hadamard.version', 3), /version/);
  bad((k) => k.set('prism.hadamard.tied_output', false), /tied_output/);
  bad((k) => k.set('prism.hadamard.block_size', 6), /block_size/);
  bad((k) => k.set('prism.hadamard.block_size', 8192), /block_size/);
  bad((k) => k.set('prism.hadamard.transform', 'dct'), /transform/);
  bad((k) => k.set('prism.hadamard.axis', 'output'), /axis/);
  bad((k) => k.set('prism.hadamard.sign_values', [...Array(24)].map(() => 2)), /sign/);
  bad((k) => k.set('prism.hadamard.sign_widths', [8, 8]), /sign/);
  bad((k) => k.set('prism.hadamard.inverse_weight_names', ['output.weight']), /inverse/);
});

await check('DeltaNet with 16 key heads and 32 value heads: layouts', () => {
  assert(deltaConvCh(32, 16) === 8192 && deltaProjStride(32, 16) === 12352, `Qwen3.5-4B ${deltaConvCh(32, 16)} ${deltaProjStride(32, 16)}`);
  assert(deltaConvCh(8) === 3 * 8 * 128 && deltaProjStride(8) === 4 * 8 * 128 + 16, 'equal heads unchanged');
});
await check('DeltaNet Hk < Hv: seq, chunk32 and chunk64 recurrences agree; value head h reads key head h % Hk', () => {
  const H = 4, Hk = 2, T = 70, W = deltaTestWeights(H, 7, Hk), proj = deltaTestProj(T, H, 11, Hk);
  const a = deltaNewState(H, Hk), b = deltaNewState(H, Hk), c = deltaNewState(H, Hk);
  const o0 = deltaForwardRef(proj, T, H, W, a, 'seq', Hk), o1 = deltaForwardRef(proj, T, H, W, b, 'chunk32', Hk), o2 = deltaForwardRef(proj, T, H, W, c, 'chunk64', Hk);
  let m1 = 0, m2 = 0, mx = 0; for (let i = 0; i < o0.length; i++) { m1 = Math.max(m1, Math.abs(o0[i] - o1[i])); m2 = Math.max(m2, Math.abs(o0[i] - o2[i])); mx = Math.max(mx, Math.abs(o0[i])); assert(Number.isFinite(o0[i]), 'finite'); }
  assert(mx > 0 && m1 <= 1e-4 * Math.max(1, mx) && m2 <= 1e-4 * Math.max(1, mx), `chunk drift ${m1} ${m2} max ${mx}`);
  assert(a.conv.length === 3 * deltaConvCh(H, Hk), 'conv ring is native width');
  // value heads 0 and 2 share key head 0: swapping the key head's q/k input changes both, a distinct key head 1 only touches heads 1 and 3
  const a2 = deltaNewState(H, Hk), p2 = proj.slice(); for (let t = 0; t < T; t++) for (let i = 0; i < 128; i++) p2[t * deltaProjStride(H, Hk) + i] *= -3; // q of key head 0
  const o3 = deltaForwardRef(p2, T, H, W, a2, 'seq', Hk);
  const headDiff = (h: number) => { let d = 0; for (let t = 0; t < T; t++) for (let i = 0; i < 128; i++) d = Math.max(d, Math.abs(o3[t * H * 128 + h * 128 + i] - o0[t * H * 128 + h * 128 + i])); return d; };
  assert(headDiff(0) > 1e-6 && headDiff(2) > 1e-6, 'heads 0 and 2 depend on key head 0');
  assert(headDiff(1) === 0 && headDiff(3) === 0, 'heads 1 and 3 do not');
});

const TIERS = [
  { name: 'fast-sg32-f16', xf16: true, reduce: 'subgroup' as const },
  { name: 'portable-wg-f16', xf16: true, reduce: 'workgroup' as const },
  { name: 'portable-wg-f32', xf16: false, reduce: 'workgroup' as const },
];
await check('Q2_0 / PQ2_0 kernels per tier: zero subgroup ops off the fast tier, zero f16 on portable-wg-f32, workgroup memory <= 16,384 B', () => {
  for (const type of [GGML.Q2_0, GGML.PQ2_0]) for (const t of TIERS) for (const C of [1, 4]) for (const mode of ['store', 'add', 'swiglu'] as const) {
    const w = ggmlGemvWgsl({ type, C, mode, xf16: t.xf16, out16: mode === 'swiglu' && t.xf16, reduce: t.reduce });
    const tag = `${GPU_QUANTS[type].name} ${t.name} C=${C} ${mode}`;
    if (t.reduce === 'workgroup') assert(!hasSubgroup(w), 'subgroup in ' + tag);
    if (!t.xf16) assert(!hasF16(w), 'f16 in ' + tag);
    assert(workgroupBytes(w) <= 16384, `workgroup ${workgroupBytes(w)} B in ${tag}`);
    if (C === 1 || mode === 'swiglu') assert(w.length > 0, 'text');
  }
  for (const type of [GGML.Q2_0, GGML.PQ2_0]) for (const t of TIERS) for (const mode of ['store', 'add', 'swiglu'] as const) {
    const w = ggmlGemmWgsl({ type, mode, xf16: t.xf16, out16: mode === 'swiglu' && t.xf16 });
    const tag = `GEMM ${GPU_QUANTS[type].name} ${t.name} ${mode}`;
    assert(!hasSubgroup(w), 'subgroup in ' + tag);
    if (!t.xf16) assert(!hasF16(w), 'f16 in ' + tag);
    assert(workgroupBytes(w) <= 16384 && workgroupBytes(w) === ggmlGemmSharedBytes({ mode, xf16: t.xf16 }), `workgroup ${workgroupBytes(w)} B in ${tag}`);
  }
});

await check('Hadamard kernels per tier: no subgroup op, no f16 on portable-wg-f32, 2 KiB of shared f32', () => {
  for (const t of TIERS) for (const inverse of [false, true]) for (const perm of [false, true]) {
    if (inverse && perm) continue;
    const w = hadamardWgsl({ block: 512, xf16: t.xf16, inverse, perm, inF32: inverse, outF32: inverse });
    const tag = `WHT ${t.name} inverse=${inverse} perm=${perm}`;
    assert(!hasSubgroup(w), 'subgroup in ' + tag);
    if (!t.xf16) assert(!hasF16(w), 'f16 in ' + tag);
    assert(workgroupBytes(w) === 2048, `workgroup ${workgroupBytes(w)} B in ${tag}`);
  }
  let threw = false; try { hadamardWgsl({ block: 1024, xf16: true }); } catch { threw = true; } assert(threw, 'block 1024 rejected');
});

await check('Q2 decode kernels: word-fold family (C 1..16) on the fast tier, the table kernel at C=1 and the generic path at C>1 elsewhere', () => {
  const o = { type: GGML.Q2_0, C: 1, mode: 'store' as const, xf16: true, out16: false, reduce: 'subgroup' as const };
  for (const C of [1, 4, 16]) { const oc = { ...o, C }; assert(q2McEligible(oc) && ggmlGemvRowTile(oc) > 1 && /q2mc/.test(ggmlGemvName(oc)), `word-fold kernel at C=${C}`); }
  const w = { ...o, reduce: 'workgroup' as const };
  assert(!q2McEligible(w) && q2FastEligible(w) && ggmlGemvRowTile(w) > 1 && /q2f/.test(ggmlGemvName(w)), 'table kernel at C=1 off the fast tier');
  const w4 = { ...w, C: 4 };
  assert(!q2FastEligible(w4) && !/q2f|q2mc/.test(ggmlGemvName(w4)) && ggmlGemvRowTile(w4) === 1, 'C>1 falls back to generic off the fast tier');
  let threw = false; try { ggmlGemvWgsl({ ...o, C: 17 }); } catch { threw = true; }
  assert(threw, 'C=17 is refused');
  const f = typeFns(GGML.Q2_0, '', 'wq');
  assert(/unpack2x16float/.test(f) && />> *\(?\(?w & 3u\)? \* 8u\)?|\* 8u/.test(f), 'Q2_0 decoder text');
});

  console.log(`\nbonsai2-ternary: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
