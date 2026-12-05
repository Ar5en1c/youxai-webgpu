// SPDX-License-Identifier: Apache-2.0
//
// Wave 7A (Qwen3.5 Gated DeltaNet kill-test): the CPU oracle of the DeltaNet layer core and the structure of the WGSL
// kernels. Offline: no GPU, no weights, no network. The GPU-vs-oracle parity (max abs diff < 1e-4 in f32, prefill + decode
// against step-by-step decode) runs on the real Chrome WebGPU adapter from scripts/bench-wave7a-qwen35.mjs --phases parity.
//
//   node sdk/tests/run-node.mjs wave7a-deltanet
//
// What it proves:
//  1. The chunked WY recurrence (chunk 32 and 64, partial last chunk) equals the token-by-token recurrence on outputs and
//     final state, max abs diff < 1e-4 with the state kept in f32.
//  2. Prefill then decode equals step-by-step decode (sequential decode after a chunked prefill, and after a sequential one).
//  3. The conv ring carries across calls: any split of a sequence into calls (down to single tokens) gives the whole-sequence
//     result, outputs, state and ring.
//  4. A closed-form single-token case, the gate ranges, the GPU state layout round trip.
//  5. The WGSL kernel texts: entry points, contiguous bindings, 32 register state variables, deterministic output, and the
//     shared param blocks are 32 bytes.
import { createHash } from 'node:crypto';
import {
  DN, deltaChunkPrepWgsl, deltaChunkRecWgsl, deltaCloneState, deltaConvCh, deltaForwardRef, deltaGnormParams, deltaGnormRef, deltaGnormWgsl,
  deltaHD, deltaNewState, deltaPrepParams, deltaPrepRef, deltaPrepWgsl, deltaProjStride, deltaRecChunkRef, deltaRecParams, deltaRecSeqRef,
  deltaRecWgsl, deltaStateFromGpu, deltaStateToGpu, deltaStateWords, deltaTestProj, deltaTestWeights, type DeltaState,
} from '../../src/decoder/kernels/deltanet';
import {
  A256, a256QkvRows, attn256DecodeWgsl, attn256MergeWgsl, attn256PrefillStorageBytes, attn256PrefillWgsl, attn256PrologueWgsl, attn256Ref, attn256RopeTable, f16round,
} from '../../src/decoder/kernels/attn256';
import { gemv2Ref, pack2bit, word2Dispatch, word2Wgsl } from '../../src/decoder/kernels/gemv2';

const results: { name: string; ok: boolean; detail?: string }[] = [];
async function check(name: string, body: () => void | Promise<void>): Promise<void> {
  try { await body(); results.push({ name, ok: true }); console.log(`  ok   ${name}`); } catch (e) {
    const detail = e instanceof Error ? (e.stack ?? e.message) : String(e);
    results.push({ name, ok: false, detail });
    console.log(`  FAIL ${name}\n       ${detail.split('\n').slice(0, 6).join('\n       ')}`);
  }
}
function assert(cond: unknown, msg: string): asserts cond { if (!cond) throw new Error('assertion failed: ' + msg); }
const maxAbs = (a: ArrayLike<number>, b: ArrayLike<number>) => { let m = 0; if (a.length !== b.length) throw new Error(`length ${a.length} vs ${b.length}`); for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (!(d <= m)) m = Number.isNaN(d) ? Infinity : d; } return m; };
const sha = (s: string) => createHash('sha256').update(s).digest('hex');
const TOL = 1e-4;

const H = 2;
const W = deltaTestWeights(H);
const cat = (parts: Float32Array[]) => { const n = parts.reduce((s, p) => s + p.length, 0), o = new Float32Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o; };
const rows = (p: Float32Array, a: number, b: number) => p.slice(a * deltaProjStride(H), b * deltaProjStride(H));

export async function main(): Promise<number> {
  await check('chunked WY (32 and 64, partial last chunk) equals the token-by-token recurrence', () => {
    for (const T of [203, 64, 31]) {
      const proj = deltaTestProj(T, H);
      const seq = deltaNewState(H), c32 = deltaNewState(H), c64 = deltaNewState(H);
      const o0 = deltaForwardRef(proj, T, H, W, seq, 'seq');
      const o1 = deltaForwardRef(proj, T, H, W, c32, 'chunk32');
      const o2 = deltaForwardRef(proj, T, H, W, c64, 'chunk64');
      for (const [n, o, s] of [['chunk32', o1, c32], ['chunk64', o2, c64]] as const) {
        assert(maxAbs(o0, o) < TOL, `${n} T=${T} output diff ${maxAbs(o0, o)}`);
        assert(maxAbs(seq.S, s.S) < TOL, `${n} T=${T} state diff ${maxAbs(seq.S, s.S)}`);
        assert(maxAbs(seq.conv, s.conv) === 0, `${n} T=${T} ring differs`);
      }
      let mag = 0; for (const x of o0) mag = Math.max(mag, Math.abs(x));
      assert(mag > 0.05 && Number.isFinite(mag), `output is a real signal (max |o| ${mag})`);
    }
  });

  await check('prefill then decode equals step-by-step decode (sequential and chunked prefill)', () => {
    const T0 = 150, D = 12, T = T0 + D;
    const proj = deltaTestProj(T, H, 21);
    const ref = deltaNewState(H);
    const outs: Float32Array[] = [];
    for (let t = 0; t < T; t++) outs.push(deltaForwardRef(rows(proj, t, t + 1), 1, H, W, ref, 'seq'));
    const refAll = cat(outs);
    for (const mode of ['seq', 'chunk32', 'chunk64'] as const) {
      const st = deltaNewState(H);
      const pre = deltaForwardRef(rows(proj, 0, T0), T0, H, W, st, mode);
      const dec: Float32Array[] = [];
      for (let t = T0; t < T; t++) dec.push(deltaForwardRef(rows(proj, t, t + 1), 1, H, W, st, 'seq'));
      const got = cat([pre, ...dec]);
      assert(maxAbs(refAll, got) < TOL, `${mode} prefill + decode output diff ${maxAbs(refAll, got)}`);
      assert(maxAbs(ref.S, st.S) < TOL, `${mode} state diff ${maxAbs(ref.S, st.S)}`);
    }
  });

  await check('the conv ring and state carry across any split of the sequence', () => {
    const T = 97;
    const proj = deltaTestProj(T, H, 31);
    const whole = deltaNewState(H);
    const refOut = deltaForwardRef(proj, T, H, W, whole, 'seq');
    for (const split of [[1, 96], [2, 95], [3, 94], [5, 5, 87], [40, 57], [32, 32, 33]]) {
      const st = deltaNewState(H); let at = 0; const parts: Float32Array[] = [];
      for (const n of split) { parts.push(deltaForwardRef(rows(proj, at, at + n), n, H, W, st, n >= 32 ? 'chunk32' : 'seq')); at += n; }
      assert(at === T, 'split sums to T');
      assert(maxAbs(refOut, cat(parts)) < TOL, `split ${split} output diff ${maxAbs(refOut, cat(parts))}`);
      assert(maxAbs(whole.conv, st.conv) === 0, `split ${split} ring differs`);
      assert(maxAbs(whole.S, st.S) < TOL, `split ${split} state diff`);
    }
  });

  await check('single token, zero state: o = beta (k.q) v, state = k (beta v)^T', () => {
    const HD = deltaHD(1), C = 3 * HD;
    const cv = new Float32Array(C), gb = new Float32Array(2);
    for (let d = 0; d < 128; d++) { cv[d] = Math.sin(d + 1) * 0.1; cv[HD + d] = Math.cos(d * 0.7) * 0.1; cv[2 * HD + d] = d / 100 - 0.5; }
    gb[0] = -0.7; gb[1] = 0.6;
    const st = deltaNewState(1);
    const o = deltaRecSeqRef(cv, gb, 1, 1, st);
    let kq = 0; for (let d = 0; d < 128; d++) kq += cv[HD + d] * cv[d];
    for (let d = 0; d < 128; d++) assert(Math.abs(o[d] - 0.6 * kq * cv[2 * HD + d]) < 1e-6, `o[${d}]`);
    assert(Math.abs(st.S[5 * 128 + 9] - cv[HD + 5] * 0.6 * cv[2 * HD + 9]) < 1e-6, 'state outer product');
  });

  await check('gates: log decay is negative, beta is in (0, 1), q and k are unit-normalised', () => {
    const T = 5, proj = deltaTestProj(T, H, 41), st = deltaNewState(H);
    const { cv, gb } = deltaPrepRef(proj, T, H, W, st);
    for (let t = 0; t < T; t++) for (let h = 0; h < H; h++) { assert(gb[t * 2 * H + h] < 0, 'g < 0'); const b = gb[t * 2 * H + H + h]; assert(b > 0 && b < 1, 'beta in (0,1)'); }
    const HD = deltaHD(H), C = 3 * HD;
    let nq = 0, nk = 0; for (let d = 0; d < 128; d++) { nq += cv[d] ** 2; nk += cv[HD + d] ** 2; }
    assert(Math.abs(nq - 1 / 128) < 1e-5, `|q|^2 = 1/d_k, got ${nq}`);
    assert(Math.abs(nk - 1) < 1e-5, `|k|^2 = 1, got ${nk}`);
    assert(C === deltaConvCh(H), 'conv channels');
  });

  await check('GPU state layout round trip and sizes (Qwen3.5-2B: 16 heads, 1.048 MB per layer)', () => {
    const S = Float32Array.from({ length: deltaStateWords(H) }, (_, i) => Math.sin(i * 0.37));
    assert(maxAbs(deltaStateFromGpu(deltaStateToGpu(S, H), H), S) === 0, 'round trip');
    assert(deltaStateWords(16) * 4 === 1048576, 'S bytes per layer');
    assert(deltaConvCh(16) === 6144 && deltaProjStride(16) === 8224, 'channels and proj stride');
    assert(DN.CHUNK === 32 && DN.VB * 4 === 128, 'geometry constants');
  });

  await check('WGSL texts: entry points, contiguous bindings, 32 state registers, deterministic, 32 byte params', () => {
    const k = { prep: deltaPrepWgsl(), rec: deltaRecWgsl(), gnorm: deltaGnormWgsl(), cprep: deltaChunkPrepWgsl(), crec: deltaChunkRecWgsl() };
    const want: Record<string, number> = { prep: 8, rec: 5, gnorm: 5, cprep: 7, crec: 8 };
    for (const [name, src] of Object.entries(k)) {
      assert(/@compute @workgroup_size\(128\)/.test(src) && /fn main\(/.test(src), `${name} entry`);
      const b = [...src.matchAll(/@binding\((\d+)\)/g)].map((m) => Number(m[1]));
      assert(b.length === want[name] && b.every((v, i) => v === i), `${name} bindings ${b}`);
      assert(!/undefined|NaN|\$\{/.test(src), `${name} has no unresolved template text`);
      assert((src.match(/{/g) ?? []).length === (src.match(/}/g) ?? []).length, `${name} braces balance`);
    }
    for (const name of ['rec', 'crec']) {
      const src = (k as Record<string, string>)[name];
      for (let i = 0; i < 32; i++) assert(new RegExp(`var s${i} = st\\[sb \\+ ${i * 128}u\\];`).test(src), `${name} loads s${i}`);
      assert(/enable subgroups;/.test(src) && /subgroupShuffleXor/.test(src), `${name} uses the quad shuffle`);
    }
    assert(sha(deltaRecWgsl()) === sha(k.rec) && sha(deltaChunkRecWgsl()) === sha(k.crec), 'deterministic');
    for (const p of [deltaPrepParams(7, 16), deltaRecParams(7, 16), deltaGnormParams(7, 16)]) assert(p.byteLength === 32, 'param block bytes');
    assert(new Uint32Array(deltaPrepParams(7, 16))[2] === 8224, 'prep stride param');
  });

  await check('chunked prefill is exact on a rank-deficient case: repeated identical keys, strong decay and tiny decay', () => {
    // identical k, q and v every token: the WY solve is as ill-conditioned as it gets (A is dense), still equal to the recurrence.
    const T = 70, ps = deltaProjStride(H), HD = deltaHD(H);
    const proj = new Float32Array(T * ps);
    for (let t = 0; t < T; t++) for (let c = 0; c < ps; c++) proj[t * ps + c] = ((c * 2654435761) >>> 0) % 1000 / 500 - 1;
    for (const aShift of [-6, 6]) {
      const w = { ...W, dtBias: W.dtBias.map((x) => x + aShift) as Float32Array };
      const a = deltaNewState(H), b = deltaNewState(H);
      const o0 = deltaForwardRef(proj, T, H, w, a, 'seq'), o1 = deltaForwardRef(proj, T, H, w, b, 'chunk32');
      assert(maxAbs(o0, o1) < TOL && maxAbs(a.S, b.S) < TOL, `aShift ${aShift}: ${maxAbs(o0, o1)} / ${maxAbs(a.S, b.S)}`);
      assert(HD > 0, 'sanity');
    }
  });

  await check('attn256: kernel texts, bindings, workgroup memory, rope table, qkv row count', () => {
    const k: Record<string, [string, number]> = { pro: [attn256PrologueWgsl(), 8], dec: [attn256DecodeWgsl(4), 5], mrg: [attn256MergeWgsl(), 4], pre: [attn256PrefillWgsl(8), 6] };
    for (const [name, [src, n]] of Object.entries(k)) {
      const b = [...src.matchAll(/@binding\((\d+)\)/g)].map((m) => Number(m[1]));
      assert(b.length === n && b.every((v, i) => v === i), `${name} bindings ${b}`);
      assert(!/undefined|NaN|\$\{/.test(src) && (src.match(/{/g) ?? []).length === (src.match(/}/g) ?? []).length, `${name} text`);
    }
    assert(attn256PrefillStorageBytes() === 16640, 'prefill workgroup bytes');
    assert(a256QkvRows() === 5120 && A256.D === 256 && A256.G === 4, 'geometry');
    const r = attn256RopeTable(8);
    assert(r[0] === 1 && r[1] === 0 && Math.abs(r[(3 * 32 + 0) * 2] - Math.cos(3)) < 1e-6, 'rope position 3, frequency 0');
    let threw = false; try { attn256PrefillWgsl(3); } catch { threw = true; }
    assert(!threw, 'BQ 3 gives 12 rows (multiple of 4)');
    assert(f16round(1 + 2 ** -11) === 1 && f16round(1 + 3 * 2 ** -12) === 1 + 2 ** -10, 'f16 rounding ties and neighbours');
  });

  await check('attn256 oracle: the first token attends only to itself, out = v * sigmoid(gate); causal mask', () => {
    const stride = a256QkvRows(), T = 3;
    const qkv = Float32Array.from({ length: T * stride }, (_, i) => Math.sin(i * 0.013) * 1.3);
    const nw = new Float32Array(512).fill(1), rope = attn256RopeTable(16);
    const out = attn256Ref(qkv, T, 0, nw, rope, [], []);
    for (let h = 0; h < A256.NQ; h++) for (const d of [0, 17, 255]) {
      const g = Math.floor(h / A256.G), v = f16round(qkv[A256.NQ * 512 + A256.NKV * 256 + g * 256 + d]), gate = qkv[h * 512 + 256 + d];
      assert(Math.abs(out[h * 256 + d] - v / (1 + Math.exp(-gate))) < 1e-9, `h${h} d${d}`);
    }
    // changing a LATER token's k/v must not change an earlier token's output
    const q2 = qkv.slice(); for (let i = 0; i < stride; i++) q2[2 * stride + i] += 0.5;
    const o2 = attn256Ref(q2, T, 0, nw, rope, [], []);
    for (let i = 0; i < 2 * A256.NQ * 256; i++) assert(out[i] === o2[i], 'earlier tokens unchanged');
  });

  await check('2-bit g32 GEMV: packing, reference maths (w = (code - 2) * scale), kernel text', () => {
    const rows = 5, K = 64, r = deltaTestWeights(1, 3);
    const codes = Uint8Array.from({ length: rows * K }, (_, i) => (i * 7 + (i >> 3)) & 3);
    const packed = pack2bit(codes, rows, K);
    assert(packed.length === rows * K / 16, 'words');
    for (let rr = 0; rr < rows; rr++) for (let k = 0; k < K; k++) assert(((packed[rr * K / 16 + (k >> 4)] >>> (2 * (k & 15))) & 3) === codes[rr * K + k], 'unpack');
    const scales = Float32Array.from({ length: rows * K / 32 }, (_, i) => 0.01 * (1 + (i % 3)));
    const x = Float32Array.from({ length: K }, (_, i) => Math.cos(i));
    const y = gemv2Ref(codes, scales, x, rows, K);
    for (let rr = 0; rr < rows; rr++) { let a = 0; for (let k = 0; k < K; k++) a += (codes[rr * K + k] - 2) * scales[rr * (K / 32) + (k >> 5)] * x[k]; assert(Math.abs(a - y[rr]) < 1e-12, 'row ' + rr); }
    const src = word2Wgsl({ wg: 64, R: 4 });
    assert(/enable subgroups;/.test(src) && /nGroups \* 2u/.test(src) && /- xs\)/.test(src) && !/\$\{/.test(src), 'text');
    assert(word2Dispatch({ wg: 64, R: 4 }, 248320)[0] === Math.ceil(248320 / 8), 'dispatch groups under 65,535');
    assert(r.normW.length === 128, 'unused');
  });

  const failed = results.filter((r) => !r.ok);
  console.log(`\nwave7a-deltanet: ${results.length - failed.length}/${results.length} passed`);
  return failed.length === 0 ? 0 : 1;
}
