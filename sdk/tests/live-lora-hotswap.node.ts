// SPDX-License-Identifier: Apache-2.0
// Offline verification of the unmerged LoRA hot-swap (src/decoder/lora.ts + the Qwen3Engine hooks). No GPU needed; the GPU known-answer test of the same kernels
// (verifyLoraKernels) runs live in Chrome on all three tiers (scripts/bench-lora-bonsai2-chrome.mjs):
//   1. PEFT adapter_config.json + safetensors parsing: F32 / F16 / BF16, scale alpha / r (rsLoRA alpha / sqrt r), every rejection path;
//   2. target module mapping: dense Qwen3 (q k v o gate up down) and Qwen3.5 hybrid (in_proj_qkv, in_proj_z, out_proj on DeltaNet; q k v o on attention; gate up down on both);
//   3. LoRA math against an exact Float64 reference: T = 1 decode and T = 16 prefill, the offset-and-stride write of a slice of a fused row;
//   4. SwiGLU: the delta lands BEFORE silu(gate) * up (and differs materially from applying it after);
//   5. Hadamard (Ternary-Bonsai-2): the adapter reads the UNROTATED input, so one PEFT adapter works on a rotated and an unrotated trunk;
//   6. prefix cache isolation: a snapshot saved under one adapter never matches under another adapter or under none;
//   7. kernel text per tier: no subgroup op anywhere, no f16 in the portable-wg-f32 text, workgroup memory <= 16,384 B;
//   8. the engine wiring: zero extra dispatches while no adapter is active, scoped prefix save / match, unload frees the adapter's snapshots.
import fs from 'node:fs';
import path from 'node:path';
import {
  parsePeftAdapter, createSyntheticLoraAdapter, exportPeftAdapter, readSafetensors, writeSafetensors, tensorToF32, loraModuleDims, loraLayerModules, loraScale, loraApplyRef, swigluLoraRef,
  loraDownWgsl, loraUpWgsl, loraSiluMulWgsl, loraDownParams, loraUpParams, loraDownGrid, loraUpGrid, packLoraWeights, LORA_WORKGROUP_BYTES, loraStats,
  hadamardForwardRef, ggufF16ToF32, ggufF32ToF16, type DecoderConfig,
} from '../../src/decoder';
import { PrefixKvCache, createPrefixKvLayout } from '../../src/prefixCache';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
function throws(fn: () => unknown, re: RegExp, msg: string): void {
  try { fn(); } catch (e) { if (re.test(String((e as Error).message))) return; throw new Error(`${msg}: wrong error ${(e as Error).message}`); }
  throw new Error(`${msg}: did not throw`);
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
function lcg(seed: number): () => number { let s = seed >>> 0; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }
const relErr = (a: ArrayLike<number>, b: ArrayLike<number>): number => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]) / Math.max(1, Math.abs(b[i]))); return m; };

// Small stand-ins for a dense Qwen3 and a Qwen3.5 hybrid config (only the fields lora.ts reads).
const dense = { family: 'qwen3', hidden: 64, intermediate: 128, layers: 2, heads: 4, kvHeads: 2, headDim: 16 } as unknown as DecoderConfig;
const hybrid = { family: 'qwen3_5_text', hidden: 64, intermediate: 128, layers: 2, heads: 4, kvHeads: 2, headDim: 16,
  hybrid: { layerTypes: ['delta', 'attn'], deltaHeads: 2, convKernel: 4, attnOutputGate: true } } as unknown as DecoderConfig;
const ENGINE = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? '', '../../src/decoder/engine.ts'), 'utf8');

export async function main(): Promise<number> {
await check('target modules: dense Qwen3 has q k v o gate up down on every layer, with the right shapes', () => {
  assert(loraLayerModules(dense, 0).join() === 'q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj', 'dense module list');
  const d = (m: string) => loraModuleDims(dense, 1, m)!;
  assert(d('q_proj').inDim === 64 && d('q_proj').outDim === 64, 'q 64 -> 64');
  assert(d('k_proj').outDim === 32 && d('v_proj').outDim === 32, 'k v 64 -> 32');
  assert(d('o_proj').inDim === 64 && d('o_proj').outDim === 64, 'o');
  assert(d('gate_proj').outDim === 128 && d('up_proj').outDim === 128 && d('down_proj').inDim === 128 && d('down_proj').outDim === 64, 'mlp');
  assert(loraModuleDims(dense, 2, 'q_proj') === null && loraModuleDims(dense, 0, 'in_proj_qkv') === null, 'out of range layer / DeltaNet module on a dense model');
});

await check('target modules: Qwen3.5 hybrid maps in_proj_qkv, in_proj_z, out_proj on DeltaNet layers and q k v o on attention layers (q_proj has the output gate: 2x rows)', () => {
  assert(loraLayerModules(hybrid, 0).join() === 'in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj', 'delta layer');
  assert(loraLayerModules(hybrid, 1).join() === 'q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj', 'attention layer');
  const d0 = (m: string) => loraModuleDims(hybrid, 0, m)!, d1 = (m: string) => loraModuleDims(hybrid, 1, m)!;
  assert(d0('in_proj_qkv').outDim === (2 * 2 + 2) * 128 && d0('in_proj_z').outDim === 2 * 128 && d0('out_proj').inDim === 2 * 128 && d0('out_proj').outDim === 64, 'delta shapes');
  assert(d1('q_proj').outDim === 2 * 4 * 16 && d1('k_proj').outDim === 32 && d1('o_proj').inDim === 64, 'attention shapes');
  assert(loraModuleDims(hybrid, 0, 'q_proj') === null && loraModuleDims(hybrid, 1, 'in_proj_z') === null, 'attention module on a DeltaNet layer and back');
  assert(d0('gate_proj').outDim === 128 && d1('down_proj').inDim === 128, 'mlp on both layer kinds');
});

await check('PEFT parse: F32, F16 and BF16 adapter_model.safetensors round trip, scale = lora_alpha / r', () => {
  for (const [cfg, name] of [[dense, 'dense'], [hybrid, 'hybrid']] as const) for (const dt of ['F32', 'F16', 'BF16'] as const) {
    const a = createSyntheticLoraAdapter(cfg, { r: 8, alpha: 16, seed: 5 });
    const { adapterConfig, safetensors } = exportPeftAdapter(a, cfg, dt);
    const b = parsePeftAdapter(adapterConfig, safetensors, cfg);
    assert(b.r === 8 && b.alpha === 16 && b.modules.size === a.modules.size, `${name} ${dt}: header ${b.modules.size} vs ${a.modules.size}`);
    let worst = 0;
    for (const [k, p] of a.modules) {
      const q = b.modules.get(k)!;
      assert(q && q.scale === 2 && q.r === 8 && q.inDim === p.inDim && q.outDim === p.outDim, `${name} ${dt} ${k} meta`);
      worst = Math.max(worst, relErr(q.A, p.A), relErr(q.B, p.B));
    }
    const tol = dt === 'F32' ? 0 : dt === 'F16' ? 1e-3 : 8e-3;
    assert(worst <= tol, `${name} ${dt}: worst rel error ${worst} > ${tol}`);
  }
});

await check('PEFT parse: rsLoRA scale, key spellings (.default., language_model prefix) and an unaligned buffer', () => {
  assert(loraScale(16, 8, false) === 2 && Math.abs(loraScale(16, 4, true) - 8) < 1e-12, 'scale formulas');
  const a = createSyntheticLoraAdapter(dense, { r: 4, alpha: 8, rsLora: true, targets: ['q_proj'], layers: [1], seed: 9 });
  const p = a.modules.get('1.q_proj')!;
  const st = writeSafetensors([
    { name: 'base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.default.weight', dtype: 'F32', shape: [4, 64], values: p.A },
    { name: 'base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.default.weight', dtype: 'F32', shape: [64, 4], values: p.B }]);
  const shifted = new Uint8Array(st.length + 3); shifted.set(st, 3);
  const b = parsePeftAdapter({ peft_type: 'LORA', r: 4, lora_alpha: 8, use_rslora: true, target_modules: ['q_proj'] }, shifted.subarray(3), dense);
  const q = b.modules.get('1.q_proj')!;
  assert(Math.abs(q.scale - 4) < 1e-12, 'rsLoRA scale 8 / sqrt(4) = 4, got ' + q.scale);
  assert(relErr(q.A, p.A) === 0 && relErr(q.B, p.B) === 0, 'values');
});

await check('PEFT parse rejects what it cannot run: DoRA, alpha_pattern, modules_to_save, bad shapes, missing B, wrong module for the layer, int dtypes', () => {
  const a = createSyntheticLoraAdapter(hybrid, { r: 4, alpha: 4, seed: 2 });
  const ok = exportPeftAdapter(a, hybrid);
  const cfg = JSON.parse(ok.adapterConfig);
  throws(() => parsePeftAdapter({ ...cfg, use_dora: true }, ok.safetensors, hybrid), /DoRA/, 'dora');
  throws(() => parsePeftAdapter({ ...cfg, alpha_pattern: { q_proj: 4 } }, ok.safetensors, hybrid), /alpha_pattern/, 'alpha_pattern');
  throws(() => parsePeftAdapter({ ...cfg, modules_to_save: ['lm_head'] }, ok.safetensors, hybrid), /modules_to_save/, 'modules_to_save');
  throws(() => parsePeftAdapter({ ...cfg, r: 0 }, ok.safetensors, hybrid), /positive integer/, 'r 0');
  throws(() => parsePeftAdapter(ok.adapterConfig, ok.safetensors, dense), /layer 0 has no in_proj_qkv|no .* in this model/, 'hybrid adapter on a dense model');
  const bad = writeSafetensors([{ name: 'base_model.model.model.layers.1.self_attn.k_proj.lora_A.weight', dtype: 'F32', shape: [4, 64], values: new Float32Array(256) }]);
  throws(() => parsePeftAdapter({ peft_type: 'LORA', r: 4, lora_alpha: 4 }, bad, hybrid), /no lora_B/, 'missing B');
  const wrong = writeSafetensors([
    { name: 'base_model.model.model.layers.1.self_attn.k_proj.lora_A.weight', dtype: 'F32', shape: [4, 63], values: new Float32Array(252) },
    { name: 'base_model.model.model.layers.1.self_attn.k_proj.lora_B.weight', dtype: 'F32', shape: [32, 4], values: new Float32Array(128) }]);
  throws(() => parsePeftAdapter({ peft_type: 'LORA', r: 4, lora_alpha: 4 }, wrong, hybrid), /63 -> 32/, 'wrong in dim');
  const rankBad = writeSafetensors([
    { name: 'base_model.model.model.layers.1.self_attn.k_proj.lora_A.weight', dtype: 'F32', shape: [4, 64], values: new Float32Array(256) },
    { name: 'base_model.model.model.layers.1.self_attn.k_proj.lora_B.weight', dtype: 'F32', shape: [32, 8], values: new Float32Array(256) }]);
  throws(() => parsePeftAdapter({ peft_type: 'LORA', r: 4, lora_alpha: 4 }, rankBad, hybrid), /rank mismatch/, 'rank mismatch');
  const onDelta = writeSafetensors([
    { name: 'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight', dtype: 'F32', shape: [4, 64], values: new Float32Array(256) },
    { name: 'base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight', dtype: 'F32', shape: [128, 4], values: new Float32Array(512) }]);
  throws(() => parsePeftAdapter({ peft_type: 'LORA', r: 4, lora_alpha: 4 }, onDelta, hybrid), /layer 0 has no q_proj/, 'q_proj on a DeltaNet layer');
  const hj = new TextEncoder().encode(JSON.stringify({ w: { dtype: 'I8', shape: [1], data_offsets: [0, 1] } }));
  const buf = new Uint8Array(8 + hj.length + 1); new DataView(buf.buffer).setBigUint64(0, BigInt(hj.length), true); buf.set(hj, 8);
  throws(() => readSafetensors(buf), /only F16, BF16 and F32/, 'int8 dtype');
  throws(() => readSafetensors(new Uint8Array(4)), /shorter/, 'truncated');
  assert(tensorToF32(readSafetensors(writeSafetensors([{ name: 'a', dtype: 'F16', shape: [2], values: Float32Array.of(0.5, -2) }])).get('a')!).join() === '0.5,-2', 'f16 widen');
});

await check('LoRA math: T = 1 decode and T = 16 prefill, slice written at dstOff / dstStride, against an exact Float64 reference built independently', () => {
  const rnd = lcg(11);
  for (const T of [1, 16]) for (const r of [1, 8, 32]) {
    const K = 48, rows = 20, dstStride = 90, dstOff = 37, scale = 0.75;
    const A = Float32Array.from({ length: r * K }, () => rnd() - 0.5), B = Float32Array.from({ length: rows * r }, () => rnd() - 0.5);
    const x = Float32Array.from({ length: T * K }, () => (rnd() - 0.5) * 4), y0 = Float32Array.from({ length: T * dstStride }, () => rnd());
    const y = new Float64Array(y0);
    loraApplyRef(x, T, { r, inDim: K, outDim: rows, A, B }, scale, y, dstStride, dstOff);
    // independent restatement: materialize the dense delta W = scale * B A and multiply
    const W = new Float64Array(rows * K);
    for (let o = 0; o < rows; o++) for (let k = 0; k < K; k++) { let a = 0; for (let j = 0; j < r; j++) a += B[o * r + j] * A[j * K + k]; W[o * K + k] = scale * a; }
    for (let t = 0; t < T; t++) for (let i = 0; i < dstStride; i++) {
      let want = y0[t * dstStride + i];
      if (i >= dstOff && i < dstOff + rows) { const o = i - dstOff; for (let k = 0; k < K; k++) want += W[o * K + k] * x[t * K + k]; }
      assert(Math.abs(y[t * dstStride + i] - want) <= 1e-9 * Math.max(1, Math.abs(want)), `T${T} r${r} t${t} i${i}: ${y[t * dstStride + i]} vs ${want}`);
    }
  }
});

await check('LoRA math: the two-pass kernel algorithm (h = A x, then y += scale B h) as WGSL runs it, in f32 steps, stays within 1e-5 of the f64 reference, T = 1 and T = 16', () => {
  const rnd = lcg(21), f = Math.fround;
  for (const T of [1, 16]) {
    const K = 300, r = 32, rows = 70, dstStride = 200, dstOff = 33, scale = 0.5;
    const A = Float32Array.from({ length: r * K }, () => rnd() - 0.5), B = Float32Array.from({ length: rows * r }, () => rnd() - 0.5), x = Float32Array.from({ length: T * K }, () => (rnd() - 0.5) * 3);
    const y0 = Float32Array.from({ length: T * dstStride }, () => rnd()), got = Float32Array.from(y0), want = new Float64Array(y0);
    const h = new Float32Array(T * r);
    for (let tok = 0; tok < T; tok++) for (let j = 0; j < r; j++) {
      // 64 lanes stride over K, then a tree reduction (kernel loraDownWgsl)
      const red = new Float32Array(64);
      for (let t = 0; t < 64; t++) { let a = 0; for (let k = t; k < K; k += 64) a = f(a + f(A[j * K + k] * x[tok * K + k])); red[t] = a; }
      for (let s = 32; s > 0; s >>= 1) for (let t = 0; t < s; t++) red[t] = f(red[t] + red[t + s]);
      h[tok * r + j] = red[0];
    }
    for (let tok = 0; tok < T; tok++) for (let o = 0; o < rows; o++) {
      let a = 0; for (let j = 0; j < r; j++) a = f(a + f(B[o * r + j] * h[tok * r + j]));
      got[tok * dstStride + dstOff + o] = f(got[tok * dstStride + dstOff + o] + f(scale * a));
    }
    loraApplyRef(x, T, { r, inDim: K, outDim: rows, A, B }, scale, want, dstStride, dstOff);
    assert(relErr(got, want) <= 1e-5, `T${T}: ${relErr(got, want)}`);
  }
});

await check('SwiGLU: the LoRA delta on gate_proj / up_proj is applied BEFORE silu(gate) * up; applying it after is a different (wrong) function', () => {
  const rnd = lcg(33);
  const T = 4, K = 40, I = 24, r = 4;
  const x = Float32Array.from({ length: T * K }, () => (rnd() - 0.5) * 2);
  const g = Float32Array.from({ length: T * I }, () => (rnd() - 0.5) * 6), u = Float32Array.from({ length: T * I }, () => (rnd() - 0.5) * 4);
  const mk = () => ({ r, inDim: K, outDim: I, A: Float32Array.from({ length: r * K }, () => rnd() - 0.5), B: Float32Array.from({ length: I * r }, () => (rnd() - 0.5) * 2) });
  const pg = mk(), pu = mk(), scale = 1.5;
  const dG = new Float64Array(T * I), dU = new Float64Array(T * I);
  loraApplyRef(x, T, pg, scale, dG, I, 0); loraApplyRef(x, T, pu, scale, dU, I, 0);
  // what the engine does: gate = Wg x, up = Wu x, each takes its own delta, then silu-mul (gateUpSplit)
  const gA = Float64Array.from(g), uA = Float64Array.from(u);
  loraApplyRef(x, T, pg, scale, gA, I, 0); loraApplyRef(x, T, pu, scale, uA, I, 0);
  const engine = Float64Array.from(gA, (a, i) => a / (1 + Math.exp(-a)) * uA[i]);
  const ref = swigluLoraRef(g, u, dG, dU);
  assert(relErr(engine, ref) <= 1e-12, 'split path == silu(g + dG) * (u + dU)');
  const after = Float64Array.from(g, (a, i) => a / (1 + Math.exp(-a)) * u[i] + (dG[i] + dU[i]));
  assert(relErr(after, ref) > 1e-2, 'delta after the activation must differ, rel ' + relErr(after, ref));
  assert(relErr(swigluLoraRef(g, u, null, null), ref) > 1e-2, 'no adapter differs from adapter');
  const onlyUp = swigluLoraRef(g, u, null, dU), manual = Float64Array.from(g, (a, i) => a / (1 + Math.exp(-a)) * (u[i] + dU[i]));
  assert(relErr(onlyUp, manual) <= 1e-12, 'an adapter on up_proj alone leaves gate untouched');
});

await check('Hadamard: LoRA reads the UNROTATED input; W_f rot(x) + LoRA(x) == W x + LoRA(x), while LoRA(rot(x)) is wrong', () => {
  const rnd = lcg(44), K = 1024, rows = 16, r = 8, block = 512, f = Math.fround;
  const signs = Float32Array.from({ length: K }, () => (rnd() < 0.5 ? -1 : 1));
  const W = Array.from({ length: rows }, () => Float32Array.from({ length: K }, () => (rnd() - 0.5) * 0.2));
  const Wf = W.map((w) => hadamardForwardRef(w, block, signs)); // (W D H) row = rot(W row), H and D symmetric
  const x = Float32Array.from({ length: K }, () => (rnd() - 0.5) * 2), xr = hadamardForwardRef(x, block, signs);
  const lora = { r, inDim: K, outDim: rows, A: Float32Array.from({ length: r * K }, () => (rnd() - 0.5) * 0.1), B: Float32Array.from({ length: rows * r }, () => (rnd() - 0.5) * 0.5) };
  const dense_ = new Float64Array(rows), folded = new Float64Array(rows), wrongIn = new Float64Array(rows);
  for (let o = 0; o < rows; o++) { let a = 0, b = 0; for (let k = 0; k < K; k++) { a += W[o][k] * x[k]; b += Wf[o][k] * xr[k]; } dense_[o] = a; folded[o] = b; }
  assert(relErr(folded, dense_) <= 1e-5, 'the fold identity W_f rot(x) = W x, rel ' + relErr(folded, dense_));
  const withDense = Float64Array.from(dense_), withFolded = Float64Array.from(folded), withWrong = Float64Array.from(folded);
  loraApplyRef(x, 1, lora, 2, withDense, rows, 0);   // adapter trained on unpacked weights: reads x
  loraApplyRef(x, 1, lora, 2, withFolded, rows, 0);  // the engine: reads the same unrotated x, adds to the folded matmul output
  loraApplyRef(xr, 1, lora, 2, withWrong, rows, 0);  // what wiring it to xrot would do
  assert(relErr(withFolded, withDense) <= 1e-5, 'rotated trunk + LoRA(x) equals unrotated trunk + LoRA(x), rel ' + relErr(withFolded, withDense));
  assert(relErr(withWrong, withDense) > 1e-3, 'LoRA(xrot) must NOT match (this is the bug the wiring avoids), rel ' + relErr(withWrong, withDense));
  void wrongIn; void f;
});

await check('f16 weight packing: low half first, odd length padded; f32 tier keeps raw f32 bytes', () => {
  const v = Float32Array.of(1, -2, 0.5);
  const p = packLoraWeights(v, true), w = new Uint32Array(p.buffer, p.byteOffset, 2);
  assert(p.length === 8 && (w[0] & 0xffff) === ggufF32ToF16(1) && (w[0] >>> 16) === ggufF32ToF16(-2) && (w[1] & 0xffff) === ggufF32ToF16(0.5) && (w[1] >>> 16) === 0, 'f16 words');
  assert(ggufF16ToF32(w[0] >>> 16) === -2, 'roundtrip');
  const q = packLoraWeights(v, false);
  assert(q.length === 12 && new Float32Array(q.buffer, q.byteOffset, 3).join() === '1,-2,0.5', 'f32 bytes');
  const s = loraStats(createSyntheticLoraAdapter(dense, { r: 8, seed: 1 }), true);
  assert(s.params > 0 && s.gpuBytes === 2 * s.params && s.modules === 14, 'stats ' + JSON.stringify(s));
});

await check('prefix cache isolation: a snapshot saved under adapter A never matches under adapter B or under none (and the reverse), unload frees only its own', () => {
  const layout = createPrefixKvLayout(256, [16]);
  const backend = { allocate: (_l: number, bytes: number) => ({ bytes }), destroy: () => {}, copyFromLive: () => {}, copyToLive: () => {} };
  const pc = new PrefixKvCache<{ bytes: number }>(layout, backend as any, { minPrefixTokens: 4, maxSlots: 8 });
  const ids = Array.from({ length: 40 }, (_, i) => i + 1), longer = [...ids, 99, 98];
  assert(pc.savePrefix(ids, undefined, { scope: 'r8' }).saved === true, 'save under r8');
  assert(pc.matchPrefix(longer, { scope: 'r8' })?.reuseTokens === 40, 'same adapter hits');
  assert(pc.matchPrefix(longer, { scope: 'r32' }) === null, 'other adapter misses');
  assert(pc.matchPrefix(longer) === null, 'no adapter misses');
  assert(pc.savePrefix(ids).saved === true, 'the same ids under no adapter are NOT covered by the r8 slot');
  assert(pc.savePrefix(ids, undefined, { scope: 'r32' }).saved === true, '... nor under r32');
  assert(pc.matchPrefix(longer)?.reuseTokens === 40 && pc.matchPrefix(longer, { scope: 'r32' })?.reuseTokens === 40, 'each scope hits its own slot');
  assert(pc.slotInfo().length === 3, 'three slots');
  assert(pc.invalidateByScope('r8') === 1 && pc.matchPrefix(longer, { scope: 'r8' }) === null && pc.matchPrefix(longer)?.reuseTokens === 40, 'unload r8 drops only r8');
  // supersede stays inside a scope
  assert(pc.savePrefix(longer, undefined, { scope: 'r32' }).saved === true, 'longer under r32');
  assert(pc.slotInfo().length === 2, 'r32 short slot superseded by the r32 longer one, the unscoped one kept: ' + pc.slotInfo().length);
});

await check('kernel text per tier: no subgroup op, f32 text has no f16, workgroup memory <= 16,384 B (3 tiers: fast-sg32-f16, portable-wg-f16, portable-wg-f32)', () => {
  const tiers = [{ name: 'fast-sg32-f16', f16: true }, { name: 'portable-wg-f16', f16: true }, { name: 'portable-wg-f32', f16: false }];
  for (const t of tiers) for (const [n, code] of [['down', loraDownWgsl({ f16: t.f16 })], ['up', loraUpWgsl({ f16: t.f16 })], ['silumul', loraSiluMulWgsl(t.f16)]] as const) {
    assert(!hasSubgroup(code), `${t.name} ${n}: subgroup op`);
    if (!t.f16) assert(!hasF16(code), `${t.name} ${n}: f16 in the f32 text`);
    else if (n !== 'up') assert(hasF16(code), `${t.name} ${n}: expected enable f16`);
    assert(workgroupBytes(code) <= 16384, `${t.name} ${n}: ${workgroupBytes(code)} B workgroup memory`);
  }
  assert(workgroupBytes(loraDownWgsl({ f16: false })) === LORA_WORKGROUP_BYTES && LORA_WORKGROUP_BYTES === 256, 'down kernel uses 256 B');
  assert(loraDownGrid(32, 16).join() === '32,16,1' && loraUpGrid(2048, 16).join() === '32,16,1' && loraUpGrid(2049, 1).join() === '33,1,1', 'grids');
  assert(new Uint32Array(loraDownParams(300, 8, 16, 300)).join() === '300,8,16,300', 'down params');
  const u = loraUpParams(70, 8, 16, 200, 33, 0.5), uu = new Uint32Array(u), uf = new Float32Array(u);
  assert(uu[0] === 70 && uu[1] === 8 && uu[2] === 16 && uu[3] === 200 && uu[4] === 33 && uf[5] === 0.5, 'up params');
});

await check('engine wiring: LoRA off adds no dispatch (null test first, base call otherwise), prefix snapshots are scoped, unload frees scope, hooks sit on gemv AND gemm', () => {
  const body = (sig: string) => { const i = ENGINE.indexOf(sig); assert(i > 0, 'missing ' + sig); return ENGINE.slice(i, i + 2600); };
  const gv = body('  private gemv(pass');
  assert(/const site = this\.activeLora !== null \? this\.loraSites\.get\(w\[0\]\) : undefined;\s+if \(!site\) \{ this\.gemvBase\(/.test(gv), 'gemv: the null test comes first and returns straight to gemvBase');
  const gm = body('  private gemm(pass');
  assert(/this\.activeLora !== null \? this\.loraSites\.get\(w\[0\]\)/.test(gm) && /if \(site && ad\) this\.loraAdd\(/.test(gm), 'gemm hook');
  assert(/gateUpSplit\(pass, ad, site, w, \{ buffer: xin \}/.test(gm), 'gemm swiglu split takes the cast, unrotated x');
  // the adapter's input is the matmul's own x binding, never the xrot scratch
  const split = ENGINE.slice(ENGINE.indexOf('private loraAdd('), ENGINE.indexOf('private gateUpSplit('));
  assert(!/xrot|rotateInput/.test(split), 'loraAdd never reads xrot');
  assert((ENGINE.match(/scope: this\.activeLora \?\? undefined/g) ?? []).length === 6, 'all six prefix match calls (three peek and hit pairs) are scoped');
  assert(/\{ \.\.\.options, scope: this\.activeLora \}/.test(ENGINE), 'save is scoped');
  assert(/invalidateByScope\(id\)/.test(ENGINE), 'unload drops the adapter snapshots');
  assert(/setActiveLora\(id: string \| null\)/.test(ENGINE) && /loadLoraAdapter\(id: string, source: LoraSource\)/.test(ENGINE) && /unloadLoraAdapter\(id: string\)/.test(ENGINE) && /getActiveLora\(\): string \| null/.test(ENGINE) && /listLoraAdapters\(\): string\[\]/.test(ENGINE), 'public API');
});

console.log(`\n${passed} passed, ${failed} failed`);
return failed;
}
