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
  loraDownWgsl, loraUpWgsl, loraSiluMulWgsl, loraDownParams, loraUpParams, loraDownGrid, loraUpGrid, loraTm, loraRj, buildLoraSitePack, loraToEngineOrder, deltaHeadSource, packLoraWeights, LORA_WORKGROUP_BYTES, LORA_RJ_MAX, LORA_TM_MAX, loraStats,
  hadamardForwardRef, ggufF16ToF32, ggufF32ToF16, type DecoderConfig,
} from '../../src/decoder';
import { gdnPermSource } from '../../src/decoder/gguf/hadamard';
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

await check('LoRA math: the fused tiled two-pass kernel algorithm (stacked A pass: 64 lanes over K pairs, rj ranks x tm tokens in registers, tree reduce; B pass: packed transposed B walked through the module table, tm tokens per thread) stays within 1e-5 of the f64 reference for T = 1, 3, 13, 16, ranks that are not a multiple of 4, and a two module site', () => {
  const rnd = lcg(21), f = Math.fround;
  for (const T of [1, 3, 13, 16]) for (const r of [8, 30, 32]) {
    const K = 300, rowsA = 70, rowsB = 41, dstStride = 200, offA = 33, offB = 120, tm = loraTm(T), rj = loraRj(T);
    const mk = (rows: number, scale: number) => ({ r, inDim: K, outDim: rows, scale, A: Float32Array.from({ length: r * K }, () => rnd() - 0.5), B: Float32Array.from({ length: rows * r }, () => rnd() - 0.5) });
    const pA = mk(rowsA, 0.5), pB = mk(rowsB, -0.75), pack = buildLoraSitePack([{ p: pA, dstOff: offA }, { p: pB, dstOff: offB }]), R = pack.R, tab = pack.table, tabF = new Float32Array(tab.buffer);
    assert(R === 2 * r && pack.totalRows === rowsA + rowsB && pack.nm === 2, 'site pack shape');
    const x = Float32Array.from({ length: T * K }, () => (rnd() - 0.5) * 3);
    const y0 = Float32Array.from({ length: T * dstStride }, () => rnd()), got = Float32Array.from(y0), want = new Float64Array(y0);
    const h = new Float32Array(T * R);
    // pass 1 over the stacked A: one workgroup per (rj ranks, tm tokens); out of range ranks and tokens are clamped on load and skipped on store
    for (let gj = 0; gj < Math.ceil(R / rj); gj++) for (let gt = 0; gt < Math.ceil(T / tm); gt++) {
      const red = Array.from({ length: rj * tm }, () => new Float32Array(64));
      for (let t = 0; t < 64; t++) {
        const acc = new Float32Array(rj * tm);
        for (let kp = t; kp < K / 2; kp += 64) for (let jj = 0; jj < rj; jj++) {
          const j = Math.min(gj * rj + jj, R - 1);
          for (let m = 0; m < tm; m++) { const tok = Math.min(gt * tm + m, T - 1); acc[jj * tm + m] = f(acc[jj * tm + m] + f(f(pack.A[j * K + 2 * kp] * x[tok * K + 2 * kp]) + f(pack.A[j * K + 2 * kp + 1] * x[tok * K + 2 * kp + 1]))); }
        }
        for (let i = 0; i < rj * tm; i++) red[i][t] = acc[i];
      }
      for (let s = 32; s > 0; s >>= 1) for (let i = 0; i < rj * tm; i++) for (let t = 0; t < s; t++) red[i][t] = f(red[i][t] + red[i][t + s]);
      for (let jj = 0; jj < rj; jj++) for (let m = 0; m < tm; m++) { const j = gj * rj + jj, tok = gt * tm + m; if (j < R && tok < T) h[tok * R + j] = red[jj * tm + m][0]; }
    }
    // pass 2: thread per stacked output row (module found by walking the table exactly as the kernel does), tm tokens per thread
    for (let gt = 0; gt < Math.ceil(T / tm); gt++) for (let gi = 0; gi < Math.ceil(pack.totalRows / 64) * 64; gi++) {
      let o = gi, mi = 0;
      for (let k = 0; k + 1 < pack.nm; k++) { const rk = tab[k * 8]; if (mi === k && o >= rk) { o -= rk; mi = k + 1; } }
      const rows = tab[mi * 8]; if (o >= rows) continue;
      const mr = tab[mi * 8 + 1], hOff = tab[mi * 8 + 2], bOff = tab[mi * 8 + 3], dOff = tab[mi * 8 + 4], sc = tabF[mi * 8 + 5];
      for (let m = 0; m < tm; m++) {
        const tok = gt * tm + m; if (tok >= T) continue;
        let a = 0; for (let j = 0; j < mr; j++) a = f(a + f(pack.Bt[bOff + j * rows + o] * h[Math.min(tok, T - 1) * R + hOff + j]));
        got[tok * dstStride + dOff + o] = f(got[tok * dstStride + dOff + o] + f(sc * a));
      }
    }
    loraApplyRef(x, T, pA, pA.scale, want, dstStride, offA); loraApplyRef(x, T, pB, pB.scale, want, dstStride, offB);
    assert(relErr(got, want) <= 1e-5, `T${T} r${r}: ${relErr(got, want)}`);
  }
});

await check('unequal head DeltaNet (Qwen3.5-4B / Ternary-Bonsai-2-4B geometry, 16 key heads, 32 value heads): dims, PEFT round trip, and HF grouped -> engine tiled value head order for in_proj_qkv, in_proj_z, out_proj', () => {
  const g4b = { family: 'qwen3_5_text', hidden: 64, intermediate: 128, layers: 2, heads: 4, kvHeads: 2, headDim: 16,
    hybrid: { layerTypes: ['delta', 'attn'], deltaHeads: 32, keyHeads: 16, convKernel: 4, attnOutputGate: true } } as unknown as DecoderConfig;
  const H = 32, Hk = 16, rep = H / Hk, HD = 128;
  assert(JSON.stringify(loraModuleDims(g4b, 0, 'in_proj_qkv')) === JSON.stringify({ inDim: 64, outDim: (2 * Hk + H) * HD }), 'in_proj_qkv rows = 2 * Hk * 128 + H * 128 = 8192');
  assert(JSON.stringify(loraModuleDims(g4b, 0, 'in_proj_z')) === JSON.stringify({ inDim: 64, outDim: H * HD }), 'in_proj_z rows = H * 128');
  assert(JSON.stringify(loraModuleDims(g4b, 0, 'out_proj')) === JSON.stringify({ inDim: H * HD, outDim: 64 }), 'out_proj reads H * 128 inputs');
  // the head map is a permutation, and it agrees with the GGUF Hadamard fold's own tiled <-> grouped permutation (gdnPermSource)
  const seen = new Set<number>();
  for (let e = 0; e < H; e++) seen.add(deltaHeadSource(H, Hk, e));
  assert(seen.size === H && [...seen].every((g) => g >= 0 && g < H), 'deltaHeadSource is a permutation of the value heads');
  for (let g = 0; g < H; g++) {
    const eng = Math.floor(gdnPermSource({ hd: HD, nk: Hk, rep }, g * HD) / HD);   // the tiled block that grouped block g came from
    assert(deltaHeadSource(H, Hk, eng) === g, `grouped head ${g} <-> tiled head ${eng}`);
    assert(eng % Hk === Math.floor(g / rep), `tiled head ${eng} reads key head ${eng % Hk}, grouped head ${g} reads key head ${Math.floor(g / rep)}`);
  }
  // PEFT files of exactly this geometry parse, validate against the model and survive an F16 export / parse round trip
  const ad = createSyntheticLoraAdapter(g4b, { r: 4, alpha: 8, seed: 5, layers: [0], targets: ['in_proj_qkv', 'in_proj_z', 'out_proj'] });
  assert(ad.modules.size === 3, 'three delta modules on layer 0');
  const ex = exportPeftAdapter(ad, g4b, 'F32'), back = parsePeftAdapter(ex.adapterConfig, ex.safetensors, g4b);
  for (const [k, p] of ad.modules) { const q = back.modules.get(k)!; assert(q.inDim === p.inDim && q.outDim === p.outDim && relErr(q.A, p.A) === 0 && relErr(q.B, p.B) === 0, `${k} round trip`); }
  // semantics: the engine holds value heads tiled; an adapter trained on the HF (grouped) model must give the same function of the engine's own activations
  const rnd = lcg(404), x = Float32Array.from({ length: 64 }, () => rnd() - 0.5);
  // z = Wz x + B A x: HF block g of the result must equal engine block e with deltaHeadSource(e) = g
  const z = ad.modules.get('0.in_proj_z')!, ze = loraToEngineOrder(g4b, 0, 'in_proj_z', z);
  const zHf = new Float64Array(H * HD), zEng = new Float64Array(H * HD);
  loraApplyRef(x, 1, z, 1, zHf, H * HD, 0); loraApplyRef(x, 1, ze, 1, zEng, H * HD, 0);
  for (let e = 0; e < H; e++) { const g = deltaHeadSource(H, Hk, e); for (let i = 0; i < HD; i++) assert(Math.abs(zEng[e * HD + i] - zHf[g * HD + i]) < 1e-9, `z block ${e} <- ${g}`); }
  // in_proj_qkv: q and k rows (2 * Hk * 128) are untouched, the v rows are re-ordered
  const qkv = ad.modules.get('0.in_proj_qkv')!, qe = loraToEngineOrder(g4b, 0, 'in_proj_qkv', qkv), R = qkv.outDim;
  const yHf = new Float64Array(R), yEng = new Float64Array(R);
  loraApplyRef(x, 1, qkv, 1, yHf, R, 0); loraApplyRef(x, 1, qe, 1, yEng, R, 0);
  for (let i = 0; i < 2 * Hk * HD; i++) assert(Math.abs(yEng[i] - yHf[i]) < 1e-9, `q / k row ${i} must not move`);
  for (let e = 0; e < H; e++) { const g = deltaHeadSource(H, Hk, e); for (let i = 0; i < HD; i++) assert(Math.abs(yEng[2 * Hk * HD + e * HD + i] - yHf[2 * Hk * HD + g * HD + i]) < 1e-9, `v block ${e} <- ${g}`); }
  // out_proj: the input features are value heads; with the engine's tiled activations the adapter must add exactly what the HF adapter adds to the grouped ones
  const o = ad.modules.get('0.out_proj')!, oe = loraToEngineOrder(g4b, 0, 'out_proj', o);
  const act = Float32Array.from({ length: H * HD }, () => rnd() - 0.5), actEng = new Float32Array(H * HD);
  for (let e = 0; e < H; e++) actEng.set(act.subarray(deltaHeadSource(H, Hk, e) * HD, (deltaHeadSource(H, Hk, e) + 1) * HD), e * HD);
  const oHf = new Float64Array(64), oEng = new Float64Array(64);
  loraApplyRef(act, 1, o, 1, oHf, 64, 0); loraApplyRef(actEng, 1, oe, 1, oEng, 64, 0);
  for (let i = 0; i < 64; i++) assert(Math.abs(oEng[i] - oHf[i]) < 1e-9, `out_proj row ${i}`);
  // the permutation is not the identity here, and equal head counts (the 2B) keep the very same objects
  assert(zHf.some((v, i) => Math.abs(v - zEng[i]) > 1e-6), 'the 16 / 32 re-order really moves rows');
  const eq = hybrid, p0 = createSyntheticLoraAdapter(eq, { r: 4, seed: 2, layers: [0] }).modules.get('0.in_proj_z')!;
  assert(loraToEngineOrder(eq, 0, 'in_proj_z', p0) === p0, 'equal key and value heads: no re-order');
  assert(loraToEngineOrder(g4b, 1, 'q_proj', createSyntheticLoraAdapter(g4b, { r: 4, seed: 3, layers: [1] }).modules.get('1.q_proj')!) !== undefined, 'attention layers pass through');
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

await check('kernel text per tier: no subgroup op, f32 text has no f16, workgroup memory <= 16,384 B at every token tile (3 tiers: fast-sg32-f16, portable-wg-f16, portable-wg-f32)', () => {
  const tiers = [{ name: 'fast-sg32-f16', f16: true }, { name: 'portable-wg-f16', f16: true }, { name: 'portable-wg-f32', f16: false }];
  for (const t of tiers) for (const tm of [1, 4, 8]) for (const [n, code] of [['down', loraDownWgsl({ f16: t.f16, tm, rj: loraRj(tm) })], ['up', loraUpWgsl({ f16: t.f16, tm })], ['silumul', loraSiluMulWgsl(t.f16)]] as const) {
    assert(!hasSubgroup(code), `${t.name} ${n} tm${tm}: subgroup op`);
    if (!t.f16) assert(!hasF16(code), `${t.name} ${n} tm${tm}: f16 in the f32 text`);
    else if (n !== 'up') assert(hasF16(code), `${t.name} ${n} tm${tm}: expected enable f16`);
    assert(workgroupBytes(code) <= 16384, `${t.name} ${n} tm${tm}: ${workgroupBytes(code)} B workgroup memory`);
  }
  assert(workgroupBytes(loraDownWgsl({ f16: false, tm: LORA_TM_MAX, rj: LORA_RJ_MAX })) === LORA_WORKGROUP_BYTES && LORA_WORKGROUP_BYTES === 8192, 'widest down kernel (rj 4 x tm 8) uses 8,192 B');
  assert(workgroupBytes(loraDownWgsl({ f16: false, tm: 1, rj: LORA_RJ_MAX })) === 1024, 'decode down kernel uses 1,024 B');
  assert(loraTm(1) === 1 && loraTm(2) === 4 && loraTm(4) === 4 && loraTm(5) === 8 && loraTm(64) === 8, 'token tiles');
  assert(loraDownGrid(32, 16, 8, 4).join() === '8,2,1' && loraDownGrid(30, 1).join() === '8,1,1' && loraUpGrid(2048, 16, 8).join() === '32,2,1' && loraUpGrid(2049, 1, 1).join() === '33,1,1' && loraUpGrid(70, 13).join() === '2,2,1', 'grids');
  assert(new Uint32Array(loraDownParams(300, 8, 16, 300)).join() === '300,8,16,300', 'down params');
  assert(new Uint32Array(loraUpParams(16, 200, 2, 64)).join() === '16,200,2,64', 'up params { T, dstStride, nm, R }');
  for (const t of tiers) for (const nd of [1, 2] as const) for (const tm of [1, 4, 8]) {
    const code = loraUpWgsl({ f16: t.f16, tm, nd });
    assert((nd === 2) === /\by2\b/.test(code), `${t.name} nd${nd}: y2 binding only on the two destination variant`);
    assert(workgroupBytes(code) === 0, 'the B pass uses no workgroup memory');
  }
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
  const matchCalls = ENGINE.match(/pc\.matchPrefix\([^;]*\);/g) ?? [];
  assert(matchCalls.length >= 6 && matchCalls.length % 2 === 0 && matchCalls.every((c) => /scope: this\.activeLora \?\? undefined/.test(c)), 'every prefix match call (peek and hit pairs: generate, chat, ids and the v0.4 exact slot) is scoped');
  assert(/\{ \.\.\.options, scope: this\.activeLora \}/.test(ENGINE), 'save is scoped');
  assert(/invalidateByScope\(id\)/.test(ENGINE), 'unload drops the adapter snapshots');
  assert(!/needs equal key and value heads/.test(ENGINE) && /loraToEngineOrder\(c, site\.layer, m\.mod, p0\)/.test(ENGINE) && /buildLoraSitePack\(pairs\)/.test(ENGINE), 'unequal head DeltaNet LoRA is accepted, re-ordered to tiled heads, sites fused (stacked A, packed transposed B, module table)');
  assert(/setActiveLora\(id: string \| null\)/.test(ENGINE) && /loadLoraAdapter\(id: string, source: LoraSource\)/.test(ENGINE) && /unloadLoraAdapter\(id: string\)/.test(ENGINE) && /getActiveLora\(\): string \| null/.test(ENGINE) && /listLoraAdapters\(\): string\[\]/.test(ENGINE), 'public API');
});

console.log(`\n${passed} passed, ${failed} failed`);
return failed;
}
