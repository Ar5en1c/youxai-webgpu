// SPDX-License-Identifier: Apache-2.0
// Unmerged LoRA hot-swap for the decoder engine: Hugging Face PEFT adapters (adapter_config.json + adapter_model.safetensors) are parsed on the CPU,
// uploaded as tiny GPU buffers next to ONE frozen quantized trunk, and applied at run time as  y += scale * B (A x)  after the trunk's own matmul.
// The trunk is never touched, so setActiveLora(null) restores the exact original arithmetic (the engine dispatches zero extra kernels then).
//
// Math, per targeted linear layer with input x [T, K] (the normed activation the trunk's matmul reads, BEFORE any Hadamard rotation) and output y [T, rows]:
//   h = A x          A [r, K]   (pass 1, a [T, r] scratch)
//   y += scale * B h B [rows, r] (pass 2, written at element offset dstOff of each output row, row stride dstStride)
// scale = lora_alpha / r (use_rslora: lora_alpha / sqrt(r)).
//
// Kernels have no subgroup op on any tier; the f32 variant has no f16 anywhere in the text; adapter weights are stored as packed f16 pairs on the f16 tiers
// (read with unpack2x16float, so no shader-f16 is needed to read them) and as f32 on portable-wg-f32. Workgroup memory is at most 8,192 B.
import type { ModelConfig } from './config';
import { f16ToF32, f32ToF16 } from './gguf/dequant';

// ------------------------------------------------------------------------------------------------ modules and dims
export const LORA_DENSE_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'] as const;
export const LORA_DELTA_MODULES = ['in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj'] as const;
export type LoraModuleName = typeof LORA_DENSE_MODULES[number] | typeof LORA_DELTA_MODULES[number];
const ALL_MODULES: ReadonlySet<string> = new Set<string>([...LORA_DENSE_MODULES, ...LORA_DELTA_MODULES]);

/** Whether `layer` of this model is a Gated DeltaNet layer (qwen35 hybrid) rather than a full-attention layer. */
export const isDeltaLayer = (cfg: ModelConfig, layer: number): boolean => cfg.hybrid?.layerTypes[layer] === 'delta';

/** Modules a layer of this model can carry a LoRA on (the PEFT names). */
export function loraLayerModules(cfg: ModelConfig, layer: number): readonly string[] {
  return isDeltaLayer(cfg, layer) ? LORA_DELTA_MODULES : LORA_DENSE_MODULES;
}

/** Input and output dimensions of one module, or null when the layer does not have it. The attention q_proj of a qwen35 attention layer has 2 * heads * headDim outputs ([q | gate] per head). */
export function loraModuleDims(cfg: ModelConfig, layer: number, mod: string): { inDim: number; outDim: number } | null {
  if (layer < 0 || layer >= cfg.layers) return null;
  if (!loraLayerModules(cfg, layer).includes(mod)) return null;
  const qd = cfg.heads * cfg.headDim, kvd = cfg.kvHeads * cfg.headDim;
  switch (mod) {
    case 'q_proj': return { inDim: cfg.hidden, outDim: cfg.hybrid?.attnOutputGate ? 2 * qd : qd };
    case 'k_proj': case 'v_proj': return { inDim: cfg.hidden, outDim: kvd };
    case 'o_proj': return { inDim: qd, outDim: cfg.hidden };
    case 'gate_proj': case 'up_proj': return { inDim: cfg.hidden, outDim: cfg.intermediate };
    case 'down_proj': return { inDim: cfg.intermediate, outDim: cfg.hidden };
    case 'in_proj_qkv': { const H = cfg.hybrid!.deltaHeads, Hk = cfg.hybrid!.keyHeads ?? H; return { inDim: cfg.hidden, outDim: (2 * Hk + H) * 128 }; }
    case 'in_proj_z': return { inDim: cfg.hidden, outDim: cfg.hybrid!.deltaHeads * 128 };
    case 'out_proj': return { inDim: cfg.hybrid!.deltaHeads * 128, outDim: cfg.hidden };
    default: return null;
  }
}

// ------------------------------------------------------------------------------------------------ adapter data
/** One targeted module: A [r, inDim] and B [outDim, r], row-major f32 (exactly the PEFT tensors, converted). */
export interface LoraPair { r: number; inDim: number; outDim: number; scale: number; A: Float32Array; B: Float32Array }
export interface LoraAdapterData {
  /** Largest rank over the modules. */
  r: number;
  alpha: number;
  rsLora: boolean;
  /** Keyed `${layer}.${module}`. */
  modules: Map<string, LoraPair>;
}
/** The loadLoraAdapter source: parsed data, in-memory PEFT files, or URLs to fetch them from. */
export type LoraSource =
  | LoraAdapterData
  | { adapterConfig: string | Record<string, unknown> | Uint8Array; safetensors: Uint8Array | ArrayBuffer }
  | { adapterConfigUrl: string; safetensorsUrl: string };

export const loraKey = (layer: number, mod: string): string => `${layer}.${mod}`;
export const loraScale = (alpha: number, r: number, rsLora: boolean): number => (rsLora ? alpha / Math.sqrt(r) : alpha / r);

/** Trainable parameters and bytes at the GPU precision. */
export function loraStats(a: LoraAdapterData, f16: boolean): { params: number; gpuBytes: number; modules: number } {
  let params = 0;
  for (const p of a.modules.values()) params += p.r * (p.inDim + p.outDim);
  return { params, gpuBytes: params * (f16 ? 2 : 4), modules: a.modules.size };
}

// ------------------------------------------------------------------------------------------------ safetensors
export interface SafetensorsEntry { dtype: string; shape: number[]; data: Uint8Array }
const bf16ToF32 = (h: number): number => { const u = new Uint32Array(1); u[0] = h << 16; return new Float32Array(u.buffer)[0]; };

/** Minimal safetensors reader: 8 byte little endian header length, JSON header, raw data. Offsets and sizes are validated. */
export function readSafetensors(bytes: Uint8Array | ArrayBuffer): Map<string, SafetensorsEntry> {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (u8.length < 8) throw Error('lora: safetensors file is shorter than its 8 byte header length');
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const hl = Number(dv.getBigUint64(0, true));
  if (!Number.isSafeInteger(hl) || hl < 2 || 8 + hl > u8.length) throw Error(`lora: safetensors header length ${hl} does not fit the file`);
  const header = JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + hl))) as Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
  const base = 8 + hl, out = new Map<string, SafetensorsEntry>();
  for (const [name, t] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const [s, e] = t.data_offsets;
    if (!(s >= 0 && e >= s && base + e <= u8.length)) throw Error(`lora: tensor ${name} data offsets ${s}..${e} are outside the file`);
    const n = t.shape.reduce((a, b) => a * b, 1), bpe = t.dtype === 'F32' ? 4 : t.dtype === 'F16' || t.dtype === 'BF16' ? 2 : 0;
    if (!bpe) throw Error(`lora: tensor ${name} has dtype ${t.dtype}; only F16, BF16 and F32 adapters are supported`);
    if (e - s !== n * bpe) throw Error(`lora: tensor ${name} has ${e - s} bytes, shape ${t.shape.join('x')} ${t.dtype} needs ${n * bpe}`);
    out.set(name, { dtype: t.dtype, shape: t.shape, data: u8.subarray(base + s, base + e) });
  }
  return out;
}

/** A tensor's values as f32 (F16 and BF16 widen exactly; the data may be unaligned, so it is read through a DataView). */
export function tensorToF32(t: SafetensorsEntry): Float32Array {
  const n = t.shape.reduce((a, b) => a * b, 1), out = new Float32Array(n);
  const dv = new DataView(t.data.buffer, t.data.byteOffset, t.data.byteLength);
  if (t.dtype === 'F32') for (let i = 0; i < n; i++) out[i] = dv.getFloat32(4 * i, true);
  else if (t.dtype === 'F16') for (let i = 0; i < n; i++) out[i] = f16ToF32(dv.getUint16(2 * i, true));
  else for (let i = 0; i < n; i++) out[i] = bf16ToF32(dv.getUint16(2 * i, true));
  return out;
}

/** Encode f32 values as safetensors bytes (tests, synthetic exports). */
export function writeSafetensors(tensors: { name: string; dtype: 'F32' | 'F16' | 'BF16'; shape: number[]; values: Float32Array }[]): Uint8Array {
  const header: Record<string, unknown> = {};
  const chunks: Uint8Array[] = [];
  let off = 0;
  for (const t of tensors) {
    const bpe = t.dtype === 'F32' ? 4 : 2, b = new Uint8Array(t.values.length * bpe), dv = new DataView(b.buffer);
    for (let i = 0; i < t.values.length; i++) {
      if (t.dtype === 'F32') dv.setFloat32(4 * i, t.values[i], true);
      else if (t.dtype === 'F16') dv.setUint16(2 * i, f32ToF16(t.values[i]), true);
      else { const u = new Uint32Array(1); new Float32Array(u.buffer)[0] = t.values[i]; dv.setUint16(2 * i, (u[0] + 0x7fff + ((u[0] >>> 16) & 1)) >>> 16, true); }
    }
    header[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: [off, off + b.length] };
    chunks.push(b); off += b.length;
  }
  let hj = new TextEncoder().encode(JSON.stringify(header));
  const pad = (8 - (hj.length % 8)) % 8;
  if (pad) { const p = new Uint8Array(hj.length + pad).fill(0x20); p.set(hj); hj = p; }
  const out = new Uint8Array(8 + hj.length + off);
  new DataView(out.buffer).setBigUint64(0, BigInt(hj.length), true);
  out.set(hj, 8);
  let at = 8 + hj.length;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

// ------------------------------------------------------------------------------------------------ PEFT parsing
const PEFT_KEY = /(?:^|\.)layers\.(\d+)\.(?:self_attn|linear_attn|mlp)\.(\w+)\.lora_([AB])(?:\.[A-Za-z0-9_-]+)?\.weight$/;

/** Parse a PEFT adapter. `cfg` validates every module against the model (layer exists, module exists on that layer type, shapes match). */
export function parsePeftAdapter(config: string | Record<string, unknown> | Uint8Array, safetensors: Uint8Array | ArrayBuffer, cfg?: ModelConfig): LoraAdapterData {
  const ac = (typeof config === 'string' ? JSON.parse(config) : config instanceof Uint8Array ? JSON.parse(new TextDecoder().decode(config)) : config) as Record<string, any>;
  const alpha = Number(ac.lora_alpha ?? ac.r);
  const rCfg = Number(ac.r);
  if (!(rCfg >= 1) || !Number.isInteger(rCfg)) throw Error(`lora: adapter_config.json r = ${String(ac.r)} is not a positive integer`);
  if (!(alpha > 0)) throw Error(`lora: adapter_config.json lora_alpha = ${String(ac.lora_alpha)} must be positive`);
  if (ac.use_dora === true) throw Error('lora: DoRA adapters are not supported');
  if (ac.alpha_pattern && Object.keys(ac.alpha_pattern).length) throw Error('lora: alpha_pattern is not supported');
  if (ac.modules_to_save && ac.modules_to_save.length) throw Error('lora: modules_to_save (full trained modules) is not supported, only LoRA A and B pairs');
  if (ac.fan_in_fan_out === true) throw Error('lora: fan_in_fan_out adapters (GPT-2 style Conv1D) are not supported');
  const peftType = ac.peft_type ?? 'LORA';
  if (peftType !== 'LORA') throw Error(`lora: peft_type ${String(peftType)} is not LORA`);
  const rsLora = ac.use_rslora === true;
  const targets: string[] | null = Array.isArray(ac.target_modules) ? ac.target_modules.map(String) : typeof ac.target_modules === 'string' ? [ac.target_modules] : null;
  const st = readSafetensors(safetensors);
  const as = new Map<string, Float32Array>(), bs = new Map<string, Float32Array>(), shapes = new Map<string, number[]>();
  for (const [name, t] of st) {
    const m = PEFT_KEY.exec(name);
    if (!m) { if (/lora_/.test(name)) throw Error(`lora: cannot map tensor ${name} to a layer module`); continue; }
    const key = loraKey(Number(m[1]), m[2]);
    if (!ALL_MODULES.has(m[2])) throw Error(`lora: tensor ${name} targets module ${m[2]}, which this engine has no kernel for`);
    if (t.shape.length !== 2) throw Error(`lora: ${name} is not a matrix`);
    (m[3] === 'A' ? as : bs).set(key, tensorToF32(t));
    shapes.set(key + '.' + m[3], t.shape);
  }
  if (as.size === 0) throw Error('lora: the adapter file has no lora_A / lora_B tensors');
  const modules = new Map<string, LoraPair>();
  let rMax = 0;
  for (const key of as.keys()) {
    if (!bs.has(key)) throw Error(`lora: ${key} has lora_A but no lora_B`);
    const sa = shapes.get(key + '.A')!, sb = shapes.get(key + '.B')!;
    const r = sa[0];
    if (sb[1] !== r) throw Error(`lora: ${key} lora_A is [${sa.join(', ')}] but lora_B is [${sb.join(', ')}] (rank mismatch)`);
    const [layerS, mod] = [key.slice(0, key.indexOf('.')), key.slice(key.indexOf('.') + 1)];
    if (cfg) {
      const d = loraModuleDims(cfg, Number(layerS), mod);
      if (!d) throw Error(`lora: layer ${layerS} has no ${mod} in this model`);
      if (sa[1] !== d.inDim || sb[0] !== d.outDim) throw Error(`lora: ${key} is ${sa[1]} -> ${sb[0]}, the model's ${mod} is ${d.inDim} -> ${d.outDim}`);
    }
    if (targets && !targets.some((t) => t === mod || mod.endsWith('.' + t))) throw Error(`lora: ${key} is not listed in target_modules ${JSON.stringify(targets)}`);
    modules.set(key, { r, inDim: sa[1], outDim: sb[0], scale: loraScale(alpha, r, rsLora), A: as.get(key)!, B: bs.get(key)! });
    if (r > rMax) rMax = r;
  }
  for (const key of bs.keys()) if (!as.has(key)) throw Error(`lora: ${key} has lora_B but no lora_A`);
  return { r: rMax, alpha, rsLora, modules };
}

/** Deterministic synthetic adapter (tests and benchmarks): A ~ N(0, 1 / K), B ~ N(0, bStd), every layer and module of `targets` (default every module the model has). */
export function createSyntheticLoraAdapter(cfg: ModelConfig, o: { r: number; alpha?: number; seed?: number; bStd?: number; targets?: readonly string[]; layers?: readonly number[]; rsLora?: boolean; zeroB?: boolean }): LoraAdapterData {
  const alpha = o.alpha ?? 2 * o.r, rs = o.rsLora === true;
  let s = (o.seed ?? 1) >>> 0 || 1;
  const u = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return (s + 0.5) / 4294967296; };
  const gauss = () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
  const modules = new Map<string, LoraPair>();
  const layers = o.layers ?? Array.from({ length: cfg.layers }, (_, i) => i);
  for (const li of layers) for (const mod of loraLayerModules(cfg, li)) {
    if (o.targets && !o.targets.includes(mod)) continue;
    const d = loraModuleDims(cfg, li, mod)!;
    const A = new Float32Array(o.r * d.inDim), B = new Float32Array(d.outDim * o.r);
    const sa = 1 / Math.sqrt(d.inDim), sb = o.bStd ?? 0.02;
    for (let i = 0; i < A.length; i++) A[i] = gauss() * sa;
    if (!o.zeroB) for (let i = 0; i < B.length; i++) B[i] = gauss() * sb;
    modules.set(loraKey(li, mod), { r: o.r, inDim: d.inDim, outDim: d.outDim, scale: loraScale(alpha, o.r, rs), A, B });
  }
  return { r: o.r, alpha, rsLora: rs, modules };
}

/** Serialize adapter data as PEFT files (the same names a `peft` export writes), f32 / f16 / bf16 weights. */
export function exportPeftAdapter(a: LoraAdapterData, cfg: ModelConfig, dtype: 'F32' | 'F16' | 'BF16' = 'F32', prefix = 'base_model.model.model.'): { adapterConfig: string; safetensors: Uint8Array } {
  const tensors: Parameters<typeof writeSafetensors>[0] = [];
  const targets = new Set<string>();
  for (const [key, p] of a.modules) {
    const li = Number(key.slice(0, key.indexOf('.'))), mod = key.slice(key.indexOf('.') + 1);
    const block = isDeltaLayer(cfg, li) ? 'linear_attn' : mod.endsWith('gate_proj') || mod === 'up_proj' || mod === 'down_proj' ? 'mlp' : 'self_attn';
    const blk = ['gate_proj', 'up_proj', 'down_proj'].includes(mod) ? 'mlp' : block;
    tensors.push({ name: `${prefix}layers.${li}.${blk}.${mod}.lora_A.weight`, dtype, shape: [p.r, p.inDim], values: p.A });
    tensors.push({ name: `${prefix}layers.${li}.${blk}.${mod}.lora_B.weight`, dtype, shape: [p.outDim, p.r], values: p.B });
    targets.add(mod);
  }
  return { adapterConfig: JSON.stringify({ peft_type: 'LORA', r: a.r, lora_alpha: a.alpha, target_modules: [...targets], use_rslora: a.rsLora, bias: 'none', task_type: 'CAUSAL_LM' }), safetensors: writeSafetensors(tensors) };
}

/** Resolve any LoraSource to parsed data (URLs are fetched). */
export async function resolveLoraSource(src: LoraSource, cfg: ModelConfig): Promise<LoraAdapterData> {
  if ('modules' in src) return src;
  if ('adapterConfigUrl' in src) {
    const [c, w] = await Promise.all([fetch(src.adapterConfigUrl).then((r) => { if (!r.ok) throw Error(`lora: ${src.adapterConfigUrl} -> HTTP ${r.status}`); return r.text(); }),
      fetch(src.safetensorsUrl).then((r) => { if (!r.ok) throw Error(`lora: ${src.safetensorsUrl} -> HTTP ${r.status}`); return r.arrayBuffer(); })]);
    return parsePeftAdapter(c, w, cfg);
  }
  return parsePeftAdapter(src.adapterConfig, src.safetensors, cfg);
}

// ------------------------------------------------------------------------------------------------ GPU packing
/** Weights as the kernels read them: packed f16 pairs (u32 words, low half first) on the f16 tiers, plain f32 on portable-wg-f32. */
export function packLoraWeights(v: Float32Array, f16: boolean): Uint8Array {
  if (!f16) return new Uint8Array(v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength));
  const words = new Uint32Array(Math.ceil(v.length / 2));
  for (let i = 0; i < v.length; i++) words[i >> 1] |= f32ToF16(v[i]) << ((i & 1) * 16);
  return new Uint8Array(words.buffer);
}

// ------------------------------------------------------------------------------------------------ engine row order (unequal head DeltaNets)
/**
 * The Hugging Face (and PEFT) value head order of a Gated DeltaNet is grouped: value head g reads key head floor(g / rep). The GGUF, and so this engine, holds value heads in llama.cpp's tiled order:
 * value head e reads key head e % Hk. Engine block e (128 rows of v / z, or 128 input features of out_proj) is therefore HF block (e % Hk) * rep + floor(e / Hk), with rep = H / Hk. Equal head counts need no change.
 */
export function deltaHeadSource(H: number, Hk: number, e: number): number { return (e % Hk) * (H / Hk) + Math.floor(e / Hk); }

/** The adapter pair of one module with its value head blocks re-ordered from grouped (HF) to tiled (engine) order; the same pair when the module has no value head axis or key and value heads are equal. */
export function loraToEngineOrder(cfg: ModelConfig, layer: number, mod: string, p: LoraPair): LoraPair {
  const hy = cfg.hybrid;
  if (!hy || !isDeltaLayer(cfg, layer)) return p;
  const H = hy.deltaHeads, Hk = hy.keyHeads ?? H;
  if (Hk === H || !(mod === 'in_proj_qkv' || mod === 'in_proj_z' || mod === 'out_proj')) return p;
  if (H % Hk !== 0) throw Error(`lora: DeltaNet value heads ${H} are not a multiple of key heads ${Hk}`);
  const HD = 128;
  if (mod === 'out_proj') {
    // A [r, H * 128]: input feature block e of the engine is HF block deltaHeadSource(e)
    const A = new Float32Array(p.A.length), K = p.inDim;
    for (let j = 0; j < p.r; j++) for (let e = 0; e < H; e++) A.set(p.A.subarray(j * K + deltaHeadSource(H, Hk, e) * HD, j * K + (deltaHeadSource(H, Hk, e) + 1) * HD), j * K + e * HD);
    return { ...p, A };
  }
  // B [rows, r]: the v rows of in_proj_qkv start at 2 * Hk * 128, every row of in_proj_z is a value head row
  const B = new Float32Array(p.B), r = p.r, base = mod === 'in_proj_qkv' ? 2 * Hk * HD : 0;
  for (let e = 0; e < H; e++) {
    const g = deltaHeadSource(H, Hk, e);
    B.set(p.B.subarray((base + g * HD) * r, (base + (g + 1) * HD) * r), (base + e * HD) * r);
  }
  return { ...p, B };
}

/** B [rows, r] -> [r, rows], the layout the up kernel reads coalesced. */
export function transposeLoraB(B: Float32Array, rows: number, r: number): Float32Array {
  const t = new Float32Array(B.length);
  for (let o = 0; o < rows; o++) for (let j = 0; j < r; j++) t[j * rows + o] = B[o * r + j];
  return t;
}

// ------------------------------------------------------------------------------------------------ WGSL
/** f16: activations (x) are f16 (the f16 tiers); false = f32 (portable-wg-f32). Also the adapter weight format. tm: tokens per workgroup (weight reuse); rj: ranks per workgroup of the A pass (x reuse). */
export interface LoraKernelOpts { f16: boolean; tm?: number; rj?: number }
const LORA_WG = 64;
/** Largest workgroup memory any LoRA kernel declares (the A pass: rj * tm * 64 f32 partials, at its widest tile rj 4 x tm 8). Far under the 16,384 B portable limit. */
export const LORA_RJ_MAX = 4, LORA_TM_MAX = 8;
export const LORA_WORKGROUP_BYTES = LORA_RJ_MAX * LORA_TM_MAX * LORA_WG * 4;

/** Token tile for a T token call: decode (T = 1) keeps one token and spends the workgroup on ranks; prefill reuses every adapter weight load across 8 tokens (4 for the short tails of a spec verify). */
export const loraTm = (T: number): number => (T <= 1 ? 1 : T <= 4 ? 4 : LORA_TM_MAX);
/** Ranks per A pass workgroup: 4, so one x load feeds four rank rows. */
export const loraRj = (_T: number): number => LORA_RJ_MAX;

const wload = (f16: boolean, name: string) => (f16
  ? `fn ${name}(i: u32) -> f32 { let v = unpack2x16float(W[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }`
  : `fn ${name}(i: u32) -> f32 { return W[i]; }`);

/**
 * Pass 1: h[t, j] = sum_k A[j, k] x[t, k]. One workgroup per (rj ranks, tm tokens); grid [ceil(r / rj), ceil(T / tm), 1]. Each of the 64 threads walks K in pairs (one u32 of packed f16 weights or two f32),
 * keeps rj * tm f32 partial sums in registers (the loops below are unrolled in the source), and the partials are tree reduced in workgroup memory. A weight word is read once per tm tokens and an x pair once per
 * rj ranks. Rows and tokens past r and T are clamped on load and skipped on store. K must be even.
 */
export function loraDownWgsl(o: LoraKernelOpts): string {
  const RJ = o.rj ?? LORA_RJ_MAX, TM = o.tm ?? 1, f16 = o.f16, N = RJ * TM;
  const xl: string[] = [], wl: string[] = [], fm: string[] = [], rd: string[] = [], st: string[] = [];
  for (let m = 0; m < TM; m++) xl.push(`    let xb${m} = min(t0 + ${m}u, params.T - 1u) * params.xStride + 2u * kp; let x${m} = vec2<f32>(f32(x[xb${m}]), f32(x[xb${m} + 1u]));`);
  for (let j = 0; j < RJ; j++) {
    wl.push(`    let w${j} = aw2(min(j0 + ${j}u, params.r - 1u) * K2 + kp);`);
    for (let m = 0; m < TM; m++) fm.push(`    a${j * TM + m} = a${j * TM + m} + w${j}.x * x${m}.x + w${j}.y * x${m}.y;`);
  }
  const decl = Array.from({ length: N }, (_, i) => `  var a${i} = 0.0;`).join('\n');
  const put = Array.from({ length: N }, (_, i) => `  red[${i * LORA_WG}u + t] = a${i};`).join('\n');
  for (let i = 0; i < N; i++) rd.push(`    if (t < s) { red[${i * LORA_WG}u + t] = red[${i * LORA_WG}u + t] + red[${i * LORA_WG}u + t + s]; }`);
  for (let j = 0; j < RJ; j++) for (let m = 0; m < TM; m++) st.push(`  if (t == ${j * TM + m}u && j0 + ${j}u < params.r && t0 + ${m}u < params.T) { h[(t0 + ${m}u) * params.r + j0 + ${j}u] = red[${(j * TM + m) * LORA_WG}u]; }`);
  return /* wgsl */ `${f16 ? 'enable f16;\n' : ''}struct P { K: u32, r: u32, T: u32, xStride: u32 }
@group(0) @binding(0) var<storage, read> W: array<${f16 ? 'u32' : 'f32'}>;
@group(0) @binding(1) var<storage, read> x: array<${f16 ? 'f16' : 'f32'}>;
@group(0) @binding(2) var<storage, read_write> h: array<f32>;
@group(0) @binding(3) var<uniform> params: P;
var<workgroup> red: array<f32, ${N * LORA_WG}>;
${f16 ? 'fn aw2(i2: u32) -> vec2<f32> { return unpack2x16float(W[i2]); }' : 'fn aw2(i2: u32) -> vec2<f32> { return vec2<f32>(W[2u * i2], W[2u * i2 + 1u]); }'}
@compute @workgroup_size(${LORA_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let j0 = wid.x * ${RJ}u; let t0 = wid.y * ${TM}u; let K2 = params.K >> 1u;
${decl}
  for (var kp = t; kp < K2; kp = kp + ${LORA_WG}u) {
${xl.join('\n')}
${wl.join('\n')}
${fm.join('\n')}
  }
${put}
  workgroupBarrier();
  for (var s = ${LORA_WG / 2}u; s > 0u; s = s >> 1u) {
${rd.join('\n')}
    workgroupBarrier();
  }
${st.join('\n')}
}
`;
}

/** Modules one site (one matmul input) can carry: q k v, in_proj_qkv + in_proj_z, gate + up. */
export const LORA_SITE_MODS_MAX = 3;
/** One module of a fused site: its output rows, rank, offset into the site's h row and into the packed transposed B, where its rows land in the destination, and its scale. `sel` picks y (0) or y2 (1). */
export interface LoraSiteMod { rows: number; r: number; hOff: number; bOff: number; dstOff: number; scale: number; sel: number }
export interface LoraSitePack { K: number; R: number; totalRows: number; nm: number; A: Float32Array; Bt: Float32Array; table: Uint32Array }

/**
 * Fuse the modules of one site: every module reads the same x, so their A matrices stack into one [sum r, K] matrix (ONE A pass dispatch, h rows of sum r), and their transposed B matrices pack into one flat
 * array that ONE B pass dispatch walks through a small module table. `pairs` are in engine order, `dstOff` is where the module's rows land in the destination row, `sel` the destination binding.
 */
export function buildLoraSitePack(pairs: { p: LoraPair; dstOff: number; sel?: number }[]): LoraSitePack {
  if (pairs.length < 1 || pairs.length > LORA_SITE_MODS_MAX) throw Error(`lora: a site carries 1 to ${LORA_SITE_MODS_MAX} modules, got ${pairs.length}`);
  const K = pairs[0].p.inDim;
  let R = 0, totalRows = 0, bLen = 0;
  for (const { p } of pairs) { if (p.inDim !== K) throw Error('lora: the modules of one site must read the same input width'); R += p.r; totalRows += p.outDim; bLen += p.r * p.outDim + ((p.r * p.outDim) & 1); }
  const A = new Float32Array(R * K), Bt = new Float32Array(bLen), table = new Uint32Array(LORA_SITE_MODS_MAX * 8), tf = new Float32Array(table.buffer);
  let hOff = 0, bOff = 0;
  pairs.forEach(({ p, dstOff, sel }, i) => {
    A.set(p.A, hOff * K);
    Bt.set(transposeLoraB(p.B, p.outDim, p.r), bOff);
    table[i * 8] = p.outDim; table[i * 8 + 1] = p.r; table[i * 8 + 2] = hOff; table[i * 8 + 3] = bOff; table[i * 8 + 4] = dstOff; tf[i * 8 + 5] = p.scale; table[i * 8 + 6] = sel ?? 0;
    hOff += p.r; bOff += p.r * p.outDim + ((p.r * p.outDim) & 1);
  });
  return { K, R, totalRows, nm: pairs.length, A, Bt, table };
}

/**
 * Pass 2 (all modules of a site): y[t * dstStride + dstOff_m + o] += scale_m * sum_j Bt_m[j, o] h[t, hOff_m + j]. Bt_m is B transposed to [r, rows] (transposeLoraB), so the 64 threads of a workgroup read consecutive
 * weights of every rank row. One thread per output row of the stacked modules and tm tokens: a weight is read once per tm tokens. Grid [ceil(totalRows / 64), ceil(T / tm), 1]. nd 2 adds a second destination
 * binding y2 (the split SwiGLU writes gate and up rows to two scratch buffers); a one destination site binds only y.
 * Bindings: 0 W (packed Bt), 1 h, 2 y, [3 y2], then the module table (read only storage) and the uniform { T, dstStride, nm, R }.
 */
export function loraUpWgsl(o: LoraKernelOpts & { nd?: 1 | 2 }): string {
  const TM = o.tm ?? 1, nd = o.nd ?? 1, tabB = nd === 2 ? 4 : 3;
  const decl = Array.from({ length: TM }, (_, m) => `  let hb${m} = min(t0 + ${m}u, params.T - 1u) * params.R + m.hOff; var a${m} = 0.0;`).join('\n');
  const fm = Array.from({ length: TM }, (_, m) => `    a${m} = a${m} + b * h[hb${m} + j];`).join('\n');
  const store = (m: number) => {
    const at = `let at = (t0 + ${m}u) * params.dstStride + m.dstOff + o; let d = m.scale * a${m};`;
    return nd === 2 ? `  if (t0 + ${m}u < params.T) { ${at} if (m.sel == 0u) { y[at] = y[at] + d; } else { y2[at] = y2[at] + d; } }`
      : `  if (t0 + ${m}u < params.T) { ${at} y[at] = y[at] + d; }`;
  };
  return /* wgsl */ `struct Mod { rows: u32, r: u32, hOff: u32, bOff: u32, dstOff: u32, scale: f32, sel: u32, p7: u32 }
struct P { T: u32, dstStride: u32, nm: u32, R: u32 }
@group(0) @binding(0) var<storage, read> W: array<${o.f16 ? 'u32' : 'f32'}>;
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${nd === 2 ? '@group(0) @binding(3) var<storage, read_write> y2: array<f32>;\n' : ''}@group(0) @binding(${tabB}) var<storage, read> tab: array<Mod>;
@group(0) @binding(${tabB + 1}) var<uniform> params: P;
${wload(o.f16, 'bw')}
@compute @workgroup_size(${LORA_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  var o = wid.x * ${LORA_WG}u + t; let t0 = wid.y * ${TM}u;
  var mi = 0u;
  for (var k = 0u; k + 1u < params.nm; k = k + 1u) { let rk = tab[k].rows; if (mi == k && o >= rk) { o = o - rk; mi = k + 1u; } }
  let m = tab[mi];
  if (o >= m.rows) { return; }
${decl}
  for (var j = 0u; j < m.r; j = j + 1u) {
    let b = bw(m.bOff + j * m.rows + o);
${fm}
  }
${Array.from({ length: TM }, (_, i) => store(i)).join('\n')}
}
`;
}

/** Split SwiGLU (only when a LoRA targets gate_proj or up_proj of the layer): h = silu(g) * u with g and u the f32 gate and up rows (LoRA delta already added). */
export function loraSiluMulWgsl(outF16: boolean): string {
  return /* wgsl */ `${outF16 ? 'enable f16;\n' : ''}struct P { n: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> g: array<f32>;
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> h: array<${outF16 ? 'f16' : 'f32'}>;
@group(0) @binding(3) var<uniform> params: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let a = g[i];
  let e = a / (1.0 + exp(-a)) * u[i];
  h[i] = ${outF16 ? 'f16(e)' : 'e'};
}
`;
}

export const loraDownParams = (K: number, r: number, T: number, xStride: number): ArrayBuffer => new Uint32Array([K, r, T, xStride]).buffer;
export const loraUpParams = (T: number, dstStride: number, nm: number, R: number): ArrayBuffer => new Uint32Array([T, dstStride, nm, R]).buffer;
export const loraDownGrid = (r: number, T: number, tm: number = loraTm(T), rj: number = LORA_RJ_MAX): [number, number, number] => [Math.ceil(r / rj), Math.ceil(T / tm), 1];
export const loraUpGrid = (rows: number, T: number, tm: number = loraTm(T)): [number, number, number] => [Math.ceil(rows / LORA_WG), Math.ceil(T / tm), 1];
export const loraName = (kind: 'down' | 'up' | 'silumul', f16: boolean, tm = 1, nd = 1): string => `lora-${kind}-${f16 ? 'f16' : 'f32'}${kind === 'silumul' ? '' : `-tm${tm}`}${kind === 'up' && nd === 2 ? '-nd2' : ''}`;

// ------------------------------------------------------------------------------------------------ CPU references (f64 accumulate)
/** y[t * dstStride + dstOff + o] += scale * (B (A x[t]))[o], every product and sum in f64, the operands rounded the way the GPU holds them (xRound / weights as given). */
export function loraApplyRef(x: ArrayLike<number>, T: number, p: Pick<LoraPair, 'r' | 'inDim' | 'outDim' | 'A' | 'B'>, scale: number, y: Float32Array | Float64Array, dstStride: number, dstOff: number): void {
  const { r, inDim: K, outDim: rows, A, B } = p;
  for (let t = 0; t < T; t++) {
    const h = new Float64Array(r);
    for (let j = 0; j < r; j++) { let a = 0; for (let k = 0; k < K; k++) a += A[j * K + k] * x[t * K + k]; h[j] = a; }
    for (let o = 0; o < rows; o++) { let a = 0; for (let j = 0; j < r; j++) a += B[o * r + j] * h[j]; y[t * dstStride + dstOff + o] += scale * a; }
  }
}
/** Exact f64 SwiGLU with the LoRA deltas on gate and up applied BEFORE the activation: silu(g + dG) * (u + dU). */
export function swigluLoraRef(g: ArrayLike<number>, u: ArrayLike<number>, dG: ArrayLike<number> | null, dU: ArrayLike<number> | null): Float64Array {
  const out = new Float64Array(g.length);
  for (let i = 0; i < g.length; i++) { const a = g[i] + (dG ? dG[i] : 0), b = u[i] + (dU ? dU[i] : 0); out[i] = a / (1 + Math.exp(-a)) * b; }
  return out;
}

// ------------------------------------------------------------------------------------------------ v0.4 per-column adapters (generateMany)
/** One run of batch columns that share an adapter: columns [c0, c1) carry adapter `loraId` (index `index` in the plan's adapter list, 0 = none). */
export interface LoraColumnGroup { loraId: string | null; index: number; c0: number; c1: number }
/** A column plan: `order[c]` is the stream in column c, `adapters[0]` is null (no adapter), and `groups` the contiguous adapter runs over the columns. */
export interface LoraColumnPlan { order: number[]; adapters: (string | null)[]; groups: LoraColumnGroup[]; columnAdapter: number[] }

/**
 * Lay N streams out as batch columns so every adapter's streams are contiguous: the plain trunk (null, adapter index 0) first, then each adapter
 * in the order it first appears, streams in their own order inside a run. A trunk GEMV runs once over all N columns; each adapter's A and B passes
 * then run once over its own run of columns (a column range of the same LoRA kernels), so one frozen trunk pass serves Base, Apply and DOM-PI
 * streams at once. Every column's arithmetic is the single stream arithmetic of its adapter (the A and B kernels keep one accumulator per token).
 */
export function planLoraColumnGroups(loraIds: readonly (string | null | undefined)[]): LoraColumnPlan {
  const adapters: (string | null)[] = [null];
  for (const id of loraIds) { const k = id ?? null; if (k !== null && !adapters.includes(k)) adapters.push(k); }
  const idx = loraIds.map((id) => adapters.indexOf(id ?? null));
  const order = loraIds.map((_, i) => i).sort((a, b) => idx[a] - idx[b] || a - b);
  const groups: LoraColumnGroup[] = [];
  order.forEach((s, c) => {
    const g = groups[groups.length - 1];
    if (g && g.index === idx[s]) g.c1 = c + 1;
    else groups.push({ loraId: adapters[idx[s]], index: idx[s], c0: c, c1: c + 1 });
  });
  return { order, adapters, groups, columnAdapter: order.map((s) => idx[s]) };
}
