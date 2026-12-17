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
// (read with unpack2x16float, so no shader-f16 is needed to read them) and as f32 on portable-wg-f32. Workgroup memory is 256 B.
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

// ------------------------------------------------------------------------------------------------ WGSL
export interface LoraKernelOpts { /** activations (x, h16) are f16 (the f16 tiers); false = f32 (portable-wg-f32). Also the adapter weight format. */ f16: boolean }
const LORA_WG = 64;
export const LORA_WORKGROUP_BYTES = LORA_WG * 4;

const wload = (f16: boolean, name: string) => (f16
  ? `fn ${name}(i: u32) -> f32 { let v = unpack2x16float(W[i >> 1u]); return select(v.x, v.y, (i & 1u) == 1u); }`
  : `fn ${name}(i: u32) -> f32 { return W[i]; }`);

/** Pass 1: h[t, j] = sum_k A[j, k] x[t, k]. One workgroup per (j, t); grid [r, T, 1]. */
export function loraDownWgsl(o: LoraKernelOpts): string {
  return /* wgsl */ `${o.f16 ? 'enable f16;\n' : ''}struct P { K: u32, r: u32, T: u32, xStride: u32 }
@group(0) @binding(0) var<storage, read> W: array<${o.f16 ? 'u32' : 'f32'}>;
@group(0) @binding(1) var<storage, read> x: array<${o.f16 ? 'f16' : 'f32'}>;
@group(0) @binding(2) var<storage, read_write> h: array<f32>;
@group(0) @binding(3) var<uniform> params: P;
var<workgroup> red: array<f32, ${LORA_WG}>;
${wload(o.f16, 'aw')}
@compute @workgroup_size(${LORA_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let j = wid.x; let tok = wid.y;
  let aBase = j * params.K; let xBase = tok * params.xStride;
  var acc = 0.0;
  for (var k = t; k < params.K; k = k + ${LORA_WG}u) { acc = acc + aw(aBase + k) * f32(x[xBase + k]); }
  red[t] = acc;
  workgroupBarrier();
  for (var s = ${LORA_WG / 2}u; s > 0u; s = s >> 1u) { if (t < s) { red[t] = red[t] + red[t + s]; } workgroupBarrier(); }
  if (t == 0u) { h[tok * params.r + j] = red[0]; }
}
`;
}

/** Pass 2: y[t * dstStride + dstOff + o] += scale * sum_j B[o, j] h[t, j]. One thread per (o, t); grid [ceil(rows / 64), T, 1]. */
export function loraUpWgsl(o: LoraKernelOpts): string {
  return /* wgsl */ `struct P { rows: u32, r: u32, T: u32, dstStride: u32, dstOff: u32, scale: f32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> W: array<${o.f16 ? 'u32' : 'f32'}>;
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: P;
${wload(o.f16, 'bw')}
@compute @workgroup_size(${LORA_WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let o = wid.x * ${LORA_WG}u + t; let tok = wid.y;
  if (o >= params.rows) { return; }
  var acc = 0.0;
  let bBase = o * params.r; let hBase = tok * params.r;
  for (var j = 0u; j < params.r; j = j + 1u) { acc = acc + bw(bBase + j) * h[hBase + j]; }
  let at = tok * params.dstStride + params.dstOff + o;
  y[at] = y[at] + params.scale * acc;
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
export function loraUpParams(rows: number, r: number, T: number, dstStride: number, dstOff: number, scale: number): ArrayBuffer {
  const b = new ArrayBuffer(32), u = new Uint32Array(b), f = new Float32Array(b);
  u[0] = rows; u[1] = r; u[2] = T; u[3] = dstStride; u[4] = dstOff; f[5] = scale;
  return b;
}
export const loraDownGrid = (r: number, T: number): [number, number, number] => [r, T, 1];
export const loraUpGrid = (rows: number, T: number): [number, number, number] => [Math.ceil(rows / LORA_WG), T, 1];
export const loraName = (kind: 'down' | 'up' | 'silumul', f16: boolean): string => `lora-${kind}-${f16 ? 'f16' : 'f32'}`;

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
