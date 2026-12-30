// SPDX-License-Identifier: Apache-2.0
// LFM3 on WebGPU, straight from a standard GGUF: LFM3-Omni's text trunk generates, the d1 decision model answers in one pass.
//
// Every matmul is the shared GGML GEMM (prefill) or GEMV (one token) over the file's own blocks; attention, the RoPE prologue and the argmax are the
// kernels of the other families. New here are the short convolution, the per-head gate, the sandwich norms (kernels.ts) and two attention masks:
//   window layers  the K / V cache keeps every row, the prefill kernel masks what is out of the window, and a decode step binds K and V from the first
//                  row it may read (a row is 256 B, so any row is a legal binding offset)
//   d1             the full attention layers read both ways, so its whole prompt is one pass and nothing is kept
//
// The convolution state is the last 6 gated inputs of each conv layer (48 KB a layer at width 2048). A checkpoint copies those, so a prompt prefix can be
// reused: rewind(checkpoint) puts them back and moves the write position; the K / V rows before it are still there.
import { Qwen3Engine, type EngineOptions } from '../engine';
import type { BpeTokenizer } from '../tokenizer';
import { parseGguf, rowBytes, type GgufFile, type GgufSource } from '../gguf/reader';
import { openGgufSource, tensorReader, coalescingReader, resolveCoalesceConfig, STREAM_CHUNK, type GgufLoadOptions, type GgufTensorReader } from '../gguf/load';
import { normalizeCacheOption } from '../gguf/opfsCache';
import { ggufTokenizer } from '../gguf/tokenizer';
import { gpuQuant, gpuRowWords, repackInto } from '../gguf/dequant';
import { planRowSplit, type RowSlice } from '../gguf/rowSplit';
import { ggmlGemvWgsl, ggmlGemvName, ggmlGemvGrid, ggmlGemvParams, ggmlGemvRowTile, ggmlEmbedWgsl, ggmlEmbedParams, isKMcGpuType, type GgmlGemvOpts, type GgmlMode } from '../gguf/wgsl';
import { runFastGgmlSelfTest, type FastGgmlCase, type FastGgmlBlkCase } from '../gguf/selftest';
import { isAppleAdapter, isNvidiaAdapter } from '../mtpModel';
import { GGML } from '../gguf/reader';
import { ggmlBlkWgsl, ggmlBlkName, ggmlBlkGrid, ggmlBlkPlan, ggmlBlkSharedBytes, GGML_BLK_FULL, type GgmlBlkOpts } from '../gguf/gemmBlk';
import { ggmlGemmWgsl, ggmlGemmName, ggmlGemmGrid, ggmlGemmShort, type GgmlGemmOpts } from '../gguf/gemm';
import { CAST_F16_WGSL } from '../kernels/gemm';
import { prologueWgsl, ARGMAX_PARTIAL_WGSL, ARGMAX_FINAL_WGSL, ARGMAX_PER, type ReduceMode } from '../kernels/misc';
import { attnDecodeWgsl, ATTN_MERGE_WGSL, partStride } from '../kernels/attention';
import { attnPrefillWgsl, attnPrefillStorageBytes, type AttnPrefillMask } from '../kernels/attnPrefill';
import { readLfm3Config, type Lfm3Config, type Lfm3LayerKind } from './config';
import { postNormAddWgsl, shortConvWgsl, convStateWgsl, headGateWgsl } from './kernels';
import { decisionPrompt, decisionAnswer, type Lfm3Question, type Lfm3Answer } from './decision';

interface Mat { type: number; rows: number; K: number; slices: (RowSlice & { buf: GPUBuffer })[] }
interface Layer {
  kind: Lfm3LayerKind; norm: GPUBuffer; postNorm: GPUBuffer | null; ffnNorm: GPUBuffer; ffnPost: GPUBuffer | null; gate: Mat; up: Mat; down: Mat; out: Mat;
  /** conv: [b | c | x]. attention: q, k, v (one row block) and the head gate. */
  proj: Mat[]; headGate?: Mat; qkNorm?: GPUBuffer; k?: GPUBuffer; v?: GPUBuffer; conv?: GPUBuffer; state?: [GPUBuffer, GPUBuffer];
}
export interface Lfm3Options extends Pick<EngineOptions, 'reduce' | 'precision' | 'deviceLimits' | 'onProgress' | 'timestamps' | 'skipSelfTest'>, GgufLoadOptions {
  /** Longest prompt plus reply (default 4096; a decision model 2048, and its scratch grows with it because a prompt is one pass). */
  maxContext?: number;
  /** Most tokens of one prefill pass (default 256). A decision model always takes maxContext. */
  prefillChunk?: number;
}
/** The state behind the first `position` tokens (see the file header). Free it with destroy(). */
export interface Lfm3Checkpoint { position: number; destroy(): void }
type Bind = GPUBuffer | GPUBufferBinding;
type Grid = [number, number, number];
interface Op { p: GPUComputePipeline; bg: GPUBindGroup; grid: Grid }

const CHUNK = 64; // keys per workgroup of the decode attention
const SU = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

export class Lfm3Engine {
  readonly adapterInfo: Record<string, string> = {};
  readonly errors: string[] = [];
  lost: string | null = null;
  loadMs = 0; weightBytes = 0; bufferBytes = 0;
  lastStopReason: 'eos' | 'length' | 'context' | 'aborted' | null = null;
  private layers: Layer[] = [];
  private embed!: Mat; private head!: Mat; private finalNorm!: GPUBuffer;
  private rope!: { global: GPUBuffer; window: GPUBuffer };
  private B!: Record<'ids' | 'x' | 'x16' | 'proj' | 'gate' | 'q' | 'att' | 'a16' | 'h16' | 'y' | 'logits' | 'argPart' | 'part', GPUBuffer>;
  private zero!: GPUBuffer; private logitsRead!: GPUBuffer; private reads: GPUBuffer[] = []; private readN = 0;
  private pipes = new Map<string, GPUComputePipeline>();
  private uni: GPUBuffer[] = []; private uniUsed = 0;
  private par = 0; private pos = 0; private busy = false; private own: GPUBuffer[] = [];
  private fastQ4 = true; private fastK = true; private fastBlk = true; private readonly skipSelfTest: boolean;
  readonly maxContext: number; readonly maxCols: number;

  private constructor(readonly device: GPUDevice, readonly cfg: Lfm3Config, readonly tok: BpeTokenizer, private reduce: ReduceMode, private f16: boolean, opts: Lfm3Options) {
    this.maxContext = Math.min(opts.maxContext ?? (cfg.decision ? 2048 : 4096), cfg.contextLength);
    this.maxCols = cfg.decision ? this.maxContext : Math.min(opts.prefillChunk ?? 256, this.maxContext);
    this.skipSelfTest = !!opts.skipSelfTest;
    device.addEventListener?.('uncapturederror', (e) => { this.errors.push(String((e as GPUUncapturedErrorEvent).error?.message ?? e)); });
    device.lost.then((i) => { this.lost = i.message || i.reason || 'lost'; }).catch(() => { this.lost = 'lost'; });
  }

  static async loadGguf(source: GgufSource, opts: Lfm3Options = {}): Promise<Lfm3Engine> {
    const t0 = performance.now();
    const checkAborted = () => {
      if (opts.signal?.aborted) {
        if (typeof opts.signal.throwIfAborted === 'function') opts.signal.throwIfAborted();
        throw opts.signal.reason ?? new Error('gguf: load aborted');
      }
    };
    const cacheOpt = normalizeCacheOption(opts.cache);
    const maxAttempts = cacheOpt?.fallbackOnError ? 3 : 2;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      checkAborted();
      const useCache = attempt < 2 ? opts.cache : 'none';
      const src = await openGgufSource(source, { fetch: opts.fetch, fetchCache: opts.fetchCache, signal: opts.signal, cache: useCache });
      const ownsSrc = src !== source;
      try {
        const file = await parseGguf(src, { signal: opts.signal }), r = tensorReader(src, file);
        const cfg = await readLfm3Config(file, r.readF32), tok = ggufTokenizer(file);
        checkAborted();
        const dv = await Qwen3Engine.openDevice({ reduce: opts.reduce, precision: opts.precision, deviceLimits: opts.deviceLimits, timestamps: opts.timestamps, skipSelfTest: opts.skipSelfTest });
        try {
          checkAborted();
          const e = new Lfm3Engine(dv.device, cfg, tok, dv.reduce, dv.hasF16, opts);
          for (const k of ['vendor', 'architecture', 'device', 'description'] as const) e.adapterInfo[k] = String(dv.adapter.info?.[k] ?? '');
          e.adapterInfo.tier = !dv.hasF16 ? 'portable-wg-f32' : dv.reduce === 'subgroup' ? 'fast-sg32-f16' : 'portable-wg-f16';
          e.adapterInfo.reduceReason = dv.reduceWhy;
          e.adapterInfo.modelCache = src.cacheStatus ?? 'none';
          e.fastQ4 = !isAppleAdapter(e.adapterInfo.vendor, e.adapterInfo.device);
          await e.loadWeights(file, r, opts);
          checkAborted();
          if (ownsSrc) await src.finalize?.(opts.signal);
          e.adapterInfo.modelCache = src.cacheStatus ?? 'none';
          checkAborted();
          await e.verifyFastGgmlKernels();
          checkAborted();
          e.allocate();
          e.loadMs = performance.now() - t0;
          return e;
        } catch (err) { dv.device.destroy(); throw err; }
      } catch (err) {
        if (ownsSrc) await src.close?.().catch(() => {});
        if ((err as { code?: string })?.code === 'FILE_CHANGED' && attempt + 1 < maxAttempts && !opts.signal?.aborted) {
          if (attempt === 1) {
            try { cacheOpt?.onCacheError?.(err); } catch { /* ignore callback error */ }
          }
          continue;
        }
        throw err;
      } finally {
        if (ownsSrc) await src.close?.().catch(() => {});
      }
    }
    throw Error('gguf: unexpected load retry exhaustion');
  }

  // ------------------------------------------------------------------------------------------------------------------------------ memory
  private buf(label: string, size: number, usage: number = SU()): GPUBuffer {
    const b = this.device.createBuffer({ label, size: Math.ceil(size / 4) * 4, usage });
    this.bufferBytes += b.size; this.own.push(b);
    return b;
  }

  private async loadWeights(file: GgufFile, rIn: GgufTensorReader, opts: Lfm3Options): Promise<void> {
    const { windowBytes, prefetch } = resolveCoalesceConfig({ deviceLimits: opts.deviceLimits, coalesce: opts.coalesce });
    const r = coalescingReader(rIn, windowBytes, prefetch, opts.signal);
    try {
    const c = this.cfg, d = this.device, W = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    let total = 0; for (const t of file.tensors.values()) total += Math.max(0, t.byteLength);
    const add = (n: number) => { this.weightBytes += n; opts.onProgress?.({ phase: 'weights', loaded: this.weightBytes, total }); };
    let raw: Uint8Array = new Uint8Array(0), gpu: Uint8Array = new Uint8Array(0);
    const grow = (a: Uint8Array, n: number) => (a.length >= n ? a : new Uint8Array(Math.max(n, STREAM_CHUNK)));
    const mat = async (name: string, rows: number, K: number): Promise<Mat> => {
      const t = file.tensors.get(name);
      if (!t) throw Error(`lfm3: tensor ${name} is missing`);
      if (t.ne[0] !== K || t.ne[1] !== rows) throw Error(`lfm3: ${name} is ${t.ne.join('x')}, the config needs ${K}x${rows}`);
      gpuQuant(t.type);
      const fr = rowBytes(t.type, K), gr = gpuRowWords(t.type, K) * 4, plan = planRowSplit(rows, gr, d.limits), step = Math.max(1, Math.floor(STREAM_CHUNK / Math.max(fr, gr)));
      raw = grow(raw, step * fr); gpu = grow(gpu, step * gr);
      const slices: Mat['slices'] = [];
      for (const sl of plan.slices) {
        const b = this.buf(name, sl.bytes, W); slices.push({ ...sl, buf: b });
        for (let at = sl.row0, end = sl.row0 + sl.rows; at < end; at += step) {
          const n = Math.min(step, end - at), bytes = n * fr;
          let v: Uint8Array;
          if (r.readView) {
            v = await r.readView(t, at * fr, bytes, raw);
          } else {
            const cap = raw.length;
            v = await r.readInto(t, at * fr, raw.subarray(0, bytes));
            raw = new Uint8Array(v.buffer, 0, cap);
          }
          d.queue.writeBuffer(b, (at - sl.row0) * gr, repackInto(t.type, v, gpu) as Uint8Array<ArrayBuffer>);
        }
      }
      add(t.byteLength);
      return { type: t.type, rows, K, slices };
    };
    const put = (label: string, v: Float32Array) => { const b = this.buf(label, v.byteLength, W); d.queue.writeBuffer(b, 0, v as Float32Array<ArrayBuffer>); return b; };
    const vec = async (name: string, n: number) => {
      const v = await r.readF32(name);
      if (v.length !== n) throw Error(`lfm3: ${name} has ${v.length} values, expected ${n}`);
      add(file.tensors.get(name)!.byteLength);
      return put(name, v);
    };
    // Stream all model tensors in ascending file-offset order so coalesced prefetch windows advance sequentially.
    const kvd = c.kvHeads * c.headDim, H = c.hidden;
    type LoadJobInput =
      | { kind: 'mat'; name: string; rows: number; K: number }
      | { kind: 'vec'; name: string; n: number }
      | { kind: 'f32'; name: string; n: number };
    type LoadJob = LoadJobInput & { off: number };
    const jobs: LoadJob[] = [];
    const seenJob = new Set<string>();
    const addJob = (j: LoadJobInput) => {
      if (seenJob.has(j.name)) return;
      seenJob.add(j.name);
      const t = file.tensors.get(j.name);
      jobs.push({ ...j, off: t ? t.absOffset : Number.MAX_SAFE_INTEGER });
    };
    addJob({ kind: 'mat', name: 'token_embd.weight', rows: c.vocab, K: H });
    if (!c.tied) addJob({ kind: 'mat', name: 'output.weight', rows: c.vocab, K: H });
    addJob({ kind: 'vec', name: 'output_norm.weight', n: H });
    for (const [i, kind] of c.layers.entries()) {
      const p = `blk.${i}.`;
      addJob({ kind: 'vec', name: p + 'attn_norm.weight', n: H });
      if (c.postNorms) addJob({ kind: 'vec', name: p + 'post_attention_norm.weight', n: H });
      addJob({ kind: 'vec', name: p + 'ffn_norm.weight', n: H });
      if (c.postNorms) addJob({ kind: 'vec', name: p + 'post_ffw_norm.weight', n: H });
      addJob({ kind: 'mat', name: p + 'ffn_gate.weight', rows: c.intermediate, K: H });
      addJob({ kind: 'mat', name: p + 'ffn_up.weight', rows: c.intermediate, K: H });
      addJob({ kind: 'mat', name: p + 'ffn_down.weight', rows: H, K: c.intermediate });
      addJob({ kind: 'mat', name: p + (kind === 'conv' ? 'shortconv.out_proj.weight' : 'attn_output.weight'), rows: H, K: H });
      if (kind === 'conv') {
        addJob({ kind: 'mat', name: p + 'shortconv.in_proj.weight', rows: 3 * H, K: H });
        addJob({ kind: 'vec', name: p + 'shortconv.conv.weight', n: H * c.convKernel });
      } else {
        addJob({ kind: 'mat', name: p + 'attn_q.weight', rows: H, K: H });
        addJob({ kind: 'mat', name: p + 'attn_k.weight', rows: kvd, K: H });
        addJob({ kind: 'mat', name: p + 'attn_v.weight', rows: kvd, K: H });
        addJob({ kind: 'mat', name: p + 'attn_gate.weight', rows: c.heads, K: H });
        addJob({ kind: 'f32', name: p + 'attn_q_norm.weight', n: c.headDim });
        addJob({ kind: 'f32', name: p + 'attn_k_norm.weight', n: c.headDim });
      }
    }
    jobs.sort((a, b) => a.off - b.off);
    const mats = new Map<string, Mat>();
    const vecs = new Map<string, GPUBuffer>();
    const f32s = new Map<string, Float32Array>();
    for (const j of jobs) {
      if (j.kind === 'mat') mats.set(j.name, await mat(j.name, j.rows, j.K));
      else if (j.kind === 'vec') vecs.set(j.name, await vec(j.name, j.n));
      else {
        const v = await r.readF32(j.name);
        if (v.length !== j.n) throw Error(`lfm3: ${j.name} has ${v.length} values, expected ${j.n}`);
        f32s.set(j.name, v);
      }
    }
    this.embed = mats.get('token_embd.weight')!;
    this.head = c.tied ? this.embed : mats.get('output.weight')!;
    this.finalNorm = vecs.get('output_norm.weight')!;
    for (const [i, kind] of c.layers.entries()) {
      const p = `blk.${i}.`;
      const L: Layer = {
        kind, norm: vecs.get(p + 'attn_norm.weight')!, postNorm: c.postNorms ? vecs.get(p + 'post_attention_norm.weight')! : null,
        ffnNorm: vecs.get(p + 'ffn_norm.weight')!, ffnPost: c.postNorms ? vecs.get(p + 'post_ffw_norm.weight')! : null,
        gate: mats.get(p + 'ffn_gate.weight')!, up: mats.get(p + 'ffn_up.weight')!, down: mats.get(p + 'ffn_down.weight')!,
        out: mats.get(p + (kind === 'conv' ? 'shortconv.out_proj.weight' : 'attn_output.weight'))!, proj: [],
      };
      if (kind === 'conv') {
        L.proj = [mats.get(p + 'shortconv.in_proj.weight')!];
        L.conv = vecs.get(p + 'shortconv.conv.weight')!;
        const st = (c.convKernel - 1) * H * 4;
        if (!c.decision) L.state = [this.buf(p + 'state0', st), this.buf(p + 'state1', st)];
      } else {
        L.proj = [mats.get(p + 'attn_q.weight')!, mats.get(p + 'attn_k.weight')!, mats.get(p + 'attn_v.weight')!];
        L.headGate = mats.get(p + 'attn_gate.weight')!;
        const qk = new Float32Array(2 * c.headDim), qn = f32s.get(p + 'attn_q_norm.weight')!, kn = f32s.get(p + 'attn_k_norm.weight')!;
        qk.set(qn, 0); qk.set(kn, c.headDim); L.qkNorm = put(p + 'qk_norm', qk);
        L.k = this.buf(p + 'k', kvd * this.maxContext * 2); L.v = this.buf(p + 'v', kvd * this.maxContext * 2);
      }
      this.layers.push(L);
    }
    } finally { r.dispose(); }
  }

  private allocate(): void {
    const c = this.cfg, C = this.maxCols, H = c.hidden, a = this.f16 ? 2 : 4, D = c.headDim, half = D / 2, f = Math.fround;
    const parts = Math.ceil(c.vocab / (256 * ARGMAX_PER));
    const size = { ids: C * 4, x: C * H * 4, x16: C * H * a, proj: C * 3 * H * 4, gate: C * c.heads * 4, q: C * H * 4, att: C * H * 4, a16: C * H * a, h16: C * c.intermediate * a, y: C * H * 4,
      logits: c.vocab * 4, argPart: parts * 8, part: c.heads * Math.ceil(this.maxContext / CHUNK) * partStride(D) * 4 };
    this.B = Object.fromEntries(Object.entries(size).map(([k, n]) => [k, this.buf(k, n)])) as typeof this.B;
    this.zero = this.buf('zero-state', (c.convKernel - 1) * H * 4);
    const table = (inv: Float32Array) => {
      const t = new Float32Array(this.maxContext * half * 2);
      for (let p = 0; p < this.maxContext; p++) for (let i = 0; i < half; i++) { const an = f(f(p) * inv[i]); t[(p * half + i) * 2] = Math.cos(an); t[(p * half + i) * 2 + 1] = Math.sin(an); }
      const b = this.buf('rope', t.byteLength); this.device.queue.writeBuffer(b, 0, t); return b;
    };
    this.rope = { global: table(c.invFreqGlobal), window: table(c.invFreqWindow) };
    const rd = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    this.logitsRead = this.buf('logits-read', c.vocab * 4, rd);
    this.reads = [0, 1, 2, 3].map((i) => this.buf('read' + i, 16, rd));
    if (attnPrefillStorageBytes(D, 4, this.BQ, 32, this.reduce) > this.device.limits.maxComputeWorkgroupStorageSize) throw Error('lfm3: the prefill attention does not fit this device');
  }

  // ------------------------------------------------------------------------------------------------------------------------------ encoding
  private get BQ(): number { return attnPrefillStorageBytes(128, 4, 8, 32, this.reduce) <= this.device.limits.maxComputeWorkgroupStorageSize ? 8 : 4; }

  private pipe(name: string, code: () => string): GPUComputePipeline {
    let p = this.pipes.get(name);
    if (!p) { p = this.device.createComputePipeline({ label: name, layout: 'auto', compute: { module: this.device.createShaderModule({ label: name, code: code() }), entryPoint: 'main' } }); this.pipes.set(name, p); }
    return p;
  }
  private pipeAsync(name: string, code: () => string): Promise<GPUComputePipeline> {
    const hit = this.pipes.get(name);
    if (hit) return Promise.resolve(hit);
    if (typeof this.device.createComputePipelineAsync !== 'function') return Promise.resolve(this.pipe(name, code));
    const mod = this.device.createShaderModule({ label: name, code: code() });
    return this.device.createComputePipelineAsync({ label: name, layout: 'auto', compute: { module: mod, entryPoint: 'main' } }).then((p) => { this.pipes.set(name, p); return p; });
  }
  private uniform(data: ArrayBuffer): GPUBuffer {
    const b = (this.uni[this.uniUsed] ??= this.buf('uniform', 64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)); this.uniUsed++;
    this.device.queue.writeBuffer(b, 0, data);
    return b;
  }
  private op(p: GPUComputePipeline, entries: Bind[], grid: Grid): Op {
    return { p, grid, bg: this.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: entries.map((e, i) => ({ binding: i, resource: 'size' in e && 'usage' in e ? { buffer: e as GPUBuffer } : (e as GPUBufferBinding) })) }) };
  }
  private u32(...v: number[]): ArrayBuffer { return new Uint32Array(v).buffer; }
  private normU(K: number, T: number): ArrayBuffer { const b = new ArrayBuffer(16), u = new Uint32Array(b); u[0] = K; u[1] = T; new Float32Array(b)[2] = this.cfg.eps; return b; }

  /** dst[t] = W x[t] for T rows, or silu(gate x) * (up x) when `up` is given. T = 1 takes the GEMV. */
  private mat(ops: Op[], m: Mat, x: Bind, dst: Bind, T: number, o: { stride?: number; off?: number; up?: Mat } = {}): void {
    const mode: GgmlMode = o.up ? 'swiglu' : 'store', stride = o.stride ?? m.rows, type2 = o.up && o.up.type !== m.type ? o.up.type : undefined;
    for (const [i, sl] of m.slices.entries()) {
      const params = (tok0: number, T: number) => { const p = ggmlGemvParams({ rows: sl.rows, K: m.K, type: m.type, type2, xStride: m.K, dstStride: stride, dstOff: (o.off ?? 0) + sl.row0, T }); new Uint32Array(p)[10] = tok0; return this.uniform(p); };
      const bind = (u: GPUBuffer): Bind[] => o.up ? [sl.buf, o.up.slices[i].buf, x, dst, u] : [sl.buf, x, dst, u];
      if (T > 1 && this.blk) {
        for (const part of ggmlBlkPlan(T)) {
          const g: GgmlBlkOpts = { ...part.geom, type: m.type, type2, mode, xf16: true, out16: !!o.up };
          ops.push(this.op(this.pipe(ggmlBlkName(g), () => ggmlBlkWgsl(g)), bind(params(part.tok0, part.tok0 + part.T)), ggmlBlkGrid(g, sl.rows, part.T)));
        }
        continue;
      }
      const ent = bind(params(0, T));
      if (T > 1) {
        const g: GgmlGemmOpts = { type: m.type, type2, mode, xf16: this.f16, out16: !!o.up && this.f16, short: ggmlGemmShort(this.f16, T) };
        ops.push(this.op(this.pipe(ggmlGemmName(g), () => ggmlGemmWgsl(g)), ent, ggmlGemmGrid(sl.rows, T, this.f16, mode, undefined, g.short)));
      } else {
        const g: GgmlGemvOpts = { type: m.type, type2, C: 1, mode, xf16: this.f16, out16: !!o.up && this.f16, reduce: this.reduce, fastQ4: this.fastQ4, fastK: this.fastK };
        ops.push(this.op(this.pipe(ggmlGemvName(g), () => ggmlGemvWgsl(g)), ent, ggmlGemvGrid(Math.ceil(sl.rows / ggmlGemvRowTile(g)))));
      }
    }
  }

  /** Load-time known-answer check for the fast Q4_0 / K-quant decode and blocked prefill GEMM kernels; falls back to 0.5.0 kernels on any mismatch. */
  private async verifyFastGgmlKernels(): Promise<void> {
    if (!this.f16) return;
    const isTestedVendor = isAppleAdapter(this.adapterInfo.vendor, this.adapterInfo.device) || isNvidiaAdapter(this.adapterInfo.vendor, this.adapterInfo.device);
    if (this.skipSelfTest) {
      if (!isTestedVendor) { this.fastQ4 = false; this.fastK = false; this.fastBlk = false; }
      return;
    }
    const specs: FastGgmlCase[] = [];
    const blkSpecs: FastGgmlBlkCase[] = [];
    const seen = new Set<string>(), blkSeen = new Set<string>();
    const probeK = (type: number, K: number, isBlk: boolean): number => {
      if (isBlk) return K <= 512 ? K : 512;
      if (type === GGML.Q4_0) return K <= 512 ? K : (K % 256 === 0 ? 512 : 256 + (K % 256));
      if (isKMcGpuType(type)) return K <= 768 ? K : ((K / 256) % 2 === 0 ? 512 : 768);
      return K <= 512 ? K : 512;
    };
    const add = (type: number, mode: GgmlMode, K: number) => {
      if (this.reduce !== 'subgroup') return;
      if (type === GGML.Q4_0 && !this.fastQ4) return;
      if (type !== GGML.Q4_0 && !isKMcGpuType(type)) return;
      const pk = probeK(type, K, false);
      const key = `${type}:${mode}:${pk}`;
      if (seen.has(key)) return;
      seen.add(key);
      specs.push({ type, mode, C: 1, K: pk });
    };
    const addBlk = (type: number, mode: GgmlMode, K: number, type2?: number) => {
      if (!this.blk) return;
      const t2 = mode === 'swiglu' && type2 !== undefined && type2 !== type ? type2 : undefined;
      const pk = probeK(type, K, true);
      const key = `${type}:${t2 ?? type}:${mode}:${pk}`;
      if (blkSeen.has(key)) return;
      blkSeen.add(key);
      blkSpecs.push({ type, type2: t2, mode, K: pk });
    };
    add(this.head.type, 'store', this.head.K);
    for (const L of this.layers) {
      for (const m of L.proj) { add(m.type, 'store', m.K); addBlk(m.type, 'store', m.K); }
      if (L.headGate) { add(L.headGate.type, 'store', L.headGate.K); addBlk(L.headGate.type, 'store', L.headGate.K); }
      add(L.out.type, 'store', L.out.K); addBlk(L.out.type, 'store', L.out.K);
      if (L.gate.type === L.up.type) add(L.gate.type, 'swiglu', L.gate.K);
      addBlk(L.gate.type, 'swiglu', L.gate.K, L.up.type);
      add(L.down.type, 'store', L.down.K); addBlk(L.down.type, 'store', L.down.K);
    }
    if (!specs.length && !blkSpecs.length) return;
    const res = await runFastGgmlSelfTest(this.device, specs, { pipe: (n, c) => this.pipe(n, c), pipeAsync: (n, c) => this.pipeAsync(n, c), blkCases: blkSpecs });
    this.adapterInfo.fastLoadProbeMs = res.ms.toFixed(1);
    if (specs.some((s) => s.type === GGML.Q4_0)) {
      if (!res.q4Ok) { this.fastQ4 = false; this.adapterInfo.fastQ4 = `fallback: ${res.q4Reason}`; }
      else this.adapterInfo.fastQ4 = 'verified';
    }
    if (specs.some((s) => isKMcGpuType(s.type))) {
      if (!res.kOk) { this.fastK = false; this.adapterInfo.fastK = `fallback: ${res.kReason}`; }
      else this.adapterInfo.fastK = 'verified';
    }
    if (blkSpecs.length) {
      if (!res.blkOk) { this.fastBlk = false; this.adapterInfo.fastBlk = `fallback: ${res.blkReason}`; }
      else this.adapterInfo.fastBlk = 'verified';
    }
  }
  /** The blocked GEMM needs f16, 14 KiB of workgroup memory, a non-NVIDIA GPU, and a passing load-time check; otherwise keeps gemm.ts. */
  private get blk(): boolean { return this.f16 && this.fastBlk && !isNvidiaAdapter(this.adapterInfo.vendor, this.adapterInfo.device) && ggmlBlkSharedBytes({ ...GGML_BLK_FULL, type: 0, mode: 'swiglu', xf16: true }) <= (this.device.limits?.maxComputeWorkgroupStorageSize ?? 16384); }
  private norm(ops: Op[], x: Bind, w: GPUBuffer, T: number): void {
    ops.push(this.op(this.pipe('norm', () => CAST_F16_WGSL(true, this.f16)), [x, this.B.x16, this.uniform(this.normU(this.cfg.hidden, T)), w], [T, 1, 1]));
  }
  private addBack(ops: Op[], w: GPUBuffer | null, x: Bind, T: number): void {
    const u = this.uniform(this.normU(this.cfg.hidden, T));
    ops.push(this.op(this.pipe(w ? 'post-norm-add' : 'add', () => postNormAddWgsl(!!w)), w ? [this.B.y, x, u, w] : [this.B.y, x, u], [T, 1, 1]));
  }

  /** Bind `b` from row `row` of `stride` bytes. */
  private from(b: GPUBuffer, row: number, stride: number): Bind { return row ? { buffer: b, offset: row * stride, size: b.size - row * stride } : b; }

  /**
   * One layer over the T new tokens at pos0. Only the last `n` rows of its output are needed (the layers above read no others), so everything that does not feed
   * the KV cache or the conv state runs on those rows alone. Scratch rows start at 0 whatever `n` is; residual rows keep their place.
   */
  private layerOps(ops: Op[], L: Layer, T: number, pos0: number, n: number): void {
    const c = this.cfg, B = this.B, H = c.hidden, D = c.headDim, rowsG = Math.ceil(H / 4 / 256), a = this.f16 ? 2 : 4, res = this.from(B.x, T - n, H * 4);
    let a16: Bind = B.a16;
    if (L.kind === 'conv') {
      const m = Math.min(T, n + c.convKernel - 1); // the kernel reaches convKernel - 1 rows back, which are also the rows the next state keeps
      const u = this.uniform(this.u32(H, m, 0, 0)), st = L.state ? L.state[this.par] : this.zero;
      this.norm(ops, this.from(B.x, T - m, H * 4), L.norm, m);
      this.mat(ops, L.proj[0], B.x16, B.proj, m);
      ops.push(this.op(this.pipe('short-conv', () => shortConvWgsl(c.convKernel, this.f16)), [B.proj, st, L.conv!, B.a16, u], [rowsG, m, 1]));
      if (L.state) ops.push(this.op(this.pipe('conv-state', () => convStateWgsl(c.convKernel)), [B.proj, st, L.state[this.par ^ 1], u], [rowsG, c.convKernel - 1, 1]));
      a16 = this.from(B.a16, m - n, H * a);
    } else {
      const win = L.kind === 'window', kvd = c.kvHeads * D, stride = H + 2 * kvd, scale = 1 / Math.sqrt(D), x16 = this.from(B.x16, T - n, H * a);
      this.norm(ops, B.x, L.norm, T);
      this.mat(ops, L.proj[0], x16, this.from(B.proj, T - n, stride * 4), n, { stride }); this.mat(ops, L.proj[1], B.x16, B.proj, T, { stride, off: H }); this.mat(ops, L.proj[2], B.x16, B.proj, T, { stride, off: H + kvd });
      this.mat(ops, L.headGate!, x16, B.gate, n);
      const pu = new ArrayBuffer(32); { const u = new Uint32Array(pu); u[0] = c.heads; u[1] = c.kvHeads; u[2] = pos0; u[3] = this.maxContext; new Float32Array(pu)[4] = c.eps; u[5] = stride; u[6] = D; }
      ops.push(this.op(this.pipe('prologue', () => prologueWgsl(D, true, D, true, this.reduce, 0, this.f16)), [B.proj, B.q, L.k!, L.v!, win ? this.rope.window : this.rope.global, L.qkNorm!, this.uniform(pu)], [c.heads + 2 * c.kvHeads, T, 1]));
      const au = new ArrayBuffer(32), u = new Uint32Array(au), q = this.from(B.q, T - n, H * 4), at = pos0 + T - n; u[0] = c.heads; u[1] = this.maxContext; new Float32Array(au)[5] = scale;
      if (n > 1) {
        const BQ = this.BQ, mask: AttnPrefillMask = win ? 'window' : c.decision ? 'both' : 'causal';
        u[2] = at; u[3] = n; u[6] = c.window;
        ops.push(this.op(this.pipe(`attn-prefill-${mask}`, () => attnPrefillWgsl(D, 4, BQ, 32, true, true, this.reduce, 0, this.f16, mask)), [q, L.k!, L.v!, B.att, this.uniform(au)], [Math.ceil(n / BQ), c.kvHeads, 1]));
        ops.push(this.op(this.pipe('head-gate', () => headGateWgsl('move', this.f16)), [B.gate, B.att, B.a16, this.uniform(this.u32(c.heads, D, n, 0))], [rowsG, n, 1]));
      } else {
        const lo = win ? Math.max(0, at + 1 - c.window) : 0, off = lo * D * 2, kv = (b: GPUBuffer): GPUBufferBinding => ({ buffer: b, offset: off, size: b.size - off });
        u[2] = at - lo; u[3] = CHUNK; u[4] = Math.ceil(this.maxContext / CHUNK);
        const un = this.uniform(au);
        ops.push(this.op(this.pipe('attn-decode', () => attnDecodeWgsl(D, 4, 4, this.reduce, 0, this.f16)), [q, kv(L.k!), kv(L.v!), B.part, un], [Math.ceil((at - lo + 1) / CHUNK), c.kvHeads, 1]));
        ops.push(this.op(this.pipe('attn-merge', () => ATTN_MERGE_WGSL(this.f16, D, 1)), [B.part, B.a16, un], [c.heads, 1, 1]));
        ops.push(this.op(this.pipe('head-gate-1', () => headGateWgsl('inplace', this.f16)), [B.gate, B.a16, this.uniform(this.u32(c.heads, D, 1, 0))], [rowsG, 1, 1]));
      }
    }
    this.mat(ops, L.out, a16, B.y, n); this.addBack(ops, L.postNorm, res, n);
    this.norm(ops, res, L.ffnNorm, n);
    this.mat(ops, L.gate, B.x16, B.h16, n, { up: L.up }); this.mat(ops, L.down, B.h16, B.y, n); this.addBack(ops, L.ffnPost, res, n);
  }

  private headOps(ops: Op[], col: number): void {
    const c = this.cfg, B = this.B, parts = Math.ceil(c.vocab / (256 * ARGMAX_PER));
    this.norm(ops, { buffer: B.x, offset: col * c.hidden * 4, size: c.hidden * 4 }, this.finalNorm, 1);
    this.mat(ops, this.head, B.x16, B.logits, 1, { stride: c.vocab });
    const u = this.uniform(this.u32(c.vocab, 1, c.vocab, parts));
    ops.push(this.op(this.pipe('argmax-partial', () => ARGMAX_PARTIAL_WGSL), [B.logits, B.argPart, u], [parts, 1, 1]), this.op(this.pipe('argmax-final', () => ARGMAX_FINAL_WGSL), [B.argPart, B.ids, u], [1, 1, 1]));
  }

  /** Encode T tokens (already in `ids`) at the write position. `upTo` stops after that many layers without a head (inspection only). */
  private encode(enc: GPUCommandEncoder, T: number, head: boolean, upTo = this.layers.length): void {
    const pass = enc.beginComputePass();
    for (const o of this.ops(T, head, upTo)) { pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); }
    pass.end();
  }
  private ops(T: number, head: boolean, upTo = this.layers.length): Op[] {
    const c = this.cfg, B = this.B, ops: Op[] = [];
    for (const sl of this.embed.slices) ops.push(this.op(this.pipe('embed', () => ggmlEmbedWgsl(this.embed.type)), [sl.buf, B.ids, B.x, this.uniform(ggmlEmbedParams(c.hidden, T, this.embed.K, this.embed.type, sl.row0, sl.row0 + sl.rows))], [Math.ceil((T * c.hidden) / 4 / 64), 1, 1]));
    // rows each layer must get right: only the last one feeds the head, a conv layer reads a few rows back, an attention layer reads them all
    const need = new Array<number>(upTo).fill(T);
    if (upTo === this.layers.length) for (let i = upTo - 1, n = 1; i >= 0 && n < T; i--) { need[i] = n; n = c.layers[i] === 'conv' ? Math.min(T, n + c.convKernel - 1) : T; }
    this.layers.slice(0, upTo).forEach((L, i) => this.layerOps(ops, L, T, this.pos, need[i]));
    if (head && upTo === this.layers.length) this.headOps(ops, T - 1);
    this.par ^= 1; this.pos += T;
    return ops;
  }
  private submitRead(enc: GPUCommandEncoder): Promise<number> {
    const rb = this.reads[this.readN++ % this.reads.length];
    enc.copyBufferToBuffer(this.B.ids, 0, rb, 0, 4);
    this.device.queue.submit([enc.finish()]); this.uniUsed = 0;
    return rb.mapAsync(GPUMapMode.READ).then(() => { const id = new Uint32Array(rb.getMappedRange())[0]; rb.unmap(); return id; });
  }

  // ------------------------------------------------------------------------------------------------------------------------------ public
  get position(): number { return this.pos; }
  reset(): void {
    this.pos = 0; this.par = 0;
    if (this.cfg.decision) return;
    const enc = this.device.createCommandEncoder();
    for (const L of this.layers) if (L.state) enc.clearBuffer(L.state[0]);
    this.device.queue.submit([enc.finish()]);
  }

  /** Read `ids` from the write position on and return the greedy next id. */
  async prefill(ids: readonly number[]): Promise<number> {
    if (!ids.length) throw Error('lfm3: nothing to read');
    if (this.pos + ids.length > this.maxContext) throw Error(`lfm3: ${this.pos + ids.length} tokens do not fit the context of ${this.maxContext}`);
    if (this.cfg.decision && this.pos !== 0) throw Error('lfm3: a decision model reads its whole prompt in one pass');
    let out = 0;
    for (let s = 0; s < ids.length; s += this.maxCols) {
      const part = ids.slice(s, s + this.maxCols), last = s + part.length === ids.length;
      this.device.queue.writeBuffer(this.B.ids, 0, new Uint32Array(part));
      const enc = this.device.createCommandEncoder();
      this.encode(enc, part.length, last);
      if (last) out = await this.submitRead(enc); else { this.device.queue.submit([enc.finish()]); this.uniUsed = 0; }
    }
    return out;
  }

  private stepNext(): Promise<number> { const enc = this.device.createCommandEncoder(); this.encode(enc, 1, true); return this.submitRead(enc); }

  async readLogits(): Promise<Float32Array> { return this.readBack(this.B.logits, this.cfg.vocab); }
  private async readBack(b: GPUBuffer, n: number): Promise<Float32Array> {
    const own = n * 4 > this.logitsRead.size, r = own ? this.device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : this.logitsRead;
    const enc = this.device.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, r, 0, n * 4); this.device.queue.submit([enc.finish()]);
    await r.mapAsync(GPUMapMode.READ, 0, n * 4); const v = new Float32Array(r.getMappedRange(0, n * 4).slice(0)); r.unmap(); if (own) r.destroy();
    return v;
  }
  /** Dev: the residual rows after `layers` layers for a prompt read from position 0. */
  async residualAfter(ids: readonly number[], layers: number): Promise<Float32Array> {
    this.reset(); this.device.queue.writeBuffer(this.B.ids, 0, new Uint32Array(ids));
    const enc = this.device.createCommandEncoder(); this.encode(enc, ids.length, false, layers); this.device.queue.submit([enc.finish()]); this.uniUsed = 0;
    const v = await this.readBack(this.B.x, ids.length * this.cfg.hidden); this.reset(); return v;
  }

  /** Dev: GPU milliseconds per kernel for one prefill of `ids` from position 0, each dispatch in its own pass. Needs `timestamps: true`. */
  async profile(ids: readonly number[]): Promise<{ name: string; ms: number; n: number }[]> {
    this.reset(); this.device.queue.writeBuffer(this.B.ids, 0, new Uint32Array(ids));
    const enc = this.device.createCommandEncoder(), ops = this.ops(ids.length, true), n = ops.length * 2;
    const qs = this.device.createQuerySet({ type: 'timestamp', count: n }), q = this.device.createBuffer({ size: n * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }), r = this.device.createBuffer({ size: n * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    ops.forEach((o, i) => { const p = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } }); p.setPipeline(o.p); p.setBindGroup(0, o.bg); p.dispatchWorkgroups(...o.grid); p.end(); });
    enc.resolveQuerySet(qs, 0, n, q, 0); enc.copyBufferToBuffer(q, 0, r, 0, n * 8); this.device.queue.submit([enc.finish()]); this.uniUsed = 0;
    await r.mapAsync(GPUMapMode.READ); const t = new BigInt64Array(r.getMappedRange()), m = new Map<string, { name: string; ms: number; n: number }>();
    ops.forEach((o, i) => { const k = `${o.p.label} ${o.grid.join('x')}`, e = m.get(k) ?? { name: k, ms: 0, n: 0 }; e.ms += Number(t[i * 2 + 1] - t[i * 2]) / 1e6; e.n++; m.set(k, e); });
    r.destroy(); q.destroy(); qs.destroy(); this.reset();
    return [...m.values()].sort((a, b) => b.ms - a.ms);
  }

  /** Keep the state behind the tokens read so far, to come back to with rewind(). */
  checkpoint(): Lfm3Checkpoint {
    if (this.cfg.decision) throw Error('lfm3: a decision model keeps no state');
    const enc = this.device.createCommandEncoder(), conv = this.layers.filter((L) => L.state), n = conv[0].state![0].size;
    const b = this.device.createBuffer({ label: 'lfm3-checkpoint', size: n * conv.length, usage: SU() });
    conv.forEach((L, i) => enc.copyBufferToBuffer(L.state![this.par], 0, b, i * n, n));
    this.device.queue.submit([enc.finish()]);
    const cp = { position: this.pos, destroy: () => { this.saved.delete(cp); b.destroy(); } };
    this.saved.set(cp, b);
    return cp;
  }
  private saved = new Map<Lfm3Checkpoint, GPUBuffer>();
  /** Go back to a checkpoint of the text being read now. Checkpoints of a longer text that was since overwritten are dropped. */
  rewind(cp: Lfm3Checkpoint): void {
    const b = this.saved.get(cp);
    if (!b) throw Error('lfm3: that checkpoint is gone');
    if (cp.position > this.pos) throw Error('lfm3: that checkpoint is ahead of the write position');
    const enc = this.device.createCommandEncoder(), conv = this.layers.filter((L) => L.state), n = conv[0].state![0].size;
    conv.forEach((L, i) => enc.copyBufferToBuffer(b, i * n, L.state![0], 0, n));
    this.device.queue.submit([enc.finish()]); this.par = 0; this.pos = cp.position;
    for (const o of [...this.saved.keys()]) if (o.position > cp.position) o.destroy();
  }

  /** Greedy decode of `ids` from the write position. Two steps are in flight: the next one reads the id the GPU just wrote. */
  async *generateIds(ids: readonly number[], o: { maxNewTokens?: number; stopIds?: readonly number[]; signal?: AbortSignal } = {}): AsyncGenerator<{ token: number; text: string }> {
    if (this.cfg.decision) throw Error('lfm3: a decision model generates nothing, use decide()');
    if (this.busy) throw Error('lfm3: generateIds() is already running');
    this.busy = true; this.lastStopReason = null;
    try {
      const max = o.maxNewTokens ?? 256, stop = new Set(o.stopIds ?? this.tok.eosIds), start = this.pos + ids.length;
      let cur: Promise<number> = this.prefill(ids), next: Promise<number> | null = null;
      for (let n = 0; ; n++) {
        const id = await cur;
        if (stop.has(id)) this.lastStopReason = 'eos';
        else { yield { token: id, text: this.tok.decode([id]) }; if (o.signal?.aborted) this.lastStopReason = 'aborted'; else if (n + 1 >= max) this.lastStopReason = 'length'; else if (start + n + 1 >= this.maxContext) this.lastStopReason = 'context'; }
        if (this.lastStopReason) { await next; return; }
        cur = next ?? this.stepNext();
        next = n + 2 < max && this.pos + 1 < this.maxContext ? this.stepNext() : null;
      }
    } finally { this.busy = false; }
  }

  /** Answer one question with a decision model: a pick among `options`, with a probability for each. */
  async decide(q: Lfm3Question): Promise<Lfm3Answer & { promptTokens: number; ms: number }> {
    if (!this.cfg.decision) throw Error('lfm3: decide() needs a decision model (d1)');
    const t = performance.now(), { text, labels } = decisionPrompt(q, this.tok), ids = this.tok.encode(text);
    this.reset(); await this.prefill(ids);
    const a = decisionAnswer(q, labels, await this.readLogits(), this.cfg.decision.temperature.choice ?? 1);
    return { ...a, promptTokens: ids.length, ms: performance.now() - t };
  }

  dispose(): void { for (const b of this.saved.values()) b.destroy(); for (const b of this.own) b.destroy(); this.device.destroy(); }
}
