// SPDX-License-Identifier: Apache-2.0
// Offline tests for cross-GPU reach, resilience, clear errors, NaN guards, and timed submit splitting
// across both dense (Llama/SmolLM2/Qwen3) and hybrid (Qwen3.5/fit-0.8b) models.
//
//   node sdk/tests/run-node.mjs any-gpu-resilience
import fs from 'node:fs';
import path from 'node:path';
import {
  Qwen3Engine, DEFAULT_MAX_SUBMIT_MS, planPrefillSubmits,
  isSubgroupSizeSupported, runTierSelfTest, runFastGgmlSelfTest,
  ggmlGemvWgsl, ggmlGemvGenericWgsl, ggmlGemvRowTile, ggmlGemvName,
  isAppleAdapter, isNvidiaAdapter,
  EngineError, classifyEngineError, assertFiniteFloat32,
  noWebGpuError, noAdapterError, deviceLostError, outOfMemoryError, bufferLimitError,
  workgroupLimitError, selfTestFailedError, nanOutputError, gpuTimeoutError,
  contextExceededError, unsupportedModelError, unsupportedQuantError,
  ARGMAX_NAN_SENTINEL,
} from '../../src/decoder/index';
import { GGML } from '../../src/decoder/gguf/reader';
import { tierSelfTestExpected, subgroupSelfTestExpected } from '../../src/decoder/engine';
import { ARGMAX_PARTIAL_WGSL, ARGMAX_FINAL_WGSL } from '../../src/decoder/kernels/misc';
import { SPEC, specAcceptRef, specAcceptWgsl, type SpecConfig } from '../../src/decoder/kernels/specResident';
import { readConfig } from '../../src/decoder/config';

const results: { name: string; ok: boolean; detail?: string }[] = [];
async function check(name: string, body: () => void | Promise<void>): Promise<void> {
  try { await body(); results.push({ name, ok: true }); console.log(`  ok   ${name}`); } catch (e) {
    const detail = e instanceof Error ? (e.stack ?? e.message) : String(e);
    results.push({ name, ok: false, detail });
    console.log(`  FAIL ${name}\n       ${detail.split('\n').slice(0, 6).join('\n       ')}`);
  }
}
function assert(cond: unknown, msg: string): asserts cond { if (!cond) throw new Error('assertion failed: ' + msg); }
function equal(a: unknown, b: unknown, msg: string): void {
  if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${msg}: ${JSON.stringify(a)} !== ${JSON.stringify(b)}`);
}

export async function main(): Promise<number> {
  await check('EngineError builders: plain-sentence reason + actionable suggestion, zero em/en dashes', () => {
    const errs = [
      noWebGpuError(),
      noAdapterError(),
      deviceLostError('driver reset'),
      outOfMemoryError('model load'),
      bufferLimitError('embed', 400_000_000, 268_435_456),
      workgroupLimitError('attn', 32768, 16384),
      selfTestFailedError('portable-wg-f32'),
      nanOutputError('decode'),
      gpuTimeoutError('decode', 60_000),
      contextExceededError(3000, 2048),
      unsupportedModelError('gemma2', ['llama', 'qwen2', 'qwen3', 'qwen35']),
      unsupportedQuantError('Q8_K'),
    ];
    for (const e of errs) {
      assert(e instanceof EngineError && e instanceof Error, `instanceof EngineError for ${e.code}`);
      assert(e.reason.length > 15 && e.suggestion.length > 15, `plain reason + suggestion for ${e.code}`);
      assert(!/[\u2013\u2014]/.test(e.message), `no em/en dashes in ${e.code}: ${e.message}`);
    }
    const oom = classifyEngineError(new Error('GPU Out of Memory creating buffer'), 'loading');
    assert(oom.code === 'OUT_OF_MEMORY', `classify OOM -> ${oom.code}`);
    const lost = classifyEngineError(new Error('Device was lost during submit'), 'decode');
    assert(lost.code === 'DEVICE_LOST', `classify lost -> ${lost.code}`);
  });

  await check('NaN guards: ARGMAX WGSL uses IEEE 754 bitcast NaN sentinel and assertFiniteFloat32 rejects NaN/Inf', () => {
    assert(ARGMAX_NAN_SENTINEL === 0xfffffffe, 'sentinel value');
    assert(/bitcast<u32>/.test(ARGMAX_PARTIAL_WGSL) && /0x7f800000u/.test(ARGMAX_PARTIAL_WGSL), 'partial argmax detects NaN');
    assert(ARGMAX_PARTIAL_WGSL.includes(`${ARGMAX_NAN_SENTINEL}u`) && ARGMAX_FINAL_WGSL.includes(`${ARGMAX_NAN_SENTINEL}u`), 'argmax emits sentinel');
    assertFiniteFloat32(new Float32Array([0, -1.5, 42.25]), 'ok');
    let caught: unknown = null;
    try { assertFiniteFloat32(new Float32Array([1, Number.NaN, 2]), 'logits'); } catch (e) { caught = e; }
    assert(caught instanceof EngineError && caught.code === 'NAN_OUTPUT', 'NaN rejected with NAN_OUTPUT');
    caught = null;
    try { assertFiniteFloat32(new Float32Array([1, Number.POSITIVE_INFINITY]), 'hidden'); } catch (e) { caught = e; }
    assert(caught instanceof EngineError && caught.code === 'NAN_OUTPUT', 'Inf rejected with NAN_OUTPUT');
  });

  await check('planPrefillSubmits and DEFAULT_MAX_SUBMIT_MS: keeps submits <= 150 ms target and halves chunk only when 1 layer exceeds budget', () => {
    assert(DEFAULT_MAX_SUBMIT_MS === 150, `DEFAULT_MAX_SUBMIT_MS should be 150, got ${DEFAULT_MAX_SUBMIT_MS}`);
    equal(planPrefillSubmits(512, 24, Infinity), { tokens: 512, layers: 24 }, 'untimed');
    equal(planPrefillSubmits(512, 24, 1536), { tokens: 512, layers: 3 }, '512 tokens x 3 layers = 1536');
    equal(planPrefillSubmits(64, 24, 64), { tokens: 64, layers: 1 }, 'exact 1 layer of 64');
    equal(planPrefillSubmits(64, 24, 40), { tokens: 32, layers: 1 }, 'chunk shrinks to power of two when 1 layer > budget');
    equal(planPrefillSubmits(64, 24, 4), { tokens: 8, layers: 1 }, 'minimum chunk is 8');
  });

  await check('timed dense prefill: splits between layers on EVERY tier (including fast-sg32-f16) with identical layer sequence', () => {
    (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
    const run = (reduce: 'subgroup' | 'workgroup', f16: boolean, budget: number, n: number) => {
      let submits = 0;
      const calls: string[] = [];
      const mkEnc = () => ({ copyBufferToBuffer() {}, finish: () => ({}) });
      const dev = { createBuffer: () => ({ getMappedRange: () => new ArrayBuffer(4096), unmap() {} }), createCommandEncoder: mkEnc, queue: { submit: () => { submits++; } } };
      const e: any = Object.create(Qwen3Engine.prototype);
      Object.assign(e, {
        device: dev, reduce, hasF16: f16, opts: { prefillChunk: 512 },
        cfg: { hybrid: undefined }, layers: new Array(32).fill(null), bufs: { ids: {} },
        ggml: new Map(), pos: 0, uniUsed: 0, submitBudget: budget, adapterInfo: {},
      });
      e.encodeGemmColumns = (_enc: unknown, T: number, pos0: number, head: boolean, xo: { layers?: [number, number]; skipEmbed?: boolean } = {}) => {
        const [l0, l1] = xo.layers ?? [0, 32];
        calls.push(`gemm:${pos0}+${T}:L${l0}..${l1}:skip=${!!xo.skipEmbed}:head=${head}`);
      };
      e.encodeGemvColumns = (_enc: unknown, T: number, pos0: number, head: boolean, _all: boolean, xo: { layers?: [number, number]; skipEmbed?: boolean } = {}) => {
        const [l0, l1] = xo.layers ?? [0, 32];
        calls.push(`gemv:${pos0}+${T}:L${l0}..${l1}:skip=${!!xo.skipEmbed}:head=${head}`);
      };
      e.encodePrefill(mkEnc(), Array.from({ length: n }, (_, i) => i));
      return { submits, calls };
    };
    // Fast tier with timed budget (e.g. SmolLM2 32 layers, 981 tokens, budget 10000 token-layers): splits across submits!
    const timedFast = run('subgroup', true, 10000, 981);
    assert(timedFast.submits >= 3, `dense fast tier must split when timed, got ${timedFast.submits} submits`);
    assert(timedFast.calls[0]!.includes('skip=false') && timedFast.calls[1]!.includes('skip=true'), 'second layer slice skips embed');
    assert(timedFast.calls.at(-1)!.endsWith('head=true'), 'only final slice of final chunk runs head');
    assert(timedFast.calls.slice(0, -1).every((c) => c.endsWith('head=false')), 'no earlier slice runs head');
    // Cold-start budget (64 token-layers) on 20 tokens across 32 layers: max 3 layers per submit!
    const cold = run('workgroup', false, 64, 20);
    assert(cold.submits >= 10, `cold start splits 20 tokens x 32 layers into >= 10 submits, got ${cold.submits}`);
    assert(cold.calls.length === 11, `32 layers / 3 per slice = 11 slices, got ${cold.calls.length}`);
  });

  await check('openDevice cascade fallback: falls back fast-sg32-f16 -> portable-wg-f16 -> portable-wg-f32 -> SELF_TEST_FAILED', async () => {
    const g = globalThis as any;
    const saved = { navigator: Object.getOwnPropertyDescriptor(g, 'navigator'), GPUBufferUsage: g.GPUBufferUsage, GPUMapMode: g.GPUMapMode };
    g.GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
    g.GPUMapMode ??= { READ: 1, WRITE: 2 };
    try {
      const makeMockGpu = (cfg: { sgPass: boolean; f16Pass: boolean; f32Pass: boolean; vendor?: string; sgMin?: number; sgMax?: number }) => ({
        requestAdapter: async () => {
          let activeHasF16 = true;
          const limits = { maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256, maxStorageBufferBindingSize: 1 << 28, maxBufferSize: 1 << 28, maxStorageBuffersPerShaderStage: 8 };
          return {
            features: new Set(['shader-f16', 'subgroups']),
            limits,
            info: { vendor: cfg.vendor ?? 'test-gpu', architecture: 'arch', device: '', description: '', subgroupMinSize: cfg.sgMin, subgroupMaxSize: cfg.sgMax },
            requestDevice: async (desc?: GPUDeviceDescriptor) => {
              const feats = new Set<string>((desc?.requiredFeatures as Iterable<string>) ?? []);
              return {
                features: feats, limits, lost: new Promise(() => {}), addEventListener() {}, destroy() {},
                pushErrorScope() {}, async popErrorScope() { return null; },
                createShaderModule: (d: any) => { activeHasF16 = /enable f16;/.test(String(d?.code ?? '')); return d; },
                createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
                createBindGroup: () => ({}),
                createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }), copyBufferToBuffer() {}, finish: () => ({}) }),
                queue: { submit() {}, writeBuffer() {} },
                createBuffer: (d: any) => {
                  const data = new ArrayBuffer(d.size);
                  return {
                    label: d.label ?? '', size: d.size, destroy() {}, unmap() {}, getMappedRange: () => data,
                    async mapAsync() {
                      const f = new Float32Array(data);
                      if (d.label === 'subgroup-selftest:staging' && cfg.sgPass) {
                        for (let i = 0; i < f.length / 4; i++) for (let k = 0; k < 4; k++) f[i * 4 + k] = subgroupSelfTestExpected(i, k);
                      } else if (d.label === 'tier-selftest:staging') {
                        const pass = activeHasF16 ? cfg.f16Pass : cfg.f32Pass;
                        if (pass) { const [s, c] = tierSelfTestExpected(); f[0] = s; f[1] = c; }
                      }
                    },
                  };
                },
              };
            },
          };
        },
      });

      // 1. Subgroup fails, f16 passes -> portable-wg-f16
      Object.defineProperty(g, 'navigator', { value: { gpu: makeMockGpu({ sgPass: false, f16Pass: true, f32Pass: true, sgMin: 32, sgMax: 32 }) }, configurable: true, writable: true });
      const r1 = await Qwen3Engine.openDevice({});
      equal([r1.reduce, r1.hasF16], ['workgroup', true], 'fallback to portable-wg-f16');
      r1.device.destroy();

      // 2. Subgroup fails AND f16 math self-test fails, f32 passes -> portable-wg-f32
      Object.defineProperty(g, 'navigator', { value: { gpu: makeMockGpu({ sgPass: false, f16Pass: false, f32Pass: true, sgMin: 32, sgMax: 32 }) }, configurable: true, writable: true });
      const r2 = await Qwen3Engine.openDevice({});
      equal([r2.reduce, r2.hasF16], ['workgroup', false], 'cascade fallback to portable-wg-f32');
      r2.device.destroy();

      // 3. All tiers fail math self-test -> throws EngineError(SELF_TEST_FAILED)
      Object.defineProperty(g, 'navigator', { value: { gpu: makeMockGpu({ sgPass: false, f16Pass: false, f32Pass: false, sgMin: 32, sgMax: 32 }) }, configurable: true, writable: true });
      let err3: unknown = null;
      try { await Qwen3Engine.openDevice({}); } catch (e) { err3 = e; }
      assert(err3 instanceof EngineError && err3.code === 'SELF_TEST_FAILED', `all-fail throws SELF_TEST_FAILED, got ${String(err3)}`);

      // 4. Intel with unreported subgroup bounds -> skips subgroups even if sgPass=true
      Object.defineProperty(g, 'navigator', { value: { gpu: makeMockGpu({ sgPass: true, f16Pass: true, f32Pass: true, vendor: 'intel' }) }, configurable: true, writable: true });
      const r4 = await Qwen3Engine.openDevice({});
      equal([r4.reduce, r4.hasF16], ['workgroup', true], 'Intel with unreported subgroup bounds routes safely to portable-wg-f16');
      r4.device.destroy();
    } finally {
      if (saved.navigator) Object.defineProperty(g, 'navigator', saved.navigator); else delete g.navigator;
    }
  });

  await check('portableSubmitChunk adapts by vendor (software 16, Intel/mobile 32, default 64) and buf() enforces maxBufferSize', () => {
    const e: any = Object.create(Qwen3Engine.prototype);
    e.opts = {};
    e.adapterInfo = { vendor: 'google', description: 'SwiftShader', isFallback: 'true' };
    equal(e.portableSubmitChunk(), 16, 'software fallback -> 16');
    e.adapterInfo = { vendor: 'intel', description: 'Intel Iris Xe', isFallback: 'false' };
    equal(e.portableSubmitChunk(), 32, 'Intel -> 32');
    e.adapterInfo = { vendor: 'apple', description: 'Apple M1', isFallback: 'false' };
    equal(e.portableSubmitChunk(), 64, 'Apple default -> 64');
    e.device = { limits: { maxBufferSize: 1024 }, createBuffer() { throw new Error('should not call createBuffer'); } };
    e.vram = { add() {} };
    let caught: unknown = null;
    try { e.buf('weight', { label: 'big', size: 2048, usage: 128 }); } catch (err) { caught = err; }
    assert(caught instanceof EngineError && caught.code === 'BUFFER_LIMIT', `oversized buffer throws BUFFER_LIMIT, got ${String(caught)}`);
  });

  await check('isSubgroupSizeSupported and runTierSelfTest exported cleanly', () => {
    assert(isSubgroupSizeSupported(32, 32) === true, '32..32 ok');
    assert(isSubgroupSizeSupported(8, 32) === false, 'Intel 8..32 rejected');
    assert(isSubgroupSizeSupported(32, 64) === false, 'AMD 32..64 rejected');
    assert(isSubgroupSizeSupported(64, 64) === false, 'AMD 64..64 rejected');
    assert(typeof runTierSelfTest === 'function', 'runTierSelfTest exported');
  });

  await check('audit E2/E3/E4/E6 and 65-token edge: NaN guards on all paths, scaled prefill timeout, untimed fast split, precompile keys, 64+1 tile trim', () => {
    const scfg: SpecConfig = { C: 3, K: 2, vocab: 1000, eos: [999], hidden: 16 };
    const st = new Uint32Array(SPEC.WORDS);
    st[SPEC.LAST] = 5;
    specAcceptRef(scfg, st, [ARGMAX_NAN_SENTINEL, 1, 2]);
    assert(st[SPEC.EOS] === 1, 'specAcceptRef sets EOS=1 on ARGMAX_NAN_SENTINEL');
    assert(specAcceptWgsl(scfg).includes(`t == ${ARGMAX_NAN_SENTINEL}u`), 'specAcceptWgsl guards ARGMAX_NAN_SENTINEL');

    const src = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? '.', '../../src/decoder/engine.ts'), 'utf8');
    assert(src.includes("throw nanOutputError('prefill'"), 'prefill NaN guard');
    assert(src.includes("throw nanOutputError('draft verify'"), 'draft verify NaN guard');
    assert(src.includes("throw nanOutputError('speculative decode'"), 'speculative decode NaN guard');
    assert(src.includes("throw nanOutputError('generateMany'"), 'generateMany NaN guard');
    assert(src.includes('60_000 + Math.max(0, workTokens - 1) * (this.isPortableTier ? 1_000 : 150)'), 'scaled prefill timeout');
    assert(src.includes('const UNTIMED_FAST_SUBMIT_BUDGET = 4096;'), 'untimed fast-tier split budget');
    assert(src.includes("['cast-f16-norm',") && src.includes("['cast-f16',") && src.includes("a256-prefill-bq${BQ}${BK !== 32 ? '-bk' + BK : ''}"), 'precompile pipeline keys match');
    assert(src.includes('const rem64 = (e - s) % 64;'), '64-column tile boundary trim present');

    const e: any = Object.create(Qwen3Engine.prototype);
    e.cfg = {}; e.reduce = 'subgroup'; e.hasF16 = true; e.submitBudget = Infinity; e.opts = { prefillChunk: 512 };
    e.layers = new Array(32).fill({}); e.pos = 0; e.uniUsed = 0; e.bufs = { ids: {} };
    let submits = 0;
    const chunksSeen: number[] = [];
    e.device = { queue: { submit() { submits++; } }, createCommandEncoder: () => ({ finish: () => ({}) }) };
    e.releaseStaging = () => {}; e.stageIds = (_enc: unknown, part: number[]) => { chunksSeen.push(part.length); };
    e.encodeGemmColumns = () => {}; e.encodeGemvColumns = () => {};
    e.encodePrefill(e.device.createCommandEncoder(), new Array(512).fill(1));
    assert(submits >= 3, `untimed fast-tier 512t x 32L should split into >= 3 submits, got ${submits}`);

    e.pos = 0; submits = 0; chunksSeen.length = 0;
    e.encodePrefill(e.device.createCommandEncoder(), new Array(65).fill(1));
    equal(chunksSeen, [64, 1], '65-token prompt trims to 64 + 1 chunks');

    // N1: 66..68 stay single chunks (no 2..4 divergence between plain and MTP, no useCols split)
    e.pos = 0; chunksSeen.length = 0;
    e.encodePrefill(e.device.createCommandEncoder(), new Array(66).fill(1));
    equal(chunksSeen, [66], '66-token prompt stays one 66-token chunk');

    // N1 hybrid check: plain and mtpFill active produce identical chunk plan at 65, 66, 67, 68, 129, 130
    const eh: any = Object.create(Qwen3Engine.prototype);
    eh.cfg = { hybrid: { deltaHeads: 4, layerTypes: new Array(4).fill('delta') } };
    eh.hl = new Array(4).fill({}); eh.reduce = 'subgroup'; eh.hasF16 = true;
    eh.submitBudget = Infinity; eh.opts = { prefillChunk: 512 }; eh.uniUsed = 0; eh.bufs = { ids: {} }; eh.convPar = 0;
    eh.device = { queue: { submit() {} }, createCommandEncoder: () => ({ finish: () => ({}) }) };
    eh.releaseStaging = () => {}; eh.stageIds = () => {}; eh.encodeMtpChunk = () => {};
    for (const len of [65, 66, 67, 68, 129, 130]) {
      const runMode = (withMtp: boolean) => {
        const seen: number[] = [];
        eh.pos = 0; eh.mtpFill = withMtp ? { ids: new Array(len).fill(1), last: null } : null;
        eh.encodeHybrid = (_enc: unknown, T: number, _pos0: number, _head: boolean, xo: Record<string, unknown>) => {
          assert(!xo.cols, `N1: hybrid prefill must not switch to cols GEMV (len=${len})`);
          seen.push(T);
        };
        eh.encodePrefillHybrid(eh.device.createCommandEncoder(), new Array(len).fill(1), 512, null);
        return seen;
      };
      const plainPlan = runMode(false), mtpPlan = runMode(true);
      equal(mtpPlan, plainPlan, `N1: MTP and plain hybrid prefill chunk plan must match at len=${len}`);
      if (len === 65) equal(plainPlan, [64, 1], 'hybrid 65 trims to 64 + 1');
      if (len === 66) equal(plainPlan, [66], 'hybrid 66 stays single chunk');
      if (len === 129) equal(plainPlan, [128, 1], 'hybrid 129 trims to 128 + 1');
      if (len === 130) equal(plainPlan, [130], 'hybrid 130 stays single chunk');
    }

    // N2 & N3 wiring checks
    assert(src.includes('let loopErr = false;') && src.includes('if (loopErr) {'), 'N2: finally preserves original NAN_OUTPUT error without calling take()');
    assert(src.includes("await this.mapReadGuarded(tb.read, 'prefillHidden', 0, bytes, prefillWork);"), 'N3: prefillHidden/scoreHead scales timeout with prefillWork');
    assert(!src.includes('const useCols ='), 'N1: useCols removed from encodePrefillHybrid');
  });

  await check('fast Q4_0 and K-quant load-time self-test: exact kernel check and fallback to 0.5.0 generic kernels on row mismatch or GPU error', async () => {
    // 1. Disabling fastQ4 / fastK routes Q4_0, Q4_K, Q5_K, Q6_K back to the exact 0.5.0 generic kernel (rowTile === 1)
    for (const mode of ['store', 'add', 'swiglu'] as const) {
      const q4Off = { type: GGML.Q4_0, C: 1, mode, xf16: true, out16: mode === 'swiglu', reduce: 'subgroup' as const, fastQ4: false };
      assert(ggmlGemvWgsl(q4Off) === ggmlGemvGenericWgsl(q4Off) && ggmlGemvRowTile(q4Off) === 1, `fastQ4=false falls back to generic for Q4_0 ${mode}`);
      for (const type of [GGML.Q4_K, GGML.Q5_K, GGML.Q6_K]) {
        for (const C of [1, 4]) {
          const kOff = { type, C, mode, xf16: true, out16: mode === 'swiglu', reduce: 'subgroup' as const, fastK: false };
          assert(ggmlGemvWgsl(kOff) === ggmlGemvGenericWgsl(kOff) && ggmlGemvRowTile(kOff) === 1, `fastK=false falls back to generic for type=${type} C=${C} ${mode}`);
        }
      }
    }

    // 2. Simulated buggy GPU returning wrong math (zeros) or NaN fails runFastGgmlSelfTest for both Q4_0 and K-quant families
    const makeFakeDev = (mode: 'zero' | 'nan' | 'gpu-err') => {
      let scopes: number[] = [];
      const dev: any = {
        pushErrorScope() { scopes.push(0); },
        async popErrorScope() { scopes.pop(); return mode === 'gpu-err' ? { message: 'simulated driver validation error' } : null; },
        createShaderModule({ code }: { code: string }) { return { code }; },
        createComputePipeline({ compute }: any) { return { code: compute.module.code, getBindGroupLayout: () => ({}) }; },
        createBindGroup() { return {}; },
        createBuffer({ size }: { size: number }) {
          const data = new Uint8Array(size);
          if (mode === 'nan') new Float32Array(data.buffer).fill(Number.NaN);
          return {
            size,
            data,
            async mapAsync() {},
            getMappedRange() { return data.buffer; },
            unmap() {},
            destroy() {},
          };
        },
        queue: {
          writeBuffer(buf: any, off: number, src: ArrayBufferView | ArrayBuffer) {
            const u = src instanceof ArrayBuffer ? new Uint8Array(src) : new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
            if (mode !== 'nan') buf.data.set(u, off);
          },
          submit() {},
        },
        createCommandEncoder() {
          return {
            beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
            copyBufferToBuffer(src: any, so: number, dst: any, doff: number, len: number) {
              dst.data.set(src.data.subarray(so, so + len), doff);
            },
            finish() { return {}; },
          };
        },
      };
      return dev;
    };
    const cases = [
      { type: GGML.Q4_0, mode: 'store' as const, C: 1, K: 288 },
      { type: GGML.Q4_K, mode: 'store' as const, C: 1, K: 768 },
      { type: GGML.Q6_K, mode: 'add' as const, C: 4, K: 768 },
    ];
    for (const m of ['zero', 'nan', 'gpu-err'] as const) {
      const res = await runFastGgmlSelfTest(makeFakeDev(m), cases);
      assert(!res.q4Ok && res.q4Reason !== null, `fake ${m} GPU must fail Q4_0 fast check`);
      assert(!res.kOk && res.kReason !== null, `fake ${m} GPU must fail K-quant fast check`);
    }

    // 2b. Single-row-off check: even if rows 0..17 are exact, corrupting only the last partial-tile row (row 18) must fail!
    const { dequantTensor, f16ToF32 } = await import('../../src/decoder/gguf/dequant');
    const makeExactOrCorruptDev = (corruptRow: number | null) => {
      const bufs: any[] = [];
      let lastEntries: any[] = [];
      return {
        pushErrorScope() {},
        async popErrorScope() { return null; },
        createShaderModule({ code }: { code: string }) { return { code }; },
        createComputePipeline({ label, compute }: any) { return { label, code: compute.module.code, getBindGroupLayout: () => ({}) }; },
        createBindGroup({ entries }: any) { return { entries }; },
        createBuffer({ size }: { size: number }) {
          const b = { size, data: new Uint8Array(size), async mapAsync() {}, getMappedRange() { return b.data.buffer; }, unmap() {}, destroy() {} };
          bufs.push(b);
          return b;
        },
        queue: {
          writeBuffer(buf: any, off: number, src: ArrayBufferView | ArrayBuffer) {
            const u = src instanceof ArrayBuffer ? new Uint8Array(src) : new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
            buf.data.set(u, off);
          },
          submit() {},
        },
        createCommandEncoder() {
          let activePipe: any = null;
          return {
            beginComputePass() {
              return {
                setPipeline(p: any) { activePipe = p; },
                setBindGroup(_i: number, bg: any) { lastEntries = bg.entries; },
                dispatchWorkgroups() {
                  // Compute exact CPU reference directly from bound buffers (Q4_0 store C=1, K=288)
                  if (!activePipe || !lastEntries.length) return;
                  const dstBuf = lastEntries[lastEntries.length - 2].resource.buffer;
                  const xBuf = lastEntries[lastEntries.length - 3].resource.buffer;
                  const wBuf = lastEntries[0].resource.buffer;
                  const pU32 = new Uint32Array(lastEntries[lastEntries.length - 1].resource.buffer.data.buffer);
                  const R = pU32[0], units = pU32[1], K = units * 32;
                  const xU16 = new Uint16Array(xBuf.data.buffer, 0, K);
                  const xF32 = Float32Array.from(xU16, (h) => f16ToF32(h));
                  // Unpack GPU Q4_0 (20 B -> 18 B file layout) for dequantTensor
                  const fileQ4 = new Uint8Array(R * units * 18);
                  for (let b = 0; b < R * units; b++) {
                    fileQ4[b * 18] = wBuf.data[b * 20]; fileQ4[b * 18 + 1] = wBuf.data[b * 20 + 1];
                    fileQ4.set(wBuf.data.subarray(b * 20 + 4, b * 20 + 20), b * 18 + 2);
                  }
                  const wF32 = dequantTensor(GGML.Q4_0, fileQ4, R * K);
                  const out = new Float32Array(dstBuf.data.buffer, 0, R);
                  for (let r = 0; r < R; r++) {
                    let s = 0;
                    for (let k = 0; k < K; k++) s += wF32[r * K + k] * xF32[k];
                    out[r] = r === corruptRow ? s + 0.05 : s;
                  }
                },
                end() {},
              };
            },
            copyBufferToBuffer(src: any, so: number, dst: any, doff: number, len: number) {
              dst.data.set(src.data.subarray(so, so + len), doff);
            },
            finish() { return {}; },
          };
        },
      } as any;
    };
    const exactQ4 = await runFastGgmlSelfTest(makeExactOrCorruptDev(null), [{ type: GGML.Q4_0, mode: 'store', C: 1, K: 288 }]);
    assert(exactQ4.q4Ok && exactQ4.checked === 1 && exactQ4.maxRel < 1e-5, `exact Q4_0 must pass, got ${JSON.stringify(exactQ4)}`);
    const badTailRow = await runFastGgmlSelfTest(makeExactOrCorruptDev(18), [{ type: GGML.Q4_0, mode: 'store', C: 1, K: 288 }]);
    assert(!badTailRow.q4Ok && badTailRow.q4Reason!.includes('row=18'), `single corrupted tail row 18 must fail, got ${JSON.stringify(badTailRow)}`);

    // 3. Engine wiring: Qwen3Engine and Lfm3Engine call verifyFastGgmlKernels() on load and verifyCols respects fastK
    const e: any = Object.create(Qwen3Engine.prototype);
    e.cfg = { hybrid: {} }; e.reduce = 'subgroup'; e.hasF16 = true; e.maxCols = 512; e.fastK = true; e.fastBlk = true;
    e.adapterInfo = { vendor: 'apple', device: 'Apple M1' };
    e.device = { limits: { maxComputeWorkgroupStorageSize: 16384 } };
    e.ggml = new Map([['a', { kind: 'mat', m: { type: GGML.Q4_K, rows: 2560, K: 2560 } }]]);
    equal(e.verifyCols, 16, 'fastK=true enables verifyCols=16 on Q4_K hybrid');
    e.fastK = false; e.vmax = undefined;
    equal(e.verifyCols, 8, 'fastK=false drops verifyCols back to 8 (0.5.0 behavior)');
    assert(e.useGgmlBlk(GGML.Q4_K, GGML.Q6_K) === true, 'fastBlk=true enables ggmlBlkWgsl on Apple M1');
    e.fastBlk = false;
    assert(e.useGgmlBlk(GGML.Q4_K, GGML.Q6_K) === false, 'fastBlk=false falls back to 0.5.0 gemm.ts');

    // 4. ggmlBlkWgsl load-time self-test: bad GPU fails blkOk -> portable-wg-f16 & fast-sg32-f16 fall back to 0.5.0 gemm.ts
    for (const m of ['zero', 'nan', 'gpu-err'] as const) {
      const blkRes = await runFastGgmlSelfTest(makeFakeDev(m), [], { blkCases: [{ type: GGML.Q4_K, type2: GGML.Q6_K, mode: 'swiglu', K: 256 }] });
      assert(!blkRes.blkOk && blkRes.blkReason !== null, `fake ${m} GPU must fail ggmlBlk self-test`);
    }
    const ePort: any = Object.create(Qwen3Engine.prototype);
    ePort.reduce = 'workgroup'; ePort.hasF16 = true; ePort.fastQ4 = true; ePort.fastK = true; ePort.fastBlk = true;
    ePort.opts = {}; ePort.adapterInfo = { vendor: 'intel', device: 'Intel(R) Iris(R) Xe' };
    ePort.device = Object.assign(makeFakeDev('zero'), { limits: { maxComputeWorkgroupStorageSize: 16384 } });
    ePort.pipes = new Map();
    ePort.ggml = new Map([['gu', { kind: 'gu2', gate: { type: GGML.Q4_K, K: 256 }, up: { type: GGML.Q6_K, K: 256 } }]]);
    await ePort.verifyFastGgmlKernels();
    assert(ePort.fastBlk === false && ePort.useGgmlBlk(GGML.Q4_K, GGML.Q6_K) === false, 'portable-wg-f16 Intel falls back to 0.5.0 gemm.ts when ggmlBlk fails self-test');
    assert(String(ePort.adapterInfo.fastBlk).startsWith('fallback:'), `adapterInfo.fastBlk records fallback reason, got ${ePort.adapterInfo.fastBlk}`);

    // 5. Untested GPU vendor with skipSelfTest=true disables all unverified fast kernels; vendor regexes match full strings
    assert(isNvidiaAdapter('NVIDIA Corporation', 'GeForce RTX 5070') && isNvidiaAdapter('', 'RTX 4090') && !isNvidiaAdapter('intel', 'Iris Xe'), 'isNvidiaAdapter regex');
    assert(isAppleAdapter('apple', 'Apple M1') && isAppleAdapter('', 'Apple M4 Max') && !isAppleAdapter('amd', 'Radeon RX 7900'), 'isAppleAdapter regex');
    const eSkip: any = Object.create(Qwen3Engine.prototype);
    eSkip.reduce = 'subgroup'; eSkip.hasF16 = true; eSkip.fastQ4 = true; eSkip.fastK = true; eSkip.fastBlk = true;
    eSkip.opts = { skipSelfTest: true }; eSkip.adapterInfo = { vendor: 'amd', device: 'Radeon RX 7900' };
    eSkip.ggml = new Map();
    await eSkip.verifyFastGgmlKernels();
    assert(!eSkip.fastQ4 && !eSkip.fastK && !eSkip.fastBlk, 'untested vendor with skipSelfTest disables all fast kernels');

    // 6. P2 #1: precompile() and kernelBuildHash() share ggmlGemvOpts (fastQ4/fastK) and include mixed Q4_K+Q6_K pairs
    const ePre: any = Object.create(Qwen3Engine.prototype);
    ePre.cfg = { hidden: 256, intermediate: 512, heads: 4, kvHeads: 2, headDim: 64, hybrid: null };
    ePre.reduce = 'subgroup'; ePre.hasF16 = true; ePre.fastQ4 = false; ePre.fastK = true; ePre.fastBlk = true;
    ePre.adapterInfo = { vendor: 'apple', device: 'Apple M1' }; ePre.opts = {}; ePre.pipes = new Map();
    ePre.ggml = new Map([
      ['q4', { kind: 'mat', m: { type: GGML.Q4_0, K: 256 } }],
      ['gu', { kind: 'gu2', gate: { type: GGML.Q4_K, K: 256 }, up: { type: GGML.Q6_K, K: 256 } }],
    ]);
    const compiledNames: string[] = [];
    ePre.device = {
      limits: { maxComputeWorkgroupStorageSize: 16384 },
      createShaderModule({ label, code }: any) { return { label, code }; },
      async createComputePipelineAsync({ label }: any) { compiledNames.push(label); return { label }; },
    };
    await ePre.precompile();
    const q4GenericName = ggmlGemvName({ type: GGML.Q4_0, C: 1, mode: 'store', xf16: true, out16: false, reduce: 'subgroup', fastQ4: false });
    const q4FastName = ggmlGemvName({ type: GGML.Q4_0, C: 1, mode: 'store', xf16: true, out16: false, reduce: 'subgroup', fastQ4: true });
    assert(compiledNames.includes(q4GenericName) && !compiledNames.includes(q4FastName), `Apple precompile() must compile generic Q4_0 (${q4GenericName}), not fast Q4_0 (${q4FastName})`);
    assert(compiledNames.some((n) => n.includes('ggml-blk-Q4_K+Q6_K-swiglu')), 'precompile() compiles mixed Q4_K+Q6_K blocked swiglu kernel');

    const engSrc = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? '.', '../../src/decoder/engine.ts'), 'utf8');
    const lfmSrc = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? '.', '../../src/decoder/lfm3/engine.ts'), 'utf8');
    const stSrc = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? '.', '../../src/decoder/gguf/selftest.ts'), 'utf8');
    assert(engSrc.includes('await e.verifyFastGgmlKernels();'), 'Qwen3Engine runs verifyFastGgmlKernels on loadGguf');
    assert(lfmSrc.includes('await e.verifyFastGgmlKernels();'), 'Lfm3Engine runs verifyFastGgmlKernels on loadGguf');
    assert(stSrc.includes("for (const C of [2, 3, 5, 6, 7, 8, 16])") && stSrc.includes("kernel: out16Opt === false ? `${kind}-f32` : kind"), 'verifyGgmlKernels covers KMc multi-C + col0>0 and ggmlBlkWgsl f16/f32');

    // 7. v0.5.1-rc.3: batched submit/readback count, per-family isolation, C=3/6/col0>0 + blk out16=false coverage, readback timeout, and Lfm3Engine alignment
    let submitCount = 0, mapAsyncCount = 0;
    const seenDispatches: Array<{ label: string; units: number; col0: number; T: number }> = [];
    const batchedDev: any = {
      limits: { maxComputeWorkgroupStorageSize: 16384 },
      pushErrorScope() {},
      async popErrorScope() { return null; },
      createShaderModule({ label, code }: any) { return { label, code }; },
      createComputePipeline({ label, compute }: any) { return { label, code: compute.module.code, getBindGroupLayout: () => ({}) }; },
      async createComputePipelineAsync({ label, compute }: any) { return { label, code: compute.module.code, getBindGroupLayout: () => ({}) }; },
      createBindGroup({ entries }: any) { return { entries }; },
      createBuffer({ size }: { size: number }) {
        const b = {
          size,
          data: new Uint8Array(size),
          async mapAsync() { mapAsyncCount++; },
          getMappedRange() { return b.data.buffer; },
          unmap() {},
          destroy() {},
        };
        return b;
      },
      queue: {
        writeBuffer(buf: any, off: number, src: ArrayBufferView | ArrayBuffer) {
          const u = src instanceof ArrayBuffer ? new Uint8Array(src) : new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
          buf.data.set(u, off);
        },
        submit() { submitCount++; },
      },
      createCommandEncoder() {
        let activePipe: any = null, entries: any[] = [];
        return {
          beginComputePass() {
            return {
              setPipeline(p: any) { activePipe = p; },
              setBindGroup(_i: number, bg: any) { entries = bg.entries; },
              dispatchWorkgroups() {
                const u32 = new Uint32Array(entries[entries.length - 1].resource.buffer.data.buffer);
                seenDispatches.push({ label: String(activePipe?.label ?? ''), units: u32[1] ?? 0, col0: u32[10] ?? 0, T: u32[9] ?? 0 });
              },
              end() {},
            };
          },
          copyBufferToBuffer(src: any, so: number, dst: any, doff: number, len: number) {
            dst.data.set(src.data.subarray(so, so + len), doff);
          },
          finish() { return {}; },
        };
      },
    };
    const eBatch: any = Object.create(Qwen3Engine.prototype);
    eBatch.reduce = 'subgroup'; eBatch.hasF16 = true; eBatch.fastQ4 = true; eBatch.fastK = true; eBatch.fastBlk = true;
    eBatch.opts = {}; eBatch.adapterInfo = { vendor: 'apple', device: 'Apple M1' };
    eBatch.device = batchedDev; eBatch.pipes = new Map();
    eBatch.ggml = new Map([
      ['qkv', { kind: 'qkv3', parts: [{ type: GGML.Q4_K, K: 2560 }, { type: GGML.Q6_K, K: 2560 }] }],
      ['gu', { kind: 'gu2', gate: { type: GGML.Q4_K, K: 2560 }, up: { type: GGML.Q4_K, K: 2560 } }],
      ['down', { kind: 'mat', m: { type: GGML.Q4_K, K: 9216 } }],
    ]);
    await eBatch.verifyFastGgmlKernels();
    equal(submitCount, 2, `M1 K+blk probe uses exactly 2 submits (1 per family), got ${submitCount}`);
    equal(mapAsyncCount, 1, `batched probe uses exactly 1 readback, got ${mapAsyncCount}`);
    assert(seenDispatches.some((d) => d.label.includes('ggml-Q4_K-kmc-store-c3-')), 'load probe covers C=3');
    assert(seenDispatches.some((d) => d.label.includes('ggml-Q4_K-kmc-store-c6-')), 'load probe covers C=6');
    assert(seenDispatches.some((d) => d.label.includes('ggml-Q4_K-kmc-store-c3-') && d.col0 === 4), 'load probe covers grouped col0=4 > 0');
    assert(seenDispatches.some((d) => d.label.includes('ggml-Q4_K-k1-') && d.units === 9216 / 32), 'P2-1: load probe includes C=1 at model longest row K=9216 (units=288)');
    assert(seenDispatches.some((d) => d.label.includes('ggml-Q6_K-kmc-store-c1-') && d.units === 2560 / 32), 'P2-1: load probe includes Q6_K C=1 at model longest row K=2560 (units=80)');
    assert(seenDispatches.some((d) => d.label.includes('ggml-blk-Q4_K-swiglu-') && !d.label.includes('-o16')), 'load probe covers f32-output swiglu block (out16=false)');
    assert(seenDispatches.some((d) => d.label.includes('ggml-blk-Q4_K-swiglu-') && d.label.includes('-o16')), 'load probe covers f16-output swiglu block (out16=true)');

    // 7b. Per-family isolation: Q4_0 exact passes while K-quant fails in the same batched call
    const isoDev = makeExactOrCorruptDev(null);
    const origEnc = isoDev.createCommandEncoder.bind(isoDev);
    isoDev.createCommandEncoder = () => {
      const enc = origEnc();
      const origBegin = enc.beginComputePass.bind(enc);
      enc.beginComputePass = () => {
        const pass = origBegin();
        let pLabel = '';
        const origSetP = pass.setPipeline.bind(pass);
        const origDisp = pass.dispatchWorkgroups.bind(pass);
        pass.setPipeline = (p: any) => { pLabel = String(p?.label ?? ''); origSetP(p); };
        pass.dispatchWorkgroups = (...a: any[]) => { if (pLabel.includes('Q4_0')) origDisp(...a); };
        return pass;
      };
      return enc;
    };
    const isoRes = await runFastGgmlSelfTest(isoDev, [
      { type: GGML.Q4_0, mode: 'store', C: 1, K: 288 },
      { type: GGML.Q4_K, mode: 'store', C: 1, K: 512 },
    ]);
    assert(isoRes.q4Ok && !isoRes.kOk && isoRes.kReason !== null, `batched probe must isolate broken K-quant from healthy Q4_0: ${JSON.stringify(isoRes)}`);

    // 7c. Readback timeout: never-resolving mapAsync falls back cleanly within timeoutMs
    const hungDev: any = {
      ...batchedDev,
      createBuffer({ size }: { size: number }) {
        const b = {
          size,
          data: new Uint8Array(size),
          mapAsync() { return new Promise<void>(() => {}); },
          getMappedRange() { return b.data.buffer; },
          unmap() {},
          destroy() {},
        };
        return b;
      },
    };
    const tHang0 = performance.now();
    const hangRes = await runFastGgmlSelfTest(hungDev, [{ type: GGML.Q4_0, mode: 'store', C: 1, K: 288 }], { timeoutMs: 35 });
    const hangMs = performance.now() - tHang0;
    assert(!hangRes.q4Ok && String(hangRes.q4Reason).includes('timeout'), `hung mapAsync must fail with timeout, got ${JSON.stringify(hangRes)}`);
    assert(hangMs < 500, `hung mapAsync must return promptly after 35ms timeout, took ${hangMs.toFixed(1)}ms`);

    // 7d. Lfm3Engine skipSelfTest + optional device.limits guard
    const { Lfm3Engine } = await import('../../src/decoder/lfm3/engine');
    const lfmSkip: any = Object.create(Lfm3Engine.prototype);
    lfmSkip.f16 = true; lfmSkip.reduce = 'subgroup'; lfmSkip.fastQ4 = true; lfmSkip.fastK = true; lfmSkip.fastBlk = true;
    lfmSkip.skipSelfTest = true; lfmSkip.adapterInfo = { vendor: 'intel', device: 'Intel(R) Arc(TM)' };
    lfmSkip.device = {}; // intentionally missing limits to verify optional-chaining guard
    assert(lfmSkip.blk === true, 'Lfm3Engine.blk uses 16384 fallback when device.limits is absent');
    await lfmSkip.verifyFastGgmlKernels();
    assert(!lfmSkip.fastQ4 && !lfmSkip.fastK && !lfmSkip.fastBlk, 'Lfm3Engine with skipSelfTest disables fast kernels on untested vendor');
    assert(lfmSrc.includes('skipSelfTest: opts.skipSelfTest'), 'Lfm3Engine forwards skipSelfTest to openDevice');
  });

  await check('coalescingReader aborts queued fetches on dispose/AbortSignal, cancels 200 non-Range bodies, and caps low-memory windows', async () => {
    const { httpRangeSource } = await import('../../src/decoder/gguf/reader');
    const { tensorReader, coalescingReader, resolveCoalesceConfig } = await import('../../src/decoder/gguf/load');

    // 1. resolveCoalesceConfig: deviceMemory <= 4 and floor cap to 8 MiB x 1, coalesce:false disables
    const lowMem = resolveCoalesceConfig({}, 4);
    equal(lowMem.windowBytes, 8 << 20, 'deviceMemory=4 caps windowBytes to 8 MiB');
    equal(lowMem.prefetch, 1, 'deviceMemory=4 caps prefetch to 1');
    const hiMem = resolveCoalesceConfig({}, 8);
    equal(hiMem.windowBytes, 32 << 20, 'deviceMemory=8 uses 32 MiB window');
    equal(hiMem.prefetch, 3, 'deviceMemory=8 uses prefetch=3');
    const offCfg = resolveCoalesceConfig({ coalesce: false }, 8);
    equal(offCfg.windowBytes, 0, 'coalesce:false disables coalescing');
    const floorCfg = resolveCoalesceConfig({ deviceLimits: 'floor' }, 16);
    equal(floorCfg.windowBytes, 8 << 20, 'floor caps windowBytes to 8 MiB');

    // 2. Non-Range 200 OK cancels response body stream and throws clearly on both read() and readInto()
    let cancelled = 0;
    const fake200Fetch = (async () => ({
      status: 200,
      headers: new Headers(),
      body: { cancel: async () => { cancelled++; } },
      arrayBuffer: async () => new ArrayBuffer(0),
    })) as unknown as typeof fetch;
    const badSrc = httpRangeSource('http://example.invalid/model.gguf', { fetch: fake200Fetch });
    let err200Read = '';
    try { await badSrc.read(0, 64); } catch (e) { err200Read = String(e); }
    assert(err200Read.includes('answered 200'), `read() must reject 200 OK clearly, got: ${err200Read}`);
    let err200Into = '';
    try { await badSrc.readInto!(0, new Uint8Array(64)); } catch (e) { err200Into = String(e); }
    assert(err200Into.includes('answered 200'), `readInto() must reject 200 OK clearly, got: ${err200Into}`);
    equal(cancelled, 2, `both 200 OK responses must cancel body stream (got ${cancelled})`);

    // 3. dispose() aborts all queued prefetch fetches immediately
    const totalBytes = 64 * 1024;
    const winBytes = 8 * 1024;
    const payload = new Uint8Array(totalBytes);
    for (let i = 0; i < totalBytes; i++) payload[i] = i & 0xff;
    const queuedSignals: AbortSignal[] = [];
    let callIdx = 0;
    const fakeFile: any = {
      version: 3, label: 'fake', kv: new Map(), alignment: 32, dataStart: 0, headerBytesFetched: 0,
      tensors: new Map([['t0', { name: 't0', ne: [totalBytes], type: 0, absOffset: 0, byteLength: totalBytes }]]),
    };
    const hangingSrc: any = {
      label: 'fake',
      size: totalBytes,
      read(offset: number, length: number, signal?: AbortSignal) {
        const idx = callIdx++;
        if (idx === 0) return Promise.resolve(payload.subarray(offset, offset + length));
        if (signal) queuedSignals.push(signal);
        return new Promise<Uint8Array>((_resolve, reject) => {
          signal?.addEventListener('abort', () => reject(signal.reason ?? new Error('aborted')), { once: true });
        });
      },
    };
    const cr = coalescingReader(tensorReader(hangingSrc, fakeFile), winBytes, 3);
    const out0 = new Uint8Array(1024);
    await cr.readInto(fakeFile.tensors.get('t0'), 0, out0);
    equal(queuedSignals.length, 3, `expected 3 queued prefetch signals in flight, got ${queuedSignals.length}`);
    assert(queuedSignals.every((s) => !s.aborted), 'queued prefetches should be active before dispose()');
    cr.dispose();
    assert(queuedSignals.every((s) => s.aborted), 'dispose() must abort all 3 queued prefetch signals');

    // 4. External AbortSignal aborts both active fetch and queued prefetches mid-load
    const extAc = new AbortController();
    const extSignals: AbortSignal[] = [];
    let extIdx = 0;
    const extSrc: any = {
      label: 'fake-ext',
      size: totalBytes,
      read(offset: number, length: number, signal?: AbortSignal) {
        const idx = extIdx++;
        if (signal) extSignals.push(signal);
        if (idx === 0) return Promise.resolve(payload.subarray(offset, offset + length));
        return new Promise<Uint8Array>((_resolve, reject) => {
          if (signal?.aborted) return reject(signal.reason ?? new Error('aborted'));
          signal?.addEventListener('abort', () => reject(signal.reason ?? new Error('aborted')), { once: true });
        });
      },
    };
    const crExt = coalescingReader(tensorReader(extSrc, fakeFile), winBytes, 3, extAc.signal);
    await crExt.readInto(fakeFile.tensors.get('t0'), 0, new Uint8Array(1024));
    equal(extSignals.length, 4, `expected 1 initial + 3 queued signals, got ${extSignals.length}`);
    const nextRead = crExt.readInto(fakeFile.tensors.get('t0'), winBytes, new Uint8Array(1024));
    extAc.abort(new Error('user-cancel'));
    let abortedErr = '';
    try { await nextRead; } catch (e) { abortedErr = String(e); }
    assert(abortedErr.includes('user-cancel') || abortedErr.includes('abort'), `aborted read must reject promptly, got: ${abortedErr}`);
    assert(extSignals.slice(1).every((s) => s.aborted), 'external AbortSignal must abort all queued prefetch fetches');
    crExt.dispose();

    // 5. Pooled BYOB readInto reuses at most prefetch + 1 ArrayBuffers across 8 windows
    const seenBuffers = new Set<ArrayBuffer>();
    const pooledSrc: any = {
      label: 'fake-pool',
      size: totalBytes,
      async read(offset: number, length: number) { return payload.subarray(offset, offset + length); },
      async readInto(offset: number, dst: Uint8Array) {
        seenBuffers.add(dst.buffer as ArrayBuffer);
        const take = Math.min(dst.length, totalBytes - offset);
        dst.set(payload.subarray(offset, offset + take));
        return dst.subarray(0, take);
      },
    };
    const crPool = coalescingReader(tensorReader(pooledSrc, fakeFile), winBytes, 2);
    const outCheck = new Uint8Array(4096);
    for (let off = 0; off < totalBytes; off += 4096) {
      await crPool.readInto(fakeFile.tensors.get('t0'), off, outCheck);
      equal(outCheck[0], off & 0xff, `pooled readInto byte match at offset ${off}`);
    }
    crPool.dispose();
    assert(seenBuffers.size <= 3, `pooled BYOB coalescingReader must allocate at most prefetch+1 (3) buffers across 8 windows, saw ${seenBuffers.size}`);
  });

  await check('Q2_0 fast C=1 probe/fallback, 1-barrier WHT512-sg hygiene, and NVIDIA decodeDepth=3 default', async () => {
    const { hadamardWgsl, hadamardName } = await import('../../src/decoder/gguf/hadamard');
    // 1. Q2_0 Split-K and wg32 R8 WGSL emit unconditional subgroupAdd before lane==0 write (D3D12/DXC rule)
    const skOpts = { type: GGML.Q2_0, C: 1, mode: 'add' as const, xf16: true, out16: false, reduce: 'subgroup' as const, q2SplitK: true };
    const skWgsl = ggmlGemvWgsl(skOpts);
    assert(ggmlGemvName(skOpts).includes('q2sk'), `expected q2sk name, got ${ggmlGemvName(skOpts)}`);
    assert(skWgsl.includes('subgroupAdd(a0)') && skWgsl.includes('subgroupAdd(a7)'), 'q2sk must reduce all 8 rows via subgroupAdd');
    const firstIfLane0 = skWgsl.indexOf('if (lane == 0u)');
    const lastSgAdd = skWgsl.lastIndexOf('subgroupAdd(');
    assert(lastSgAdd > 0 && firstIfLane0 > lastSgAdd, 'all subgroupAdd calls must precede if (lane == 0u) for DXC safety');

    // 2. Disabling q2SplitK / q2FastC1 falls back to the 0.5.1 word-fold kernel cleanly
    const fc1Opts = { type: GGML.Q2_0, C: 1, mode: 'store' as const, xf16: true, out16: false, reduce: 'subgroup' as const, q2FastC1: true };
    assert(ggmlGemvRowTile(fc1Opts) === 8 && ggmlGemvName(fc1Opts).includes('r8k32w32'), 'q2FastC1 uses R=8 wg=32');
    const baseOpts = { type: GGML.Q2_0, C: 1, mode: 'store' as const, xf16: true, out16: false, reduce: 'subgroup' as const };
    assert(ggmlGemvRowTile(baseOpts) === 16 && ggmlGemvName(baseOpts).includes('r4k32w128'), 'fallback uses 0.5.1 R=4 wg=128');

    // 3. Simulated failing GPU fails q2Ok in runFastGgmlSelfTest independently
    const zeroDev: any = {
      pushErrorScope() {},
      async popErrorScope() { return null; },
      createShaderModule({ code }: { code: string }) { return { code }; },
      createComputePipeline({ compute }: any) { return { code: compute.module.code, getBindGroupLayout: () => ({}) }; },
      createBindGroup() { return {}; },
      createBuffer({ size }: { size: number }) {
        const data = new Uint8Array(size);
        return { size, data, async mapAsync() {}, getMappedRange() { return data.buffer; }, unmap() {}, destroy() {} };
      },
      queue: { writeBuffer() {}, submit() {} },
      createCommandEncoder() {
        return {
          beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
          copyBufferToBuffer() {},
          finish() { return {}; },
        };
      },
    };
    const q2Fail = await runFastGgmlSelfTest(zeroDev, [
      { type: GGML.Q2_0, mode: 'add', C: 1, K: 1024, q2SplitK: true },
      { type: GGML.Q2_0, mode: 'store', C: 1, K: 512, q2FastC1: true },
    ]);
    assert(!q2Fail.q2Ok && q2Fail.q2Reason !== null && q2Fail.q4Ok && q2Fail.kOk, `expected isolated q2Ok failure, got ${JSON.stringify(q2Fail)}`);

    // 4. 1-barrier subgroup WHT512 hygiene: uses subgroupShuffleXor + 1 workgroupBarrier when sg=true, zero subgroup ops when sg=false
    const sgWht = hadamardWgsl({ block: 512, xf16: true, sg: true });
    assert(hadamardName({ block: 512, xf16: true, sg: true }).endsWith('-sg'), 'sg WHT512 name ends with -sg');
    assert(sgWht.includes('subgroupShuffleXor('), 'sg WHT512 uses subgroupShuffleXor');
    equal((sgWht.match(/workgroupBarrier\(\)/g) ?? []).length, 1, 'sg WHT512 uses exactly 1 workgroupBarrier');
    const portWht = hadamardWgsl({ block: 512, xf16: false, sg: false });
    assert(!portWht.includes('subgroup') && !portWht.includes('f16'), 'portable WHT512 has zero subgroup/f16 ops');

    // 5. NVIDIA default decodeDepth = 3 outside JSON mask mode is wired in engine.ts
    const engSrc = fs.readFileSync(path.join(process.cwd(), 'src/decoder/engine.ts'), 'utf8');
    assert(engSrc.includes('!maskOn && isNvidiaAdapter(this.adapterInfo.vendor, this.adapterInfo.device) ? 3 : 2'), 'engine.ts defaults decodeDepth to 3 on NVIDIA outside JSON mask mode');
  });

  await check('0.5.2-rc.2 review P1/P2: readRing drain on break/abort (50x, depth 2/3/4 + draft), stop-before-submit + pos/cached, whtSg/normSg probe, Blob post-await abort', async () => {
    const { coalescingReader, tensorReader } = await import('../../src/decoder/gguf/load');

    // 1. Strict mock GPUDevice that throws ValidationError on any copyBufferToBuffer into a readRing buffer while mapAsync is still pending.
    const makeStrictDecodeEngine = (depth: number, opts: { draft?: number; eosId?: number } = {}) => {
      const eosId = opts.eosId ?? 99;
      let nextStepTok = 10;
      let submissions = 0;
      let mapCollisions = 0;
      const e: any = Object.create(Qwen3Engine.prototype);
      e.disposed = false;
      e.lost = null;
      e.generating = false;
      e.cfg = { hybrid: undefined };
      e.prefixCache = null;
      e.pos = 0;
      e.cached = [];
      e.ropeOff = 0;
      e.uniUsed = 0;
      e.readRing = [];
      e.readNext = 0;
      e.maxContext = 256;
      e.adapterInfo = { vendor: 'nvidia', device: 'rtx 5070' };
      e.opts = { decodeDepth: depth, draft: opts.draft ?? 0, gpuTimeoutMs: 5000 };
      e.ggml = new Map();
      e.bufs = { ids: { label: 'ids' } };
      e.tok = {
        eosIds: [eosId],
        decode: (ids: number[]) => ids.map((x) => `t${x}`).join(' '),
      };
      e.vram = { add() {}, sub() {} };
      e.mtpTrack = { invalidate() {} };
      e.discardPendingDelta = () => {};
      e.savePromptPrefix = () => {};
      e.releaseStaging = () => {};
      e.setRepetition = () => {};
      e.encodePrefill = (enc: any, part: number[]) => {
        e.pos += part.length;
        nextStepTok = 10;
        enc._tok = nextStepTok++;
        return enc;
      };
      e.encodeStep = (enc: any) => {
        e.pos += 1;
        enc._tok = nextStepTok++;
      };
      e.verifyDraftTokens = async (_ids: number[], drafts: number[]) => {
        // Accept first draft when drafting is active, returning deterministic token stream matching plain decode
        const accepted: number[] = [];
        let matched = 0;
        for (const d of drafts) {
          const want = nextStepTok++;
          e.pos += 1;
          accepted.push(want);
          if (d === want) matched++;
          else break;
        }
        if (matched === drafts.length) {
          accepted.push(nextStepTok++);
          e.pos += 1;
        }
        return { tokens: accepted, accepted: matched };
      };
      e.device = {
        limits: null,
        lost: new Promise(() => {}),
        createBuffer({ size }: { size: number }) {
          const b: any = {
            size,
            state: 'unmapped',
            val: 0,
            async mapAsync() {
              if (b.state !== 'unmapped') { mapCollisions++; throw new Error(`WebGPU Validation Error: mapAsync while state=${b.state}`); }
              b.state = 'pending';
              await new Promise((r) => setTimeout(r, 1));
              b.state = 'mapped';
            },
            getMappedRange() { return new Uint32Array([b.val]).buffer; },
            unmap() { b.state = 'unmapped'; },
            destroy() {},
          };
          return b;
        },
        createCommandEncoder() {
          let dstBuf: any = null;
          const enc: any = {
            _tok: 0,
            copyBufferToBuffer(_src: any, _so: number, dst: any) {
              if (dst.state !== 'unmapped') { mapCollisions++; throw new Error(`WebGPU Validation Error: copyBufferToBuffer while state=${dst.state}`); }
              dstBuf = dst;
            },
            finish() { return { dstBuf, tok: enc._tok }; },
          };
          return enc;
        },
        queue: {
          writeBuffer() {},
          submit(cmds: any[]) {
            submissions++;
            for (const c of cmds) { if (c.dstBuf) c.dstBuf.val = c.tok; }
          },
        },
      };
      return { e, getSubmissions: () => submissions, resetSubmissions: () => { submissions = 0; }, getCollisions: () => mapCollisions };
    };

    const prompt = [1, 2, 3, 4, 5];
    // Fresh reference text for 10 tokens
    const runFull = async (e: any, n = 10, draft = 0) => {
      const toks: number[] = [];
      let text = '';
      for await (const ch of e.generateIds(prompt, { maxNewTokens: n, ...(draft ? { draft } : {}) })) {
        toks.push(ch.token);
        text = ch.text;
      }
      return { toks, text };
    };

    for (const depth of [2, 3, 4]) {
      const { e, getCollisions } = makeStrictDecodeEngine(depth);
      const ref = await runFull(e, 10);
      assert(e.readRing.length >= 2 * depth, `readRing (${e.readRing.length}) must be >= 2 * depth (${2 * depth})`);
      // 50 iterations: break after 1, 2, and 3 tokens, then immediately generate full reply and verify exact text + pos/cached
      for (let iter = 0; iter < 50; iter++) {
        const cut = (iter % 3) + 1;
        let seen = 0;
        for await (const _ch of e.generateIds(prompt, { maxNewTokens: 20 })) {
          seen++;
          if (seen === cut) break;
        }
        assert(!e.generating, `generating must be false after break (depth=${depth}, iter=${iter})`);
        equal(e.cached.length, prompt.length + cut - 1, `cached length after break at ${cut} (depth=${depth})`);
        equal(e.pos, e.cached.length, `dense pos must match cached.length after break at ${cut} (depth=${depth})`);
        const after = await runFull(e, 10);
        equal(after.text, ref.text, `text after break must match fresh run (depth=${depth}, iter=${iter})`);
      }
      // Mid-stream abort via gen.throw() must drain pending cleanly without colliding on immediate next generate
      const gen = e.generateIds(prompt, { maxNewTokens: 20 });
      await gen.next();
      let threw = false;
      try { await gen.throw(new Error('abort-mid-stream')); } catch { threw = true; }
      assert(threw && !e.generating, `abort must propagate and clear generating (depth=${depth})`);
      const afterAbort = await runFull(e, 10);
      equal(afterAbort.text, ref.text, `text after mid-stream abort must match fresh run (depth=${depth})`);
      equal(getCollisions(), 0, `zero readRing pending-map collisions for depth=${depth}`);
    }

    // Early stop on EOS: depth=3 submits at most depth-1 (2) wasted steps, NOT 3
    {
      const { e, getSubmissions, resetSubmissions, getCollisions } = makeStrictDecodeEngine(3, { eosId: 10 });
      resetSubmissions();
      const got: number[] = [];
      for await (const ch of e.generateIds(prompt, { maxNewTokens: 20 })) got.push(ch.token);
      equal(got, [10], 'stopped immediately on token 0 EOS');
      equal(getSubmissions(), 3, '1 prefill + 2 initial depth-1 steps = 3 submits (no 3rd post-EOS submit)');
      equal(e.cached.length, prompt.length, 'cached holds only prompt after token-0 EOS');
      equal(e.pos, prompt.length, 'dense pos equals prompt.length after token-0 EOS');
      equal(getCollisions(), 0, 'zero collisions on EOS early stop');
    }

    // Drafting on (prompt lookup): break after 1, 2, 3 tokens and generate again at once
    {
      const { e, getCollisions } = makeStrictDecodeEngine(3, { draft: 3 });
      const ref = await runFull(e, 10, 3);
      for (let iter = 0; iter < 10; iter++) {
        const cut = (iter % 3) + 1;
        let seen = 0;
        for await (const _ch of e.generateIds(prompt, { maxNewTokens: 20, draft: 3 })) {
          seen++;
          if (seen === cut) break;
        }
        const after = await runFull(e, 10, 3);
        equal(after.text, ref.text, `drafting text after break must match fresh run (iter=${iter})`);
      }
      equal(getCollisions(), 0, 'zero collisions with drafting on');
    }

    // 2. P1 #3: runFastGgmlSelfTest fails whtSgOk and normSgOk independently on a bad GPU
    const zeroDev: any = {
      pushErrorScope() {},
      async popErrorScope() { return null; },
      createShaderModule({ code }: { code: string }) { return { code }; },
      createComputePipeline({ compute }: any) { return { code: compute.module.code, getBindGroupLayout: () => ({}) }; },
      createBindGroup() { return {}; },
      createBuffer({ size }: { size: number }) {
        const data = new Uint8Array(size);
        return { size, data, async mapAsync() {}, getMappedRange() { return data.buffer; }, unmap() {}, destroy() {} };
      },
      queue: { writeBuffer() {}, submit() {} },
      createCommandEncoder() {
        return {
          beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
          copyBufferToBuffer() {},
          finish() { return {}; },
        };
      },
    };
    const sgFail = await runFastGgmlSelfTest(zeroDev, [], { checkWhtSg: true, checkNormSg: true });
    assert(!sgFail.whtSgOk && sgFail.whtSgReason !== null, `expected whtSgOk failure, got ${JSON.stringify(sgFail)}`);
    assert(!sgFail.normSgOk && sgFail.normSgReason !== null, `expected normSgOk failure, got ${JSON.stringify(sgFail)}`);
    assert(sgFail.q4Ok && sgFail.q2Ok && sgFail.f32Ok && sgFail.kOk && sgFail.blkOk, 'other families stay true when only whtSg/normSg checked');

    // 3. P2 #1: non-abortable Blob-like source resolving after AbortSignal must still reject immediately
    const totalBytes = 32 * 1024;
    const winBytes = 8 * 1024;
    const payload = new Uint8Array(totalBytes).fill(7);
    const fakeFile: any = {
      version: 3, label: 'blob-fake', kv: new Map(), alignment: 32, dataStart: 0, headerBytesFetched: 0,
      tensors: new Map([['t0', { name: 't0', ne: [totalBytes], type: 0, absOffset: 0, byteLength: totalBytes }]]),
    };
    let releaseRead!: () => void;
    const blobLikeSrc: any = {
      label: 'blob-fake',
      size: totalBytes,
      read(offset: number, length: number) {
        // Deliberately ignores AbortSignal like Blob.slice().arrayBuffer()
        return new Promise<Uint8Array>((resolve) => {
          releaseRead = () => resolve(payload.subarray(offset, offset + length));
        });
      },
    };
    const ac = new AbortController();
    const crBlob = coalescingReader(tensorReader(blobLikeSrc, fakeFile), winBytes, 1, ac.signal);
    const pRead = crBlob.readView!(fakeFile.tensors.get('t0'), 0, 1024, new Uint8Array(1024));
    await new Promise((r) => setTimeout(r, 2));
    ac.abort(new Error('blob-abort'));
    releaseRead();
    let blobAborted = false;
    try { await pRead; } catch (err) { blobAborted = String(err).includes('blob-abort') || String(err).includes('abort'); }
    assert(blobAborted, 'non-abortable Blob read resolving after AbortSignal must reject immediately');
    crBlob.dispose();

    // 4. P1-2: Lfm3Engine streams tensors in ascending absOffset order (1.00x requested bytes, zero backward jumps)
    const { Lfm3Engine } = await import('../../src/decoder/lfm3/engine');
    const lfmBytesPerTensor = 16 * 1024;
    const makeLfmT = (name: string, ne: number[], type: number, absOffset: number) => ({ name, ne, type, absOffset, byteLength: lfmBytesPerTensor });
    // Reverse layer order in file (blk.1 before blk.0, token_embd last) to force backward jumps if not sorted
    const lfmTensors = new Map([
      ['blk.1.attn_norm.weight', makeLfmT('blk.1.attn_norm.weight', [32], GGML.F32, 0)],
      ['blk.1.ffn_norm.weight', makeLfmT('blk.1.ffn_norm.weight', [32], GGML.F32, 128)],
      ['blk.1.ffn_gate.weight', makeLfmT('blk.1.ffn_gate.weight', [32, 32], GGML.Q4_0, 256)],
      ['blk.1.ffn_up.weight', makeLfmT('blk.1.ffn_up.weight', [32, 32], GGML.Q4_0, 256 + 18 * 32)],
      ['blk.1.ffn_down.weight', makeLfmT('blk.1.ffn_down.weight', [32, 32], GGML.Q4_0, 256 + 18 * 64)],
      ['blk.1.shortconv.out_proj.weight', makeLfmT('blk.1.shortconv.out_proj.weight', [32, 32], GGML.Q4_0, 256 + 18 * 96)],
      ['blk.1.shortconv.in_proj.weight', makeLfmT('blk.1.shortconv.in_proj.weight', [32, 96], GGML.Q4_0, 256 + 18 * 128)],
      ['blk.1.shortconv.conv.weight', makeLfmT('blk.1.shortconv.conv.weight', [128], GGML.F32, 256 + 18 * 224)],
      ['blk.0.attn_norm.weight', makeLfmT('blk.0.attn_norm.weight', [32], GGML.F32, 64 * 1024)],
      ['blk.0.ffn_norm.weight', makeLfmT('blk.0.ffn_norm.weight', [32], GGML.F32, 64 * 1024 + 128)],
      ['blk.0.ffn_gate.weight', makeLfmT('blk.0.ffn_gate.weight', [32, 32], GGML.Q4_0, 64 * 1024 + 256)],
      ['blk.0.ffn_up.weight', makeLfmT('blk.0.ffn_up.weight', [32, 32], GGML.Q4_0, 64 * 1024 + 256 + 18 * 32)],
      ['blk.0.ffn_down.weight', makeLfmT('blk.0.ffn_down.weight', [32, 32], GGML.Q4_0, 64 * 1024 + 256 + 18 * 64)],
      ['blk.0.shortconv.out_proj.weight', makeLfmT('blk.0.shortconv.out_proj.weight', [32, 32], GGML.Q4_0, 64 * 1024 + 256 + 18 * 96)],
      ['blk.0.shortconv.in_proj.weight', makeLfmT('blk.0.shortconv.in_proj.weight', [32, 96], GGML.Q4_0, 64 * 1024 + 256 + 18 * 128)],
      ['blk.0.shortconv.conv.weight', makeLfmT('blk.0.shortconv.conv.weight', [128], GGML.F32, 64 * 1024 + 256 + 18 * 224)],
      ['output_norm.weight', makeLfmT('output_norm.weight', [32], GGML.F32, 128 * 1024)],
      ['token_embd.weight', makeLfmT('token_embd.weight', [32, 32], GGML.Q4_0, 128 * 1024 + 128)],
    ]);
    for (const t of lfmTensors.values()) {
      t.byteLength = t.type === GGML.F32 ? t.ne.reduce((a, b) => a * b, 1) * 4 : (t.ne[0] / 32) * t.ne[1] * 18;
    }
    const lfmFileSize = 128 * 1024 + 128 + 18 * 32;
    const lfmPayload = new Uint8Array(lfmFileSize);
    let requestedBytes = 0;
    let lastReqOff = -1;
    let backJumps = 0;
    const lfmSrc: any = {
      label: 'lfm-seq',
      size: lfmFileSize,
      async read(offset: number, length: number) {
        if (offset < lastReqOff) backJumps++;
        lastReqOff = offset;
        const take = Math.min(length, lfmFileSize - offset);
        requestedBytes += take;
        return lfmPayload.subarray(offset, offset + take);
      },
    };
    const lfmFile: any = { version: 3, label: 'lfm-seq', kv: new Map(), alignment: 32, dataStart: 0, headerBytesFetched: 0, tensors: lfmTensors };
    const le: any = Object.create(Lfm3Engine.prototype);
    le.cfg = { vocab: 32, hidden: 32, intermediate: 32, heads: 2, kvHeads: 2, headDim: 16, convKernel: 4, tied: true, postNorms: false, decision: false, layers: ['conv', 'conv'] };
    le.layers = []; le.own = []; le.bufferBytes = 0; le.weightBytes = 0; le.maxContext = 64;
    le.device = { limits: { maxBufferSize: 1 << 28, maxStorageBufferBindingSize: 1 << 27 }, createBuffer: ({ size }: any) => ({ size, destroy() {} }), queue: { writeBuffer() {} } };
    await le.loadWeights(lfmFile, tensorReader(lfmSrc, lfmFile), { coalesce: { windowBytes: 32 * 1024, prefetch: 2 } });
    equal(backJumps, 0, `Lfm3Engine.loadWeights must stream in ascending absOffset order with 0 backward jumps, got ${backJumps}`);
    assert(requestedBytes <= lfmFileSize, `Lfm3Engine.loadWeights requested ${requestedBytes} B > file ${lfmFileSize} B`);

    // 5. P2-1: g32 loadWeights rejects embed_bits !== '4' and wrong embed.qweight byte length
    const makeG32Fetch = (meta: Record<string, string>, embedBytes: number) => {
      const hdr = JSON.stringify({
        __metadata__: { format: 'purrview-g32', ...meta },
        'embed.qweight': { dtype: 'U8', shape: [8, 32], data_offsets: [0, embedBytes] },
        'embed.scales': { dtype: 'F16', shape: [8, 1], data_offsets: [embedBytes, embedBytes + 16] },
        final_norm: { dtype: 'F32', shape: [32], data_offsets: [embedBytes + 16, embedBytes + 144] },
      });
      const hBytes = new TextEncoder().encode(hdr);
      const file = new Uint8Array(8 + hBytes.length + embedBytes + 144);
      new DataView(file.buffer).setBigUint64(0, BigInt(hBytes.length), true);
      file.set(hBytes, 8);
      return async (_url: string, init?: RequestInit) => {
        const m = /^bytes=(\d+)-(\d+)$/.exec(String((init?.headers as any)?.Range ?? ''));
        const s = m ? +m[1] : 0, end = m ? +m[2] + 1 : file.length;
        const slice = file.subarray(s, end);
        return {
          ok: true, status: 206,
          async arrayBuffer() { return slice.slice().buffer; },
          async text() { return new TextDecoder().decode(slice); },
          body: new ReadableStream({ start(c) { c.enqueue(slice); c.close(); } }),
        } as any;
      };
    };
    const mkG32Eng = (meta: Record<string, string>, embedBytes: number) => {
      const e: any = Object.create(Qwen3Engine.prototype);
      e.cfg = { vocab: 8, hidden: 32, intermediate: 32, layers: 0, heads: 1, kvHeads: 1, headDim: 32, tied: true, qkNorm: false, hybrid: undefined };
      e.opts = { fetch: makeG32Fetch(meta, embedBytes) };
      e.vram = { add() {}, sub() {} }; e.layers = []; e.layerKv = []; e.w8 = new Set();
      e.device = { limits: null, createBuffer: ({ size }: any) => ({ size }), queue: { writeBuffer() {} } };
      return e;
    };
    let eb8Err = '';
    try { await mkG32Eng({ embed_bits: '8' }, 128).loadWeights('http://fake/model.safetensors'); } catch (err) { eb8Err = String(err); }
    assert(eb8Err.includes('embed_bits 8 is not supported'), `expected embed_bits 8 error, got: ${eb8Err}`);
    let ebLenErr = '';
    try { await mkG32Eng({}, 256).loadWeights('http://fake/model.safetensors'); } catch (err) { ebLenErr = String(err); }
    assert(ebLenErr.includes('embed.qweight is 256 bytes, 4 bit g32 needs 128'), `expected embed.qweight size error, got: ${ebLenErr}`);
  });

  const failed = results.filter((r) => !r.ok);
  console.log(`\nany-gpu-resilience: ${results.length - failed.length} passed, ${failed.length} failed`);
  return failed.length ? 1 : 0;
}
