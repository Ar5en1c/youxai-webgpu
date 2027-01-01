// SPDX-License-Identifier: Apache-2.0
// Offline verification for youxai-webgpu 0.5.4 fixes:
//   1. IQ4_XS coalesced K-quant multi-column kernel (ggmlKMcWgsl C = 1..16) + verifyCols = 16 enabling bundled GGUF MTP (OCC-4B shape);
//   2. prefixCache: 0.5.3-exact default LRU on multi-turn & interleaved chats, importPrefix/exportPrefix saveLiveSlot admission,
//      warm({ tag, pinned }) in-place upgrade, dense-cache supersede protection, zero-allocation planDeltaSnap pre-check on pinned caches,
//      and opt-in scan-resistant admit: 'reuse' for unpinned warmed schemas under dynamic per-page scans;
//   3. Node 22 package.json exports pointing cleanly to built dist/pkg ESM JS + .d.ts (version 0.5.6).
import fs from 'node:fs';
import path from 'node:path';
import { Qwen3Engine } from '../../src/decoder/engine';
import { GGML, loadGgufModel, randomBlocks, repackForGpu } from '../../src/decoder';
import { isKMcGpuType, kMcEligible, ggmlK1Wgsl, ggmlKMcWgsl, ggmlGemvName, ggmlGemvRowTile, type GgmlGemvOpts } from '../../src/decoder/gguf/wgsl';
import { PrefixKvCache, createPrefixKvLayout, type PrefixKvCopyBackend } from '../../src/prefixCache';
import { writeGguf, f32Bytes, tinyVocab, type KV } from './fixtures/gguf-writer';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const HERE = process.env.SDK_TEST_DIR ?? path.dirname(new URL(import.meta.url).pathname);
const REPO = path.join(HERE, '../..');
const strip = (w: string) => w.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
const P = (base: number, n = 16) => Array.from({ length: n }, (_, i) => base + i);

interface MockBuf { label: string; size: number; data: Uint8Array; destroyed?: boolean; destroy(): void }
function mockEngine(cfg: any, opts: Record<string, unknown> = {}): { e: any; bufs: MockBuf[] } {
  (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
  const bufs: MockBuf[] = [];
  const device = {
    limits: { maxComputeWorkgroupStorageSize: 32768, maxStorageBufferBindingSize: 1 << 28, maxBufferSize: 1 << 28, minStorageBufferOffsetAlignment: 256 },
    createBuffer: (d: { label?: string; size: number }) => { const b: MockBuf = { label: d.label ?? '', size: d.size, data: new Uint8Array(d.size), destroy() { this.destroyed = true; } }; bufs.push(b); return b; },
    createCommandEncoder: () => ({ copyBufferToBuffer() {}, clearBuffer() {}, beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; }, finish() { return {}; } }),
    queue: {
      writeBuffer: (b: MockBuf, off: number, data: ArrayBufferView | ArrayBuffer) => {
        const u8 = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
        b.data.set(u8, off);
      },
      submit() {},
      onSubmittedWorkDone: async () => {},
    },
  };
  const e: any = Object.create(Qwen3Engine.prototype);
  Object.assign(e, {
    device, opts, maxContext: 4096, maxCols: 16, hasF16: true, reduce: 'subgroup', fastK: true, fastBlk: true,
    adapterInfo: { vendor: 'apple', device: 'apple m1', tier: 'fast-sg32-f16', architecture: 'metal-3', description: '' },
    vram: { add() {}, sub() {} }, cfg, layers: [], hl: [], ggml: new Map(), bytesLoaded: 0, featBuf: null,
    mtp: null, mtpDrafter: null, mtpSnaps: new Map(), deltaSnaps: new Map(), pendingMtp: null, pendingDelta: null,
    gres: null, mtpChain: null, mtpFill: null, mtpTrack: { invalidate() {}, canReuse() { return true; } },
    vmax: undefined, activeLora: null, pos: 0, deltaPos: 0, deltaZero: true, convPar: 0, ropeOff: 0, cached: [],
  });
  return { e, bufs };
}

// Tiny qwen35 GGUF matching OCC-4B-IQ4_XS.gguf quant mix: IQ4_XS trunk + MTP, Q5_K attn_v, Q6_K embed, F32 ssm_alpha/beta.
const hid = 256, H = 2, HD = H * 128, heads = 4, kvh = 1, hd = 256, ff = 512, VOC = 512;
function tinyOcc4bIq4xsGguf(): Uint8Array {
  const layers = 4, vocab = tinyVocab();
  const T: { name: string; ne: number[]; type: number; data: Uint8Array }[] = [];
  const add = (name: string, ne: number[], type: number, seed: number) => T.push({ name, ne, type, data: randomBlocks(type, ne.reduce((a, b) => a * b, 1), seed) });
  const vecT = (name: string, vals: number[]) => T.push({ name, ne: [vals.length], type: GGML.F32, data: f32Bytes(vals) });
  add('token_embd.weight', [hid, VOC], GGML.Q6_K, 1);
  vecT('output_norm.weight', new Array(hid).fill(1.5));
  const attn = (p: string, seed: number) => {
    add(p + 'attn_q.weight', [hid, 2 * heads * hd], GGML.IQ4_XS, seed);
    add(p + 'attn_k.weight', [hid, kvh * hd], GGML.IQ4_XS, seed + 1);
    add(p + 'attn_v.weight', [hid, kvh * hd], GGML.Q5_K, seed + 2);
    add(p + 'attn_output.weight', [heads * hd, hid], GGML.IQ4_XS, seed + 3);
    vecT(p + 'attn_q_norm.weight', Array.from({ length: hd }, (_, k) => 1 + k / 1000));
    vecT(p + 'attn_k_norm.weight', Array.from({ length: hd }, (_, k) => 2 + k / 1000));
  };
  for (let i = 0; i < layers; i++) {
    const p = `blk.${i}.`;
    vecT(p + 'attn_norm.weight', new Array(hid).fill(1 + i));
    vecT(p + 'post_attention_norm.weight', new Array(hid).fill(2 + i));
    add(p + 'ffn_gate.weight', [hid, ff], GGML.IQ4_XS, 100 + i);
    add(p + 'ffn_up.weight', [hid, ff], GGML.IQ4_XS, 200 + i);
    add(p + 'ffn_down.weight', [ff, hid], GGML.IQ4_XS, 300 + i);
    if (i % 4 !== 3) {
      add(p + 'attn_qkv.weight', [hid, 3 * HD], GGML.IQ4_XS, 400 + i);
      add(p + 'attn_gate.weight', [hid, HD], GGML.IQ4_XS, 500 + i);
      add(p + 'ssm_beta.weight', [hid, H], GGML.F32, 600 + i);
      add(p + 'ssm_alpha.weight', [hid, H], GGML.F32, 700 + i);
      T.push({ name: p + 'ssm_conv1d.weight', ne: [4, 3 * HD], type: GGML.F32, data: f32Bytes(new Array(4 * 3 * HD).fill(0.25)) });
      vecT(p + 'ssm_a', [-1, -2]); vecT(p + 'ssm_dt.bias', [0.25, 0.75]); vecT(p + 'ssm_norm.weight', new Array(128).fill(0.5));
      add(p + 'ssm_out.weight', [HD, hid], GGML.IQ4_XS, 800 + i);
    } else attn(p, 900 + i);
  }
  const mp = `blk.${layers}.`;
  vecT(mp + 'attn_norm.weight', new Array(hid).fill(1.25));
  vecT(mp + 'post_attention_norm.weight', new Array(hid).fill(1.375));
  add(mp + 'ffn_gate.weight', [hid, ff], GGML.IQ4_XS, 1100);
  add(mp + 'ffn_up.weight', [hid, ff], GGML.IQ4_XS, 1101);
  add(mp + 'ffn_down.weight', [ff, hid], GGML.IQ4_XS, 1102);
  attn(mp, 1200);
  add(mp + 'nextn.eh_proj.weight', [2 * hid, hid], GGML.IQ4_XS, 1300);
  vecT(mp + 'nextn.enorm.weight', new Array(hid).fill(0.5));
  vecT(mp + 'nextn.hnorm.weight', new Array(hid).fill(0.75));
  vecT(mp + 'nextn.shared_head_norm.weight', new Array(hid).fill(3.5));
  const A = (k: string) => `qwen35.${k}`;
  const kv: KV = [
    ['general.architecture', 'qwen35'], [A('block_count'), layers + 1], [A('embedding_length'), hid], [A('feed_forward_length'), ff],
    [A('attention.head_count'), heads], [A('attention.head_count_kv'), kvh], [A('attention.key_length'), hd],
    [A('attention.layer_norm_rms_epsilon'), 1e-6, 'f32'], [A('rope.freq_base'), 10000000, 'f32'], [A('rope.dimension_count'), 64],
    [A('full_attention_interval'), 4], [A('ssm.inner_size'), HD], [A('ssm.time_step_rank'), H], [A('ssm.state_size'), 128],
    [A('ssm.group_count'), H], [A('ssm.conv_kernel'), 4], [A('nextn_predict_layers'), 1],
    ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen35'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'],
    ['tokenizer.ggml.token_type', vocab.types, 'arrI32'], ['tokenizer.ggml.merges', vocab.merges, 'arrStr'],
    ['tokenizer.ggml.eos_token_id', vocab.tokens.indexOf('<|im_end|>')],
  ];
  return writeGguf(kv, T);
}

function mkPrefixBackend() {
  let allocs = 0, destroys = 0, nextId = 1;
  const live = new Set<number>();
  const backend: PrefixKvCopyBackend<{ id: number; bytes: number }> = {
    allocate(_layer, bytes) { allocs++; const id = nextId++; live.add(id); return { id, bytes }; },
    destroy(b) { destroys++; live.delete(b.id); },
    copyFromLive() {},
    copyToLive() {},
  };
  return { backend, stats: () => ({ allocs, destroys, live: live.size }) };
}

async function mkHybridPrefixEngine(slots: number, admit?: 'always' | 'reuse') {
  const model = await loadGgufModel(tinyOcc4bIq4xsGguf());
  const pcOpts = { maxSlots: slots, maxBytes: 128 * 1024 * 1024, minPrefixTokens: 4, ...(admit ? { admit } : {}) };
  const { e, bufs } = mockEngine(model.cfg, { prefixCache: pcOpts });
  await e.loadGgufWeights(model);
  e.initHybridPrefixCache(pcOpts);
  e.prefill = async (rest: number[]) => {
    e.cached = e.cached.slice(0, e.pos).concat(rest);
    e.pos += rest.length;
    e.deltaPos = e.pos;
    return 0;
  };
  return { e, bufs };
}

async function runTurn(e: any, ids: number[], o: any = {}) {
  e.lastReusedTokens = e.reusePrompt(ids);
  e.planDeltaSnap(ids, o);
  await e.prefill(ids.slice(e.pos));
  e.savePromptPrefix(ids, o);
}

export async function main(): Promise<number> {
  console.log('v054-mtp-prefix-exports');

  await check('IQ4_XS fast coalesced kernel: eligible C = 1..16 on fast-sg32-f16, workgroup LUT (no private spill), coalesced loads', () => {
    assert(isKMcGpuType(GGML.IQ4_XS), 'IQ4_XS in isKMcGpuType');
    for (const mode of ['store', 'add', 'swiglu'] as const) {
      for (const C of [1, 2, 3, 4, 6, 16]) {
        const o: GgmlGemvOpts = { type: GGML.IQ4_XS, C, mode, xf16: true, reduce: 'subgroup', out16: mode === 'swiglu' };
        assert(kMcEligible(o), `kMcEligible IQ4_XS ${mode} C=${C}`);
        assert(ggmlGemvName(o).includes('IQ4_XS-kmc-'), `name ${ggmlGemvName(o)}`);
        assert(ggmlGemvRowTile(o) >= 2, `rowTile ${ggmlGemvRowTile(o)}`);
        const wgsl = strip(ggmlKMcWgsl(o));
        assert(wgsl.includes('var<workgroup> KV2: array<u32, 256>;'), 'workgroup KV2 packed byte-pair table');
        assert(!wgsl.includes('var<private>'), 'no private array spill');
        assert(wgsl.includes('wq[bo + 2u + hl]') && wgsl.includes('wq[bo + 18u + hl]'), 'unit-stride coalesced qs read');
        assert(wgsl.includes('workgroupBarrier();'), 'uniform workgroupBarrier before loop');
      }
      assert(!kMcEligible({ type: GGML.IQ4_XS, C: 2, mode, xf16: true, reduce: 'workgroup' }), 'workgroup tier excluded');
      assert(!kMcEligible({ type: GGML.IQ4_XS, C: 2, mode, xf16: false, reduce: 'workgroup' }), 'f32 tier excluded');
      assert(!kMcEligible({ type: GGML.IQ4_XS, C: 2, mode, xf16: true, reduce: 'subgroup', fastK: false }), 'fastK false excluded');
    }
    assert(!kMcEligible({ type: GGML.IQ4_XS, type2: GGML.Q5_K, C: 2, mode: 'swiglu', xf16: true, reduce: 'subgroup' }), 'mixed swiglu excluded');
    const loraWgsl = strip(ggmlKMcWgsl({ type: GGML.IQ4_XS, C: 2, mode: 'store', xf16: true, reduce: 'subgroup', lora: { nd: 1 } }));
    assert(loraWgsl.includes('loraDelta('), 'LoRA epilogue supported on IQ4_XS kMc');
  });

  await check('OCC-4B IQ4_XS bundled MTP GGUF: loads blk.{layers} MTP, verifyCols = 16 (ungated), falls back to 8 when fastK is false', async () => {
    const model = await loadGgufModel(tinyOcc4bIq4xsGguf());
    assert(model.cfg.layers === 4 && model.info.nextnLayers === 1, '4 trunk layers + 1 nextn MTP layer');
    const { e } = mockEngine(model.cfg);
    await e.loadGgufWeights(model);
    assert(e.mtp && e.mtp.gguf && e.mtpDrafter, 'bundled IQ4_XS MTP loaded');
    assert(e.verifyCols === 16, `expected verifyCols 16 for IQ4_XS+Q5_K+Q6_K OCC-4B mix, got ${e.verifyCols}`);
    assert(e.useGgmlBlk(GGML.IQ4_XS) === false, 'IQ4_XS stays on gemm.ts prefill');
    const ehT = model.file.tensors.get('blk.4.nextn.eh_proj.weight')!;
    const ehWant = repackForGpu(ehT.type, await model.readRaw(ehT));
    const ehEntry = e.ggml.get(e.mtp.fc[0]);
    assert(ehEntry.m.type === GGML.IQ4_XS && Buffer.compare(Buffer.from(ehEntry.m.buf.data.subarray(0, ehWant.length)), Buffer.from(ehWant)) === 0, 'blk.4.nextn.eh_proj IQ4_XS bytes exact');
    e.fastK = false; e.vmax = undefined;
    assert(e.verifyCols === 8, `expected verifyCols 8 when fastK=false, got ${e.verifyCols}`);
  });

  await check('prefixCache P0 regression guard: default LRU preserves 100% reuse across all 5 multi-turn & interleaved chat scenarios', async () => {
    const genUnmatchedReply = (e: any, n: number, t: number) => {
      e.cached = e.cached.slice(0, e.pos).concat(P(3000000 + t * 1000, n));
      e.pos += n;
      e.deltaPos = e.pos;
    };
    // Rows 2..5: 1 chat and 2 interleaved chats on maxSlots 3 and 4
    for (const [chats, slots, want] of [[1, 3, 4180], [1, 4, 4180], [2, 3, 8360], [2, 4, 8360]] as const) {
      const { e, bufs } = await mkHybridPrefixEngine(slots);
      const h = Array.from({ length: chats }, (_, c) => P(100000 * (c + 1), 40));
      let total = 0;
      for (let t = 0; t < 20; t++) for (let c = 0; c < chats; c++) {
        if (t) h[c] = h[c].concat(P(100000 * (c + 1) + 1000 + t * 100, 20));
        await runTurn(e, h[c]);
        total += e.lastReusedTokens;
        genUnmatchedReply(e, 8, t * 10 + c);
      }
      assert(total === want, `chats=${chats} maxSlots=${slots}: expected ${want}, got ${total}`);
      const live = bufs.filter((b) => b.label === 'delta-snapshot' && !b.destroyed).length;
      assert(live === e.deltaSnaps.size, `live delta buffers ${live} != deltaSnaps ${e.deltaSnaps.size}`);
    }
    // Row 1: 3 warmed unpinned system prompts, then 20-turn chat starting from system prompt 0
    {
      const { e } = await mkHybridPrefixEngine(3);
      for (let s = 0; s < 3; s++) await e.warm(P(1000 + s * 100), {});
      let h = P(1000, 16).concat(P(400000, 24)), total = 0;
      for (let t = 0; t < 20; t++) {
        if (t) h = h.concat(P(400000 + 1000 + t * 100, 20));
        await runTurn(e, h);
        total += e.lastReusedTokens;
        genUnmatchedReply(e, 8, 500 + t);
      }
      assert(total === 4196, `warmed+chat: expected 4196, got ${total}`);
    }
  });

  await check('prefixCache P1-1 & P2-2: saveLiveSlot (importPrefix/exportPrefix) always admits; warm({ pinned, tag }) upgrades existing slot in place', async () => {
    for (const admit of ['always', 'reuse'] as const) {
      const { e } = await mkHybridPrefixEngine(3, admit);
      for (let s = 0; s < 3; s++) await e.warm(P(1000 + s * 100), {});
      const ids: (number | null)[] = [];
      for (let i = 0; i < 3; i++) {
        e.reset(); e.cached = P(8000); e.pos = 16; e.deltaPos = 16;
        ids.push(e.saveLiveSlot(P(8000), {}));
      }
      assert(ids[0] !== null && ids[0] === ids[1] && ids[1] === ids[2], `admit=${admit}: saveLiveSlot must admit & reuse slot, got ${JSON.stringify(ids)}`);
    }
    // P2-2: warm(S, { pinned: true, tag: 'sys' }) after an implicit save of S updates pinned & tag in place
    const { e } = await mkHybridPrefixEngine(3);
    const S = P(5000, 24);
    await runTurn(e, S);
    e.reset();
    const w = await e.warm(S, { pinned: true, tag: 'sys' });
    const info = e.prefixCache.slotInfo().find((x: any) => x.slotId === w.slotId);
    assert(info && info.pinned === true && info.tag === 'sys', `warm must upgrade existing slot in place, got ${JSON.stringify(info)}`);
    for (let i = 0; i < 6; i++) { e.reset(); await runTurn(e, P(70000 + i * 100, 24)); }
    e.reset(); await runTurn(e, S.concat(P(9, 4)), { savePrefix: false });
    assert(e.lastReusedTokens === S.length, `pinned warmed slot must survive 6 one-shot prompts, got ${e.lastReusedTokens}/${S.length}`);
  });

  await check('prefixCache P1-2: dense cache supersede preserves warmed/hit protection against unrelated scans', () => {
    const layout = createPrefixKvLayout(512, [64]);
    const bk = mkPrefixBackend();
    const pc = new PrefixKvCache(layout, bk.backend, { maxSlots: 2, maxBytes: 16 * 1024 * 1024, minPrefixTokens: 4, exactSlots: false, admit: 'reuse' });
    const S = P(100, 32);
    const w = pc.savePrefix(S, undefined, { warmed: true });
    assert(w.saved, 'warm S');
    const filler = pc.savePrefix(P(500, 32), undefined, { warmed: true });
    assert(filler.saved, 'warm filler');
    // Implicit save of S + question supersedes S and must inherit warmed=true
    const ext = pc.savePrefix(S.concat(P(900, 16)), undefined, { admit: 'reuse' });
    assert(ext.saved && ext.superseded.includes(w.slotId), 'S superseded by S+question');
    // An unrelated one-shot request must NOT evict the superseded S+question slot
    const un = pc.savePrefix(P(9000, 32), undefined, { admit: 'reuse' });
    assert(!un.saved && un.reason === 'scan-protected', `unrelated scan must be scan-protected, got ${JSON.stringify(un)}`);
    const m = pc.matchPrefix(S.concat(P(1200, 16)), { leaveTokens: 1 });
    assert(m !== null && m.reuseTokens === 32, `reuse of S must remain 32 tokens, got ${m?.reuseTokens}`);
  });

  await check('prefixCache dynamic-page no-thrash: pinned default LRU AND opt-in admit="reuse" both keep 4 warmed schemas with 0 evictions & 0 wasted GPU delta allocs', async () => {
    // Mode A: default LRU + warm(sys_i, { tag, pinned: true }) -> 0 evictions, 0 wasted GPU delta-snapshot allocs
    {
      const { e, bufs } = await mkHybridPrefixEngine(4);
      const schemas = [0, 1, 2, 3].map((s) => P(100 + s * 32, 16));
      for (let i = 0; i < 4; i++) await e.warm(schemas[i], { tag: `sys_${i}`, pinned: true });
      const allocsAfterWarm = bufs.filter((b) => b.label === 'delta-snapshot').length;
      for (let p = 0; p < 20; p++) {
        e.reset();
        const pagePrompt = schemas[p % 4].concat(P(5000 + p * 64, 24));
        await runTurn(e, pagePrompt); // NO savePrefix: false
        assert(e.lastReusedTokens === 16, `pinned mode page ${p} must reuse 16 tokens`);
      }
      const allocsAfterPages = bufs.filter((b) => b.label === 'delta-snapshot').length;
      assert(allocsAfterPages === allocsAfterWarm, `expected 0 wasted delta-snapshot allocs, got ${allocsAfterPages - allocsAfterWarm}`);
      assert(e.prefixCacheStats()!.evictions === 0 && e.prefixCacheStats()!.hits === 20, '0 evictions, 20/20 hits');
    }
    // Mode B: opt-in admit: 'reuse' + unpinned warm(sys_i) -> 0 evictions, 0 wasted GPU delta-snapshot allocs, working-set shift promotes on 2nd sighting
    {
      const { e, bufs } = await mkHybridPrefixEngine(4, 'reuse');
      const schemas = [0, 1, 2, 3].map((s) => P(100 + s * 32, 16));
      for (let i = 0; i < 4; i++) await e.warm(schemas[i], { tag: `sys_${i}` });
      const allocsAfterWarm = bufs.filter((b) => b.label === 'delta-snapshot').length;
      for (let p = 0; p < 20; p++) {
        e.reset();
        const pagePrompt = schemas[p % 4].concat(P(5000 + p * 64, 24));
        await runTurn(e, pagePrompt); // NO savePrefix: false
        assert(e.lastReusedTokens === 16, `reuse mode page ${p} must reuse 16 tokens`);
      }
      const allocsAfterPages = bufs.filter((b) => b.label === 'delta-snapshot').length;
      assert(allocsAfterPages === allocsAfterWarm, `expected 0 wasted delta-snapshot allocs in reuse mode, got ${allocsAfterPages - allocsAfterWarm}`);
      assert(e.prefixCacheStats()!.evictions === 0 && e.prefixCacheStats()!.hits === 20, '0 evictions, 20/20 hits');
      // Second sighting of a repeating prompt (p = 3 used schemas[3]) promotes via ghost ring
      const repeated = schemas[3].concat(P(5000 + 3 * 64, 24));
      e.reset();
      const snap = e.planDeltaSnap(repeated, {});
      assert(snap !== null && snap.at === repeated.length, 'repeated prompt promotes on 2nd sighting');
      e.discardPendingDelta();
    }
  });

  await check('package.json Node 22 exports & version 0.5.6: "." and "./decoder" resolve to built dist/pkg JS + .d.ts (never ./src/*.ts)', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(REPO, 'package.json'), 'utf8'));
    assert(pkg.version === '0.5.6', `expected version 0.5.6, got ${pkg.version}`);
    assert(pkg.main === './dist/pkg/index.js', `main=${pkg.main}`);
    assert(pkg.types === './dist/pkg/index.d.ts', `types=${pkg.types}`);
    assert(pkg.exports['.'].default === './dist/pkg/index.js' && pkg.exports['.'].import === './dist/pkg/index.js' && pkg.exports['.'].types === './dist/pkg/index.d.ts', 'root export');
    assert(pkg.exports['./decoder'].default === './dist/pkg/decoder/index.js' && pkg.exports['./decoder'].import === './dist/pkg/decoder/index.js' && pkg.exports['./decoder'].types === './dist/pkg/decoder/index.d.ts', 'decoder export');
    assert(pkg.exports['./pkg'].default === './dist/pkg/index.js' && pkg.exports['./pkg/decoder'].default === './dist/pkg/decoder/index.js', 'legacy ./pkg exports preserved');
  });

  await check('roofline 0.5.5 kernels & graph: unit-stride 16L hm4/hm5/hm6/KV2 exact-f32 dot, per-layer fuseGgufQkv(), and 0-leak detachMtp()', async () => {
    const q4 = strip(ggmlK1Wgsl({ type: GGML.Q4_K, C: 1, mode: 'store', xf16: true, reduce: 'subgroup' }));
    assert(q4.includes('fn hm4(') && q4.includes('wq[bo + 4u + hl]') && q4.includes('wq[bo + 20u + hl]') && !q4.includes('hiG'), 'Q4_K unit-stride branch-free hm4');
    const q5 = strip(ggmlK1Wgsl({ type: GGML.Q5_K, C: 1, mode: 'store', xf16: true, reduce: 'subgroup' }));
    assert(q5.includes('fn hm5(') && q5.includes('wq[bo + 12u + hl]') && q5.includes('wq[bo + 28u + hl]') && q5.includes('wq[bo + 4u + kw]'), 'Q5_K unit-stride single-qh hm5');
    const q6 = strip(ggmlKMcWgsl({ type: GGML.Q6_K, C: 1, mode: 'store', xf16: true, reduce: 'subgroup' }));
    assert(q6.includes('fn hm6(') && q6.includes('wq[bo + hl]') && q6.includes('wq[bo + 16u + hl]'), 'Q6_K unit-stride hm6');
    const model = await loadGgufModel(tinyOcc4bIq4xsGguf());
    // Measure trunk-only weight baseline (ggufMtp: false) to prove detachMtp() after fuseGgufQkv() returns to exact 0-leak VRAM & buffer count.
    const trunkOnly = mockEngine(model.cfg, { ggufMtp: false });
    let trunkWeightBytes = 0;
    trunkOnly.e.vram = { add(c: string, n: number) { if (c === 'weight') trunkWeightBytes += n; }, sub(c: string, n: number) { if (c === 'weight') trunkWeightBytes -= n; } };
    await trunkOnly.e.loadGgufWeights(model);
    trunkOnly.e.fuseGgufQkv();
    const trunkLiveBufs = trunkOnly.bufs.filter((b) => !b.destroyed).length;

    const { e, bufs } = mockEngine(model.cfg);
    let weightBytes = 0, actBytes = 0;
    e.vram = {
      add(c: string, n: number) { if (c === 'weight') weightBytes += n; else if (c === 'activation') actBytes += n; },
      sub(c: string, n: number) { if (c === 'weight') weightBytes -= n; else if (c === 'activation') actBytes -= n; },
    };
    await e.loadGgufWeights(model);
    const beforeParts = e.hl.reduce((a: number, l: any) => a + e.ggml.get(l.kind === 'delta' ? l.proj[0] : l.qkv[0]).parts.length, 0);
    const beforeMtpParts = e.ggml.get(e.mtp.qkv[0]).parts.length;
    e.fuseGgufQkv();
    const afterParts = e.hl.reduce((a: number, l: any) => a + e.ggml.get(l.kind === 'delta' ? l.proj[0] : l.qkv[0]).parts.length, 0);
    const afterMtpParts = e.ggml.get(e.mtp.qkv[0]).parts.length;
    assert(afterParts < beforeParts, `fuseGgufQkv must reduce trunk qkv3 dispatches (${beforeParts} -> ${afterParts})`);
    assert(afterMtpParts < beforeMtpParts, `fuseGgufQkv must fuse MTP Q+K IQ4_XS parts (${beforeMtpParts} -> ${afterMtpParts})`);
    // Regression guard for P1-1: detachMtp() after fuseGgufQkv() must destroy 100% of fused MTP QKV, unfused attn_v, ffn_up, norms, qk_norm, and owned activations.
    const mtpKeysBeforeDetach = [...e.mtp.gguf.keys];
    const mtpOwnedBeforeDetach = e.mtp.owned.map((x: any) => x.b);
    e.detachMtp();
    assert(e.mtp === null, 'mtp detached');
    const leakedKeys = mtpKeysBeforeDetach.filter((b) => !b.destroyed);
    const leakedOwned = mtpOwnedBeforeDetach.filter((b: any) => !b.destroyed);
    assert(leakedKeys.length === 0, `leaked ${leakedKeys.length} MTP weight/norm buffers after detachMtp(): ${leakedKeys.map((b) => b.label).join(', ')}`);
    assert(leakedOwned.length === 0, `leaked ${leakedOwned.length} MTP owned buffers after detachMtp()`);
    const liveAfterDetach = bufs.filter((b) => !b.destroyed && b !== e.featBuf);
    assert(liveAfterDetach.length === trunkLiveBufs, `live buffers after detachMtp (${liveAfterDetach.length}) != trunk-only (${trunkLiveBufs}); leaked: ${liveAfterDetach.filter((b) => b.label.startsWith('blk.4.') || b.label.startsWith('mtp.')).map((b) => b.label).join(', ')}`);
    assert(weightBytes === trunkWeightBytes, `weight VRAM after detachMtp (${weightBytes} B) != trunk-only (${trunkWeightBytes} B), delta=${weightBytes - trunkWeightBytes} B`);
    assert(actBytes === (e.featBuf ? e.featBuf.size : 0), `activation VRAM after detachMtp (${actBytes} B) != engine featBuf (${e.featBuf ? e.featBuf.size : 0} B)`);
  });

  console.log(`\nv054-mtp-prefix-exports: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
