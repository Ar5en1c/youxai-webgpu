// SPDX-License-Identifier: Apache-2.0
// Offline verification for youxai-webgpu 0.5.4 fixes:
//   1. IQ4_XS coalesced K-quant multi-column kernel (ggmlKMcWgsl C = 1..16) + verifyCols = 16 unlocking bundled GGUF MTP (OCC-4B shape);
//   2. Scan-resistant prefixCache eviction & zero-allocation planDeltaSnap pre-check on diverse per-page prompts (maxSlots = 4);
//   3. Node 22 package.json exports pointing cleanly to built dist/pkg ESM JS + .d.ts.
import fs from 'node:fs';
import path from 'node:path';
import { Qwen3Engine } from '../../src/decoder/engine';
import { GGML, loadGgufModel, randomBlocks, repackForGpu } from '../../src/decoder';
import { isKMcGpuType, kMcEligible, ggmlKMcWgsl, ggmlGemvName, ggmlGemvRowTile, type GgmlGemvOpts } from '../../src/decoder/gguf/wgsl';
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

interface MockBuf { label: string; size: number; data: Uint8Array; destroyed?: boolean; destroy(): void }
function mockEngine(cfg: any, opts: Record<string, unknown> = {}): { e: any; bufs: MockBuf[] } {
  (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
  const bufs: MockBuf[] = [];
  const device = {
    limits: { maxComputeWorkgroupStorageSize: 32768, maxStorageBufferBindingSize: 1 << 28, maxBufferSize: 1 << 28, minStorageBufferOffsetAlignment: 256 },
    createBuffer: (d: { label?: string; size: number }) => { const b: MockBuf = { label: d.label ?? '', size: d.size, data: new Uint8Array(d.size), destroy() { this.destroyed = true; } }; bufs.push(b); return b; },
    createCommandEncoder: () => ({ copyBufferToBuffer() {}, beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; }, finish() { return {}; } }),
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
    device, opts, maxContext: 256, maxCols: 16, hasF16: true, reduce: 'subgroup', fastK: true, fastBlk: true,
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
        assert(wgsl.includes('var<workgroup> KV: array<f32, 16>;'), 'workgroup KV table');
        assert(!wgsl.includes('var<private>'), 'no private array spill');
        assert(wgsl.includes('wq[bo + 2u + kl]'), 'coalesced 32-lane qs read');
        assert(wgsl.includes('workgroupBarrier();'), 'uniform workgroupBarrier before loop');
      }
      // Portable tiers and fastK: false stay off kMc
      assert(!kMcEligible({ type: GGML.IQ4_XS, C: 2, mode, xf16: true, reduce: 'workgroup' }), 'workgroup tier excluded');
      assert(!kMcEligible({ type: GGML.IQ4_XS, C: 2, mode, xf16: false, reduce: 'workgroup' }), 'f32 tier excluded');
      assert(!kMcEligible({ type: GGML.IQ4_XS, C: 2, mode, xf16: true, reduce: 'subgroup', fastK: false }), 'fastK false excluded');
    }
    // Mixed swiglu stays off kMc
    assert(!kMcEligible({ type: GGML.IQ4_XS, type2: GGML.Q5_K, C: 2, mode: 'swiglu', xf16: true, reduce: 'subgroup' }), 'mixed swiglu excluded');
    // LoRA epilogue generates cleanly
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
    assert(e.useGgmlBlk(GGML.IQ4_XS) === false, 'IQ4_XS stays on gemm.ts prefill (empirically faster TTFT on M1 than gemmBlk)');
    // Verify MTP eh_proj bytes match the IQ4_XS tensor directly
    const ehT = model.file.tensors.get('blk.4.nextn.eh_proj.weight')!;
    const ehWant = repackForGpu(ehT.type, await model.readRaw(ehT));
    const ehEntry = e.ggml.get(e.mtp.fc[0]);
    assert(ehEntry.m.type === GGML.IQ4_XS && Buffer.compare(Buffer.from(ehEntry.m.buf.data.subarray(0, ehWant.length)), Buffer.from(ehWant)) === 0, 'blk.4.nextn.eh_proj IQ4_XS bytes exact');
    // When fastK is disabled (selftest fallback), verifyCols cleanly drops to 8
    e.fastK = false; e.vmax = undefined;
    assert(e.verifyCols === 8, `expected verifyCols 8 when fastK=false, got ${e.verifyCols}`);
  });

  await check('prefixCache no-thrash: 4 warmed unpinned prefixes survive 40 diverse per-page prompts on maxSlots=4 with 0 evictions & 100% hits', () => {
    const layout = createPrefixKvLayout(512, [64, 64]);
    const bk = mkPrefixBackend();
    const pc = new PrefixKvCache(layout, bk.backend, { maxSlots: 4, maxBytes: 16 * 1024 * 1024, minPrefixTokens: 4, exactSlots: true });
    const schemas = [0, 1, 2, 3].map((s) => Array.from({ length: 16 }, (_, i) => 100 + s * 32 + i));
    const warmedIds = schemas.map((toks, i) => {
      const r = pc.savePrefix(toks, undefined, { tag: `sys_${i}`, warmed: true });
      assert(r.saved, `warm schema ${i}`);
      return r.slotId;
    });
    const allocsAfterWarm = bk.stats().allocs;
    let pageHits = 0;
    for (let p = 0; p < 40; p++) {
      const s = p % 4;
      const pagePrompt = schemas[s].concat(Array.from({ length: 24 }, (_, k) => 1000 + p * 64 + k));
      const m = pc.matchPrefix(pagePrompt, { leaveTokens: 1 });
      assert(m !== null && m.slotId === warmedIds[s] && m.reuseTokens === 16, `page ${p} must hit schema ${s}`);
      pageHits++;
      // Implicit auto-save without savePrefix: false
      const dry = pc.canSave(pagePrompt, { admit: 'reuse' });
      assert(!dry.canSave && dry.reason === 'scan-protected', `page ${p} canSave must report scan-protected`);
      const res = pc.savePrefix(pagePrompt, undefined, { admit: 'reuse' });
      assert(!res.saved && res.reason === 'scan-protected', `page ${p} implicit save must not evict warmed slot`);
    }
    const st = pc.stats();
    assert(pageHits === 40 && st.hits === 40 && st.misses === 0, `expected 40/40 hits, got ${st.hits}/${st.misses}`);
    assert(st.evictions === 0 && st.slotCount === 4, `expected 0 evictions and 4 slots, got evictions=${st.evictions} slots=${st.slotCount}`);
    assert(bk.stats().allocs === allocsAfterWarm, 'zero GPU buffer allocations during scan-protected pages');
    assert(pc.slotInfo().every((s) => s.hits === 10), 'each warmed slot tracks 10 hits');
  });

  await check('prefixCache scan-resistant 2-tier LRU: 3 reused prefixes stay resident while slot 4 absorbs 30 diverse pages; repeated new prefix promotes via ghost ring', () => {
    const layout = createPrefixKvLayout(512, [64]);
    const bk = mkPrefixBackend();
    const pc = new PrefixKvCache(layout, bk.backend, { maxSlots: 4, maxBytes: 16 * 1024 * 1024, minPrefixTokens: 4, exactSlots: true });
    const shared = [0, 1, 2].map((s) => Array.from({ length: 12 }, (_, i) => 50 + s * 20 + i));
    const sharedIds = shared.map((toks) => {
      const r = pc.savePrefix(toks);
      assert(r.saved, 'save shared');
      // One reuse hit promotes into Tier 1 (protected)
      const m = pc.matchPrefix(toks.concat([999]), { leaveTokens: 1 });
      assert(m !== null && m.slotId === r.slotId, 'promote shared');
      return r.slotId;
    });
    // 30 unique one-shot pages with default admit ('always') still only churn slot 4 (Tier 0)
    for (let p = 0; p < 30; p++) {
      const page = Array.from({ length: 16 }, (_, i) => 2000 + p * 32 + i);
      const r = pc.savePrefix(page);
      assert(r.saved, `probationary save ${p}`);
      const liveIds = new Set(pc.slotInfo().map((s) => s.slotId));
      for (const sid of sharedIds) assert(liveIds.has(sid), `shared slot ${sid} evicted at page ${p}`);
    }
    // Promote slot 4 too so all 4 slots are Tier 1, then verify a genuinely repeated new prefix S5 promotes on 2nd sighting
    const slot4 = pc.slotInfo().find((s) => !sharedIds.includes(s.slotId))!;
    const slot4Toks = pc.slotTokens(slot4.slotId)!;
    assert(pc.matchPrefix(slot4Toks.concat([999]), { leaveTokens: 1 }) !== null, 'promote slot 4');
    const s5 = Array.from({ length: 14 }, (_, i) => 9000 + i);
    const first = pc.savePrefix(s5, undefined, { admit: 'reuse' });
    assert(!first.saved && first.reason === 'scan-protected', 'first sighting of S5 blocked from evicting protected set');
    const second = pc.savePrefix(s5, undefined, { admit: 'reuse' });
    assert(second.saved && second.evicted.length === 1 && second.evicted[0] === sharedIds[0], 'second sighting of S5 admitted via ghost ring, evicting oldest LRU protected slot');
  });

  await check('Qwen3Engine planDeltaSnap + warm({ tag, pinned }): zero wasted GPU delta-snapshot allocations on diverse dynamic pages', async () => {
    const model = await loadGgufModel(tinyOcc4bIq4xsGguf());
    const { e, bufs } = mockEngine(model.cfg, { prefixCache: { maxSlots: 4, maxBytes: 128 * 1024 * 1024, minPrefixTokens: 4 } });
    await e.loadGgufWeights(model);
    e.initHybridPrefixCache({ maxSlots: 4, maxBytes: 128 * 1024 * 1024, minPrefixTokens: 4 });
    // Warm 4 slots via prefixCache directly + verify tag/pinned alias mapping in promptSaveOptions
    const optAlias = e.promptSaveOptions({ tag: 'sys_billing', pinned: true });
    assert(optAlias.tag === 'sys_billing' && optAlias.pinned === true && optAlias.admit === 'always', 'tag and pinned aliases respected');
    const optImplicit = e.promptSaveOptions({});
    assert(optImplicit.admit === 'reuse' && !optImplicit.pinned, 'implicit save uses scan-resistant reuse admission');
    for (let i = 0; i < 4; i++) {
      const toks = Array.from({ length: 16 }, (_, k) => 10 + i * 32 + k);
      const r = e.prefixCache.savePrefix(toks, undefined, { tag: `sys_${i}`, warmed: true });
      assert(r.saved, `seed slot ${i}`);
      e.deltaSnaps.set(r.slotId, e.device.createBuffer({ label: 'delta-snapshot', size: 64 }));
    }
    const deltaAllocsBefore = bufs.filter((b) => b.label === 'delta-snapshot').length;
    for (let p = 0; p < 12; p++) {
      const dynamicPage = Array.from({ length: 40 }, (_, k) => 5000 + p * 64 + k);
      const snap = e.planDeltaSnap(dynamicPage, {});
      assert(snap === null, `dynamic page ${p} must skip delta-snapshot allocation when cache holds 4 warmed slots`);
    }
    const deltaAllocsAfter = bufs.filter((b) => b.label === 'delta-snapshot').length;
    assert(deltaAllocsAfter === deltaAllocsBefore, `expected 0 wasted delta-snapshot allocs, got ${deltaAllocsAfter - deltaAllocsBefore}`);
    // Second sighting of the SAME prompt hits the ghost ring and allocates cleanly
    const repeated = Array.from({ length: 40 }, (_, k) => 5000 + 3 * 64 + k);
    const snap2 = e.planDeltaSnap(repeated, {});
    assert(snap2 !== null && snap2.at === 40, 'repeated prompt passes ghost check and plans snapshot');
    e.discardPendingDelta();
  });

  await check('package.json Node 22 exports: "." and "./decoder" resolve to built dist/pkg JS + .d.ts (never ./src/*.ts)', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(REPO, 'package.json'), 'utf8'));
    assert(pkg.main === './dist/pkg/index.js', `main=${pkg.main}`);
    assert(pkg.types === './dist/pkg/index.d.ts', `types=${pkg.types}`);
    assert(pkg.exports['.'].default === './dist/pkg/index.js' && pkg.exports['.'].import === './dist/pkg/index.js' && pkg.exports['.'].types === './dist/pkg/index.d.ts', 'root export');
    assert(pkg.exports['./decoder'].default === './dist/pkg/decoder/index.js' && pkg.exports['./decoder'].import === './dist/pkg/decoder/index.js' && pkg.exports['./decoder'].types === './dist/pkg/decoder/index.d.ts', 'decoder export');
    assert(pkg.exports['./pkg'].default === './dist/pkg/index.js' && pkg.exports['./pkg/decoder'].default === './dist/pkg/decoder/index.js', 'legacy ./pkg exports preserved');
  });

  console.log(`\nv054-mtp-prefix-exports: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
