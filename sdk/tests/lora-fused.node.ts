// SPDX-License-Identifier: Apache-2.0
// Offline checks of the fused LoRA decode epilogue (Lane B, gguf/wgsl.ts GgmlGemvOpts.lora + engine.ts gemv) and of 10 module PEFT adapters on unequal head
// Gated DeltaNets (Ternary-Bonsai-2-4B / Qwen3.5-4B geometry: 16 key heads, 32 value heads). No GPU; the GPU known-answer test of the fused kernels against the
// two-pass path runs live in Chrome on all three tiers (verifyLoraKernels, scripts/bench-lora-bonsai2-chrome.mjs).
//   1. the null path: every GEMV built without `lora` has no LoRA text, and every fused variant is the null kernel plus the epilogue (same prologue, same main loop);
//   2. the epilogue does the separate B pass's arithmetic in the same order (a = a + b * h over j, then y = y + scale * a), gate and up deltas before silu(g) * u;
//   3. the uniform site table (ggmlLoraTable) matches the WGSL struct and the storage module table of buildLoraSitePack word for word;
//   4. every fused variant (all GPU types, C 1..8, store / add / swiglu, mixed gate | up types, 3 tiers): <= 8 storage buffers (6 at most), <= 16,384 B workgroup
//      memory, no subgroup op on the workgroup tiers, no f16 on portable-wg-f32, contiguous bindings, a distinct pipeline name;
//   5. an f32 emulation of the fused epilogue over a site equals an f32 emulation of today's two-pass path bit for bit, and the f64 reference;
//   6. 10 module adapter on the 16 / 32 head DeltaNet: PEFT export / parse of all 10 target modules, then for every site the engine builds, trunk + fused delta in
//      the engine's tiled order equals the HF merged weights (W + scale * B A) applied in HF grouped order, to 1e-8 relative; skipping the head re-order is caught;
//   7. engine wiring: the null test, decode on the two-pass path (the fused GEMV is not routed since the Wave 2A rollback), prefill keeps the two-pass path, the uniform table buffer, the staging buffer release.
import fs from 'node:fs';
import path from 'node:path';
import {
  createSyntheticLoraAdapter, exportPeftAdapter, parsePeftAdapter, loraModuleDims, loraToEngineOrder, deltaHeadSource, buildLoraSitePack, loraUpWgsl, loraKey, swigluLoraRef,
  type DecoderConfig, type LoraPair,
} from '../../src/decoder';
import { ggmlGemvWgsl, ggmlGemvName, ggmlLoraTable, GGML_LORA_TABLE_MODS, type GgmlGemvOpts, type GgmlMode } from '../../src/decoder/gguf/wgsl';
import { GPU_QUANTS } from '../../src/decoder/gguf/dequant';
import { GGML } from '../../src/decoder/gguf/reader';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const strip = (w: string) => w.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
const hasSubgroup = (w: string) => { const s = strip(w); return /\benable\s+subgroups\b/.test(s) || /\bsubgroup[A-Z]\w*/.test(s) || /\bsubgroup_/.test(s); };
const hasF16 = (w: string) => { const s = strip(w); return /\benable\s+f16\b/.test(s) || /\bf16\b/.test(s) || /\d+\.\d+h\b/.test(s); };
const storageBuffers = (w: string) => (strip(w).match(/var<storage\b/g) ?? []).length;
function workgroupBytes(w: string): number {
  const size: Record<string, number> = { f32: 4, u32: 4, f16: 2, 'vec4<f32>': 16, 'vec4<u32>': 16, 'vec4<f16>': 8 };
  let t = 0;
  for (const m of strip(w).matchAll(/var<workgroup>\s+\w+\s*:\s*array<\s*([^,>]+(?:<[^>]*>)?)\s*,\s*(\d+)\s*>/g)) { const e = m[1].trim(); if (!(e in size)) throw Error('unknown workgroup type ' + e); t += size[e] * Number(m[2]); }
  return t;
}
const TIERS = [{ name: 'fast-sg32-f16', xf16: true, reduce: 'subgroup' }, { name: 'portable-wg-f16', xf16: true, reduce: 'workgroup' }, { name: 'portable-wg-f32', xf16: false, reduce: 'workgroup' }] as const;
const TYPES = Object.keys(GPU_QUANTS).map(Number);
const MODES: GgmlMode[] = ['store', 'add', 'swiglu'];
const f = Math.fround;
function lcg(seed: number) { let s = seed >>> 0 || 1; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }
const ENGINE = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? path.dirname(new URL(import.meta.url).pathname), '../../src/decoder/engine.ts'), 'utf8');

/** Every GEMV option set the engine can build (all types, C, modes, mixed gate | up), per tier. */
function allOpts(): GgmlGemvOpts[] {
  const out: GgmlGemvOpts[] = [];
  for (const t of TIERS) for (const type of TYPES) for (let C = 1; C <= 8; C++) for (const mode of MODES) {
    const type2s = mode === 'swiglu' ? [undefined, ...TYPES.filter((x) => x !== type)] : [undefined];
    for (const type2 of type2s) out.push({ type, type2, C, mode, xf16: t.xf16, out16: t.xf16 && mode === 'swiglu', reduce: t.reduce });
  }
  return out;
}

/** The f32 emulation of the WGSL loraDelta (gguf/wgsl.ts) over a site pack, for site row s, destination sel and column c. */
function emuLoraDelta(v: number, s: number, sel: number, c: number, pk: ReturnType<typeof buildLoraSitePack>, h: Float32Array, Bt: Float32Array): number {
  let y = f(v);
  const tf = new Float32Array(pk.table.buffer);
  for (let k = 0; k < pk.nm; k++) {
    const rows = pk.table[k * 8], r = pk.table[k * 8 + 1], hOff = pk.table[k * 8 + 2], bOff = pk.table[k * 8 + 3], dstOff = pk.table[k * 8 + 4], scale = tf[k * 8 + 5], ms = pk.table[k * 8 + 6];
    if (ms === sel && s >= dstOff && s < dstOff + rows) {
      const o = s - dstOff, hb = c * pk.R + hOff;
      let a = 0;
      for (let j = 0; j < r; j++) a = f(a + f(Bt[bOff + j * rows + o] * h[hb + j]));
      y = f(y + f(scale * a));
    }
  }
  return y;
}

export async function main(): Promise<number> {
  const OPTS = allOpts();

  await check(`null path: none of the ${OPTS.length} GEMV builds without lora carries LoRA text; each fused variant is the null kernel's prologue and main loop plus the epilogue`, () => {
    let n = 0;
    for (const o of OPTS) {
      const nul = ggmlGemvWgsl(o);
      assert(!/loraDelta|lB\[|lT\.|lora/.test(nul), `${ggmlGemvName(o)}: LoRA text in the null kernel`);
      assert(!ggmlGemvName(o).includes('lora'), 'null name');
      const fz = ggmlGemvWgsl({ ...o, lora: { nd: o.mode === 'swiglu' ? 2 : 1 } });
      const lines = nul.split('\n'), pi = lines.findIndex((l) => /var<uniform> params: P;/.test(l)), ei = lines.findIndex((l) => /^ {2}if \((lane == 0u && (row|r0) < params\.rows|kl == 0u)\) \{$/.test(l));
      assert(pi > 0 && ei > pi, `${ggmlGemvName(o)}: cannot find the params binding / epilogue`);
      const head = lines.slice(0, pi + 1).join('\n') + '\n', mid = lines.slice(pi + 1, ei).join('\n');
      assert(fz.startsWith(head) && fz.includes(mid), `${ggmlGemvName(o)}: the fused kernel's prologue or main loop differs from the null kernel`);
      n++;
    }
    assert(n === OPTS.length && n > 10_000, `${n} pairs`);
  });

  await check('operation order: the fused epilogue does the B pass arithmetic of loraUpWgsl (a = a + b * h, then y = y + scale * a) after the base value; swiglu adds both deltas before silu(g) * u', () => {
    const up = strip(loraUpWgsl({ f16: true, tm: 1, nd: 1 }));
    assert(/a0 = a0 \+ b \* h\[hb0 \+ j\];/.test(up) && /let d = m\.scale \* a0; y\[at\] = y\[at\] \+ d;/.test(up), 'today\'s B pass order changed: update this test and the epilogue together');
    for (const t of TIERS) for (const type of [GGML.Q2_0, GGML.Q1_0, GGML.Q4_K]) for (const mode of MODES) {
      const w = strip(ggmlGemvWgsl({ type, C: 1, mode, xf16: t.xf16, out16: t.xf16 && mode === 'swiglu', reduce: t.reduce, lora: { nd: mode === 'swiglu' ? 2 : 1 } })).replace(/\(params\.col0 \+ 0u\)|params\.col0 \+ 0u/g, '0u'); // the word-fold kernel's column 0 (its dispatch may start at a later column)
      assert(/a = a \+ lbw\(m\.bOff \+ j \* m\.rows \+ o\) \* lH\[hb \+ j\];/.test(w) && /y = y \+ m\.scale \* a;/.test(w), `${t.name} ${type} ${mode}: dot order`);
      // the unrolled trip loads b0..b7 / h0..h7 for j .. j + 7, then adds them to a in ascending j, then the tail loop runs the rest of j in order
      const trip = /for \(; j \+ 8u <= m\.r; j = j \+ 8u\) \{([^}]*)\}/.exec(w);
      assert(trip, `${type} ${mode}: unrolled trip`);
      for (let i = 0; i < 8; i++) assert(trip![1].includes(`let b${i} = lbw(m.bOff + (j + ${i}u) * m.rows + o); let h${i} = lH[hb + j + ${i}u];`), `trip load ${i}`);
      assert(trip![1].includes(Array.from({ length: 8 }, (_, i) => `a = a + b${i} * h${i};`).join(' ')), 'trip adds in ascending j');
      assert(/var j = 0u;\s*for \(; j \+ 8u/.test(w) && /for \(; j < m\.r; j = j \+ 1u\) \{ a = a \+ lbw/.test(w), 'j runs 0 .. r in order');
      if (mode === 'store') assert(/dst\[s\] = loraDelta\((tA|t_a0), s, 0u, 0u\);|= loraDelta\(t_a0, params\.dstOff \+ row, 0u, 0u\);|dst\[0u \* params\.dstStride \+ s\] = loraDelta\(t_a0_0, s, 0u, 0u\);/.test(w), `${type} store`);
      if (mode === 'add') assert(/dst\[s\] = loraDelta\(dst\[s\] \+ (tA|t_a0), s, 0u, 0u\);|= loraDelta\(dst\[0u \* params\.dstStride \+ params\.dstOff \+ row\] \+ t_a0, params\.dstOff \+ row, 0u, 0u\);|dst\[0u \* params\.dstStride \+ s\] = loraDelta\(dst\[0u \* params\.dstStride \+ s\] \+ t_a0_0, s, 0u, 0u\);/.test(w), `${type} add: (y + base) then + delta`);
      if (mode === 'swiglu') {
        assert(/let g = loraDelta\((tA|t_a0|t_a0_0), [^;]+, 0u, 0u\); let v = loraDelta\((tU|t_u0|t_u0_0), [^;]+, 1u, 0u\);/.test(w), `${type} swiglu: gate (sel 0) and up (sel 1) deltas first`);
        assert(/g \/ \(1\.0 \+ exp\(-g\)\) \* v/.test(w), `${type} swiglu: silu(g) * u of the corrected values`);
      }
    }
    let threw = 0;
    for (const [mode, nd] of [['swiglu', 1], ['store', 2], ['add', 2]] as [GgmlMode, 1 | 2][]) { try { ggmlGemvWgsl({ type: GGML.Q2_0, C: 1, mode, xf16: true, out16: mode === 'swiglu', reduce: 'workgroup', lora: { nd } }); } catch { threw++; } }
    assert(threw === 3, 'nd must match the mode');
  });

  await check('uniform site table: ggmlLoraTable = { R, nm, 0, 0 } + buildLoraSitePack.table (8 words per module, scale as f32 bits), 112 B, and the WGSL LTab / LMod structs match it', () => {
    const rnd = lcg(5), mk = (r: number, rows: number, K: number, scale: number): LoraPair => ({ r, inDim: K, outDim: rows, scale, A: Float32Array.from({ length: r * K }, rnd), B: Float32Array.from({ length: rows * r }, rnd) });
    const pk = buildLoraSitePack([{ p: mk(8, 10, 16, 0.5), dstOff: 0 }, { p: mk(4, 6, 16, -2), dstOff: 10 }, { p: mk(30, 6, 16, 0.125), dstOff: 16 }]);
    const t = new Uint32Array(ggmlLoraTable(pk.R, pk.nm, pk.table)), tf = new Float32Array(t.buffer);
    assert(t.byteLength === 16 + GGML_LORA_TABLE_MODS * 32 && t.byteLength === 112, 'size');
    assert(t[0] === 42 && t[1] === 3 && t[2] === 0 && t[3] === 0, 'header');
    for (let i = 0; i < 24; i++) assert(t[4 + i] === pk.table[i], `word ${i}`);
    assert(tf[4 + 5] === 0.5 && tf[4 + 8 + 5] === -2 && tf[4 + 16 + 5] === 0.125, 'scales');
    const one = new Uint32Array(ggmlLoraTable(8, 1, buildLoraSitePack([{ p: mk(8, 10, 16, 1), dstOff: 3 }]).table));
    assert(one[1] === 1 && one[4 + 8] === 0 && one[4 + 4] === 3, 'unused records are zero, dstOff kept');
    let threw = false; try { ggmlLoraTable(1, 4, new Uint32Array(32)); } catch { threw = true; }
    assert(threw, 'more than 3 modules is refused');
    const w = strip(ggmlGemvWgsl({ type: GGML.Q2_0, C: 1, mode: 'store', xf16: true, reduce: 'subgroup', lora: { nd: 1 } }));
    assert(/struct LMod \{ rows: u32, r: u32, hOff: u32, bOff: u32, dstOff: u32, scale: f32, sel: u32, p7: u32 \}/.test(w), 'LMod is the table record');
    assert(/struct LTab \{ R: u32, nm: u32, p2: u32, p3: u32, m: array<LMod, 3> \}/.test(w) && /var<uniform> lT: LTab;/.test(w), 'LTab header + 3 records, a uniform');
  });

  await check(`floor and tier hygiene of every fused variant (${OPTS.length} builds): <= 6 storage buffers, <= 16,384 B workgroup memory, no subgroup op on the workgroup tiers, no f16 on portable-wg-f32, bindings 0..n-1, distinct names`, () => {
    let maxSb = 0, maxWb = 0;
    const names = new Set<string>();
    for (const o of OPTS) {
      const fo: GgmlGemvOpts = { ...o, lora: { nd: o.mode === 'swiglu' ? 2 : 1 } };
      const w = ggmlGemvWgsl(fo), nm = ggmlGemvName(fo), sb = storageBuffers(w), wb = workgroupBytes(w);
      assert(sb === (o.mode === 'swiglu' ? 6 : 5), `${nm}: ${sb} storage buffers`);
      assert(wb <= 16_384 && wb === workgroupBytes(ggmlGemvWgsl(o)), `${nm}: workgroup bytes ${wb} (the epilogue adds none)`);
      if (o.reduce === 'workgroup') assert(!hasSubgroup(w), `${nm}: subgroup op on a workgroup tier`);
      if (!o.xf16) assert(!hasF16(w), `${nm}: f16 on the f32 tier`);
      const b = [...strip(w).matchAll(/@binding\((\d+)\)/g)].map((m) => Number(m[1]));
      assert(b.join() === b.map((_, i) => i).join(), `${nm}: bindings ${b.join()}`);
      assert(nm.endsWith(`-lora${o.mode === 'swiglu' ? 2 : 1}`) && nm.startsWith(ggmlGemvName(o)), `${nm}: name`);
      names.add(nm); maxSb = Math.max(maxSb, sb); maxWb = Math.max(maxWb, wb);
    }
    assert(names.size === new Set(OPTS.map((o) => ggmlGemvName(o))).size, 'one fused name per null name');
    console.log(`       max storage buffers ${maxSb}, max workgroup bytes ${maxWb}`);
  });

  await check('f32 emulation: fused epilogue == base value then the separate B pass (two-pass) bit for bit, and == the f64 reference; swiglu through silu of the corrected rows', () => {
    const rnd = lcg(77), rf = (n: number, s: number) => Float32Array.from({ length: n }, () => f((rnd() - 0.5) * 2 * s));
    for (const C of [1, 3]) {
      const K = 48, rows = 40, DO = 5, stride = DO + rows + 2;
      const pairs = [{ p: { r: 8, inDim: K, outDim: 12, scale: 0.75, A: rf(8 * K, 0.2), B: rf(12 * 8, 0.2) }, dstOff: DO + 2 }, { p: { r: 30, inDim: K, outDim: 9, scale: -0.5, A: rf(30 * K, 0.2), B: rf(9 * 30, 0.2) }, dstOff: DO + 25 }];
      const pk = buildLoraSitePack(pairs), x = rf(C * K, 1), base = rf(C * rows, 2), y0 = rf(C * stride, 1);
      const h = new Float32Array(C * pk.R);
      for (let c = 0; c < C; c++) for (let j = 0; j < pk.R; j++) { let a = 0; for (let k = 0; k < K; k++) a = f(a + f(pk.A[j * K + k] * x[c * K + k])); h[c * pk.R + j] = a; }
      for (const mode of ['store', 'add'] as const) {
        const fused = Float32Array.from(y0), two = Float32Array.from(y0);
        for (let c = 0; c < C; c++) for (let row = 0; row < rows; row++) {
          const at = c * stride + DO + row, v = mode === 'add' ? f(fused[at] + base[c * rows + row]) : base[c * rows + row];
          fused[at] = emuLoraDelta(v, DO + row, 0, c, pk, h, pk.Bt);
          two[at] = mode === 'add' ? f(two[at] + base[c * rows + row]) : base[c * rows + row];
        }
        // today's B pass over the stored base (loraUpWgsl: one thread per module row, a = a + b * h, d = scale * a, y = y + d)
        const tf = new Float32Array(pk.table.buffer);
        for (let k = 0; k < pk.nm; k++) for (let o = 0; o < pk.table[k * 8]; o++) for (let c = 0; c < C; c++) {
          let a = 0; for (let j = 0; j < pk.table[k * 8 + 1]; j++) a = f(a + f(pk.Bt[pk.table[k * 8 + 3] + j * pk.table[k * 8] + o] * h[c * pk.R + pk.table[k * 8 + 2] + j]));
          const at = c * stride + pk.table[k * 8 + 4] + o; two[at] = f(two[at] + f(tf[k * 8 + 5] * a));
        }
        for (let i = 0; i < fused.length; i++) assert(Object.is(fused[i], two[i]), `C${C} ${mode}: element ${i} fused ${fused[i]} two-pass ${two[i]}`);
        // f64 reference
        let m = 0;
        for (let c = 0; c < C; c++) for (let row = 0; row < rows; row++) {
          let want = (mode === 'add' ? y0[c * stride + DO + row] : 0) + base[c * rows + row];
          for (const { p, dstOff } of pairs) { const o = DO + row - dstOff; if (o < 0 || o >= p.outDim) continue; let hOff = 0; for (const q of pairs) { if (q.p === p) break; hOff += q.p.r; }
            let a = 0; for (let j = 0; j < p.r; j++) { let hh = 0; for (let k = 0; k < K; k++) hh += p.A[j * K + k] * x[c * K + k]; a += p.B[o * p.r + j] * hh; } want += p.scale * a; void hOff; }
          m = Math.max(m, Math.abs(fused[c * stride + DO + row] - want) / Math.max(1, Math.abs(want)));
        }
        assert(m < 2e-5, `C${C} ${mode}: f64 rel ${m}`);
      }
      // swiglu: g and u rows with their own modules (sel 0 / 1), silu of the corrected values; equals the split path (stores, B pass nd 2, silu-mul) bit for bit
      const I = 20, gp = { p: { r: 8, inDim: K, outDim: I, scale: 0.5, A: rf(8 * K, 0.2), B: rf(I * 8, 0.2) }, dstOff: 0, sel: 0 }, upp = { p: { r: 4, inDim: K, outDim: I, scale: 1.5, A: rf(4 * K, 0.2), B: rf(I * 4, 0.2) }, dstOff: 0, sel: 1 };
      const pk2 = buildLoraSitePack([gp, upp]), g0 = rf(C * I, 2), u0 = rf(C * I, 2), h2 = new Float32Array(C * pk2.R);
      for (let c = 0; c < C; c++) for (let j = 0; j < pk2.R; j++) { let a = 0; for (let k = 0; k < K; k++) a = f(a + f(pk2.A[j * K + k] * x[c * K + k])); h2[c * pk2.R + j] = a; }
      const dG = new Float64Array(C * I), dU = new Float64Array(C * I);
      for (let c = 0; c < C; c++) for (let row = 0; row < I; row++) {
        const g = emuLoraDelta(g0[c * I + row], row, 0, c, pk2, h2, pk2.Bt), u = emuLoraDelta(u0[c * I + row], row, 1, c, pk2, h2, pk2.Bt);
        dG[c * I + row] = g - g0[c * I + row]; dU[c * I + row] = u - u0[c * I + row];
      }
      const want = swigluLoraRef(g0, u0, dG, dU);
      for (let i = 0; i < want.length; i++) { const g = g0[i] + dG[i]; assert(Math.abs(want[i] - g / (1 + Math.exp(-g)) * (u0[i] + dU[i])) < 1e-12, 'swiglu ref'); }
      assert(dG.some((v) => Math.abs(v) > 1e-4) && dU.some((v) => Math.abs(v) > 1e-4), 'both deltas are live');
    }
  });

  await check('10 module PEFT adapter on the 16 key / 32 value head Gated DeltaNet: every site the engine builds gives trunk + fused delta in engine (tiled) order == HF merged weights (W + scale B A) in HF (grouped) order, to 1e-8 relative; no re-order is caught', () => {
    const g4b = { family: 'qwen3_5_text', hidden: 64, intermediate: 96, layers: 2, heads: 4, kvHeads: 2, headDim: 16, vocab: 32,
      hybrid: { layerTypes: ['delta', 'attn'], deltaHeads: 32, keyHeads: 16, convKernel: 4, attnOutputGate: true } } as unknown as DecoderConfig;
    const H = 32, Hk = 16, HD = 128, CH = (2 * Hk + H) * HD, ZD = H * HD, c = g4b as any, qd = c.heads * c.headDim, kvd = c.kvHeads * c.headDim;
    const TEN = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj'];
    const syn = createSyntheticLoraAdapter(g4b, { r: 4, alpha: 8, seed: 1010, bStd: 0.05, targets: TEN });
    const ex = exportPeftAdapter(syn, g4b, 'F32');
    assert(JSON.stringify(JSON.parse(ex.adapterConfig).target_modules.sort()) === JSON.stringify([...TEN].sort()), 'all 10 target modules in adapter_config.json');
    const ad = parsePeftAdapter(ex.adapterConfig, ex.safetensors, g4b);
    assert(ad.modules.size === 13, `13 module instances (6 on the DeltaNet layer, 7 on the attention layer), got ${ad.modules.size}`);
    // the engine's own site table (engine.ts buildLoraSites), checked against its source so this mirror cannot drift
    assert(/kind: 'proj', mods: \[\{ mod: 'in_proj_qkv', off: 0, rows: CH \}, \{ mod: 'in_proj_z', off: CH, rows: HD \}\]/.test(ENGINE) && /CH = \(2 \* Hk \+ H\) \* 128, HD = H \* 128/.test(ENGINE), 'engine proj site');
    assert(/kind: 'qkv', mods: \[\{ mod: 'q_proj', off: 0, rows: q \}, \{ mod: 'k_proj', off: q, rows: kvd \}, \{ mod: 'v_proj', off: q \+ kvd, rows: kvd \}\]/.test(ENGINE), 'engine attention qkv site');
    assert(/mods: \[\{ mod: 'gate_proj', off: 0, rows: c\.intermediate \}, \{ mod: 'up_proj', off: 0, rows: c\.intermediate \}\]/.test(ENGINE) && /sel: m\.mod === 'up_proj' \? 1 : 0/.test(ENGINE), 'engine gate | up site, up is sel 1');
    const q2 = 2 * qd;
    const sites: { layer: number; kind: string; K: number; mods: { mod: string; off: number; rows: number }[] }[] = [
      { layer: 0, kind: 'proj', K: c.hidden, mods: [{ mod: 'in_proj_qkv', off: 0, rows: CH }, { mod: 'in_proj_z', off: CH, rows: ZD }] },
      { layer: 0, kind: 'o', K: ZD, mods: [{ mod: 'out_proj', off: 0, rows: c.hidden }] },
      { layer: 0, kind: 'gateUp', K: c.hidden, mods: [{ mod: 'gate_proj', off: 0, rows: c.intermediate }, { mod: 'up_proj', off: 0, rows: c.intermediate }] },
      { layer: 0, kind: 'down', K: c.intermediate, mods: [{ mod: 'down_proj', off: 0, rows: c.hidden }] },
      { layer: 1, kind: 'qkv', K: c.hidden, mods: [{ mod: 'q_proj', off: 0, rows: q2 }, { mod: 'k_proj', off: q2, rows: kvd }, { mod: 'v_proj', off: q2 + kvd, rows: kvd }] },
      { layer: 1, kind: 'o', K: qd, mods: [{ mod: 'o_proj', off: 0, rows: c.hidden }] },
      { layer: 1, kind: 'gateUp', K: c.hidden, mods: [{ mod: 'gate_proj', off: 0, rows: c.intermediate }, { mod: 'up_proj', off: 0, rows: c.intermediate }] },
      { layer: 1, kind: 'down', K: c.intermediate, mods: [{ mod: 'down_proj', off: 0, rows: c.hidden }] },
    ];
    // engine row r of a value-head module (v rows of in_proj_qkv, z) is HF row: block deltaHeadSource(e) of the same 128; out_proj input feature likewise
    const vMap = (mod: string, r: number): number => {
      if (mod === 'in_proj_z') return deltaHeadSource(H, Hk, Math.floor(r / HD)) * HD + (r % HD);
      if (mod === 'in_proj_qkv' && r >= 2 * Hk * HD) { const v = r - 2 * Hk * HD; return 2 * Hk * HD + deltaHeadSource(H, Hk, Math.floor(v / HD)) * HD + (v % HD); }
      return r;
    };
    const rnd = lcg(4242);
    let worst = 0, worstNoReorder = 0, covered = 0;
    for (const reorder of [true, false]) for (const site of sites) {
      const isDelta = site.layer === 0;
      // HF trunk weights per module and an HF-order input; the engine (GGUF) trunk holds the same rows / columns in tiled order
      const Whf = new Map<string, Float64Array>(), xHf = Float64Array.from({ length: site.K }, () => rnd() - 0.5);
      const inMap = (k: number) => (site.kind === 'o' && isDelta ? deltaHeadSource(H, Hk, Math.floor(k / HD)) * HD + (k % HD) : k);   // engine input k reads HF input inMap(k)
      const xEng = Float64Array.from({ length: site.K }, (_, k) => xHf[inMap(k)]);
      const pairs: { p: LoraPair; dstOff: number; sel: number }[] = [];
      for (const m of site.mods) {
        const p0 = ad.modules.get(loraKey(site.layer, m.mod));
        assert(p0 && p0.outDim === m.rows && p0.inDim === site.K && loraModuleDims(g4b, site.layer, m.mod)!.outDim === m.rows, `${site.layer}.${m.mod} dims`);
        Whf.set(m.mod, Float64Array.from({ length: m.rows * site.K }, () => rnd() - 0.5));
        pairs.push({ p: reorder ? loraToEngineOrder(g4b, site.layer, m.mod, p0!) : p0!, dstOff: m.off, sel: m.mod === 'up_proj' ? 1 : 0 });
      }
      const pk = buildLoraSitePack(pairs);
      const h = new Float32Array(pk.R);
      for (let j = 0; j < pk.R; j++) { let a = 0; for (let k = 0; k < site.K; k++) a += pk.A[j * site.K + k] * xEng[k]; h[j] = a; }
      // engine: trunk rows (tiled) + fused delta at site row s; HF: (W + scale B A) x per module, read back through the head map
      const engRow = (m: { mod: string; off: number; rows: number }, sel: number, r: number) => {
        const W = Whf.get(m.mod)!, hr = vMap(m.mod, r);
        let base = 0; for (let k = 0; k < site.K; k++) base += W[hr * site.K + inMap(k)] * xEng[k];
        return emuDelta64(base, m.off + r, sel, pk, h);
      };
      const hfRow = (m: { mod: string; off: number; rows: number }, r: number) => {
        const W = Whf.get(m.mod)!, p = ad.modules.get(loraKey(site.layer, m.mod))!;
        let y = 0; for (let k = 0; k < site.K; k++) { let ba = 0; for (let j = 0; j < p.r; j++) ba += p.B[r * p.r + j] * p.A[j * site.K + k]; y += (W[r * site.K + k] + p.scale * ba) * xHf[k]; }
        return y;
      };
      let err = 0, scale = 1e-9;
      if (site.kind === 'gateUp') {
        const [gm, um] = site.mods;
        for (let r = 0; r < gm.rows; r++) {
          const g = engRow(gm, 0, r), u = engRow(um, 1, r), gh = hfRow(gm, r), uh = hfRow(um, r);
          const e = g / (1 + Math.exp(-g)) * u, want = gh / (1 + Math.exp(-gh)) * uh;
          err = Math.max(err, Math.abs(e - want)); scale = Math.max(scale, Math.abs(want));
        }
      } else for (const m of site.mods) for (let r = 0; r < m.rows; r++) {
        const e = engRow(m, 0, r), want = hfRow(m, vMap(m.mod, r));
        err = Math.max(err, Math.abs(e - want)); scale = Math.max(scale, Math.abs(want));
      }
      covered += reorder ? site.mods.length : 0;
      if (reorder) worst = Math.max(worst, err / scale);
      else if (isDelta && site.kind !== 'gateUp' && site.kind !== 'down') worstNoReorder = Math.max(worstNoReorder, err / scale);
    }
    console.log(`       10 modules, ${covered} module sites: max rel err ${worst.toExponential(2)} with the head re-order, ${worstNoReorder.toExponential(2)} without`);
    assert(covered === 13, `${covered} modules covered`);
    assert(worst < 1e-8, `engine order with the re-order: rel err ${worst}`);
    assert(worstNoReorder > 1e-3, `skipping the re-order must break the DeltaNet sites (rel err ${worstNoReorder})`);
  });

  await check('engine wiring: null test unchanged; decode keeps the two-pass adapter path (the fused GEMV is built but not routed, Wave 2A rollback after the Lane B A/B); the fused bindings stay wired in gemvGgml; prefill keeps the two-pass path; staging buffers are released after submit', () => {
    const body = (sig: string, n = 2600) => { const i = ENGINE.indexOf(sig); assert(i > 0, 'missing ' + sig); return ENGINE.slice(i, i + n); };
    const gv = body('  private gemv(pass');
    assert(/const site = this\.activeLora !== null \? this\.loraSites\.get\(w\[0\]\) : undefined;\s+if \(!site\) \{ this\.gemvBase\(pass, role, mode, w, x, dst, rows, K, C, out16\); return; \}/.test(gv), 'null test first, straight to gemvBase');
    const gvEnd = gv.indexOf('\n  }\n');
    const gvBody = gv.slice(0, gvEnd);
    assert(!/gs && gg/.test(gvBody) && !/this\.gemvGgml\(/.test(gvBody), 'decode does not route an adapter site to the fused GEMV');
    assert(/this\.gateUpSplit\(pass, ad, site, w, x, dst, rows, K, C, out16, false\); return; \}\s+this\.gemvBase\(pass, role, mode, w, x, dst, rows, K, C, out16\);\s+this\.loraAdd\(pass, ad, site, x, dst, rows, K, C\);/.test(gvBody), 'decode: split SwiGLU or base GEMV then the two-pass loraAdd');
    const gg = body('  private gemvGgml(pass', 3200);
    assert(/if \(lora\) ent\.push\(lora\.B, this\.loraScratch!\.h, lora\.ltab\);/.test(gg), 'fused bindings: B, h, table');
    assert(/lora: \{ nd: m === 'swiglu' \? 2 : 1 \}/.test(gg), 'nd follows the mode of each dispatch');
    const gm = body('  private gemm(pass');
    assert(/gateUpSplit\(pass, ad, site, w, \{ buffer: xin \}/.test(gm) && /if \(site && ad\) this\.loraAdd\(/.test(gm), 'prefill GEMM keeps the two-pass LoRA');
    assert(/ltab: up\(`lora\.\$\{id\}\.\$\{key\}\.ltab`, new Uint8Array\(ggmlLoraTable\(pk\.R, pk\.nm, pk\.table\)\), GPUBufferUsage\.UNIFORM \| GPUBufferUsage\.COPY_DST\)/.test(ENGINE), 'uniform table per site');
    assert(/g\.ltab\.destroy\(\)/.test(ENGINE), 'unload frees the table');
    // staging: only stageIds creates mappedAtCreation id buffers; each is destroyed by releaseStaging after its encoder's submit
    assert((ENGINE.match(/mappedAtCreation: true/g) ?? []).length === 1 && /private stageIds\(/.test(ENGINE), 'one staging creation site');
    assert((ENGINE.match(/this\.stageIds\(enc, /g) ?? []).length === 4, 'four prefill paths stage ids (v0.4 Wave 2 adds the batched fork pass)');
    const subs = [...ENGINE.matchAll(/queue\.submit\(\[enc\.finish\(\)\]\);\s*\n\s*this\.releaseStaging\(enc\);/g)].length;
    assert(subs === 8, `releaseStaging right after 8 submits (v0.4 adds the generateMany fork prefill, Wave 2 its batched fork pass), found ${subs}`);
    assert(!/releaseStaging\(enc\);\s*\n[^\n]*queue\.submit/.test(ENGINE), 'never released before a submit');
  });

  console.log(`\n${passed} passed, ${failed} failed`);
  return failed;
}

/** f64 twin of the epilogue (the order does not matter at f64 here; the f32 order is proven above). */
function emuDelta64(v: number, s: number, sel: number, pk: ReturnType<typeof buildLoraSitePack>, h: Float32Array): number {
  let y = v;
  const tf = new Float32Array(pk.table.buffer);
  for (let k = 0; k < pk.nm; k++) {
    const rows = pk.table[k * 8], r = pk.table[k * 8 + 1], hOff = pk.table[k * 8 + 2], bOff = pk.table[k * 8 + 3], dstOff = pk.table[k * 8 + 4], ms = pk.table[k * 8 + 6];
    if (ms !== sel || s < dstOff || s >= dstOff + rows) continue;
    let a = 0; for (let j = 0; j < r; j++) a += pk.Bt[bOff + j * rows + (s - dstOff)] * h[hOff + j];
    y += tf[k * 8 + 5] * a;
  }
  return y;
}
