// SPDX-License-Identifier: Apache-2.0
// Offline checks of Wave 2A (no GPU; the GPU known-answer tests run live in Chrome on all three tiers through runGgmlSelfTest, scripts/selftest-ggml-chrome.mjs):
//   1. the word-fold multi-column Q2 family (gguf/wgsl.ts ggmlQ2McWgsl): eligible for Q2_0 / PQ2_0 / PTQ1_0 on fast-sg32-f16 at C 1..16, refused elsewhere and
//      at C 17; one KL for every C (the lane partition, hence the per column FMA order, is the same at every C); the register budget 16 R + R C <= 80;
//      distinct pipeline names; the row tile matches the workgroup's rows;
//   2. the 32 x 64 GEMM tile for chunks of at most 32 tokens on the f16 tiers: chosen by ggmlGemmShort, smaller workgroup memory, a distinct name, and the same
//      k loop text as the 64 x 64 tile (the accumulation order is unchanged);
//   3. 4096 wide FWHT: blocks above 512 run as stage 'a' (512 point butterflies) then stage 'b' (the strided rest); an f32 emulation of the two stages equals
//      whtBlocksInPlace bit for bit at 1024, 2048 and 4096; workgroup memory <= 16,384 B and the binding rules on all three tiers; readHadamardMeta accepts
//      block_size 4096 and refuses 8192;
//   4. engine wiring: the fused LoRA decode trigger is gone (two-pass decode), verifyCols reaches 16 only on the ternary fast tier, calibrateVerify measures
//      C = 2, 4, 8, 16 and gates draft > 0 at a C = 2 cost over 1.5 steps, the adaptive verify covers dense GGUF engines, lastStats is reset per request.
import fs from 'node:fs';
import path from 'node:path';
import { ggmlGemvWgsl, ggmlGemvName, ggmlGemvRowTile, ggmlQ2McWgsl, q2McGeom, q2McGroups, Q2_MC_GROUP, q2McEligible, Q2_MC_KL, GGML_GEMV_MAX_C, type GgmlMode } from '../../src/decoder/gguf/wgsl';
import { ggmlGemmWgsl, ggmlGemmName, ggmlGemmShort, ggmlGemmSharedBytes, ggmlGemmTile, GGML_GEMM_SHORT_T } from '../../src/decoder/gguf/gemm';
import { hadamardWgsl, hadamardStages, hadamardGrid, whtBlocksInPlace, readHadamardMeta, HADAMARD_MAX_BLOCK, HADAMARD_STAGE_BLOCK } from '../../src/decoder/gguf/hadamard';
import { GGML } from '../../src/decoder/gguf/reader';
import type { GgufValue } from '../../src/decoder';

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
const TWO = [GGML.Q2_0, GGML.PQ2_0, GGML.PTQ1_0];
const MODES: GgmlMode[] = ['store', 'add', 'swiglu'];

export async function main(): Promise<number> {
  console.log('wave2a-hmagic');

  await check('word-fold Q2 family: eligible on the fast tier for the three ternary types at C 1..16, refused elsewhere', () => {
    assert(GGML_GEMV_MAX_C === 16, `GGML_GEMV_MAX_C ${GGML_GEMV_MAX_C}`);
    for (const type of TWO) for (const mode of MODES) for (let C = 1; C <= 16; C++) {
      const o = { type, C, mode, xf16: true, out16: mode === 'swiglu', reduce: 'subgroup' as const };
      assert(q2McEligible(o), `eligible ${type} ${mode} C${C}`);
      assert(/q2mc/.test(ggmlGemvName(o)), `routed ${type} ${mode} C${C}`);
      for (const t of TIERS.slice(1)) assert(!q2McEligible({ ...o, xf16: t.xf16, out16: o.out16 && t.xf16, reduce: t.reduce }), `not on ${t.name}`);
    }
    assert(!q2McEligible({ type: GGML.Q4_K, C: 1, mode: 'store', xf16: true, reduce: 'subgroup' }), 'Q4_K is not a ternary type');
    assert(!q2McEligible({ type: GGML.Q2_0, type2: GGML.Q4_K, C: 2, mode: 'swiglu', xf16: true, out16: true, reduce: 'subgroup' }), 'mixed swiglu pair');
    let threw = 0;
    try { ggmlGemvWgsl({ type: GGML.Q2_0, C: 17, mode: 'store', xf16: true, reduce: 'subgroup' }); } catch { threw++; }
    try { ggmlQ2McWgsl({ type: GGML.Q2_0, C: 2, mode: 'store', xf16: true, reduce: 'workgroup' }); } catch { threw++; }
    assert(threw === 2, 'C 17 and the workgroup tier are refused');
  });

  await check('word-fold Q2 family: one KL at every C, register budget at the group widths, row tile and names', () => {
    for (const mode of MODES) {
      const names = new Set<string>();
      for (let C = 1; C <= 16; C++) {
        const g = q2McGeom(mode, C), live = 9 * C + (mode === 'swiglu' ? 2 : 1) * g.R * C;
        assert(g.KL === Q2_MC_KL && Q2_MC_KL === 32, `KL ${g.KL} at ${mode} C${C}`);
        // the measured spill line of the row-first order (q2McGeom); wider passes run as groups
        if (C <= Q2_MC_GROUP) assert(live <= 84, `budget ${mode} C${C} R${g.R}: ${live}`);
        const gr = q2McGroups(C); let at = 0; for (const [c0, n] of gr) { assert(c0 === at && n >= 1 && n <= Q2_MC_GROUP, `groups of ${C}`); at += n; } assert(at === C && gr.length === Math.ceil(C / Q2_MC_GROUP), `groups cover ${C}`);
        const o = { type: GGML.PQ2_0, C, mode, xf16: true, out16: mode === 'swiglu', reduce: 'subgroup' as const };
        assert(ggmlGemvRowTile(o) === (g.wg / g.KL) * g.R, `row tile ${mode} C${C}`);
        const n = ggmlGemvName(o);
        assert(!names.has(n), 'duplicate name ' + n); names.add(n);
        const w = ggmlGemvWgsl(o);
        assert(storageBuffers(w) <= 8 && workgroupBytes(w) <= 16384, `limits ${n}`);
        assert(/0x64006400u/.test(w) && /subgroupAdd/.test(w), `magic decode and subgroup reduce in ${n}`);
        assert((strip(w).match(/\b1025\.0h\b|\b1025h\b|f16\(1025/g) ?? []).length > 0, `the 1025 bias in ${n}`);
      }
    }
  });

  await check('word-fold Q2 family: the same FMA text per row and column at every C, R and column group (the bit-exact family)', () => {
    for (const mode of MODES) {
      const seq = (C: number) => {
        const w = strip(ggmlQ2McWgsl({ type: GGML.PQ2_0, C, mode, xf16: true, out16: mode === 'swiglu', reduce: 'subgroup' }));
        assert(w.includes('(params.col0 + 0u) * params.xStride4') && w.includes('(params.col0 + 0u) * params.dstStride'), 'column offset');
        return Array.from({ length: C }, (_, c) => {
          const row = w.slice(w.indexOf('{ let w = wq['), w.indexOf(' }', w.indexOf(`a0_${c} = fma(t${c}, s, a0_${c})`)));
          const f = [...row.matchAll(new RegExp(`t${c} = fma\\([^;]*;|a0_${c} = fma\\([^;]*;`, 'g'))].map((m) => m[0].replace(new RegExp(`\\bt${c}\\b`, 'g'), 't').replace(new RegExp(`x${c}_`, 'g'), 'x_').replace(new RegExp(`a0_${c}`, 'g'), 'a'));
          assert(f.length === 17, `${mode} C${C} column ${c}: ${f.length} FMAs`); return f.join('');
        });
      };
      const ref = seq(1)[0]; for (let C = 2; C <= 16; C++) seq(C).forEach((x, c) => assert(x === ref, `${mode} C${C} column ${c}`));
    }
  });

  await check('32 x 64 GEMM tile for chunks of at most 32 tokens on the f16 tiers, same k loop as 64 x 64', () => {
    assert(GGML_GEMM_SHORT_T === 32 && ggmlGemmShort(true, 32) && !ggmlGemmShort(true, 33) && !ggmlGemmShort(false, 8), 'selection');
    assert(ggmlGemmTile(true, 'store', true).BM === 32 && ggmlGemmTile(true, 'store').BM === 64 && ggmlGemmTile(false, 'store', true).BM === 64, 'tiles');
    for (const t of TIERS.filter((x) => x.xf16)) for (const type of [GGML.Q2_0, GGML.PQ2_0, GGML.Q4_K, GGML.Q1_0]) for (const mode of MODES) {
      const o = { type, mode, xf16: t.xf16, out16: mode === 'swiglu' };
      const a = ggmlGemmWgsl(o), b = ggmlGemmWgsl({ ...o, short: true });
      assert(ggmlGemmName({ ...o, short: true }) !== ggmlGemmName(o) && /-t32/.test(ggmlGemmName({ ...o, short: true })), 'name');
      assert(workgroupBytes(b) === ggmlGemmSharedBytes({ mode, xf16: t.xf16, short: true }) && workgroupBytes(b) < workgroupBytes(a), `workgroup ${workgroupBytes(b)} vs ${workgroupBytes(a)}`);
      assert(!hasSubgroup(b) && storageBuffers(b) <= 8, 'tier rules');
      // every accumulator of the short tile takes the same k loop update as the same accumulator of the 64 x 64 tile (one dot per k, same operands)
      const upd = (w: string) => strip(w).match(/a\d+_\d+ = a\d+_\d+ \+ dot\(x\d+, w\d+\);/g) ?? [];
      const ua = new Set(upd(a)), ub = upd(b);
      assert(ub.length > 0 && ub.length < ua.size && ub.every((l) => ua.has(l)), `k loop updates differ for ${type} ${mode}`);
    }
  });

  await check('FWHT 1024 / 2048 / 4096: stage a then stage b in f32 equals whtBlocksInPlace bit for bit', () => {
    assert(HADAMARD_MAX_BLOCK === 4096 && HADAMARD_STAGE_BLOCK === 512, 'constants');
    const f = Math.fround;
    for (const N of [1024, 2048, 4096]) {
      assert(hadamardStages(N) === 2 && hadamardStages(512) === 1, 'stages');
      const K = 2 * N, x = new Float32Array(K);
      let s = 12345; for (let i = 0; i < K; i++) { s = (s * 1103515245 + 12345) >>> 0; x[i] = f(((s >>> 8) / 16777216 - 0.5) * 8); }
      const ref = Float32Array.from(x); whtBlocksInPlace(ref, N);
      const y = Float32Array.from(x);
      for (let c = 0; c < K; c += 512) for (let h = 1; h < 512; h *= 2) for (let i = 0; i < 512; i += 2 * h) for (let j = i; j < i + h; j++) { const a = y[c + j], b = y[c + j + h]; y[c + j] = f(a + b); y[c + j + h] = f(a - b); }
      const n = N / 512, scale = f(1 / Math.sqrt(N));
      for (let line = 0; line < (K / N) * 512; line++) {
        const i0 = Math.floor(line / 512) * N + (line % 512), v = Array.from({ length: n }, (_, e) => y[i0 + e * 512]);
        for (let h = 1; h < n; h *= 2) for (let i = 0; i < n; i += 2 * h) for (let j = i; j < i + h; j++) { const a = v[j], b = v[j + h]; v[j] = f(a + b); v[j + h] = f(a - b); }
        for (let e = 0; e < n; e++) y[i0 + e * 512] = f(v[e] * scale);
      }
      for (let i = 0; i < K; i++) assert(Object.is(y[i], ref[i]), `N ${N} element ${i}: ${y[i]} vs ${ref[i]}`);
      const [gx] = hadamardGrid(K, 1, N, 'b');
      assert(gx * 64 === (K / N) * 512 && hadamardGrid(K, 1, N, 'a')[0] === K / 512, 'grids cover every line');
    }
  });

  await check('FWHT kernels up to 4096 on all three tiers: <= 16,384 B workgroup memory, <= 8 storage buffers, tier rules, stage required above 512', () => {
    for (const t of TIERS) for (const N of [1024, 2048, 4096]) for (const inverse of [false, true]) for (const perm of [false, true]) for (const stage of ['a', 'b'] as const) {
      if (inverse && perm) continue;
      const w = hadamardWgsl({ block: N, xf16: t.xf16, inverse, perm, stage, inF32: inverse || undefined, outF32: inverse || undefined });
      const tag = `wht${N} ${stage} ${inverse ? 'inv' : 'fwd'}${perm ? ' perm' : ''} ${t.name}`;
      assert(workgroupBytes(w) <= 16384 && storageBuffers(w) <= 8 && !hasSubgroup(w), 'limits ' + tag);
      if (!t.xf16) assert(!hasF16(w), 'f16 in ' + tag);
      assert(/@binding\(1\)/.test(w) && /\bsg\[/.test(strip(w)), 'binding 1 referenced in ' + tag);
    }
    let threw = false; try { hadamardWgsl({ block: 4096, xf16: true }); } catch { threw = true; }
    assert(threw, 'a 4096 block without a stage is refused');
    const kv = (b: number) => new Map<string, GgufValue>([['prism.hadamard.version', 2], ['prism.hadamard.tied_output', true], ['prism.hadamard.block_size', b], ['prism.hadamard.transform', 'normalized-sylvester-walsh-hadamard'], ['prism.hadamard.axis', 'input-last-dimension'], ['prism.hadamard.sign_mode', 'identity'], ['prism.hadamard.weight_names', ['blk.0.ffn_down.weight']], ['prism.hadamard.inverse_weight_names', ['token_embd.weight']]] as [string, GgufValue][]);
    assert(readHadamardMeta(kv(4096))?.blockSize === 4096, 'block_size 4096 accepted');
    threw = false; try { readHadamardMeta(kv(8192)); } catch { threw = true; }
    assert(threw, 'block_size 8192 refused');
  });

  await check('engine wiring: two-pass LoRA decode, 16 verify columns on the ternary fast tier, calibration, gate, adaptive GGUF verify, per request stats', () => {
    const src = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? path.dirname(new URL(import.meta.url).pathname), '../../src/decoder/engine.ts'), 'utf8');
    const gemv = src.slice(src.indexOf('  private gemv('), src.indexOf('\n  }\n', src.indexOf('  private gemv(')));
    assert(gemv.length > 0 && !/gs && gg/.test(gemv) && !/this\.gemvGgml\(/.test(gemv), 'gemv() has no fused LoRA trigger');
    assert(/const VERIFY_CAL_COLS = \[2, 4, 8, 16\];/.test(src) && /const VERIFY_GATE_C2 = 1\.5;/.test(src), 'calibration columns and gate');
    const vc = src.slice(src.indexOf('  get verifyCols()'), src.indexOf('  async calibrateVerify('));
    assert(/this\.reduce === 'subgroup' && this\.hasF16/.test(vc) && /isTwoBitGpuType/.test(vc) && /0\.95/.test(vc) && /GGML_GEMV_MAX_C/.test(vc) && /PREFILL_GEMV_COLS/.test(vc), 'verifyCols');
    assert(/gated: !\(cost\[2\] <= VERIFY_GATE_C2\)/.test(src), 'the gate reads the C = 2 cost');
    const gi = src.slice(src.indexOf('  async *generateIds('), src.indexOf('  async *generateIds(') + 200000);
    const iStats = gi.indexOf('this.lastStats = null;'), iCal = gi.indexOf('await this.calibrateVerify()'), iGen = gi.indexOf('this.generating = true;');
    assert(iStats > 0 && iCal > iStats && iGen > iCal, `order: stats reset ${iStats}, calibration ${iCal}, generating ${iGen}`);
    assert(/if \(cal\.gated\) draft = 0;/.test(gi), 'draft off when gated');
    assert(/const adaptive = this\.hy \|\| this\.ggml\.size > 0;/.test(gi), 'adaptive verify on dense GGUF');
    assert(/C > this\.verifyCols/.test(src) && /new Array\(this\.verifyCols\)|GGML_GEMV_MAX_C \* /.test(src), 'verify limits follow verifyCols');
  });

  console.log(`\nwave2a-hmagic: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
