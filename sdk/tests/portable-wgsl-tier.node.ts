// SPDX-License-Identifier: Apache-2.0
// Unit verification of the Universal Portable WGSL Kernel Tier:
//   - fast-sg32-f16:   fixed 32-lane subgroups + shader-f16 (untouched fast path)
//   - portable-wg-f16: workgroup-memory tree reductions + shader-f16 (zero subgroup builtins)
//   - portable-wg-f32: pure core WebGPU 1.0 (zero enable f16, zero enable subgroups)
import { deltaPrepWgsl, deltaRecWgsl, deltaGnormWgsl, deltaChunkRecWgsl } from '../../src/decoder/kernels/deltanet';
import { attn256PrologueWgsl, attn256DecodeWgsl, attn256MergeWgsl, attn256PrefillWgsl, attn256PrefillStorageBytes } from '../../src/decoder/kernels/attn256';
import { wordWgsl } from '../../src/decoder/kernels/gemvMulti';
import { word8Wgsl } from '../../src/decoder/kernels/gemv8';
import { gemmWgsl, CAST_F16_WGSL } from '../../src/decoder/kernels/gemm';
import { blkWgsl, blkTile } from '../../src/decoder/kernels/gemmBlk';
import { mtpFuseWgsl, MTP_GATHER_WGSL, MTP_MAP_WGSL, mtpPickWgsl, mtpPosWgsl } from '../../src/decoder/kernels/mtp';
import { attnImportanceWgsl, gatherRowsWgsl, LOGIT_MASK_WGSL } from '../../src/decoder/kernels/prune';
import { isSubgroupSizeSupported, hybridScratchBytes } from '../../src/decoder/engine';
import { readConfig } from '../../src/decoder/config';

let passed = 0;
let failed = 0;

function assert(cond: unknown, msg: string): void {
  if (!cond) throw new Error(msg);
}

async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try {
    await fn();
    console.log(`  ok   ${name}`);
    passed++;
  } catch (e) {
    console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`);
    failed++;
  }
}

function stripComments(wgsl: string): string {
  return wgsl.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
}

function hasSubgroupOps(wgsl: string): boolean {
  const s = stripComments(wgsl);
  return /\benable\s+subgroups\b/.test(s) || /\bsubgroup[A-Z]\w*/.test(s) || /\bsubgroup_/.test(s);
}

function hasF16Ops(wgsl: string): boolean {
  const s = stripComments(wgsl);
  return /\benable\s+f16\b/.test(s) || /\bf16\b/.test(s) || /\d+\.\d+h\b/.test(s);
}

export async function main(): Promise<number> {
  await check('routing: isSubgroupSizeSupported enforces strict 32..32 or unreported', () => {
    assert(isSubgroupSizeSupported(32, 32) === true, '32..32 must pass');
    assert(isSubgroupSizeSupported(undefined, undefined) === true, 'unreported defers to self-test');
    for (const [lo, hi] of [[4, 4], [8, 16], [8, 32], [16, 32], [32, 64], [64, 64]] as [number, number][]) {
      assert(isSubgroupSizeSupported(lo, hi) === false, `${lo}..${hi} must route to portable tier`);
    }
  });

  await check('portable-wg-f16: zero subgroup directives or builtins across all hybrid + MTP + GEMV + GEMM kernels', () => {
    const shaders: [string, string][] = [
      ['delta-prep', deltaPrepWgsl(false)],
      ['delta-prep-guard', deltaPrepWgsl(true)],
      ['delta-rec', deltaRecWgsl(false, false, 'workgroup')],
      ['delta-rec-split', deltaRecWgsl(true, false, 'workgroup')],
      ['delta-rec-guard', deltaRecWgsl(false, true, 'workgroup')],
      ['delta-chunk-rec', deltaChunkRecWgsl('workgroup')],
      ['delta-gnorm-f16', deltaGnormWgsl(true)],
      ['a256-prologue-f16', attn256PrologueWgsl(false, true)],
      ['a256-prologue-pos-f16', attn256PrologueWgsl(true, true)],
      ['a256-decode-wg-f16', attn256DecodeWgsl(4, 'workgroup', true)],
      ['a256-merge-f16', attn256MergeWgsl(true)],
      ['a256-prefill-bq8-bk32-wg-f16', attn256PrefillWgsl(8, 'workgroup', true, 32)],
      ['a256-prefill-bq8-bk16-wg-f16', attn256PrefillWgsl(8, 'workgroup', true, 16)],
      ['a256-prefill-bq4-bk16-wg-f16', attn256PrefillWgsl(4, 'workgroup', true, 16)],
      ['word-store-wg-f16', wordWgsl({ rowsPerWg: 4, unroll: 4, C: 1, mode: 'store' }, 'workgroup', true)],
      ['word-swiglu-o16-wg-f16', wordWgsl({ rowsPerWg: 4, unroll: 4, C: 4, mode: 'swiglu', out16: true }, 'workgroup', true)],
      ['word8-add-wg-f16', word8Wgsl({ rowsPerWg: 4, unroll: 4, C: 1, mode: 'add' }, 'workgroup', true)],
      ['blk-store-f16', blkWgsl({ RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4, mode: 'store' }, true)],
      ['blk-swiglu-f16', blkWgsl({ RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4, mode: 'swiglu', out16: true }, true)],
      ['blk-w8-f16', blkWgsl({ RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4, mode: 'add', w8: true }, true)],
      ['cast-f16-norm', CAST_F16_WGSL(true, true)],
      ['mtp-fuse-f16', mtpFuseWgsl(true)],
      ['prune-importance-f16', attnImportanceWgsl(true)],
    ];
    for (const [name, code] of shaders) {
      assert(!hasSubgroupOps(code), `${name} leaked subgroup directive or builtin in portable-wg-f16 mode`);
    }
  });

  await check('portable-wg-f32: zero f16 and zero subgroup tokens across every hybrid + MTP + GEMV + GEMM + prune kernel', () => {
    const shaders: [string, string][] = [
      ['delta-prep', deltaPrepWgsl(false)],
      ['delta-prep-guard', deltaPrepWgsl(true)],
      ['delta-rec', deltaRecWgsl(false, false, 'workgroup')],
      ['delta-rec-split', deltaRecWgsl(true, false, 'workgroup')],
      ['delta-rec-guard', deltaRecWgsl(false, true, 'workgroup')],
      ['delta-chunk-rec', deltaChunkRecWgsl('workgroup')],
      ['delta-gnorm-f32', deltaGnormWgsl(false)],
      ['a256-prologue-f32', attn256PrologueWgsl(false, false)],
      ['a256-prologue-pos-f32', attn256PrologueWgsl(true, false)],
      ['a256-decode-wg-f32', attn256DecodeWgsl(4, 'workgroup', false)],
      ['a256-merge-f32', attn256MergeWgsl(false)],
      ['a256-prefill-bq8-bk32-wg-f32', attn256PrefillWgsl(8, 'workgroup', false, 32)],
      ['a256-prefill-bq8-bk16-wg-f32', attn256PrefillWgsl(8, 'workgroup', false, 16)],
      ['a256-prefill-bq4-bk16-wg-f32', attn256PrefillWgsl(4, 'workgroup', false, 16)],
      ['word-store-wg-f32', wordWgsl({ rowsPerWg: 4, unroll: 4, C: 1, mode: 'store' }, 'workgroup', false)],
      ['word-add-wg-f32', wordWgsl({ rowsPerWg: 4, unroll: 4, C: 4, mode: 'add' }, 'workgroup', false)],
      ['word-swiglu-wg-f32', wordWgsl({ rowsPerWg: 4, unroll: 4, C: 1, mode: 'swiglu', out16: true }, 'workgroup', false)],
      ['word8-add-wg-f32', word8Wgsl({ rowsPerWg: 4, unroll: 4, C: 4, mode: 'add' }, 'workgroup', false)],
      ['gemm-blk-store-f32', gemmWgsl({ BM: 32, BN: 32, BK: 32, TM: 4, TN: 4, mode: 'store', blk: { RQ: 1, TQ: 1, NX: 8, NY: 8, U: 4 } }, false)],
      ['gemm-blk-swiglu-f32', gemmWgsl({ BM: 32, BN: 32, BK: 32, TM: 4, TN: 4, mode: 'swiglu', out16: true, blk: { RQ: 1, TQ: 1, NX: 8, NY: 8, U: 4 } }, false)],
      ['gemm-blk-w8-f32', gemmWgsl({ BM: 32, BN: 32, BK: 32, TM: 4, TN: 4, mode: 'add', w8: true, blk: { RQ: 1, TQ: 1, NX: 8, NY: 8, U: 4 } }, false)],
      ['cast-f32-norm', CAST_F16_WGSL(true, false)],
      ['cast-f32-plain', CAST_F16_WGSL(false, false)],
      ['mtp-fuse-f32', mtpFuseWgsl(false)],
      ['mtp-gather', MTP_GATHER_WGSL],
      ['mtp-map', MTP_MAP_WGSL],
      ['mtp-pick', mtpPickWgsl(2048, 3)],
      ['mtp-pos', mtpPosWgsl(2, 0, 3)],
      ['prune-importance-f32', attnImportanceWgsl(false)],
      ['prune-gather', gatherRowsWgsl()],
      ['logit-mask', LOGIT_MASK_WGSL],
    ];
    for (const [name, code] of shaders) {
      assert(!hasSubgroupOps(code), `${name} leaked subgroup op in portable-wg-f32 mode`);
      assert(!hasF16Ops(code), `${name} leaked f16 directive or type in portable-wg-f32 mode`);
    }
  });

  await check('workgroup storage: portable attn256 prefill and f32 blocked GEMM fit inside 16,384 B WebGPU minimum', () => {
    const a256Bq8Bk16 = attn256PrefillStorageBytes(16, 'workgroup', 8);
    const a256Bq4Bk16 = attn256PrefillStorageBytes(16, 'workgroup', 4);
    const a256Bq8Bk32 = attn256PrefillStorageBytes(32, 'workgroup', 8);
    assert(a256Bq8Bk16 <= 16384, `attn256(BQ=8, BK=16, wg) = ${a256Bq8Bk16} B exceeds 16,384 B`);
    assert(a256Bq4Bk16 <= 16384, `attn256(BQ=4, BK=16, wg) = ${a256Bq4Bk16} B exceeds 16,384 B`);
    assert(a256Bq8Bk32 <= 32768, `attn256(BQ=8, BK=32, wg) = ${a256Bq8Bk32} B exceeds 32,768 B`);

    const compact = blkTile({ RQ: 1, TQ: 1, NX: 8, NY: 8, U: 4, mode: 'swiglu' });
    const compactSwigluBytes = 32 * (compact.BM / 4) * 16 + 32 * ((compact.BN * 2) / 4) * 16;
    assert(compactSwigluBytes === 12288 && compactSwigluBytes <= 16384, `compact f32 blk SwiGLU = ${compactSwigluBytes} B`);

    const wide = blkTile({ RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4, mode: 'swiglu' });
    const wideSwigluBytes = 32 * (wide.BM / 4) * 16 + 32 * ((wide.BN * 2) / 4) * 16;
    assert(wideSwigluBytes === 24576 && wideSwigluBytes <= 32768, `wide f32 blk SwiGLU = ${wideSwigluBytes} B`);
  });

  await check('scratch sizing: hybridScratchBytes scales x16, a16, h16 cleanly between f16 (2 B) and f32 (4 B)', () => {
    const cfg = readConfig({
      model_type: 'qwen3_5',
      text_config: {
        model_type: 'qwen3_5_text', hidden_size: 2048, intermediate_size: 6144, num_hidden_layers: 24,
        num_attention_heads: 8, num_key_value_heads: 2, head_dim: 256, vocab_size: 140189,
        rms_norm_eps: 1e-6, tie_word_embeddings: true, attn_output_gate: true, hidden_act: 'silu',
        linear_conv_kernel_dim: 4, linear_key_head_dim: 128, linear_value_head_dim: 128,
        linear_num_key_heads: 16, linear_num_value_heads: 16,
        rope_parameters: { rope_type: 'default', rope_theta: 10000000, partial_rotary_factor: 0.25 },
        layer_types: Array.from({ length: 24 }, (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention')),
      },
    });
    const s16 = hybridScratchBytes(cfg, 2048, 64, 64, 2);
    const s32 = hybridScratchBytes(cfg, 2048, 64, 64, 4);
    assert(s32.x16 === s16.x16 * 2, `x16 expected ${s16.x16 * 2}, got ${s32.x16}`);
    assert(s32.a16 === s16.a16 * 2, `a16 expected ${s16.a16 * 2}, got ${s32.a16}`);
    assert(s32.h16 === s16.h16 * 2, `h16 expected ${s16.h16 * 2}, got ${s32.h16}`);
    assert(s32.x === s16.x && s32.proj === s16.proj, 'f32 buffers unchanged');
  });

  await check('fast-sg32-f16: subgroup + f16 kernels remain enabled on default fast path', () => {
    assert(hasSubgroupOps(deltaRecWgsl(false, false, 'subgroup')), 'deltaRec subgroup must keep subgroup ops');
    assert(hasSubgroupOps(attn256DecodeWgsl(4, 'subgroup', true)), 'attn256Decode subgroup must keep subgroup ops');
    assert(hasSubgroupOps(attn256PrefillWgsl(8, 'subgroup', true, 32)), 'attn256Prefill subgroup must keep subgroup ops');
    assert(hasF16Ops(attn256DecodeWgsl(4, 'subgroup', true)), 'attn256Decode f16 must keep f16');
    assert(hasF16Ops(wordWgsl({ rowsPerWg: 4, unroll: 4, C: 1, mode: 'store' }, 'subgroup', true)), 'wordWgsl f16 must keep f16');
  });

  await check('portable-wg-f32 attn256 prologue: uniform barrier separates RoPE reads from pack2x16float staging write', () => {
    for (const hasGate of [false, true]) {
      const code = attn256PrologueWgsl(hasGate, false);
      assert(/else\s*\{\s*workgroupBarrier\(\);\s*vals\[d\]\s*=\s*v;\s*workgroupBarrier\(\);/.test(code), `attn256PrologueWgsl(${hasGate}, false) missing pre-write workgroupBarrier before vals[d] = v`);
    }
  });

  console.log(`\nportable-wgsl-tier: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
