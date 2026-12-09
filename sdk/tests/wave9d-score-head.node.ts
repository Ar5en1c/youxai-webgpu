// SPDX-License-Identifier: Apache-2.0
// Offline tests for src/decoder/scoreHead.ts: f16 decoding, head JSON parsing (linear, MLP, multi-layer),
// hidden-state scoring, and exact compatibility with the YouxAI-Labs 16-layer 1024-dim ridge head format.
import { f16ToF32, parseScoreHead, applyScoreHead } from '../../src/decoder/scoreHead';
import * as rootPkg from '../../src/index';
import * as decoderPkg from '../../src/decoder/index';

let failed = 0, passed = 0;
function check(name: string, fn: () => void): void {
  try { fn(); passed += 1; console.log(`PASS  ${name}`); } catch (e) { failed += 1; console.error(`FAIL  ${name}: ${e instanceof Error ? e.message : String(e)}`); }
}
function assert(c: unknown, m: string): asserts c { if (!c) throw new Error(m); }

/** f32 to f16 bits (round to nearest even), enough for test values. */
function f32ToF16(v: number): number {
  const f = new Float32Array([v]), u = new Uint32Array(f.buffer)[0];
  const s = (u >>> 16) & 0x8000, e = ((u >>> 23) & 0xff) - 127 + 15, m = u & 0x7fffff;
  if (e <= 0) return s | Math.round((m | 0x800000) / 2 ** (14 - e));
  if (e >= 31) return s | 0x7c00;
  let h = s | (e << 10) | (m >>> 13);
  const rest = m & 0x1fff;
  if (rest > 0x1000 || (rest === 0x1000 && (h & 1))) h += 1;
  return h;
}
const b64 = (u8: Uint8Array) => Buffer.from(u8).toString('base64');

export async function main(_args: string[] = []): Promise<number> {
  check('public exports: root and decoder entry points expose scoreHead helpers', () => {
    assert(typeof rootPkg.parseScoreHead === 'function', 'root parseScoreHead');
    assert(typeof rootPkg.applyScoreHead === 'function', 'root applyScoreHead');
    assert(typeof rootPkg.f16ToF32 === 'function', 'root f16ToF32');
    assert(typeof decoderPkg.parseScoreHead === 'function', 'decoder parseScoreHead');
    assert(typeof decoderPkg.Qwen3Engine.prototype.scoreHead === 'function', 'engine.scoreHead method');
  });
  check('f16ToF32: one, minus two, half, subnormal, infinity, NaN', () => {
    assert(f16ToF32(0x3c00) === 1 && f16ToF32(0xc000) === -2 && f16ToF32(0x3800) === 0.5, 'normals');
    assert(f16ToF32(0x0001) === 2 ** -24 && f16ToF32(0x7c00) === Infinity && Number.isNaN(f16ToF32(0x7e00)), 'edges');
  });
  check('parseScoreHead + applyScoreHead: f16 weights, rms norm, clamp and round', () => {
    const dim = 4, outputs = ['roleFit', 'skillsFit'];
    const w = [1, 0.5, -2, 0, 0.25, 1, 3, -1]; // [d][o]
    const u16 = new Uint16Array(w.map(f32ToF16));
    const head = parseScoreHead({ format: 'linear-score-head-v1', layer: 16, norm: 'rms', eps: 0, dim, outputs, weightF16: b64(new Uint8Array(u16.buffer)), bias: [10, 200], clamp: [0, 100], round: true });
    assert(head.layer === 16 && head.norm === 'rms' && head.weight.length === 8, 'parsed');
    const h = new Float32Array([2, 2, 2, 2]); // rms 2, normalized to ones
    const v = applyScoreHead(head, h);
    // role: 10 + (1 - 2 + 0.25 + 3) = 12.25 -> 12; skills: 200 + (0.5 + 0 + 1 - 1) = 200.5 -> clamp 100
    assert(v.roleFit === 12 && v.skillsFit === 100, JSON.stringify(v));
  });
  check('linear-score-head-v1 1024-dim 3-axis layout (youxai-fit-0.8b-webgpu-q4f16 shape)', () => {
    const dim = 1024, outputs = ['roleFit', 'skillsFit', 'seniorityFit'];
    const u16 = new Uint16Array(dim * outputs.length);
    // Put known weights on feature 0 for each axis: [10, 20, 30]
    u16[0] = f32ToF16(10); u16[1] = f32ToF16(20); u16[2] = f32ToF16(30);
    const head = parseScoreHead({
      format: 'linear-score-head-v1', layer: 16, norm: 'rms', eps: 1e-6, dim, outputs,
      weightF16: b64(new Uint8Array(u16.buffer)), bias: [50, 40, 30], clamp: [0, 100], round: true,
    });
    assert(head.dim === 1024 && head.layer === 16 && head.outputs.length === 3, 'shape');
    const h = new Float32Array(dim);
    h[0] = 32; // rms = sqrt(1024 / 1024) = 1.0 -> normalized h[0] = 32
    const v = applyScoreHead(head, h);
    // roleFit: 50 + 320 -> clamp 100; bias-only check on zero vector:
    const vZero = applyScoreHead(head, new Float32Array(dim));
    assert(v.roleFit === 100 && v.skillsFit === 100 && v.seniorityFit === 100, JSON.stringify(v));
    assert(vZero.roleFit === 50 && vZero.skillsFit === 40 && vZero.seniorityFit === 30, JSON.stringify(vZero));
  });
  check('multi-layer concatenated taps: independent per-layer rms norm', () => {
    const head = parseScoreHead({
      format: 'linear-score-head-v1', layer: 16, layers: [8, 16], norm: 'rms', eps: 0, dim: 4,
      outputs: ['fit'], weight: [1, 0, 1, 0], bias: [0],
    });
    // Layer 8 segment [2, 2] -> rms 2 -> [1, 1]; Layer 16 segment [4, 4] -> rms 4 -> [1, 1]; sum = 2
    const v = applyScoreHead(head, new Float32Array([2, 2, 4, 4]));
    assert(Math.abs(v.fit - 2) < 1e-9, JSON.stringify(v));
  });
  check('applyScoreHead: norm none, no clamp, float weights; rejects a wrong hidden size', () => {
    const head = parseScoreHead({ format: 'linear-score-head-v1', layer: 24, norm: 'none', dim: 2, outputs: ['a'], weight: [0.5, -1], bias: [1] });
    const v = applyScoreHead(head, new Float32Array([4, 1]));
    assert(v.a === 2, JSON.stringify(v));
    let threw = false; try { applyScoreHead(head, new Float32Array(3)); } catch { threw = true; }
    assert(threw, 'size check');
  });
  check('parseScoreHead: refuses unknown format, short weight blob, missing bias, and invalid layers', () => {
    const expectsScoreHeadErr = (fn: () => void) => {
      try { fn(); return false; } catch (e) { return e instanceof Error && e.message.startsWith('scoreHead:'); }
    };
    assert(expectsScoreHeadErr(() => parseScoreHead({ format: 'x', layer: 1, dim: 1, outputs: ['a'], weight: [1], bias: [0] })), 'unknown format');
    assert(expectsScoreHeadErr(() => parseScoreHead({ format: 'linear-score-head-v1', layer: 1, dim: 2, outputs: ['a'], weightF16: b64(new Uint8Array(2)), bias: [0] })), 'short blob');
    assert(expectsScoreHeadErr(() => parseScoreHead({ format: 'linear-score-head-v1', layer: 16, layers: [16, 8], dim: 4, outputs: ['a'], weight: [1, 1, 1, 1], bias: [0] })), 'descending layers');
    assert(expectsScoreHeadErr(() => parseScoreHead({ format: 'linear-score-head-v1', layer: 1, dim: 1, outputs: ['a'], weight: [1] })), 'missing bias');
    assert(expectsScoreHeadErr(() => parseScoreHead({ format: 'linear-score-head-v1', layer: 16, layers: 'bad', dim: 2, outputs: ['a'], weight: [1, 1], bias: [0] })), 'non-array layers');
  });
  check('mlp-score-head-v1: relu and gelu hidden layer, f16 and float weights, clamp and round', () => {
    const base = { layer: 16, norm: 'none', dim: 2, outputs: ['roleFit'], hiddenSize: 2, bias1: [0, -1], bias: [1], round: true, clamp: [0, 100] };
    const u16 = new Uint16Array([1, -1, 2, 0.5].map(f32ToF16));
    const relu = parseScoreHead({ ...base, format: 'mlp-score-head-v1', act: 'relu', weight1F16: b64(new Uint8Array(u16.buffer)), weight: [3, -2] });
    assert(relu.hidden?.size === 2 && relu.weight.length === 2, 'parsed');
    assert(applyScoreHead(relu, new Float32Array([1, 2])).roleFit === 16, 'relu');
    const gelu = parseScoreHead({ ...base, format: 'mlp-score-head-v1', act: 'gelu', weight1: [1, -1, 2, 0.5], weight: [3, -2], round: false, clamp: undefined });
    const g = (x: number) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)));
    const want = 1 + 3 * g(5) - 2 * g(-1);
    assert(Math.abs(applyScoreHead(gelu, new Float32Array([1, 2])).roleFit - want) < 1e-9, 'gelu');
    let threw = false; try { parseScoreHead({ ...base, format: 'mlp-score-head-v1', act: 'tanh', weight1: [1, -1, 2, 0.5], weight: [3, -2] }); } catch { threw = true; }
    assert(threw, 'unknown act refused');
  });
  console.log(`\n${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
