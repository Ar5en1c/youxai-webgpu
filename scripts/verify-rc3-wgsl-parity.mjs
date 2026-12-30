#!/usr/bin/env node
// Prove byte-identical generation-path WGSL between 0.5.1-rc.2 (8a2fb12) and 0.5.1-rc.3
// across Qwen3.5-4B-Q4_K_M, Ternary-Bonsai-2-4B-Q2_0, and Llama-3.2-1B-Q4_K_M on both
// Apple M1 and NVIDIA RTX 5070 adapter profiles.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const arg = (flag, fallback) => {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};

const ROOT = process.cwd();
const RC2_TGZ = path.resolve(arg('--rc2-tgz', ''));
const RC3_ENTRY = path.resolve(arg('--rc3-entry', path.join(ROOT, 'dist/pkg/decoder/index.js')));
const OUT = path.resolve(arg('--out', path.join(ROOT, 'rc3_wgsl_parity_vs_rc2.json')));
const BASE_COMMIT = arg('--base-commit', '8a2fb12');
if (!arg('--rc2-tgz', '')) {
  console.error('Usage: verify-rc3-wgsl-parity.mjs --rc2-tgz <path-to-rc2.tgz> [--rc3-entry <entry.js>] [--out <json>]');
  process.exit(2);
}

const sha256Text = (s) => crypto.createHash('sha256').update(s, 'utf8').digest('hex');
const sha256File = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-wgsl-parity-'));
try {
  execFileSync('tar', ['-xzf', RC2_TGZ, '-C', tmp]);
  const rc2Entry = path.join(tmp, 'package/dist/pkg/decoder/index.js');
  const rc2Pkg = JSON.parse(fs.readFileSync(path.join(tmp, 'package/package.json'), 'utf8'));
  const rc3Pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));

  const [rc2, rc3] = await Promise.all([
    import(pathToFileURL(rc2Entry).href),
    import(pathToFileURL(RC3_ENTRY).href),
  ]);

  const MODELS = [
    {
      name: 'Qwen3.5-4B-Q4_K_M',
      cfg: { hidden: 2560, intermediate: 9216, heads: 16, kvHeads: 4, headDim: 256, hybrid: { deltaHeads: 32, keyHeads: 16, layerTypes: ['delta', 'delta', 'delta', 'attn'] } },
      hy: true,
      hadamardBlock: 0,
      hasMtp: true,
      types: [rc3.GGML.Q4_K, rc3.GGML.Q5_K, rc3.GGML.Q6_K, rc3.GGML.Q8_0],
      ggmlEntries: [
        ['proj', { kind: 'qkv3', parts: [{ type: rc3.GGML.Q4_K, K: 2560 }, { type: rc3.GGML.Q6_K, K: 2560 }] }],
        ['o_q4k', { kind: 'mat', m: { type: rc3.GGML.Q4_K, K: 4096 } }],
        ['o_q5k', { kind: 'mat', m: { type: rc3.GGML.Q5_K, K: 4096 } }],
        ['down_q4k', { kind: 'mat', m: { type: rc3.GGML.Q4_K, K: 9216 } }],
        ['down_q6k', { kind: 'mat', m: { type: rc3.GGML.Q6_K, K: 9216 } }],
        ['head', { kind: 'mat', m: { type: rc3.GGML.Q6_K, K: 2560 } }],
        ['gu', { kind: 'gu2', gate: { type: rc3.GGML.Q4_K, K: 2560 }, up: { type: rc3.GGML.Q4_K, K: 2560 } }],
        ['mtp_fc', { kind: 'mat', m: { type: rc3.GGML.Q8_0, K: 5120 } }],
      ],
      mixedPairs: [],
    },
    {
      name: 'Ternary-Bonsai-2-4B-Q2_0',
      cfg: { hidden: 2560, intermediate: 9216, heads: 16, kvHeads: 4, headDim: 256, hybrid: { deltaHeads: 32, keyHeads: 16, layerTypes: ['delta', 'delta', 'delta', 'attn'] } },
      hy: true,
      hadamardBlock: 512,
      hasMtp: true,
      types: [rc3.GGML.Q2_0, rc3.GGML.Q4_0],
      ggmlEntries: [
        ['proj', { kind: 'qkv3', parts: [{ type: rc3.GGML.Q2_0, K: 2560 }] }],
        ['o', { kind: 'mat', m: { type: rc3.GGML.Q2_0, K: 4096 } }],
        ['down', { kind: 'mat', m: { type: rc3.GGML.Q2_0, K: 9216 } }],
        ['head', { kind: 'mat', m: { type: rc3.GGML.Q2_0, K: 2560 } }],
        ['gu', { kind: 'gu2', gate: { type: rc3.GGML.Q2_0, K: 2560 }, up: { type: rc3.GGML.Q2_0, K: 2560 } }],
        ['mtp_q4', { kind: 'mat', m: { type: rc3.GGML.Q4_0, K: 2560 } }],
      ],
      mixedPairs: [],
    },
    {
      name: 'Llama-3.2-1B-Q4_K_M',
      cfg: { hidden: 2048, intermediate: 8192, heads: 32, kvHeads: 8, headDim: 64, hybrid: null },
      hy: false,
      hadamardBlock: 0,
      hasMtp: false,
      types: [rc3.GGML.Q4_K, rc3.GGML.Q6_K],
      ggmlEntries: [
        ['qkv', { kind: 'qkv3', parts: [{ type: rc3.GGML.Q4_K, K: 2048 }, { type: rc3.GGML.Q6_K, K: 2048 }] }],
        ['o', { kind: 'mat', m: { type: rc3.GGML.Q4_K, K: 2048 } }],
        ['down_q4k', { kind: 'mat', m: { type: rc3.GGML.Q4_K, K: 8192 } }],
        ['down_q6k', { kind: 'mat', m: { type: rc3.GGML.Q6_K, K: 8192 } }],
        ['head', { kind: 'mat', m: { type: rc3.GGML.Q6_K, K: 2048 } }],
        ['gu', { kind: 'gu2', gate: { type: rc3.GGML.Q4_K, K: 2048 }, up: { type: rc3.GGML.Q4_K, K: 2048 } }],
      ],
      mixedPairs: [[rc3.GGML.Q4_K, rc3.GGML.Q6_K]],
    },
  ];

  const PROFILES = [
    { name: 'apple-m1-fast-sg32-f16', vendor: 'apple', device: 'Apple M1', reduce: 'subgroup', hasF16: true, maxWgStorage: 32768 },
    { name: 'nvidia-rtx5070-fast-sg32-f16', vendor: 'nvidia', device: 'GeForce RTX 5070', reduce: 'subgroup', hasF16: true, maxWgStorage: 32768 },
  ];

  async function collectShaders(mod, model, prof) {
    const shaders = new Map();
    const isApple = mod.isAppleAdapter(prof.vendor, prof.device);
    const isNvidia = mod.isNvidiaAdapter(prof.vendor, prof.device);
    const fastQ4 = !isApple;
    const fastK = true;
    const fastBlk = !isNvidia;

    // 1. Capture every shader produced by Qwen3Engine.precompile() for this exact model & adapter profile
    const eng = Object.create(mod.Qwen3Engine.prototype);
    eng.cfg = model.cfg;
    eng.reduce = prof.reduce;
    eng.hasF16 = prof.hasF16;
    eng.fastQ4 = fastQ4;
    eng.fastK = fastK;
    eng.fastBlk = fastBlk;
    eng.adapterInfo = { vendor: prof.vendor, device: prof.device };
    eng.opts = {};
    eng.pipes = new Map();
    eng.ggml = new Map(model.ggmlEntries);
    eng.device = {
      limits: { maxComputeWorkgroupStorageSize: prof.maxWgStorage },
      createShaderModule({ label, code }) { return { label, code }; },
      async createComputePipelineAsync({ label, compute }) {
        shaders.set(`precompile:${label}`, compute.module.code);
        return { label };
      },
    };
    await eng.precompile();

    // 2. Capture every generation-path decode/verify/prefill/embed/hadamard WGSL directly for this model & profile
    for (const type of model.types) {
      shaders.set(`embed:${type}`, mod.ggmlEmbedWgsl(type));
      for (const mode of ['store', 'add', 'swiglu']) {
        const out16 = mode === 'swiglu' && prof.hasF16;
        for (const C of [1, 2, 3, 4, 5, 6, 7, 8, 16]) {
          const go = { type, C, mode, xf16: prof.hasF16, out16, reduce: prof.reduce, fastQ4, fastK };
          shaders.set(`gemv:${type}:${mode}:c${C}`, mod.ggmlGemvWgsl(go));
        }
        if (fastBlk && eng.useGgmlBlk(type)) {
          for (const geom of [mod.GGML_BLK_FULL, mod.GGML_BLK_SHORT]) {
            const outOpts = mode === 'swiglu' ? [true, false] : [false];
            for (const o16 of outOpts) {
              const bo = { ...geom, type, mode, xf16: true, out16: o16 };
              shaders.set(`blk:${mod.ggmlBlkName(bo)}`, mod.ggmlBlkWgsl(bo));
            }
          }
        }
        for (const short of [false, true]) {
          const mo = { type, mode, xf16: prof.hasF16, out16, ...(short ? { short: true } : {}) };
          shaders.set(`gemm:${type}:${mode}:${short ? 'short' : 'full'}`, mod.ggmlGemmWgsl(mo));
        }
      }
      if (type === mod.GGML.Q4_0 && fastQ4) {
        for (const mode of ['store', 'add', 'swiglu']) {
          shaders.set(`q4fast:${mode}`, mod.ggmlQ4FastWgsl({ type, C: 1, mode, xf16: prof.hasF16, out16: mode === 'swiglu' && prof.hasF16, reduce: prof.reduce, fastQ4: true }));
        }
      }
      if ((type === mod.GGML.Q4_K || type === mod.GGML.Q5_K) && fastK) {
        for (const mode of ['store', 'add', 'swiglu']) {
          shaders.set(`k1:${type}:${mode}`, mod.ggmlK1Wgsl({ type, C: 1, mode, xf16: prof.hasF16, out16: mode === 'swiglu' && prof.hasF16, reduce: prof.reduce, fastK: true }));
        }
      }
      if ((type === mod.GGML.Q4_K || type === mod.GGML.Q5_K || type === mod.GGML.Q6_K) && fastK) {
        for (const mode of ['store', 'add', 'swiglu']) {
          for (const C of (type === mod.GGML.Q6_K ? [1, 2, 3, 4, 5, 6] : [2, 3, 4, 5, 6])) {
            shaders.set(`kmc:${type}:${mode}:c${C}`, mod.ggmlKMcWgsl({ type, C, mode, xf16: prof.hasF16, out16: mode === 'swiglu' && prof.hasF16, reduce: prof.reduce, fastK: true }));
          }
        }
      }
      if (type === mod.GGML.Q2_0) {
        for (const mode of ['store', 'add', 'swiglu']) {
          for (const C of [1, 2, 3, 4, 5, 6]) {
            shaders.set(`q2mc:${mode}:c${C}`, mod.ggmlQ2McWgsl({ type, C, mode, xf16: prof.hasF16, out16: mode === 'swiglu' && prof.hasF16, reduce: prof.reduce }));
          }
        }
      }
    }
    for (const [t1, t2] of model.mixedPairs) {
      if (fastBlk && eng.useGgmlBlk(t1, t2)) {
        for (const geom of [mod.GGML_BLK_FULL, mod.GGML_BLK_SHORT]) {
          for (const o16 of [true, false]) {
            const bo = { ...geom, type: t1, type2: t2, mode: 'swiglu', xf16: true, out16: o16 };
            shaders.set(`blk-mix:${mod.ggmlBlkName(bo)}`, mod.ggmlBlkWgsl(bo));
          }
        }
      }
      const mo = { type: t1, type2: t2, mode: 'swiglu', xf16: prof.hasF16, out16: prof.hasF16 };
      shaders.set(`gemm-mix:${t1}+${t2}`, mod.ggmlGemmWgsl(mo));
    }
    if (model.hadamardBlock > 0) {
      for (const inverse of [false, true]) {
        shaders.set(`wht:${model.hadamardBlock}:inv${inverse ? 1 : 0}`, mod.hadamardWgsl({
          block: model.hadamardBlock, xf16: prof.hasF16, inverse, perm: false, inF32: inverse, outF32: inverse,
        }));
      }
      shaders.set(`wht:${model.hadamardBlock}:perm`, mod.hadamardWgsl({
        block: model.hadamardBlock, xf16: prof.hasF16, inverse: false, perm: true, inF32: false, outF32: false,
      }));
    }

    const keys = [...shaders.keys()].sort();
    const combinedHash = sha256Text(keys.map((k) => `${k}\n${shaders.get(k)}\n`).join('\0'));
    return { shaders, keys, combinedHash };
  }

  const rows = [];
  let totalShaders = 0;
  let totalDiffs = 0;
  for (const model of MODELS) {
    for (const prof of PROFILES) {
      const a = await collectShaders(rc2, model, prof);
      const b = await collectShaders(rc3, model, prof);
      const allKeys = [...new Set([...a.keys, ...b.keys])].sort();
      const diffs = [];
      for (const k of allKeys) {
        const sA = a.shaders.get(k);
        const sB = b.shaders.get(k);
        if (sA !== sB) {
          diffs.push({ key: k, rc2Sha: sA ? sha256Text(sA) : null, rc3Sha: sB ? sha256Text(sB) : null });
        }
      }
      totalShaders += allKeys.length;
      totalDiffs += diffs.length;
      rows.push({
        model: model.name,
        profile: prof.name,
        shaderCount: allKeys.length,
        diffCount: diffs.length,
        byteIdentical: diffs.length === 0 && a.combinedHash === b.combinedHash,
        combinedSha256: b.combinedHash,
        diffs: diffs.slice(0, 10),
      });
    }
  }

  const kernelFiles = [
    'src/decoder/gguf/wgsl.ts',
    'src/decoder/gguf/gemmBlk.ts',
    'src/decoder/gguf/gemm.ts',
    'src/decoder/gguf/hadamard.ts',
    'src/decoder/kernels/',
  ];
  const kernelGitDiff = execFileSync('git', ['diff', BASE_COMMIT, '--', ...kernelFiles], { cwd: ROOT, encoding: 'utf8' });
  const headCommit = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim();

  const receipt = {
    schema: 'youxai-wgsl-parity-v1',
    createdAt: new Date().toISOString(),
    rc2: { version: rc2Pkg.version, tarballSha256: sha256File(RC2_TGZ), entrySha256: sha256File(rc2Entry), commit: BASE_COMMIT },
    rc3: { version: rc3Pkg.version, entrySha256: sha256File(RC3_ENTRY), commit: headCommit },
    kernelSourceGitDiffBytes: Buffer.byteLength(kernelGitDiff, 'utf8'),
    totalShadersChecked: totalShaders,
    totalDiffs,
    allByteIdentical: totalDiffs === 0 && kernelGitDiff.length === 0,
    rows,
  };

  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify(receipt, null, 2) + '\n');
  console.log(JSON.stringify({
    allByteIdentical: receipt.allByteIdentical,
    totalShadersChecked: totalShaders,
    totalDiffs,
    kernelSourceGitDiffBytes: receipt.kernelSourceGitDiffBytes,
    rows: rows.map((r) => ({ model: r.model, profile: r.profile, shaders: r.shaderCount, byteIdentical: r.byteIdentical, sha: r.combinedSha256.slice(0, 12) })),
  }, null, 2));
  if (!receipt.allByteIdentical) process.exit(1);
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
