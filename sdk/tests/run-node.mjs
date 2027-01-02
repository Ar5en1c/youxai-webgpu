// SPDX-License-Identifier: Apache-2.0
// Bundle one TypeScript test with esbuild and run it in Node.
//   node sdk/tests/run-node.mjs <wave2-neural-draft|wave7a-deltanet|...> [args...]
// Ajv 8 (a devDependency, or AJV_PATH) validates outputs; it is not a dependency of the SDK.
// Inputs default to this repo (see env.mjs).
import { build } from 'esbuild';
import { loadAjv, gemmaWeights } from './env.mjs';
import path from 'node:path';
import os from 'node:os';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const here = path.dirname(new URL(import.meta.url).pathname);
const [name, ...args] = process.argv.slice(2);
const entry = path.join(here, `${name}.node.ts`);
if (!fs.existsSync(entry)) throw Error(`no test ${entry}`);
const out = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'sdk-test-')), `${name}.mjs`);
await build({ entryPoints: [entry], bundle: true, platform: 'node', format: 'esm', outfile: out, target: 'node22', logLevel: 'warning' });
process.env.SDK_TEST_DIR = here;
process.env.GEMMA_WEIGHTS = gemmaWeights;
const mod = await import(pathToFileURL(out).href);

// Weight-free and Ajv-free offline suites run in CI with no external inputs.
const AJV_FREE = new Set([
  'wave2-neural-draft',
  'wave4-eagle3-feature',
  'wave7a-deltanet',
  'wave7b-qwen35-engine',
  'wave9d-score-head',
  'wave10c-rewind-deltanet',
  'wave11a-eagle-q08',
  'wave14a-gpuresident-spec',
  'wave14a-compact-tokenizer',
  'demo-security-hardware',
  'mtp-native',
  'portable-wgsl-tier',
  'universal-gguf-small-models',
  'ggml-gemm-bias-qwen35',
  'q1-0-bonsai',
  'bonsai2-ternary',
  'live-lora-hotswap',
  'universal-quants',
  'ptq1-repack',
  'device-floor',
  'lora-fused',
  'wave2a-hmagic',
  'gguf-mtp-bonsai4b',
  'opfs-prefix',
  'generatemany-gguf',
  'v040-wave2',
  'lfm3',
  'any-gpu-resilience',
  'fast-verify-mtp',
  'opfs-model-cache',
  'v054-mtp-prefix-exports',
  'script-aware-mtp',
  'prefix-mtp-first-token',
]);
const { Ajv2020, AjvDraft7 } = AJV_FREE.has(name) ? {} : loadAjv();
const ajvFactory = (schema) => {
  const draft7 = typeof schema === 'object' && schema && String(schema.$schema ?? '').includes('draft-0');
  const ajv = draft7 ? new AjvDraft7({ strict: false, allErrors: false, validateFormats: false })
    : new Ajv2020({ strict: false, allErrors: false, validateFormats: false });
  return ajv.compile(schema);
};
process.exitCode = await mod.main(args, ajvFactory);
