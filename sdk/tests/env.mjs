// SPDX-License-Identifier: Apache-2.0
// Where the SDK tests find their inputs. Everything defaults to this repo; each path can be moved
// with an environment variable.
//   GEMMA_WEIGHTS    Gemma 4 E2B files (config.json, tokenizer.json, tokenizer_config.json,
//                    model.safetensors). Default <repo>/weights/gemma-4-E2B-it.
//   DECODER_WEIGHTS  a purrview-g32 export (tools/export_g32.py). Default <repo>/weights/qwen3-1.7b-g32-rtn.
//   DECODER_SRC      decoder engine source for the reference ids. Default <repo>/src/decoder.
//   AJV_PATH         an Ajv 8 install. Default: `ajv` from this repo's node_modules (devDependency).
//   PLAYWRIGHT_MODULE  Playwright's index.mjs. Default: `playwright` from this repo's node_modules.
//   PROMPTS_FILE     public prompts. Default <repo>/bench/prompts-public.json.
import { createRequire } from 'node:module';
import path from 'node:path';

export const repo = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');
const requireHere = createRequire(path.join(repo, 'package.json'));

export const gemmaWeights = path.resolve(process.env.GEMMA_WEIGHTS ?? process.env.WEIGHTS_DIR ?? path.join(repo, 'weights/gemma-4-E2B-it'));
export const decoderWeights = path.resolve(process.env.DECODER_WEIGHTS ?? path.join(repo, 'weights/qwen3-1.7b-g32-rtn'));
export const decoderSrc = path.resolve(process.env.DECODER_SRC ?? path.join(repo, 'src/decoder'));
export const promptsFile = path.resolve(process.env.PROMPTS_FILE ?? path.join(repo, 'bench/prompts-public.json'));

/** The Ajv install's directory. */
export function ajvDir() {
  if (process.env.AJV_PATH) return path.resolve(process.env.AJV_PATH);
  try {
    return path.dirname(requireHere.resolve('ajv/package.json'));
  } catch {
    throw Error('the SDK tests need Ajv 8: run `npm install` (it is a devDependency) or set AJV_PATH');
  }
}

/** Ajv 2020 and draft-07 constructors. */
export function loadAjv() {
  const dir = ajvDir();
  const req = createRequire(path.join(dir, 'package.json'));
  return { Ajv2020: req(path.join(dir, 'dist/2020.js')).default, AjvDraft7: req(path.join(dir, 'dist/ajv.js')).default };
}

/** Playwright's ESM entry as a path. */
export function playwrightEntry() {
  if (process.env.PLAYWRIGHT_MODULE) return path.resolve(process.env.PLAYWRIGHT_MODULE);
  try {
    return path.join(path.dirname(requireHere.resolve('playwright/package.json')), 'index.mjs');
  } catch {
    throw Error('the GPU tests need Playwright: run `npm install` (it is a devDependency) or set PLAYWRIGHT_MODULE');
  }
}
