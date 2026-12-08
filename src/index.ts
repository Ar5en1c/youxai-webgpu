// SPDX-License-Identifier: Apache-2.0
//
// The package entry point. It re-exports two engines and adds no behaviour of its own:
//
//   Gemma4Mobile           Gemma 4 E2B (the original engine, unchanged API, still the default export).
//   loadDecoder and co.    the decoder engine for Llama style and hybrid models such as Qwen3.5-2B
//                          (Gated DeltaNet + attention), with two exact speculative drafters: Qwen3.5's native
//                          1-layer MTP head (drafter 'mtp', zero training) and the trained EAGL1 drafter.
//
// Everything below comes from the module that owns it (./engine and ./decoder). The decoder surface is also
// importable on its own as `youxai-webgpu/decoder`.

export {
  Gemma4Mobile,
  Gemma4Mobile as default,
  DEFAULT_MODEL_ID,
  resolveModelRoot,
} from './engine';

export type {
  Gemma4Message,
  Gemma4Progress,
  Gemma4RuntimeOptions,
  Gemma4LoadOptions,
  Gemma4GenerateOptions,
  Gemma4Chunk,
  Gemma4DeviceInfo,
} from './engine';

// Decoder engine (Qwen3.5-2B hybrid, Qwen3, Llama 3.2, Phi-4-mini, SmolLM3), the native MTP drafter and the EAGL1 drafter.
export * from './decoder';
