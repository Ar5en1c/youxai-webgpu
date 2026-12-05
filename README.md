# YouxAI WebGPU (by YouxAI Labs)

A zero-dependency speculative WebGPU inference runtime for running quantized language models directly inside the browser. No server, no WASM runtime, no ONNX. It fetches quantized weights, caches them in IndexedDB, and runs every kernel in plain WGSL compute shaders.

Supports **Qwen3.5-2B** (hybrid Gated DeltaNet + attention with GPU-resident speculative decoding, hitting **103.16 tok/s** on Apple M1 Chrome) and **Gemma 4 E2B** (formerly published as `gemma4-webgpu-engine`).

**Status: alpha.** Measured against transformers references with 720/720 exact live WebGPU runs (0 token mismatches). Not yet published as an npm package; APIs will evolve.

## Interactive Demo & Speculative Decoding

Try the **[YouxAI Labs Draft Race Demo](https://ar5en1c.github.io/youxai-webgpu/demo/)** to watch plain greedy decode race against GPU-resident speculative decoding (25.9 MiB `EAGL1` drafter + rewindable Gated DeltaNet) and verify token-for-token parity via SHA-256. Without WebGPU it plays the recorded Apple M1 receipt and lets you export a `1200x675` PNG benchmark card.

The decoder in `src/decoder` targets Llama-style and hybrid models such as Qwen3.5-2B, which mixes attention layers with Gated DeltaNet layers. Speculative decoding on a hybrid model needs a way to undo rejected draft tokens in the DeltaNet state, which is a running sum. This runtime leaves the live state untouched during a verify pass, writes candidate states to an 18.9 MB side buffer, and on a partial accept replays only the accepted tokens from a 4.7 MB projection buffer (0.71 ms to commit a full accept, 1.01 to 1.41 ms to replay a partial one on Apple M1).

### GPU-resident rounds

The drafter loop can now stay on the GPU. Draft, verify, accept and the DeltaNet commit or replay run as B rounds per submit with one readback per batch, and with depth 2 the next batch is queued before the current one is read. It is off by default:

```ts
engine.generate(messages, { drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 });
```

Measured on an Apple M1 in Chrome 158 (AC power) with the 25.93 MiB `qwen35-2b-eagle-w12a-v8k.eagl1` drafter at K=2, 6 prompts, 2 reps each, all in one session:

| prompt | plain tok/s | drafter, host loop | drafter, GPU-resident | speedup over plain |
|---|---:|---:|---:|---:|
| json_autofill | 53.30 | 83.94 | 103.16 | 1.94x |
| cold_math | 53.73 | 81.09 | 100.39 | 1.87x |
| code_edit | 53.23 | 70.77 | 88.36 | 1.66x |
| cover_letter | 53.57 | 66.43 | 81.82 | 1.53x |
| essay | 53.45 | 55.98 | 70.28 | 1.31x |
| cold_general | 53.61 | 56.03 | 67.91 | 1.27x |
| mean | 53.48 | 69.04 | 85.32 | 1.60x |

That is +23.6% over the host loop in the same session. An earlier receipt had the host loop at 79.20 tok/s mean (97.47 on json_autofill), which would make the gain +7.7%. That number did not reproduce: six later host loop runs landed between 69.0 and 73.6. Treat +7.7% as the floor.

The first version used `dispatchWorkgroupsIndirect` for the gated commit, replay and attention grids. It was exact but cost about 7 ms more per round, because Chrome validates every indirect dispatch. The shipped version uses plain dispatches gated by uniform flags.

Every recorded live run so far matched plain greedy decoding token for token: 720 of 720 across five rounds of M1 tests, 0 mismatches. Six prompts on one machine is a small sample, and your speedup depends on the text. Details and receipts: [docs/GPU_RESIDENT_SPECULATION.md](docs/GPU_RESIDENT_SPECULATION.md).

The mean is still short of 100 tok/s. A per-kernel profile puts 92% of each round in the K+1 verify pass, and the two biggest pieces are the FFN gate and up GEMV (about 6.4 ms) and the int8 FFN down GEMV (about 5.9 ms). Both already stream weights at about 53 GB/s on a 68.25 GB/s chip. See [docs/VERIFY_BOTTLENECK_PROFILE.md](docs/VERIFY_BOTTLENECK_PROFILE.md).

### A 1.79 MB tokenizer

The 64K trimmed model still shipped the full 248K `tokenizer.json`. `scripts/compact-tokenizer-bpe-closure.py` keeps the kept tokens plus the 3,553 merge-tree ancestors BPE needs to build them, and drops everything else. The file goes from 12,807,982 to 1,793,290 bytes (11.01 MB smaller). Ids stay the same on 206 of 206 audit prompts that the old file encodes without a byte fallback, all 451 prompts round-trip, and prompts come out 7.51% shorter because dropped words now stop at kept subwords instead of single bytes. `scripts/verify-compact-tokenizer.mjs` checks a compacted file against the original.

The drafter only works this well because it was trained on the hidden states of the 4-bit weights the engine actually runs. On CPU, bf16 vs fp32 hidden states agree at 0.9997 cosine and 98.81% argmax, while the 4-bit engine weights vs fp32 drop to 0.8667 cosine and 75.99% argmax. The same check on Gemma 4 E2B gives 0.9008 cosine for plain 4-bit and 0.4896 for Google's QAT mobile checkpoint. A Gemma drafter trained this way raised offline tau at K=4 from 1.252 to 2.048, but it does not speed Gemma up yet: the Gemma verify pass costs about 2x to 3.5x a plain step, so wall clock went down to 0.39x to 0.80x. All of it, with scripts and receipts, is in [research/quant-drift](research/quant-drift/README.md).

Prior art: rolling back linear-attention state by replaying saved inputs is known datacenter work in 2026, see ReplaySSM (arXiv:2610.13778), SpecLA (arXiv:2607.16673), HybridSpec (arXiv:2611.04055) and TreeWY (arXiv:2608.20961). This repo is a browser WebGPU version of that pattern. It is not the first rewindable DeltaNet.

| what | where |
|---|---|
| decoder engine, DeltaNet kernels, rewind | `src/decoder/`, `src/decoder/kernels/deltanet.ts` |
| EAGL1 format and WGSL drafter | `src/neuralDraft.ts`, `src/draft.ts` |
| weight export and vocabulary trim | `tools/export_g32.py`, `scripts/*.py`, see [tools/README.md](tools/README.md) |
| drift reproducer and drafter training | `research/quant-drift/` |
| model cards for the drafter files | `docs/hf-cards/` |
| GPU-resident speculation | `src/decoder/kernels/specResident.ts`, `docs/GPU_RESIDENT_SPECULATION.md` |
| tokenizer compaction | `scripts/compact-tokenizer-bpe-closure.py`, `scripts/verify-compact-tokenizer.mjs` |
| offline tests (no GPU, no weights) | `npm test` |

Drafter files (to be hosted on Hugging Face, not in git):

| file | bytes | SHA-256 |
|---|---:|---|
| `qwen35-2b-eagle-w12a-v8k.eagl1` | 27,190,992 | `81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3` |
| `gemma4-e2b-eagle-w13b-v8k.eagl1` | 22,171,328 | `db684b5ff2c3ade37d987a1823946822f38df39695cc286a5674ee3c96becf25` |

## Why it exists

It was written to replace a vendored third-party engine in a product that promises nothing leaves
the machine. That promise is only worth what the code behind it is worth, so the engine was written
from scratch, from Google's published architecture rather than from anyone else's implementation.
See [NOTICE](NOTICE).

## Where it stands

Speed figures published here earlier have been withdrawn, and a new measurement is not published
yet. The bench page in this repo measures your own hardware.

One optimization in the engine comes from the model's structure. Gemma 4 E2B computes its KV cache
in 15 of its 35 layers and the other 20 only consume it, so during prefill every position except the
last needs only the producer half, and the engine skips the rest. The generated tokens do not change.
The time this saves has not been measured on the current build.

This optimization is not new: vLLM and onnxruntime both ship a version of it.

## Requirements

- WebGPU with the `shader-f16` feature. Chrome 121+ or Edge on Windows and macOS; Safari 26+.
- **A `maxBufferSize` of 128 MiB or more**, which is the WebGPU specification floor, so every
  conformant adapter qualifies. The per layer embedding table is 1,174,405,120 bytes and no adapter
  holds that in one buffer: iOS grants exactly 1 GiB and the specification default is 256 MiB. The
  engine splits the table by vocabulary row and gathers once per slice, so the table's size stops
  being a limit on which devices can run it (`tableSplit.ts`). At iOS's 1 GiB that is two slices and
  one extra dispatch per gather. Adapters with room for the whole table allocate it whole and run
  the plan they always ran.
- About **2 GB** of download on first run, cached afterwards, and roughly 3 GB of free memory.

## Current engine snapshot

The engine is synced from the private Purrview repository. The exact revision is recorded in
[engine-source.json](engine-source.json) and included in copied benchmark results. This update
includes the latest projection batching, exact integer splits, and device profile tuning.
Blackwell-specific settings remain confined to that profile; Mac hardware uses its Apple profile.

On the RTX 5070, the latest eight-prompt runs measured 296.5 to 296.95 tokens/sec against
272.75 to 273.25 in matching controls, with identical generated IDs. Those numbers use the
Purrview benchmark setup, not this page's three-prompt test.

## Try it

Open the [live benchmark](https://ar5en1c.github.io/gemma4-webgpu-engine/) on your Mac, choose
**Profile this device**, then **Run benchmark**. Keep the page in front until it finishes and use
**Copy result JSON** to save the build, GPU details, generated text, and timings. If the page
reports an older cached build, use its **Load the current build** link.

The bench page profiles your GPU first, with no download, and only fetches weights if you ask it to.

```bash
npm install
npm run dev
```

## Use it

```ts
import { Gemma4Mobile } from 'gemma4-webgpu-engine';

const engine = await Gemma4Mobile.load(null, {
  onProgress: (p) => console.log(p.loaded, p.total),
});

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain cache invalidation in two sentences.' }],
  { maxNewTokens: 128 },
)) {
  process.stdout.write(chunk.delta);
}
```

`load(null, ...)` uses `google/gemma-4-E2B-it-qat-mobile-transformers`. Pass a repo id, or a URL, to
point it somewhere else.

## How it is built

TypeScript and WGSL source under `src/`, with no runtime dependencies. The notes below are about the Gemma engine.

- `plan.ts` builds a forward pass as a list of dispatches before anything touches the GPU, which is
  what makes the prefill exit a scheduling change rather than a kernel change.
- `kernels/` holds the WGSL. Every reduction kernel exists in a subgroup and a workgroup form, and
  the engine proves the subgroup path with a known answer self test at load rather than trusting
  the adapter's feature list.
- `quant.ts` and `safetensors.ts` read Google's `wNa8o8` mobile quantization directly, including
  the static activation scales, with ranged fetches so nothing downloads twice.

## Provenance

Written as an independent implementation from Google's published Gemma 4 architecture and config
files, the safetensors format, the Hugging Face `transformers` reference (Apache-2.0), and this
project's own measurement record. It was written without copying code from any other inference
engine.

## Licence

Apache-2.0, see [LICENSE](LICENSE). The Gemma 4 weights are Google's and are also Apache-2.0, with
no acceptance gate, so this page fetches them directly.
