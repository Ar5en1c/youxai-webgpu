# YouxAI WebGPU (by YouxAI Labs)

A zero-dependency WebGPU inference runtime that runs quantized language models inside the browser. There's no server, no WASM runtime and no ONNX. It fetches 4-bit weights, caches them in IndexedDB and runs every kernel as a plain WGSL compute shader.

It runs Qwen3.5-2B (hybrid Gated DeltaNet + attention, with an exact EAGL1 speculative drafter) and Gemma 4 E2B (first published as `gemma4-webgpu-engine`).

Status: alpha. With the drafter on ("Turbo"), every output is SHA-256 exact against plain greedy decode in the same browser: 12 of 12 pairs in the shootout below, 0 mismatches. It isn't on npm yet and the API will change.

## Same-session engine shootout (Apple M1, Chrome 158)

Qwen3.5-2B on three browser engines, each with its own 4-bit build, in one session on one Apple M1 (macOS 27.0.1, Chrome 158.0.8127.108, AC power). The four prompts from the demo page were rendered to the same chat template string for every engine and checked byte for byte. Greedy decode, 3 rounds per engine, a fresh Chrome profile per round, alternating order. Weights came from a local server, so no number includes network time.

YouxAI runs the zero-LoRA clean base export `qwen3.5-2b-g32-d8-v140k-broad` (GPTQ 4-bit g32 on a broad public corpus, int8 `down_proj`, 140,189 of 248,320 vocabulary rows) with the `qwen35-2b-eagle-w12a-v8k.eagl1` drafter at K=2, GPU-resident 2x2.

| engine | JSON | Math | Code | Prose | mean tok/s | vs Transformers.js | vs WebLLM | TTFT | Chrome RAM peak | runtime JS + WASM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YouxAI WebGPU Turbo (EAGL1) | 86.21 | 84.80 | 78.65 | 54.52 | **76.05** | 3.24x | 5.26x | 226 ms | 2.45 GB | 253 KB |
| YouxAI WebGPU plain | 47.28 | 47.91 | 47.83 | 47.82 | **47.71** | 2.03x | 3.30x | 228 ms | 2.45 GB | 253 KB |
| Transformers.js 4.3.2 (q4f16) | 23.48 | 23.16 | 23.51 | 23.67 | **23.46** | 1.00x | 1.62x | 352 ms | 5.53 GB | 27.6 MB |
| WebLLM 0.2.89 (q4f16_1) | 14.44 | 14.31 | 14.70 | 14.42 | **14.47** | 0.62x | 1.00x | 451 ms | 3.62 GB | 13.5 MB |

Read the two YouxAI rows separately:

- Plain vs plain is the engine comparison: 2.03x Transformers.js and 3.30x WebLLM, with no drafter anywhere.
- Turbo vs plain adds the EAGL1 drafter, which the other two engines don't run here: 1.59x over YouxAI plain, 3.24x Transformers.js, 5.26x WebLLM. The gain depends on the text. It's 1.82x on JSON and 1.14x on prose.

Output checks on the same runs (each engine's greedy output was identical across all 3 rounds):

| check | YouxAI | Transformers.js | WebLLM |
|---|---|---|---|
| JSON: 4 people extracted exactly | 4/4 | 4/4 | 4/4 |
| Code: refactor matches the original on 7 inputs | 7/7 | 7/7 | 3/7 |

The code check strips TypeScript with esbuild and runs the refactored function on 7 inputs against the original. The older Wave 14E scorer only strips `: any`, so it scores YouxAI's `): string | null {` answer 0/7; both numbers are in the receipt. Math stops at the 200 token cap before the final sum on every engine.

Some caveats. Each engine runs a different 4-bit build, so outputs differ. YouxAI keeps 140,189 of Qwen3.5's 248,320 tokens (English, code and Latin script) while the others use the full vocabulary. A smaller vocabulary makes the output layer cheaper, so the trim accounts for some of the gap, and this run didn't measure how much. Memory is the Chrome process footprint, not GPU memory. One Mac, four prompts.

Receipt: [`demo/public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json`](demo/public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json).

## Hardware support

The hybrid Qwen3.5 kernels (the DeltaNet recurrence and the head_dim 256 attention) need WebGPU subgroups that are exactly 32 lanes wide, and the engine checks that with a known answer test at load. Today that means Apple Silicon (Metal) or an NVIDIA GPU in desktop Chrome or Edge. Intel GPUs, 64-wide AMD GPUs, Safari and iOS aren't supported for Qwen3.5 yet. The demo says so before it downloads anything.

Gemma 4 E2B has subgroup and workgroup versions of every reduction kernel, so it runs on a wider set of adapters (see Requirements below).

## Demo

The [YouxAI Labs playground](https://ar5en1c.github.io/youxai-webgpu/demo/) opens with a 10 second, 0 MB GPU test that works in any WebGPU browser (no subgroups or `shader-f16` required). On supported GPUs it also runs a local Qwen3.5-2B chat and races plain greedy decode against Turbo, checking token-for-token parity with SHA-256 and generating a 2x shareable receipt card. Without a 32-lane subgroup GPU it still runs the 10 second probe and shows the recorded Apple M1 shootout and receipts.

First load is about 1.13 GB, cached in IndexedDB afterwards:

| file | bytes |
|---|---:|
| `model.safetensors` (`qwen3.5-2b-g32-d8-v140k-broad`) | 1,086,869,400 (1.09 GB) |
| `tokenizer.json`, full | 12,807,982 (12.8 MB) |
| `tokenizer.compact.json`, 140K list | 3,948,245 (3.95 MB) |
| `qwen35-2b-eagle-w12a-v8k.eagl1` drafter | 27,190,992 (27.2 MB) |

The engine reads `tokenizer.json`; the compact file is exact on the 140K list and can ship under that name.

## How rewind works

The decoder in `src/decoder` targets Llama style and hybrid models such as Qwen3.5-2B, which mixes attention layers with Gated DeltaNet layers. Speculative decoding on a hybrid model needs a way to undo rejected draft tokens in the DeltaNet state, which is a running sum. This runtime leaves the live state untouched during a verify pass, writes candidate states to an 18.9 MB side buffer, and on a partial accept replays only the accepted tokens from a 4.7 MB projection buffer (0.71 ms to commit a full accept, 1.01 to 1.41 ms to replay a partial one on Apple M1).

Prior art: rolling back linear-attention state by replaying saved inputs is known datacenter work in 2026, see ReplaySSM (arXiv:2610.13778), SpecLA (arXiv:2607.16673), HybridSpec (arXiv:2611.04055) and TreeWY (arXiv:2608.20961). This repo is a browser WebGPU version of that pattern. It is not the first rewindable DeltaNet.

### GPU-resident rounds

The drafter loop can stay on the GPU. Draft, verify, accept and the DeltaNet commit or replay run as B rounds per submit with one readback per batch, and with depth 2 the next batch is queued before the current one is read. It's off by default:

```ts
engine.generate(messages, { drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 });
```

On the earlier 64K vocabulary weights it was +23.6% over the host loop in the same session, and every recorded M1 run with those weights (720 of 720) matched plain greedy decode token for token. The first version used `dispatchWorkgroupsIndirect` for the gated commit, replay and attention grids. It was exact but cost about 7 ms more per round, because Chrome validates every indirect dispatch. The shipped version uses plain dispatches gated by uniform flags. Details and receipts: [docs/GPU_RESIDENT_SPECULATION.md](docs/GPU_RESIDENT_SPECULATION.md).

A per-kernel profile puts 92% of each round in the K+1 verify pass. The two biggest pieces are the FFN gate and up GEMV (about 6.4 ms) and the int8 FFN down GEMV (about 5.9 ms), and both already stream weights at about 53 GB/s on a 68.25 GB/s chip. See [docs/VERIFY_BOTTLENECK_PROFILE.md](docs/VERIFY_BOTTLENECK_PROFILE.md).

### Compact tokenizer

A trimmed model doesn't need the full 248K `tokenizer.json`. `scripts/compact-tokenizer-bpe-closure.py` keeps the kept tokens plus the merge-tree ancestors BPE needs to build them, and drops everything else. For the 140K list the file goes from 12,807,982 to 3,948,245 bytes, and `scripts/verify-compact-tokenizer.mjs` found 0 mismatches against the original (140,189 of 140,189 ids decode, 451 of 451 prompts round-trip).

### Why the drafter was retrained on 4-bit features

The drafter only works this well because it was trained on the hidden states of the 4-bit weights the engine actually runs. On CPU, bf16 vs fp32 hidden states agree at 0.9997 cosine and 98.81% argmax, while the 4-bit engine weights vs fp32 drop to 0.8667 cosine and 75.99% argmax. The same check on Gemma 4 E2B gives 0.9008 cosine for plain 4-bit and 0.4896 for Google's QAT mobile checkpoint. A Gemma drafter trained this way raised offline tau at K=4 from 1.252 to 2.048, but it doesn't speed Gemma up yet: the Gemma verify pass costs about 2x to 3.5x a plain step, so wall clock went down to 0.39x to 0.80x. Scripts and receipts are in [research/quant-drift](research/quant-drift/README.md).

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

Model files (to be hosted on Hugging Face, not in git):

| file | bytes | SHA-256 |
|---|---:|---|
| `qwen3.5-2b-g32-d8-v140k-broad/model.safetensors` | 1,086,869,400 | `b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535` |
| `qwen35-2b-eagle-w12a-v8k.eagl1` | 27,190,992 | `81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3` |
| `gemma4-e2b-eagle-w13b-v8k.eagl1` | 22,171,328 | `db684b5ff2c3ade37d987a1823946822f38df39695cc286a5674ee3c96becf25` |

## Use it

Qwen3.5-2B with the drafter:

```ts
import { loadDecoder, decodeEagleModel } from 'youxai-webgpu';

const engine = await loadDecoder('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main', { maxContext: 4096 });
const drafter = new Uint8Array(await (await fetch('/qwen35-2b-eagle-w12a-v8k.eagl1')).arrayBuffer());
engine.attachEagle(decodeEagleModel(drafter), { initialK: 2, minK: 2, maxK: 2 });
await engine.warmup();

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain cache invalidation in two sentences.' }],
  { maxNewTokens: 128, drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 },
)) {
  console.log(chunk.text);
}
```

The Hugging Face repo above isn't uploaded yet; until it is, point `loadDecoder` at a local copy of the weight folder. The decoder API is also importable on its own from `youxai-webgpu/decoder`.

Gemma 4 E2B:

```ts
import { Gemma4Mobile } from 'youxai-webgpu';

const engine = await Gemma4Mobile.load(null, {
  onProgress: (p) => console.log(p.loaded, p.total),
});

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain cache invalidation in two sentences.' }],
  { maxNewTokens: 128 },
)) {
  console.log(chunk.delta);
}
```

`load(null, ...)` uses `google/gemma-4-E2B-it-qat-mobile-transformers`. Pass a repo id, or a URL, to point it somewhere else.

## Gemma 4 E2B notes

Gemma speed figures published here earlier have been withdrawn, and a new measurement isn't published yet. The bench page measures your own hardware: open the [bench page](https://ar5en1c.github.io/youxai-webgpu/), choose **Profile this device**, then **Run benchmark**, and use **Copy result JSON** to save the build, GPU details, generated text and timings. It profiles your GPU first, with no download, and only fetches weights if you ask it to.

```bash
npm install
npm run dev
```

One optimization comes from the model's structure. Gemma 4 E2B computes its KV cache in 15 of its 35 layers and the other 20 only consume it, so during prefill every position except the last needs only the producer half, and the engine skips the rest. The generated tokens don't change. The time this saves hasn't been measured on the current build. vLLM and onnxruntime both ship a version of it.

The Gemma engine was first written inside a private product repository. The source revision it was synced from is recorded in [engine-source.json](engine-source.json).

## Requirements

Qwen3.5-2B: WebGPU with `shader-f16` and 32-lane subgroups (see Hardware support), about 1.13 GB of download on first run, and about 1.2 GB of GPU memory.

Gemma 4 E2B:

- WebGPU with the `shader-f16` feature. Chrome 121+ or Edge on Windows and macOS; Safari 26+.
- A `maxBufferSize` of 128 MiB or more, which is the WebGPU specification floor, so every conformant adapter qualifies. The per layer embedding table is 1,174,405,120 bytes and no adapter holds that in one buffer: iOS grants exactly 1 GiB and the specification default is 256 MiB. The engine splits the table by vocabulary row and gathers once per slice, so the table's size stops being a limit on which devices can run it (`tableSplit.ts`). At iOS's 1 GiB that is two slices and one extra dispatch per gather. Adapters with room for the whole table allocate it whole and run the plan they always ran.
- About 2 GB of download on first run, cached afterwards, and roughly 3 GB of free memory.

## How it is built

TypeScript and WGSL source under `src/`, with no runtime dependencies. The notes below are about the Gemma engine.

- `plan.ts` builds a forward pass as a list of dispatches before anything touches the GPU, which is what makes the prefill exit a scheduling change rather than a kernel change.
- `kernels/` holds the WGSL. Every reduction kernel exists in a subgroup and a workgroup form, and the engine proves the subgroup path with a known answer self test at load rather than trusting the adapter's feature list.
- `quant.ts` and `safetensors.ts` read Google's `wNa8o8` mobile quantization directly, including the static activation scales, with ranged fetches so nothing downloads twice.

## Why it exists

It was written to replace a vendored third-party engine in a product that promises nothing leaves the machine. That promise is only worth what the code behind it is worth, so the engine was written from scratch, from the published model architectures rather than from anyone else's implementation. See [NOTICE](NOTICE).

## Provenance

Written as an independent implementation from the published Gemma 4 and Qwen3.5 architectures and config files, the safetensors format, the Hugging Face `transformers` reference (Apache-2.0), and this project's own measurement record. It was written without copying code from any other inference engine.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The Gemma 4 and Qwen3.5 weights are not in this repository; both are released under Apache-2.0 by their authors.
