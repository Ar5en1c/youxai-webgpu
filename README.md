# YouxAI WebGPU (by YouxAI Labs)

A zero-dependency WebGPU inference runtime that runs quantized language models inside the browser. There's no server, no WASM runtime and no ONNX. It fetches 4-bit weights, caches them in IndexedDB and runs every kernel as a plain WGSL compute shader.

It runs Qwen3.5-2B (hybrid Gated DeltaNet + attention) with two exact speculative drafters, Qwen3.5's own 1-layer MTP head (the default, no training) and our trained EAGL1 drafter, and Gemma 4 E2B (first published as `gemma4-webgpu-engine`).

Status: alpha. With the drafter on ("Turbo"), every output is SHA-256 exact against plain greedy decode in the same browser: 12 of 12 pairs with the MTP head and 12 of 12 with EAGL1 in the runs below, 0 mismatches. Published on npm as `youxai-webgpu`. This tree is `v0.4.0`. The API will change.

Most of the engine and demo code was written with Claude Code, which also ran many of the benchmark jobs. Kuldeep Singh designed the architecture, the experiments and the checks, and verified every receipt.

## What's new in v0.4.0

v0.4.0 adds three things to the GGUF path: a prompt prefix you can keep in the browser and restore in about a tenth of a second, one call that runs many questions against that prefix, and a 67.9 MB file that gives the 949.5 MB `PTQ1_0` trunk its MTP drafter. Every number is copied from a committed receipt, all on an Apple M1 in Chrome 159 with `llama-server` stopped. Speed ratios are medians of paired rounds interleaved in one page. Nothing was tested on RTX, Intel or AMD hardware.

### 1. Persistent prefix state in OPFS

`engine.exportPrefix(ids)` writes a prefilled prefix (attention K and V rows, DeltaNet state, conv ring) to a versioned blob. `savePrefixToOpfs` keeps it in the browser's private file system, and `importPrefix` restores it into a fresh engine.

```ts
const blob = await engine.exportPrefix(prefixIds);
await savePrefixToOpfs('resume-job', blob);
// next visit
await engine.importPrefix(await loadPrefixFromOpfs('resume-job'));
```

On the 4B `PTQ1_0`, a 1,401 token prefix imports in 117.5 ms. A cold prefill of the same tokens takes 10,844.1 ms, so the import is 92.29x faster. The blob is 98.605 MB. After export, OPFS and import into a fresh engine, the first 64 tokens match a cold prefill by SHA-256 on 12 of 12 prompts. The blob refuses to load when it is tampered with or truncated, or when the model, tier or adapter differs. All 9 of those guard cases were refused with the right error code. Receipt: [`V040_OPFS_PREFIX_AND_GENERATEMANY_RECEIPT.md`](V040_OPFS_PREFIX_AND_GENERATEMANY_RECEIPT.md).

### 2. `generateMany` and `generateFields`

`generateMany(prefix, streams)` forks N streams from one prefix and decodes them in one batched pass per step. The suffixes of all streams that share an adapter go through a single prefill pass. Each stream can name its own LoRA adapter, so one trunk pass can serve `Base + Apply + DOM-PI` together.

| N = 8, 64 tokens each | Sequential tok/s | `generateMany` speedup |
|---|---:|---:|
| Ternary-Bonsai-2-2B `Q2_0` | 66.17 | 2.020x |
| Ternary-Bonsai-2-4B `PTQ1_0` | 32.18 | 1.871x |

Every stream was SHA-256 equal to its solo run at N = 2, 4 and 8, in every round, with ragged suffixes of 29 down to 2 tokens too. The mixed `Base + Apply + DOM-PI` batch matched its three solo runs 3 of 3 in all 5 rounds, and the three adapters gave three different outputs. The 4B result sits at the low end of my 1.85x to 2.1x target (rounds 1.845 to 1.884).

`generateFields(context, fields)` builds on this with one short stream per JSON field, typed parsing and validation. With the Apply adapter on the 4B, reading the prefix from OPFS, importing it and generating six fields took 2,252.4 ms end to end (median). The JSON was valid and 6 of 6 field streams matched their solo runs. Receipt: [`V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md`](V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md).

### 3. Standalone `Q4_0` MTP side-load

The 949.5 MB `Ternary-Bonsai-2-4B-PTQ1_0.gguf` has no MTP layer of its own. `tools/extract_mtp.py` copies the MTP layer out of the MTP GGUF and writes it as a small side-load file, and `ggufMtpSource` attaches it.

```ts
const engine = await loadGguf(trunkUrl, { maxContext: 2048, ggufMtpSource: sideLoadUrl });
```

The `Q4_0` side-load is 67.9 MB, so trunk plus side-load is 1.017 GB. Over the 12 prompt suite it decoded at 49.31 tok/s against 37.61 with drafting off, a median paired speedup of 1.318, and every output was SHA-256 equal to the plain trunk. At `deviceLimits: 'floor'` it was exact on 4 of 4 prompts and ran 1.317 paired. The `Q8_0` side-load (128.2 MB) gave 1.286. `Q4_0` accepted a little less per pass (0.845 against 0.854, lower on 2 of 12 prompts) and still came out ahead, because it reads 60.3 MB less per draft step. On the portable tiers `drafter: 'mtp'` decodes plain. Receipt: [`V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md`](V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md).

## What's new in v0.3.0

v0.3.0 makes the GGUF path faster, smaller to load and able to run on the WebGPU 1.0 default limits. Every number is copied from a committed receipt, all on an Apple M1 in Chrome 159 with `llama-server` stopped, and nothing was tested on Intel or AMD hardware.

### 1. Word-fold multi-column kernels (Lane 47C, `hmagic`)

A multi-column kernel for `Q2_0`, `PQ2_0` and `PTQ1_0` decodes four 2-bit codes per u32 and runs 1 to 16 columns on the fast tier. Column 0 is bit identical at every column count, and 12 of 12 prompts still match llama.cpp on all three tiers. Interleaved in one page against v0.2.0:

| Model | Before tok/s | After tok/s | Gain | C = 8 verify pass, plain steps |
|---|---:|---:|---:|---:|
| Ternary-Bonsai-2-2B `Q2_0` | 55.36 | 73.83 | +33.3% | 21.55 to 4.28 |
| Ternary-Bonsai-2-4B `PTQ1_0` | 27.77 | 37.62 | +35.5% | 23.78 to 4.62 |

The first prompt lookup request now times verify passes on the real layers, so drafting switches off when a 2 column verify pass costs more than 1.5 plain steps. A 32x64 GEMM tile serves prefill chunks of up to 32 tokens. Prompt lookup with 3 drafts runs 1.33x plain on the 2B typo fix prompt and 1.43x on the 4B RAG prompt. Caveat: draft 7 ended up to 2.3% slower than plain on three of eight rows, because of probing passes. Receipt: [`WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md`](WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md).

### 2. 256 token prefill chunks

`GGML_PREFILL_CHUNK` went from 64 to 256. Cold TTFT for a 1,630 token prompt fell 32.5% on the 4B and 15.8% on the 2B (paired medians 0.6753 and 0.8423), with 12 of 12 llama.cpp parity at both sizes. The per chunk staging buffers are now destroyed after each submit. A fused LoRA epilogue was built in the same lane and bit exact, but it didn't beat the two pass path on M1, so it isn't used. Receipt: [`LANE_B_LORA_FUSED_RECEIPT.md`](LANE_B_LORA_FUSED_RECEIPT.md).

### 3. `PTQ1_0`, more GGML types and the 9B

`PTQ1_0` loads through a lossless repack into the `PQ2_0` GPU block. The 4B file is 949.5 MB (under 1 GB) and the 2B file is 429.2 MB. All 201 repacked tensors of the 4B are SHA-256 identical to its `PQ2_0` twin, and tokens and logits are equal on all three tiers. `TQ1_0`, `TQ2_0`, `Q2_K`, `Q4_1`, `Q5_1`, `IQ4_NL` and `Q3_K` also load. Their CPU dequantizers match `gguf-py` bit for bit on 10,000 random blocks each. `Q3_K` stays experimental: Qwen3-1.7B Q3_K_M matched llama.cpp on 11 of 12 prompts on two tiers because of a near tie at token 25. Receipt: [`LANE_C_PTQ1_KQUANTS_RECEIPT.md`](LANE_C_PTQ1_KQUANTS_RECEIPT.md).

A 4096 wide Walsh-Hadamard transform lets `Ternary-Bonsai-2-9B-PTQ1_0` (1,997.5 MB) run in Chrome at 21.48 tok/s, and 21.44 tok/s at the WebGPU 1.0 floor. Peak JS heap was 111.9 MiB during load, with 0 WASM calls and 0 device errors. I don't have a llama.cpp reference for the 9B, because no Homebrew llama.cpp build with `PTQ1_0` was available. Its checks are a coherent answer, the 4B repack identity and the kernel tests.

### 4. WebGPU 1.0 device floor and streaming loader

```ts
const engine = await loadGguf(url, { deviceLimits: 'floor' });
```

`deviceLimits: 'floor'` requests no limits, so the device gets the spec defaults: 128 MiB per storage binding, 256 MiB per buffer, 8 storage buffers and 16,384 B of workgroup memory. The embedding and output head split into whole row slices (3 slices on Llama-3.2-3B). All five tested models load and decode with 0 Dawn errors, where the v0.2.0 code logged 571 on the 2B `Q2_0`. Across 15,241 WGSL builds the `device-floor` test measures at most 8 storage buffers and 15,616 B of workgroup memory.

Weights now stream through a 16 MiB scratch. Peak JS heap during `loadGguf` fell from 1,063.3 MB to 154.5 MB on the 2B and from 864.4 MB to 137.2 MB on the 4B. I missed my 80 MB target. The header parse and the tokenizer build account for the rest. Caveat: at the floor, greedy tokens match on every model but raw logits differ on three of the five, because 16,384 B of workgroup memory makes attention pick a smaller key block. With the adapter's workgroup size put back, every hash matches. Receipt: [`LANE_A_DEVICE_FLOOR_STREAMING_RECEIPT.md`](LANE_A_DEVICE_FLOOR_STREAMING_RECEIPT.md).

### 5. Dual adapter hot swap at the floor

One `deviceLimits: 'floor'` engine held the 949.5 MB 4B `PTQ1_0` trunk with two r32 adapters resident (Apply and DOM-PI). Every `setActiveLora` call took at most 0.30 ms across base, Apply and DOM-PI. Restoring the base gave the same token and raw logits SHA-256 as before the swaps, with 0 errors and 0 WASM calls. Decode runs 31.05 tok/s with an adapter against 37.38 for the base, since an active adapter still takes the two pass path. Receipt: [`WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md`](WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md).

### 6. Native MTP drafting straight from the GGUF (Wave 2B)

`Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf` (prism-ml) stores Qwen3.5's own next token layer after the trunk: `blk.32`, plain `Q8_0`, 128,176,128 bytes. `loadGguf` now loads that layer and `drafter: 'mtp'` drafts with it. You don't need `attachMtp` or a second file. Its 426 trunk tensors are byte identical to the plain `PQ2_0` file, and with drafting off its tokens match the `PQ2_0` and `PTQ1_0` files on 12 of 12 prompts.

```ts
const engine = await loadGguf('https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf/resolve/main/Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf', { maxContext: 2048 });
for await (const chunk of engine.generate([{ role: 'user', content: 'Fill this form as JSON.' }], { drafter: 'mtp', maxNewTokens: 256 })) console.log(chunk.text);
```

An MPS Python job was running on the M1 the whole time, so every speed number is an in-page interleaved A/B. Over 12 prompts the median paired speedup was 1.345 (geometric mean 1.401), and every MTP output was SHA-256 equal to plain greedy. By category: math 1.766, prose 1.482, JSON 1.382, code 1.348, job application 1.248, RAG 1.200. The default drafts one token a round and 0.854 of those drafts land. The draft head reads the first 65,536 rows of the tied embedding, which keeps 95% to 97% of the full vocabulary head's acceptance.

It drafts at the WebGPU floor too: 1.183 median paired, with a 101.1 MB peak JS heap above base during the load. With the 10 module r32 Apply adapter mounted it ran 1.396, still exact. On the portable tiers `drafter: 'mtp'` falls back to plain decode: they have no multi-column verify kernel, so a verify pass there costs about what the draft saves. An acceptance gate turns drafting off for any adapter whose drafts stop landing, then re-probes every 8 requests. Receipt: [`WAVE2B_4B_MTP_RECEIPT.md`](WAVE2B_4B_MTP_RECEIPT.md).

## What's new in v0.2.0

v0.2.0 adds a direct GGUF path next to the Qwen3.5 g32 path from v0.1.0. Every number below is copied from a committed receipt, and each item lists what it doesn't show. Everything here ran on an Apple M1 in Chrome, plus one Windows RTX 5070 where noted. Nothing was tested on Intel or AMD hardware.

### 1. Direct GGUF v3 loader and tiled prefill GEMM

`Qwen3Engine.loadGguf` reads an unmodified `.gguf` from a URL (HTTP Range), a buffer or a `File`, with no WASM and no conversion step. Weight types: `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `F16`, `F32`. Architectures run live: Qwen3, Llama 3.2, SmolLM2, Qwen2 with attention bias, and Qwen3.5 hybrid DeltaNet. A tiled prefill GEMM cut the 141 token TTFT of Qwen3-0.6B from 1496 ms to 205 ms.

Same Apple M1, same Chrome session, 64 new greedy tokens, decode tok/s (ours is Q4_K_M, the rivals use their own q4f16 files):

| Model | YouxAI | WebLLM 0.2.89 | Transformers.js 4.3.2 |
|---|---:|---:|---:|
| Qwen3-0.6B | 102.4 | 52.8 | 34.5 |
| Llama-3.2-1B | 61.8 | 48.0 | 22.9 |
| SmolLM2-360M | 136.0 | 76.7 | 59.8 |
| Qwen3.5-0.8B | 73.3 | 21.3 | 40.9 |

That is 1.29x to 3.44x WebLLM and 1.79x to 2.97x Transformers.js. On an RTX 5070 (Windows 11, D3D12) Qwen3-0.6B decodes at 338.8 tok/s with a 60 ms TTFT on a 141 token prompt, and Qwen3.5-0.8B at 278.8 tok/s with 68 ms. Text matches llama.cpp Metal on 3 of 3 prompts for four of the five models (Qwen2.5-0.5B matches on 2 of 3, a 0.012 logprob near tie).

Caveats: the quants differ, so this isn't a quality comparison. WebLLM reaches the first token sooner on three of the four models. No real `IQ4_XS` model file was run, only kernel tests. Receipts: [`UNIVERSAL_GGUF_ENGINE_RECEIPT.md`](UNIVERSAL_GGUF_ENGINE_RECEIPT.md) and [`SMALL_MODEL_BENCHMARK_MATRIX.md`](SMALL_MODEL_BENCHMARK_MATRIX.md).

### 2. 1-bit Bonsai-8B (`GGML_TYPE_Q1_0`) and YaRN RoPE in pure WGSL

`Bonsai-8B` has 8.19B parameters in 1.16 GB and runs straight from its GGUF in Chrome with 0 WASM calls. The loader also gained llama.cpp's static YaRN rope scaling, which that file needs.

| Tier | Apple M1 tok/s | RTX 5070 tok/s |
|---|---:|---:|
| fast-sg32-f16 | 31.7 | 112.2 |
| portable-wg-f16 | 24.9 | 110.4 |
| portable-wg-f32 | 21.8 | 78.3 |

Text equals mainline `llama-completion` on 5 of 5 prompts on all three tiers, and the GPU known answer test passes 136 of 136 on both machines. Caveats: that is 40 token raw continuations, not logits, and context was 1024 tokens, so YaRN is unchecked at long positions. No rival engine was run on this model. Receipt: [`BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md`](BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md).

### 3. Ternary-Bonsai-2-4B (`Q2_0` / `PQ2_0`, 512 point Walsh-Hadamard, unequal head DeltaNet)

The real `Ternary-Bonsai-2-4B-Q2_0.gguf` runs from the file in WGSL. Plain decode is 28.26 tok/s on an Apple M1 in Chrome, against roughly 25 tok/s for stock Metal llama.cpp in a one-off check on the same machine. Output is token exact against `llama-server` on 12 of 12 prompts on all three tiers, the GPU known answer test passes 173 of 173, and there are 0 WASM calls.

The receipt's own speed gate is a KILL, and I'm keeping that in. Decode missed its 38 tok/s pass line. Cold TTFT for a 1,630 token prompt is 11.04 s, and a cached prefix (1,400 reused tokens plus 230 new) takes 1.76 s. The `Q2_0` file was run live. `PQ2_0` decoding is covered by unit tests only, and the smaller `PTQ1_0` file wasn't decoded on the GPU in v0.2.0 (v0.3.0 below does). Receipt: [`BONSAI_2_4B_WEBGPU_GATE05_RECEIPT.md`](BONSAI_2_4B_WEBGPU_GATE05_RECEIPT.md).

### 4. Three tier portable WGSL router and Windows prefill chunking

The engine picks a kernel tier from the adapter: `fast-sg32-f16` (32 lane subgroups and `shader-f16`, the v0.1.0 kernels, unchanged), `portable-wg-f16` (no subgroup operations at all) and `portable-wg-f32` (core WebGPU 1.0 WGSL, no `enable` lines). On the portable tiers prefill is split into submits of at most 64 tokens by default, so one submit stays well under the Windows 2 s WDDM timeout.

Verified live with no overrides on Apple M1 (Metal), Windows 11 on an RTX 5070 (D3D12) and the SwiftShader CPU adapter, which routed itself to `portable-wg-f32` and produced 6 of 6 tokens identical to the RTX run. Caveats: no real Intel or AMD GPU was available, and `portable-wg-f32` can diverge from the f16 tiers on a near tie (Apply-2B matched on 9 of 10 prompts in the first M1 run). Receipt: [`PORTABLE_WGSL_TIER_RECEIPT.md`](PORTABLE_WGSL_TIER_RECEIPT.md).

### 5. Live LoRA hot-swap on one frozen trunk

`loadLoraAdapter(id, source)`, `setActiveLora(id | null)`, `unloadLoraAdapter(id)`, `getActiveLora()` and `listLoraAdapters()` keep one quantized trunk on the GPU and switch between small unmerged PEFT adapters (`adapter_config.json` plus `adapter_model.safetensors`, F32, F16 or BF16). The trunk never reloads. The adapter adds `scale * B (A x)` after each targeted matmul, reading the unrotated input, so an adapter trained on unpacked weights works on the Hadamard rotated Bonsai-2 files too.

I ran it live on `Ternary-Bonsai-2-2B-Q2_0.gguf` (546,689,504 bytes) in Chrome on an Apple M1 with llama-server stopped, with a rank 8 and a rank 32 synthetic adapter (15.6 MB and 62.5 MB on the GPU on the f16 tiers). The largest single swap call was 0.1 ms, which is the timer's resolution. After null, r8, r32, null the plain trunk gave the same tokens and the same SHA-256 of the raw logits as the first run on all three tiers, and four identical prefills on `portable-wg-f32` gave one logits hash (a missing workgroupBarrier in the f32 attn256 prologue caused the earlier run to run noise there). The 12 prompts still match `llama-server` token for token on all three tiers, with 0 WASM calls.

It still costs speed while an adapter is active, less than it did. On the fast tier plain decode was 56.89 tok/s, 49.06 with r8 (13.8% slower) and 46.96 with r32 (17.4% slower). The first version of the LoRA kernels measured 46.73 and 40.92 on the same quiet machine (17.6% and 27.8%). A cold 1,630 token prefill takes 4.50 s plain and 5.08 s with r32 (it was 8.85 s with the first kernels). The A and B kernels now tile tokens and ranks, B is stored transposed, and the modules of one matmul input share two dispatches. Adapters are synthetic, so this tests the machinery and says nothing about trained quality. Adapters on DeltaNet layers of a model with fewer key than value heads (Qwen3.5-4B geometry, 16 and 32) now load; that path is checked against a CPU reference in the Node suite, not on a live 4B model. Details and raw numbers: [`LIVE_LORA_HOTSWAP_AND_BONSAI2_2B_RECEIPT.md`](LIVE_LORA_HOTSWAP_AND_BONSAI2_2B_RECEIPT.md).

Full list of changes: [`CHANGELOG.md`](CHANGELOG.md).

## Native MTP drafter (Apple M1, Chrome 158)

Qwen3.5-2B ships with a 1-layer multi-token prediction (MTP) head. The engine runs it as the drafter with no training: the head's 15 `mtp.*` tensors are exported to the engine's 4-bit g32 layout in `mtp-q4-hot16k.safetensors` (34,516,792 bytes), and its 16,384-row hot vocabulary head is gathered on the GPU from the tied embedding table the weights already hold. It runs through the engine's own GEMV and attention kernels as one more attention layer with its own KV cache, inside the same GPU-resident draft, verify and accept loop as EAGL1. The verify pass is the shipped kernel, so every token is still a plain greedy argmax.

Same session, same 4 prompts, 3 rounds in fresh headed Chrome 158 profiles on an Apple M1, K=2, GPU-resident 2x2:

| mode | JSON | Math | Code | Prose | mean tok/s | tokens per round | TTFT | SHA-256 = plain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plain greedy | 43.13 | 45.16 | 45.33 | 45.20 | **44.71** | | 226 ms | |
| EAGL1 (trained) | 77.92 | 91.76 | 79.00 | 54.55 | **75.81** | 2.03 | 227 ms | 12 of 12 |
| native MTP, 16K hot head | 88.88 | 98.54 | 91.97 | 66.02 | **86.35** | 2.42 | 239 ms | 12 of 12 |

Native MTP is 1.14x EAGL1 and 1.93x plain here. All 4 plain streams match the Wave 0 hashes. The machine was busy during this run (load average 17.8 at the start and 19.8 at the end, from system indexing and Neural Engine compile jobs), and plain ran at 44.71 tok/s against 47.58 in Wave 0, so compare the rows with each other, not with the Wave 0 table. In the cleaner Lab 48B session the same head measured 91.20 tok/s against 81.07 for EAGL1.

The prompt's MTP KV rows are filled during prefill, chunk by chunk, so prompts of any length up to `maxContext` work. That adds about 6% to time to first token on the scoreboard prompts and about 8% on a 2,566-token prompt. A second live run checked 26 more streams against plain greedy, and all 26 matched by SHA-256:

- a 686-token prompt (2 prefill chunks) and a 2,566-token prompt (6 chunks): MTP 78.72 and 70.55 tok/s, plain 47.77 and 43.57
- a 3-turn Playground chat (prompts of 44, 585 and 1,128 tokens, up to 512 reply tokens each): MTP 70.08, 77.10 and 73.99 tok/s, plain about 44.6
- prefix reuse with `prefixCache` on: a 649-token shared system prompt restored from a snapshot, drafters mixed MTP, plain, MTP on one live state, and a `generateIds` continuation that reuses 768 live tokens

A reused prefix keeps its MTP rows, and the engine recomputes the one row that depends on the next prompt token from a saved boundary row. When it can't prove the reused MTP rows are exact (a snapshot saved by a plain request, for example), that request decodes plain and says why in `lastMtpInfo.fallback`. The output never changes, only the speed. Receipt: [`demo/public/receipts/lane50a-m1-native-mtp-16k.summary.json`](demo/public/receipts/lane50a-m1-native-mtp-16k.summary.json). The same head on an RTX 5070 is in the section below.

## Same-session engine shootout (Apple M1, Chrome 158)

Qwen3.5-2B on three browser engines, in one session on one Apple M1 (macOS 27.0.1, Chrome 158.0.8127.108). The four prompts from the demo page were rendered to the same chat template string for every engine and checked byte for byte. Greedy decode, 3 rounds per engine, a fresh Chrome profile per round, alternating order. Weights came from a local server, so no number includes network time. The Mac was on battery with Low Power Mode off. Against an earlier same-weights run on AC power, plain YouxAI moved by 0.3%, Transformers.js by 1.1% and WebLLM by 1.9%.

YouxAI runs the zero-LoRA clean base export `qwen3.5-2b-g32-d8-v140k-broad` (GPTQ 4-bit g32 on a broad public corpus, int8 `down_proj`, 140,189 of 248,320 vocabulary rows) with the `qwen35-2b-w19a-bal-v8k.eagl1` drafter at K=2, GPU-resident 2x2. That drafter was warm-started from the older `w12a_v8k` drafter and trained on 1,914,476 tokens generated by the `v140k-broad` target.

| engine | JSON | Math | Code | Prose | mean tok/s | vs Transformers.js | vs WebLLM | TTFT | Chrome RAM peak | runtime JS + WASM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YouxAI WebGPU Turbo (EAGL1) | 86.63 | 95.32 | 83.84 | 57.15 | **80.73** | 3.40x | 5.47x | 224 ms | 2.54 GB | 249 KB |
| YouxAI WebGPU plain | 46.83 | 46.81 | 48.37 | 48.32 | **47.58** | 2.01x | 3.23x | 225 ms | 2.54 GB | 249 KB |
| Transformers.js 4.3.2 (q4f16) | 24.14 | 23.58 | 23.91 | 23.26 | **23.72** | 1.00x | 1.61x | 347 ms | 5.59 GB | 27.6 MB* |
| WebLLM 0.2.89 (q4f16_1) | 14.76 | 14.73 | 14.80 | 14.70 | **14.75** | 0.62x | 1.00x | 449 ms | 3.60 GB | 13.5 MB |

*As served over the network (JS + other runtime + WASM; `runtimeTotalBytes` in the receipt is 27.4 MB).

The 249 KB in the YouxAI rows is the build measured in this session. Bundled on its own at commit `e3c2f7e` (esbuild, minified), the Qwen engine entry `youxai-webgpu/decoder` is 279,793 bytes today, about 280 kB.

Read the two YouxAI rows separately:

- Plain vs plain is the engine comparison: 2.01x Transformers.js and 3.23x WebLLM, with no drafter anywhere.
- Turbo vs plain adds the EAGL1 drafter, which the other two engines don't run here: 1.70x over YouxAI plain, 3.40x Transformers.js, 5.47x WebLLM. The gain depends on the text. It's 2.04x on math and 1.18x on prose.

Output checks on the same runs (each engine's greedy output was identical across all 3 rounds, and every Turbo run had the same token ids as plain, 12 of 12 by SHA-256):

| check | YouxAI | Transformers.js | WebLLM |
|---|---|---|---|
| JSON: 4 people extracted exactly | 4/4 | 4/4 | 4/4 |
| Code: refactor matches the original on 7 inputs | 7/7 | 7/7 | 3/7 |

The code check strips TypeScript with esbuild and runs the refactored function on 7 inputs against the original. The older Wave 14E scorer only strips `: any`, so it scores YouxAI's `): string | null {` answer 0/7; both numbers are in the receipt. Math stops at the 200 token cap before the final sum on every engine.

Some caveats. Each engine runs a different 4-bit build, so outputs differ. Memory is the Chrome process footprint, not GPU memory. One Mac, four prompts.

### How much of the gap is the vocabulary trim

YouxAI keeps 140,189 of Qwen3.5's 248,320 tokens (English, code and Latin script), and the other two engines use the full vocabulary. A smaller vocabulary makes the output layer cheaper. An earlier same-session M1 run with a full 248K-vocabulary export (round-to-nearest head, older drafter) was 9.1% slower plain and 8.2% slower with the drafter than the 140K build, in line with the ~10% byte-arithmetic bound ([research/quant-drift/QUALITY_DIAGNOSIS_SUMMARY.md](research/quant-drift/QUALITY_DIAGNOSIS_SUMMARY.md)). By byte arithmetic, the embedding and LM head are one tied 4-bit g32 matrix at 1,152 bytes per row (1,024 bytes of weights plus 128 bytes of f16 scales). The 108,131 dropped rows add 124.6 MB of head reads per token. At the roughly 53 GB/s the M1's GEMV kernels stream ([docs/VERIFY_BOTTLENECK_PROFILE.md](docs/VERIFY_BOTTLENECK_PROFILE.md)) that's about 2.35 ms on a 21.0 ms plain step, which costs about 10% of plain decode speed.

| | measured, 140K vocabulary | estimated, full 248K vocabulary |
|---|---:|---:|
| YouxAI plain | 47.58 tok/s | about 42.8 tok/s |
| plain vs Transformers.js | 2.01x | about 1.80x |
| plain vs WebLLM | 3.23x | about 2.90x |
| YouxAI Turbo (2.35 ms added to each verify round) | 80.73 tok/s | about 73.8 tok/s |
| Turbo vs Transformers.js | 3.40x | about 3.11x |
| Turbo vs WebLLM | 5.47x | about 5.00x |

The right column keeps the conservative ~10% byte-arithmetic estimate applied to the Wave 0 run; the earlier same-session full-248K measurement was 9.1% slower plain (44.85 vs 49.35 tok/s) and 8.2% slower with the older drafter (72.91 vs 79.46 tok/s).

Receipt: [`demo/public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json`](demo/public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json). The earlier run with the `w12a_v8k` drafter (76.05 tok/s Turbo, 47.71 plain, AC power) stays at [`demo/public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json`](demo/public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json).

### RTX 5070 (Windows 11, Chrome 158)

The same shipped `v140k-broad` weights (zero LoRA) and `mtp-q4-hot16k.safetensors` head also ran on an NVIDIA GeForce RTX 5070 (Windows 11 Pro 10.0.26300, Chrome 158.0.8127.108). Same session, same 4 prompts, 3 rounds in fresh headed Chrome profiles, K=2, GPU-resident 2x2, greedy decode:

| mode | JSON | Math | Code | Prose | mean tok/s | tokens per round | TTFT | SHA-256 = plain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plain greedy | 365.76 | 368.61 | 366.87 | 365.61 | **366.71** | | 36 ms | |
| EAGL1 (trained) | 484.89 | 554.56 | 464.23 | 333.00 | **459.17** | 2.03 | 35 ms | 12 of 12 |
| native MTP, 16K hot head | 537.98 | 604.50 | 535.47 | 405.72 | **520.92** | 2.42 | 54 ms | 12 of 12 |

Native MTP is 1.13x EAGL1 and 1.42x plain on this card. EAGL1 is slower than plain on Prose (333.00 against 365.61 tok/s) and the MTP head is faster (405.72). All 4 plain streams match the Wave 0 hashes and the Apple M1 run above, so the output is the same on NVIDIA D3D12 and Apple Metal. The MTP time to first token is higher mostly because of Prose at 94 ms; the other three prompts took 32 to 45 ms. The same 26 extra streams as on the M1 (two long prompts, a 3-turn chat, prefix reuse) all matched plain by SHA-256. On the 686 and 2,566-token prompts MTP ran 466.15 and 426.17 tok/s, plain 363.01 and 360.01.

On the demo's 10 second GPU probe the RTX 5070 streamed **217.25 GB/s** (2,462 GFLOPS, 256 MiB buffer, 16 of 16 known-answer rows across 3/3 reps). Together with the Apple M1 (51.3 GB/s) that gives the demo two calibration points, so the probe on this card estimates about 521 tok/s Turbo and 367 plain.

Receipts: [`demo/public/receipts/lane50b-rtx5070-native-mtp-16k.summary.json`](demo/public/receipts/lane50b-rtx5070-native-mtp-16k.summary.json) and [`demo/public/receipts/rtx5070_probe_receipt.json`](demo/public/receipts/rtx5070_probe_receipt.json). The earlier Wave 0 run on this card with EAGL1 only (480.15 tok/s Turbo, 364.65 plain, NVIDIA driver 610.88, outputs matching the M1 character for character) stays at [`demo/public/receipts/wave0-rtx5070-v140k-broad-w19abal.summary.json`](demo/public/receipts/wave0-rtx5070-v140k-broad-w19abal.summary.json).

## Multi-model matrix (Nov 15 to 18, plain decode)

The engine also ran 9 models from 5 families on two GPUs: Gemma 4 E2B and E4B, Qwen3 0.6B, 1.7B and 4B, Llama 3.2 1B and 3B, Phi-4-mini and SmolLM3-3B, on an Apple M1 and an RTX 5070, at 256, 1K, 4K and 8K prompt tokens. That's 72 cells. It's plain decode on every side with no drafter, against WebLLM, Transformers.js, wllama, LiteRT-LM and Chrome's Prompt API (Gemini Nano, a different closed model, listed for reference).

| | Apple M1 | RTX 5070 | total |
|---|---:|---:|---:|
| YouxAI fastest decode | 36 of 36 | 35 of 36 | 71 of 72 |
| YouxAI fastest first token | 36 of 36 | 27 of 36 | 63 of 72 |

A rival is faster in 10 places, all on the RTX 5070:

- LiteRT-LM gets the first token out 3.1x to 7.2x sooner on Gemma 4 E2B and E4B, at every length (8 cells). For example, E2B at 8K is 967.7 ms against 6,986.6 ms.
- LiteRT-LM also decodes faster on Gemma 4 E2B at 8K, 119.43 against 115.51 tok/s.
- Transformers.js has the faster first token on SmolLM3-3B at 256, 193.4 against 195.8 ms.

In LiteRT-LM's captured shaders every module runs f16 activations with f16 accumulation. This engine keeps f32 so its tokens stay identical to the transformers reference, so part of that first-token gap is my choice. YouxAI ran all 72 cells with 0 failures and the same token ids in all 6 of its sessions per cell. Rivals returned no number 26 times: Transformers.js 22 (on a dev build of onnxruntime-web), WebLLM 3 and wllama 1. The receipt gives the reason for each one.

Limits of this matrix:

- Builds differ by model. On the 7 decoder models every engine runs a 4-bit build. On Gemma 4, YouxAI runs Google's mixed-precision QAT checkpoints (the E2B mobile checkpoint mixes 2, 4 and 8 bit weights), LiteRT-LM runs Google's `.litertlm` web builds, and the other engines run their own 4-bit builds.
- The sweep ran on a pre-release multi-model branch of this engine (source tree `fb63f799`), before this single-model release split. Weights for 7 of the 9 models aren't hosted yet, so you can't rerun the matrix from this repo today. The Gemma checkpoints are Google's own public files.
- 3 public prompts per length and 32 new tokens per run. Each rival session sits between two YouxAI sessions, and values are medians.

Receipt: [`demo/public/receipts/nov18-multi-model-72cell.summary.json`](demo/public/receipts/nov18-multi-model-72cell.summary.json).

## Hardware support

The hybrid Qwen3.5 kernels (the DeltaNet recurrence and the head_dim 256 attention) need WebGPU subgroups that are exactly 32 lanes wide, and the engine checks that with a known answer test at load. Today that means Apple Silicon (Metal) or an NVIDIA GPU in desktop Chrome or Edge. Intel GPUs, 64-wide AMD GPUs, Safari and iOS aren't supported for Qwen3.5 yet. The demo says so before it downloads anything.

Gemma 4 E2B has subgroup and workgroup versions of every reduction kernel, so it runs on a wider set of adapters (see Requirements below).

## Demo

The [YouxAI Labs playground](https://ar5en1c.github.io/youxai-webgpu/demo/) opens with a 10 second, 0 MB GPU test that works in any WebGPU browser (no subgroups or `shader-f16` required). On supported GPUs it also runs a local Qwen3.5-2B chat and races plain greedy decode against Turbo, checking token-for-token parity with SHA-256 and generating a 2x shareable receipt card. Without a 32-lane subgroup GPU it still runs the 10 second probe and shows the recorded Apple M1 shootout and receipts.

First load is about 1.13 GB with the default MTP drafter, cached in IndexedDB afterwards:

| file | bytes |
|---|---:|
| `model.safetensors` (`qwen3.5-2b-g32-d8-v140k-broad`) | 1,086,869,400 (1.09 GB) |
| `tokenizer.json`, full | 12,807,982 (12.8 MB) |
| `tokenizer.compact.json`, 140K list | 3,948,245 (3.95 MB) |
| `mtp-q4-hot16k.safetensors` native MTP drafter (default) | 34,516,792 (34.5 MB) |
| `qwen35-2b-w19a-bal-v8k.eagl1` EAGL1 drafter (with `?drafter=`) | 27,190,992 (27.2 MB) |

The engine reads `tokenizer.json`; the compact file is exact on the 140K list and can ship under that name.

## How rewind works

The decoder in `src/decoder` targets Llama style and hybrid models such as Qwen3.5-2B, which mixes attention layers with Gated DeltaNet layers. Speculative decoding on a hybrid model needs a way to undo rejected draft tokens in the DeltaNet state, which is a running sum. This runtime leaves the live state untouched during a verify pass, writes candidate states to an 18.9 MB side buffer, and on a partial accept replays only the accepted tokens from a 4.7 MB projection buffer (0.71 ms to commit a full accept, 1.01 to 1.41 ms to replay a partial one on Apple M1; measured on the earlier 64K build, and the kernels are unchanged).

Prior art: rolling back linear-attention state by replaying saved inputs is known datacenter work in 2026, see ReplaySSM (arXiv:2610.13778), SpecLA (arXiv:2607.16673), HybridSpec (arXiv:2611.04055) and TreeWY (arXiv:2608.20961). For GPU-resident speculative decoding in browser WebGPU, Song et al. (arXiv:2610.39761) published prior work on standard Transformers. This repo applies the rewind pattern to a hybrid Gated DeltaNet model in WebGPU. It is not the first rewindable DeltaNet or the first WebGPU speculative decoder.

### GPU-resident rounds

The drafter loop can stay on the GPU. Draft, verify, accept and the DeltaNet commit or replay run as B rounds per submit with one readback per batch, and with depth 2 the next batch is queued before the current one is read. It's off by default:

```ts
engine.generate(messages, { drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 });
```

On the earlier 64K vocabulary weights it was +23.6% over the host loop in the same session, and 636 of 636 Qwen3.5 runs with those weights (720 of 720 counting 84 Gemma 4 drafter runs) matched plain greedy decode token for token. The first version used `dispatchWorkgroupsIndirect` for the gated commit, replay and attention grids. It was exact but cost about 7 ms more per round, because Chrome validates every indirect dispatch. The shipped version uses plain dispatches gated by uniform flags. Details and receipts: [docs/GPU_RESIDENT_SPECULATION.md](docs/GPU_RESIDENT_SPECULATION.md).

A per-kernel profile (measured on the earlier 64K build; the kernels are unchanged) puts 92% of each round in the K+1 verify pass. The two biggest pieces are the FFN gate and up GEMV (about 6.4 ms) and the int8 FFN down GEMV (about 5.9 ms), and both already stream weights at about 53 GB/s on a 68.25 GB/s chip. See [docs/VERIFY_BOTTLENECK_PROFILE.md](docs/VERIFY_BOTTLENECK_PROFILE.md).

### Compact tokenizer

A trimmed model doesn't need the full 248K `tokenizer.json`. `scripts/compact-tokenizer-bpe-closure.py` keeps the kept tokens plus the merge-tree ancestors BPE needs to build them, and drops everything else. For the 140K list the file goes from 12,807,982 to 3,948,245 bytes, and `scripts/verify-compact-tokenizer.mjs` found 0 mismatches against the original (140,189 of 140,189 ids decode, 451 of 451 prompts round-trip).

### Why the drafter was retrained on 4-bit features

The drafter only works this well because it was trained on the hidden states of the 4-bit weights the engine actually runs. On CPU, over the same 2,021 positions from 24 public prompts, bf16 and fp32 hidden states agree at 0.9992 cosine and 98.17% argmax. The shipped 4-bit weights (`v140k-broad`) drop to 0.8463 cosine and 83.18% argmax against fp32. An earlier build with a fine-tune merged in (`v64k-w8e`) drops further, to 0.7967 and 77.24%. The 0.8667 figure this README used to quote came from that earlier fine-tuned build on a larger prompt set, not from the shipped weights. On the exact 30 prompts behind the old 0.8667 figure, the shipped weights give 0.9261 cosine and 86.60% argmax against fp32 ([Wave 22D receipt](research/quant-drift/receipts/w22d-drift-v140k-broad-gpu.json)). On GSM8K (200 problems) and HumanEval (164 problems) in the same PyTorch 4-bit simulator, the shipped weights score 134/200 flex and 87/164 against 136/200 and 88/164 in fp32 ([Wave 22D benchmark receipt](research/quant-drift/receipts/w22d-scores-gsm8k-humaneval-3way.json); full diagnosis in [research/quant-drift/QUALITY_DIAGNOSIS_SUMMARY.md](research/quant-drift/QUALITY_DIAGNOSIS_SUMMARY.md)). The same check on Gemma 4 E2B gives 0.9008 cosine for plain 4-bit and 0.4896 for Google's QAT mobile checkpoint. A Gemma drafter trained this way raised offline tau at K=4 from 1.252 to 2.048, but it doesn't speed Gemma up yet: the Gemma verify pass costs about 2x to 3.5x a plain step, so wall clock went down to 0.39x to 0.80x. Scripts and receipts are in [research/quant-drift](research/quant-drift/README.md).

The MTP head came after EAGL1. It reads the same 4-bit hidden states, but it comes from the Qwen team's full-precision checkpoint, and the engine uses it as exported with no retraining. On the Apple M1 it still drafts better than EAGL1: 2.42 tokens per verify round against 2.03, and 86.35 against 75.81 tok/s in the same session (see the native MTP table above).

| what | where |
|---|---|
| decoder engine, DeltaNet kernels, rewind | `src/decoder/`, `src/decoder/kernels/deltanet.ts` |
| native MTP drafter (file format, KV row tracking, GPU chain) | `src/decoder/mtpModel.ts`, `src/decoder/kernels/mtp.ts`, `src/decoder/engine.ts` (`attachMtp`) |
| live MTP checks in Chrome | `bench/mtp/` |
| EAGL1 format and WGSL drafter | `src/neuralDraft.ts`, `src/draft.ts` |
| weight export and vocabulary trim | `tools/export_g32.py`, `scripts/*.py`, see [tools/README.md](tools/README.md) |
| drift reproducer and drafter training | `research/quant-drift/` |
| Hugging Face model cards | `docs/hf-cards/` |
| GPU-resident speculation | `src/decoder/kernels/specResident.ts`, `docs/GPU_RESIDENT_SPECULATION.md` |
| tokenizer compaction | `scripts/compact-tokenizer-bpe-closure.py`, `scripts/verify-compact-tokenizer.mjs` |
| offline tests (no GPU, no weights) | `npm test` |

Model files (on Hugging Face, not in git):

| file | bytes | SHA-256 |
|---|---:|---|
| `qwen3.5-2b-g32-d8-v140k-broad/model.safetensors` | 1,086,869,400 | `b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535` |
| `mtp-q4-hot16k.safetensors` (default drafter, native MTP head, model repo) | 34,516,792 | `034563b4ec7dfcc89040cf872722b9231e0f74e39f2b31791c93feb1ff8e6590` |
| `qwen35-2b-w19a-bal-v8k.eagl1` (EAGL1 drafter of the Wave 0 receipts) | 27,190,992 | `a06293c2b03649ee64e758351d952243117b16e9a10f31195751877a33aec624` |
| `qwen35-2b-eagle-w12a-v8k.eagl1` (earlier drafter, same repo) | 27,190,992 | `81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3` |
| `gemma4-e2b-eagle-w13b-v8k.eagl1` | 22,171,328 | `db684b5ff2c3ade37d987a1823946822f38df39695cc286a5674ee3c96becf25` |

## Use it

Install from npm:

```bash
npm install youxai-webgpu
```

Qwen3.5-2B with the native MTP drafter (same options as the MTP table above):

```ts
import { loadDecoder } from 'youxai-webgpu';

const engine = await loadDecoder('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main', { maxContext: 4096 });
await engine.attachMtp('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main/mtp-q4-hot16k.safetensors');
await engine.warmup();

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain cache invalidation in two sentences.' }],
  { maxNewTokens: 128, drafter: 'mtp', draft: 2 },
)) {
  console.log(chunk.text);
}
```

`attachMtp` also takes the file's bytes, so you can check its SHA-256 first. Drafter `'mtp'` always runs GPU-resident (`gpuResident` and `gpuResidentDepth` default to 2 for it).

With the trained EAGL1 drafter (same options as the shootout table below):

```ts
import { loadDecoder, decodeEagleModel } from 'youxai-webgpu';

const engine = await loadDecoder('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main', { maxContext: 4096 });
const drafter = new Uint8Array(await (await fetch('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1/resolve/main/qwen35-2b-w19a-bal-v8k.eagl1')).arrayBuffer());
engine.attachEagle(decodeEagleModel(drafter), {
  initialK: 2,
  minK: 2,
  maxK: 2,
  missCooldownThreshold: 1e9,
  cooldownSteps: 0,
  reuseHidden: true,
});
await engine.eagleDrafter?.ready;
await engine.warmup();

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain cache invalidation in two sentences.' }],
  { maxNewTokens: 128, drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 },
)) {
  console.log(chunk.text);
}
```

`loadDecoder` also takes a URL to a local copy of the weight folder, which is how the shootout above was served. The decoder API is importable on its own from `youxai-webgpu/decoder`.

Zero-decode scoring with a linear or MLP score head (`linear-score-head-v1` / `mlp-score-head-v1`), such as `YouxAI-Labs/youxai-fit-0.8b-webgpu-q4f16`:

```ts
import { loadDecoder, parseScoreHead } from 'youxai-webgpu';

const base = 'https://huggingface.co/YouxAI-Labs/youxai-fit-0.8b-webgpu-q4f16/resolve/main';
const engine = await loadDecoder(base, { maxContext: 4096, prefillPrecision: 'hmul' });
const head = parseScoreHead(await (await fetch(`${base}/score-head-w11a-B-ridge.json`)).json());
const messages = [
  { role: 'system', content: systemPrompt },
  { role: 'user', content: `Context:\n${candidateProfileAndJobDescription}` },
  { role: 'user', content: scoringPrompt },
];
const scores = await engine.scoreHead(engine.encodePrompt(messages), head, { stopAtLayer: 16 });
```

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

### Load a GGUF directly

Small dense models also load straight from a standard Hugging Face `.gguf`, no export step and no WASM. The weights stay in their GGML blocks on the GPU.

```ts
import { loadGguf } from 'youxai-webgpu';

const engine = await loadGguf('https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf', { maxContext: 2048 });
for await (const chunk of engine.generate([{ role: 'user', content: 'Say hello.' }], { maxNewTokens: 32 })) console.log(chunk.text);
```

`source` can be a URL (HTTP Range), an `ArrayBuffer`, or a `Blob` / `File`. Supported: dense `llama` (Llama 3.x, SmolLM2), `qwen3` (including YaRN rope scaling), `qwen2` (with attention bias), `phi3` and `smollm3` with byte-level BPE vocabularies, and the hybrid `qwen35`; Q1_0, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16 and F32 weights, plus Q2_0, PQ2_0, PTQ1_0, TQ1_0, TQ2_0, Q2_K, Q3_K (experimental), Q4_1, Q5_1 and IQ4_NL. All three kernel tiers run it. Prefill runs a tiled GEMM in 256 token chunks. Measured numbers and limits are in `UNIVERSAL_GGUF_ENGINE_RECEIPT.md`.

### LFM3 and the d1 decision model

`Lfm3Engine` loads Liquid AI's LFM3 2B GGUF files as they are. It covers the text side of LFM3-Omni and the d1 decision model. There's no audio or image input yet.

```ts
import { Lfm3Engine } from 'youxai-webgpu';

const chat = await Lfm3Engine.loadGguf(omniUrl, { maxContext: 4096 });
for await (const t of chat.generateIds(chat.tok.encodePrompt([{ role: 'user', content: 'Name three rivers in Peru.' }]))) console.log(t.text);

const d1 = await Lfm3Engine.loadGguf(d1Url);
const { choice, probabilities } = await d1.decide({
  state: { page: 'Checkout', 'the person said': 'pay with my card' },
  instructions: 'Which control does the person want to use first?',
  options: [{ key: 'e4', description: 'button "Pay with card"' }, { key: 'e5', description: 'link "Back to cart"' }],
});
```

d1 never writes text. It reads the question and the options once, then returns one option and a probability for each.

I checked both Q4_K_M files on an Apple M1 in Chrome 159 against llama.cpp b13598 on the same Mac. LFM3-Omni writes 44 tokens a second, where llama.cpp with Metal does 48. It reads a 537 token prompt in 1.29 s, about 416 tokens a second. llama.cpp is still well ahead there with 563 on a 512 token prompt. On both test prompts the first 48 greedy tokens match llama.cpp's, on all three tiers.

For d1 I used 48 browser commands. It picked the same option as llama.cpp on 47 of them, and the odd one was a near tie (0.347 against 0.350). Both were right on 34 of the 48. The median answer took 1.14 s here and 0.84 s in llama.cpp.

I've only run the 2B Q4_K_M files, and only on that M1. Receipts: [`lfm3_2b_q4km_m1_receipt.json`](research/receipts/lfm3_2b_q4km_m1_receipt.json) and [`gguf_blocked_gemm_sweep_m1.json`](research/receipts/gguf_blocked_gemm_sweep_m1.json).

## Gemma 4 E2B notes

The Gemma 4 E2B and E4B speeds in the multi-model matrix above come from the Nov 15 to 18 sweep on a pre-release branch, and LiteRT-LM leads first token on both on the RTX 5070. Older Gemma figures from before that sweep are withdrawn. To measure this build on your own hardware, open the [bench page](https://ar5en1c.github.io/youxai-webgpu/legacy-bench/) and choose **Profile this device**, then **Run benchmark**, and use **Copy result JSON** to save the build, GPU details, generated text and timings. It profiles your GPU first, with no download, and only fetches weights if you ask it to.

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
