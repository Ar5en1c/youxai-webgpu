# Lane A receipt: WebGPU 1.0 device floor and streaming weight loader

Branch `feat/ggml-split-swiglu-prefill-speedup`, base `4f14025`. Apple M1, Chrome 159.0.0.0, 8 cores. The tables are generated from the JSON files in `research/receipts/` whose names start with `floor_`, and every value is printed as the JSON stores it. llama-server was stopped for every Chrome run. Every run below reports 0 Dawn or validation errors, 0 console errors, 0 page errors and 0 WASM calls unless a row says otherwise.

## Summary

`deviceLimits: 'floor'` asks `requestDevice()` for no limits at all, so the engine gets the WebGPU 1.0 defaults: 128 MiB per storage binding, 256 MiB per buffer, 8 storage buffers per stage, 16384 bytes of workgroup storage. All five models load and decode there with 0 Dawn errors. On the old code the same device produced 571 Dawn errors on the 2B Q2_0 and 568 on Llama-3.2-3B, and printed `!!!!`.

Greedy tokens are identical between FLOOR=0 and FLOOR=1 on every model and every tier, and the 2B Q2_0 keeps 12/12 llama.cpp parity at the floor.

Raw logits are identical on the 4B PTQ1_0 and the 2B PTQ1_0. They differ on three models, which is a hit on the plan's kill gate. The prefill attention kernel is picked by `maxComputeWorkgroupStorageSize`, and 16384 bytes selects a different block size than the M1's 32768. The isolation runs keep every floor limit except workgroup storage, and there all five models match FLOOR=0 bit for bit, tokens and raw logits, on all three tiers. The row split and the streaming loader are exact. The difference comes from attention selection code that predates this lane. As the plan says, I stopped there and changed no attention kernel and no kernel selection.

The JS heap peak during `loadGguf` on the fast tier fell from 1063.3 MB above base to 154.8 MB on the 2B Q2_0 (154.5 MB at the floor), and from 864.4 MB to 137.4 MB on the 4B PTQ1_0 (137.2 MB at the floor). The brief's 80 MB target is not met. What remains is the GGUF header parse and the tokenizer build, which this lane does not own. The breakdown is below.

Fast decode on the default path holds. Other work was loading the M1 during the first perf rounds, and single runs went anywhere from 21.18 to 56.68 tok/s whatever the code. Over rounds 4 to 6, after it settled, the pooled medians are 51.28 tok/s for the old code, 51.36 for FLOOR=0 and 51.43 for FLOOR=1. The FLOOR=1 gate05 median of 32.33780306121682 is most likely the same contention, since the FLOOR=1 perf rounds 3 to 6 ran at medians between 50.57 and 52.44 (rounded).

## What changed

* `src/decoder/gguf/rowSplit.ts` (new): `planRowSplit()` cuts a GGML matrix into whole-row slices that fit `min(maxStorageBufferBindingSize, maxBufferSize)`, with rows per slice rounded down to a multiple of 64. `WEBGPU_FLOOR_LIMITS` holds the spec defaults.
* `src/decoder/engine.ts`: `EngineOptions.deviceLimits` (`'adapter'` default, `'floor'`). `openDevice()` sends no `requiredLimits` at the floor and records the granted limits in `adapterInfo`. Only `token_embd.weight` and `output.weight` may be split; any other tensor over the limit throws. `encodeEmbed()` gathers once per slice. A new `headGemv()` runs the head GEMV once per slice into `logits` at offset `row0 * 4` with `dstStride = vocab`. The one GEMV change is a trailing optional `dstStride` in the `gemvGgml` uniform, default `rows`. With an unsplit head, `headGemv()` makes the same `gemv()` call as before.
* `src/decoder/gguf/wgsl.ts`: `ggmlEmbedWgsl` takes a `[rowStart, rowEnd)` range and skips ids outside it. `ggmlEmbedParams` writes the range, defaulting to all rows.
* `src/decoder/gguf/load.ts`, `dequant.ts`: weights now stream through one 16 MiB raw scratch, one permute scratch and one GPU scratch (`STREAM_CHUNK`), reused across all tensors, with one `queue.writeBuffer` per chunk. `repackInto()` writes into the reused scratch and now zeroes every pad byte, since that scratch holds old data. `unpermuteRopeRows()` takes an optional output buffer.
* `src/decoder/gguf/reader.ts` is outside the brief's file list. It gets one additive method: `ByteSource.readInto?()`, and `httpRangeSource` implements it with a BYOB stream reader that fills the caller's scratch directly. Before it, every Range response became a fresh ArrayBuffer, and the 2B Q2_0 fast tier peaked at 369.1 MB above base at the floor (`floor_prebyob_bonsai2_2b_q2_0_m1.json`, an earlier run of this working tree). Nothing else in the file changed.
* `sdk/tests/device-floor.node.ts` (new) and `sdk/tests/run-node.mjs` (device-floor, universal-quants and ptq1-repack added to AJV_FREE).
* `scripts/bench-bonsai2-gate05-chrome.mjs`, `scripts/bench-universal-gguf-chrome.mjs`: `FLOOR=1` / `DEVICE_LIMITS`, `EMULATE_FLOOR=1` (strips requiredLimits so old code can be shown failing), `FLOOR_ADAPTER_WG=1` (the isolation runs), `DECODER_SRC` (bundle another source tree), `TIERS`. They record the granted limits, token SHA-256, raw-logits SHA-256 per prompt and in aggregate, prefill logits SHA-256, a draft 7 against plain greedy check, the JS heap around `loadGguf`, load average and llama-server state.

Not touched: `gemv()` LoRA routing, `src/decoder/lora.ts`, any GEMV kernel body, `package.json`, `README.md`, `CHANGELOG.md`, `src/index.ts`, `demo/`. The attention selection functions (`attn256PrefillGeom`, `tileFits`, `prefillBq`) have no diff against `4f14025`.

## Gate 1: the old code fails at the floor

`floor_before_4f14025_bonsai2_2b_q2_0_m1.json` (Ternary-Bonsai-2-2B Q2_0, all three tiers, 4f14025 source, requiredLimits stripped so the device gets the WebGPU 1.0 defaults):

| Tier | Dawn errors | Load ms | Peak above base MB | First 40 output chars |
| --- | --- | --- | --- | --- |
| fast-sg32-f16 | 571 | 4439.300000011921 | 1087.7 | `!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!` |
| portable-wg-f16 | 588 | 4318 | 708.4 | `!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!` |
| portable-wg-f32 | 587 | 3953.5 | 726.6 | `!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!` |

First Dawn error, verbatim:

```
Binding size (158924800) of [Buffer "token_embd.weight"] is larger than the maximum storage buffer binding size (134217728). This adapter supports a higher maxStorageBufferBindingSize of 4294967292, which can be specified in requiredLimits when calling requestDevice(). Limits differ by hardware, so always check the adapter limits prior to requesting a higher limit.
 - While validating entries[0] against { binding: 0, visibility: ShaderStage::Compute, buffer: {type: BufferBindingType::ReadOnlyStorage, minBindingSize: 4, hasDynamicOffset: 0} }.
 - While validating [BindGroupDescriptor] against [BindGroupLayout (unlabeled)]
 - While calling [Device].CreateBindGroup([BindGroupDescriptor]).
```

`floor_before_4f14025_llama32_3b_q4km_m1.json` (Llama-3.2-3B-Instruct Q4_K_M, fast tier, 4f14025 source, requiredLimits stripped so the device gets the WebGPU 1.0 defaults):

| Tier | Dawn errors | Load ms | Peak above base MB | First 40 output chars |
| --- | --- | --- | --- | --- |
| fast-sg32-f16 | 568 | 7984.099999964237 | 1579.7 | `!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!` |

First Dawn error, verbatim:

```
Buffer size (326283264) exceeds the max buffer size limit (268435456). This adapter supports a higher maxBufferSize of 4294967292, which can be specified in requiredLimits when calling requestDevice(). Limits differ by hardware, so always check the adapter limits prior to requesting a higher limit.
 - While calling [Device].CreateBuffer([BufferDescriptor ""token_embd.weight""]).
```


## Gate 2: floor against adapter, per model and tier

Columns: the granted limits; token SHA-256 over every prompt's greedy ids; raw-logits SHA-256 over the last-step f32 logits of every prompt; f32 logits after a 5 token prefill; draft 7 lookup decoding equal to plain greedy on a repetitive prompt; which prompts' last-step logits differ from FLOOR=0. The third run of each tier is the isolation run: floor limits with the adapter's workgroup storage put back.

### Ternary-Bonsai-2-2B Q2_0

| Tier | Run | Limits (binding / buffer / storage buffers / workgroup bytes) | Token SHA-256 | Raw logits SHA-256 (all prompts) | Prefill logits SHA-256 | Draft 7 equals plain | Prompts whose last-step logits differ from FLOOR=0 | Dawn + validation | Console | Page | WASM | Load avg before |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `abdfcff9d05fdc150abca2fbfaf98690f628169912c1e977654ce5968772b820` | `287f41bcddf3e8572daf496e1ae738e97a86a3e3ffb804fbf31ba5d917f1c7a5` | True | reference | 0 | 0 | 0 | 0 | 3.54 5.14 4.49 |
| fast-sg32-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `8f5c408c798985fdaab7288fb7e8611196cd5e6fcdd1316e909fea0243288587` | `287f41bcddf3e8572daf496e1ae738e97a86a3e3ffb804fbf31ba5d917f1c7a5` | True | #5 (20 tok), #6 (18 tok), #7 (19 tok), #8 (28 tok), #9 (22 tok), #10 (22 tok), #11 (32 tok), #12 (22 tok) | 0 | 0 | 0 | 0 | 5.05 5.16 4.58 |
| fast-sg32-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `abdfcff9d05fdc150abca2fbfaf98690f628169912c1e977654ce5968772b820` | `287f41bcddf3e8572daf496e1ae738e97a86a3e3ffb804fbf31ba5d917f1c7a5` | True | none | 0 | 0 | 0 | 0 | 2.32 3.82 4.19 |
| portable-wg-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `ed24b1fc200cbb2db7346945b115c2b2b5d42ab9bcaff4b7fdbe0a40f26b477b` | `91672d40b56cba27d7f82d3dba22be593149d4ddb1929808f33e153accc21179` | True | reference | 0 | 0 | 0 | 0 | 4.35 5.0 4.48 |
| portable-wg-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `f6570c8e8bbd0c2a1b7a30679fe652ecd5b828df2f0800b08649fdde1b1ab4e6` | `91672d40b56cba27d7f82d3dba22be593149d4ddb1929808f33e153accc21179` | True | #5 (20 tok), #6 (18 tok), #7 (19 tok), #8 (28 tok), #9 (22 tok), #10 (22 tok), #11 (32 tok), #12 (22 tok) | 0 | 0 | 0 | 0 | 4.55 5.04 4.6 |
| portable-wg-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `ed24b1fc200cbb2db7346945b115c2b2b5d42ab9bcaff4b7fdbe0a40f26b477b` | `91672d40b56cba27d7f82d3dba22be593149d4ddb1929808f33e153accc21179` | True | none | 0 | 0 | 0 | 0 | 1.45 3.23 3.93 |
| portable-wg-f32 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `2534eae10238760a37d9f17fbad9d256e5dc997718f29ab54dc251c172ce2ca9` | `5a40352f5415baea9992825b7796ef232701dbc5aef6355bef1cb0f77aa6a00a` | True | reference | 0 | 0 | 0 | 0 | 5.3 5.17 4.56 |
| portable-wg-f32 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `ae0da51967e5eedb5595fe844a1f5b264d7d941e643d9a7eb4a89ac1394aa9b3` | `5a40352f5415baea9992825b7796ef232701dbc5aef6355bef1cb0f77aa6a00a` | True | #5 (20 tok), #6 (18 tok), #7 (19 tok), #8 (28 tok), #9 (22 tok), #10 (22 tok), #11 (32 tok), #12 (22 tok) | 0 | 0 | 0 | 0 | 4.32 4.95 4.58 |
| portable-wg-f32 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `c2428c55945ab84b59ac93c01a2fb694bbe82fd04e2ec0484ff7c07ffc768a20` | `2534eae10238760a37d9f17fbad9d256e5dc997718f29ab54dc251c172ce2ca9` | `5a40352f5415baea9992825b7796ef232701dbc5aef6355bef1cb0f77aa6a00a` | True | none | 0 | 0 | 0 | 0 | 2.04 3.15 3.87 |

* fast-sg32-f16: FLOOR=1 tokens equal True, raw logits equal False, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f16: FLOOR=1 tokens equal True, raw logits equal False, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f32: FLOOR=1 tokens equal True, raw logits equal False, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.

llama.cpp parity (exact greedy match): FLOOR=0 fast-sg32-f16 12/12, FLOOR=0 portable-wg-f16 12/12, FLOOR=0 portable-wg-f32 12/12, FLOOR=1 fast-sg32-f16 12/12, FLOOR=1 portable-wg-f16 12/12, FLOOR=1 portable-wg-f32 12/12, FLOOR=1 + adapter workgroup bytes fast-sg32-f16 12/12, FLOOR=1 + adapter workgroup bytes portable-wg-f16 12/12, FLOOR=1 + adapter workgroup bytes portable-wg-f32 12/12.

llama-server running at start / end of the three runs: false false false false false false. Model bytes 546689504.

### Ternary-Bonsai-2-4B PTQ1_0

| Tier | Run | Limits (binding / buffer / storage buffers / workgroup bytes) | Token SHA-256 | Raw logits SHA-256 (all prompts) | Prefill logits SHA-256 | Draft 7 equals plain | Prompts whose last-step logits differ from FLOOR=0 | Dawn + validation | Console | Page | WASM | Load avg before |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `60ac33ce26782260053a771ddd29f3f70ea3b0503b591256ca1f9e8694887f1a` | `973b2c4010d8ee8f1b0e321bbff7a744c7199eaf95d749b70c810ccfbefd026f` | True | reference | 0 | 0 | 0 | 0 | 2.95 3.34 3.81 |
| fast-sg32-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `60ac33ce26782260053a771ddd29f3f70ea3b0503b591256ca1f9e8694887f1a` | `973b2c4010d8ee8f1b0e321bbff7a744c7199eaf95d749b70c810ccfbefd026f` | True | none | 0 | 0 | 0 | 0 | 1.74 2.7 3.47 |
| fast-sg32-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `60ac33ce26782260053a771ddd29f3f70ea3b0503b591256ca1f9e8694887f1a` | `973b2c4010d8ee8f1b0e321bbff7a744c7199eaf95d749b70c810ccfbefd026f` | True | none | 0 | 0 | 0 | 0 | 2.79 2.84 3.4 |
| portable-wg-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `9b3d3d7baf36a9056d2ffc64a12b58678c9dc36a2f8ce27b497c59355c03420a` | `c88481db1e30183573dc92f250e47bb52b5a2a3b0cc1978a4a0a8a57a02b964e` | True | reference | 0 | 0 | 0 | 0 | 2.43 3.16 3.72 |
| portable-wg-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `9b3d3d7baf36a9056d2ffc64a12b58678c9dc36a2f8ce27b497c59355c03420a` | `c88481db1e30183573dc92f250e47bb52b5a2a3b0cc1978a4a0a8a57a02b964e` | True | none | 0 | 0 | 0 | 0 | 2.6 2.82 3.48 |
| portable-wg-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `9b3d3d7baf36a9056d2ffc64a12b58678c9dc36a2f8ce27b497c59355c03420a` | `c88481db1e30183573dc92f250e47bb52b5a2a3b0cc1978a4a0a8a57a02b964e` | True | none | 0 | 0 | 0 | 0 | 2.68 2.82 3.37 |
| portable-wg-f32 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `27c8af14058543eddb841153cdb8e03887df62d50fa95b438672b45d55895b03` | `127a55b6e8872abc8d3f0cc74d26252adaa438fa66f90f133bbd2adc593ffbd8` | True | reference | 0 | 0 | 0 | 0 | 2.06 2.96 3.62 |
| portable-wg-f32 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `27c8af14058543eddb841153cdb8e03887df62d50fa95b438672b45d55895b03` | `127a55b6e8872abc8d3f0cc74d26252adaa438fa66f90f133bbd2adc593ffbd8` | True | none | 0 | 0 | 0 | 0 | 2.89 2.86 3.45 |
| portable-wg-f32 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `6ffcb7d60c016356c96d4c67c9822b310ec30b8b21583dc3e5baa77061cb1515` | `27c8af14058543eddb841153cdb8e03887df62d50fa95b438672b45d55895b03` | `127a55b6e8872abc8d3f0cc74d26252adaa438fa66f90f133bbd2adc593ffbd8` | True | none | 0 | 0 | 0 | 0 | 3.27 2.98 3.4 |

* fast-sg32-f16: FLOOR=1 tokens equal True, raw logits equal True, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f16: FLOOR=1 tokens equal True, raw logits equal True, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f32: FLOOR=1 tokens equal True, raw logits equal True, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.

llama-server running at start / end of the three runs: false false false false false false. Model bytes 949549920.

### Ternary-Bonsai-2-2B PTQ1_0

| Tier | Run | Limits (binding / buffer / storage buffers / workgroup bytes) | Token SHA-256 | Raw logits SHA-256 (all prompts) | Prefill logits SHA-256 | Draft 7 equals plain | Prompts whose last-step logits differ from FLOOR=0 | Dawn + validation | Console | Page | WASM | Load avg before |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `0941bdec27a14b1a63d53bbbb013155141ce67b83bf1586f6e5fd67e16381f73` | `287f41bcddf3e8572daf496e1ae738e97a86a3e3ffb804fbf31ba5d917f1c7a5` | True | reference | 0 | 0 | 0 | 0 | 3.93 3.74 3.67 |
| fast-sg32-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `0941bdec27a14b1a63d53bbbb013155141ce67b83bf1586f6e5fd67e16381f73` | `287f41bcddf3e8572daf496e1ae738e97a86a3e3ffb804fbf31ba5d917f1c7a5` | True | none | 0 | 0 | 0 | 0 | 3.22 3.54 3.59 |
| fast-sg32-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `0941bdec27a14b1a63d53bbbb013155141ce67b83bf1586f6e5fd67e16381f73` | `287f41bcddf3e8572daf496e1ae738e97a86a3e3ffb804fbf31ba5d917f1c7a5` | True | none | 0 | 0 | 0 | 0 | 3.68 3.78 3.69 |
| portable-wg-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `f1e3e3631ae3d9743662b724cc28af9711bbb44bac34b3ca1fc73e3409299724` | `91672d40b56cba27d7f82d3dba22be593149d4ddb1929808f33e153accc21179` | True | reference | 0 | 0 | 0 | 0 | 3.64 3.7 3.66 |
| portable-wg-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `f1e3e3631ae3d9743662b724cc28af9711bbb44bac34b3ca1fc73e3409299724` | `91672d40b56cba27d7f82d3dba22be593149d4ddb1929808f33e153accc21179` | True | none | 0 | 0 | 0 | 0 | 5.55 4.04 3.77 |
| portable-wg-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `f1e3e3631ae3d9743662b724cc28af9711bbb44bac34b3ca1fc73e3409299724` | `91672d40b56cba27d7f82d3dba22be593149d4ddb1929808f33e153accc21179` | True | none | 0 | 0 | 0 | 0 | 5.71 4.31 3.89 |
| portable-wg-f32 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `485eedfae13600dd581e4d7ec374bf56ca148796d7e75178e8fe41cb69a64e22` | `5a40352f5415baea9992825b7796ef232701dbc5aef6355bef1cb0f77aa6a00a` | True | reference | 0 | 0 | 0 | 0 | 2.94 3.53 3.59 |
| portable-wg-f32 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `485eedfae13600dd581e4d7ec374bf56ca148796d7e75178e8fe41cb69a64e22` | `5a40352f5415baea9992825b7796ef232701dbc5aef6355bef1cb0f77aa6a00a` | True | none | 0 | 0 | 0 | 0 | 4.57 3.92 3.73 |
| portable-wg-f32 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `8828eccf2ddd0d97f2a7e07c4e9746cb53d14c406e3887da60f6960c3b83ce99` | `485eedfae13600dd581e4d7ec374bf56ca148796d7e75178e8fe41cb69a64e22` | `5a40352f5415baea9992825b7796ef232701dbc5aef6355bef1cb0f77aa6a00a` | True | none | 0 | 0 | 0 | 0 | 4.88 4.23 3.87 |

* fast-sg32-f16: FLOOR=1 tokens equal True, raw logits equal True, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f16: FLOOR=1 tokens equal True, raw logits equal True, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f32: FLOOR=1 tokens equal True, raw logits equal True, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.

llama-server running at start / end of the three runs: false false false false false false. Model bytes 429183456.

### Qwen3-1.7B Q4_K_M (token_embd Q6_K 257683456 B, 2 slices at the floor)

| Tier | Run | Limits (binding / buffer / storage buffers / workgroup bytes) | Token SHA-256 | Raw logits SHA-256 (all prompts) | Prefill logits SHA-256 | Draft 7 equals plain | Prompts whose last-step logits differ from FLOOR=0 | Dawn + validation | Console | Page | WASM | Load avg before |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `05a778324ba68d9b37efbf056ad058688e1a0181e28b5b055f79113dede13a96` | `b656244e59340fa1ec185be35ab59bf7e9635ea3775ae791417dee8dfb65baa0` | True | reference | 0 | 0 | 0 | 0 | 4.61 4.2 3.87 |
| fast-sg32-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `da26649666f9d25f2c927d275e5226edf4f0c432168eb14b0f743b1b196045b7` | `b656244e59340fa1ec185be35ab59bf7e9635ea3775ae791417dee8dfb65baa0` | True | #3 (13 tok) | 0 | 0 | 0 | 0 | 2.57 3.71 3.72 |
| fast-sg32-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `05a778324ba68d9b37efbf056ad058688e1a0181e28b5b055f79113dede13a96` | `b656244e59340fa1ec185be35ab59bf7e9635ea3775ae791417dee8dfb65baa0` | True | none | 0 | 0 | 0 | 0 | 2.32 3.31 3.56 |
| portable-wg-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `284b096c117ecf2025301584f887afa4ae6fa6d6c4cdaf5f57dff9c1e0c6a6a6` | `11bfddc17a64b0ad864f92d7cdc5f826ab392f6fc1a7d89a9961103be385dc3f` | True | reference | 0 | 0 | 0 | 0 | 4.44 4.21 3.88 |
| portable-wg-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `57a977a0889d5d4f372bcab233cb70cd2a6d6bc6995c4d1e4d5075c0c6038668` | `11bfddc17a64b0ad864f92d7cdc5f826ab392f6fc1a7d89a9961103be385dc3f` | True | #3 (13 tok) | 0 | 0 | 0 | 0 | 2.04 3.5 3.64 |
| portable-wg-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `284b096c117ecf2025301584f887afa4ae6fa6d6c4cdaf5f57dff9c1e0c6a6a6` | `11bfddc17a64b0ad864f92d7cdc5f826ab392f6fc1a7d89a9961103be385dc3f` | True | none | 0 | 0 | 0 | 0 | 2.11 3.19 3.5 |
| portable-wg-f32 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `5090190ed2cfaff1a8f27955efbfc9f1966b8ac3e761c312c24668c88adb0b3d` | `77200285653fa1fc94edd2b3973451eb54a667f9821fded62709509d7243ec50` | True | reference | 0 | 0 | 0 | 0 | 3.25 3.95 3.8 |
| portable-wg-f32 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `5090190ed2cfaff1a8f27955efbfc9f1966b8ac3e761c312c24668c88adb0b3d` | `77200285653fa1fc94edd2b3973451eb54a667f9821fded62709509d7243ec50` | True | none | 0 | 0 | 0 | 0 | 2.1 3.39 3.59 |
| portable-wg-f32 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `added3362aa4ecfb95d52e7a0e96aa3c0f4c501112bc11449cccf086730afca3` | `5090190ed2cfaff1a8f27955efbfc9f1966b8ac3e761c312c24668c88adb0b3d` | `77200285653fa1fc94edd2b3973451eb54a667f9821fded62709509d7243ec50` | True | none | 0 | 0 | 0 | 0 | 4.29 3.61 3.65 |

* fast-sg32-f16: FLOOR=1 tokens equal True, raw logits equal False, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f16: FLOOR=1 tokens equal True, raw logits equal False, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f32: FLOOR=1 tokens equal True, raw logits equal True, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.

llama-server running at start / end of the three runs: false false false false false false. Model bytes 1107409472.

### Llama-3.2-3B-Instruct Q4_K_M (token_embd Q6_K 326283264 B, tied head, 3 slices at the floor)

| Tier | Run | Limits (binding / buffer / storage buffers / workgroup bytes) | Token SHA-256 | Raw logits SHA-256 (all prompts) | Prefill logits SHA-256 | Draft 7 equals plain | Prompts whose last-step logits differ from FLOOR=0 | Dawn + validation | Console | Page | WASM | Load avg before |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `c7e3544a856ec332208d6e2269c66261ea1981d01e416732267c4e04b60ec23b` | `68277c5b615df11982ee8763852c48fe87d7847cc86eab4265e09726ca2405a1` | True | reference | 0 | 0 | 0 | 0 | 4.0 3.62 3.65 |
| fast-sg32-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `dd7d9d7f7d138d6772d3598821e8a997bdbbad14998cd022edd7adb8e65d4ad1` | `68277c5b615df11982ee8763852c48fe87d7847cc86eab4265e09726ca2405a1` | True | #3 (13 tok) | 0 | 0 | 0 | 0 | 5.39 3.94 3.75 |
| fast-sg32-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `c7e3544a856ec332208d6e2269c66261ea1981d01e416732267c4e04b60ec23b` | `68277c5b615df11982ee8763852c48fe87d7847cc86eab4265e09726ca2405a1` | True | none | 0 | 0 | 0 | 0 | 3.77 4.31 3.97 |
| portable-wg-f16 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `fa8ae59b229cac0bb6ca3f71c5165c32a99c7007337227d344e876c419bed9f3` | `9ee112ba3e6bd7bc3176642547969b5a5b54d60e7550257f8951691614f2b99e` | True | reference | 0 | 0 | 0 | 0 | 3.32 3.51 3.61 |
| portable-wg-f16 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `adc51acaee844fddd2e6b6e3ebeba15d46a53191cd1fcc5ebe3b0d2406a3ee01` | `9ee112ba3e6bd7bc3176642547969b5a5b54d60e7550257f8951691614f2b99e` | True | #3 (13 tok) | 0 | 0 | 0 | 0 | 7.63 4.9 4.12 |
| portable-wg-f16 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `fa8ae59b229cac0bb6ca3f71c5165c32a99c7007337227d344e876c419bed9f3` | `9ee112ba3e6bd7bc3176642547969b5a5b54d60e7550257f8951691614f2b99e` | True | none | 0 | 0 | 0 | 0 | 4.52 4.41 4.02 |
| portable-wg-f32 | FLOOR=0 | 4294967292 / 4294967292 / 10 / 32768 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `9985c0569485536c9a84cac41e00b712b7e00aec5fc8d28ec30abc354d72723c` | `4520a76c2c4df26248357e4fda442be555e7c71b1917c6e579ce6e86ae5200fd` | True | reference | 0 | 0 | 0 | 0 | 3.33 3.5 3.6 |
| portable-wg-f32 | FLOOR=1 | 134217728 / 268435456 / 8 / 16384 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `9985c0569485536c9a84cac41e00b712b7e00aec5fc8d28ec30abc354d72723c` | `4520a76c2c4df26248357e4fda442be555e7c71b1917c6e579ce6e86ae5200fd` | True | none | 0 | 0 | 0 | 0 | 4.95 4.57 4.04 |
| portable-wg-f32 | FLOOR=1 + adapter workgroup bytes | 134217728 / 268435456 / 8 / 32768 | `990b4e94fdaad092a2af93b6317c78d8061043f91c65ce0a1ec740f184593d5e` | `9985c0569485536c9a84cac41e00b712b7e00aec5fc8d28ec30abc354d72723c` | `4520a76c2c4df26248357e4fda442be555e7c71b1917c6e579ce6e86ae5200fd` | True | none | 0 | 0 | 0 | 0 | 4.43 4.46 4.06 |

* fast-sg32-f16: FLOOR=1 tokens equal True, raw logits equal False, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f16: FLOOR=1 tokens equal True, raw logits equal False, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.
* portable-wg-f32: FLOOR=1 tokens equal True, raw logits equal True, prefill equal True. With adapter workgroup bytes: tokens equal True, raw logits equal True, prefill equal True.

llama-server running at start / end of the three runs: false false false false false false. Model bytes 2019377696.

The slice counts come from `planRowSplit()` on the real tensor shapes in `sdk/tests/device-floor.node.ts`. The Llama run is the case above 256 MiB: on the old code `createBuffer` for `token_embd.weight` fails at that size (Gate 1). At the floor it loads with 0 Dawn errors and the same tokens.

## Kill gate hit: raw logits at 16384 bytes of workgroup storage

The plan kills the lane on any SHA-256 difference between floor and adapter on the same tier. The FLOOR=1 runs hit it:

* Ternary-Bonsai-2-2B Q2_0: prompts 5 to 12 (18 to 32 prompt tokens) differ on all three tiers. Prompts 1 to 4 (4 to 15 tokens) match.
* Qwen3-1.7B and Llama-3.2-3B: prompt 3 (13 tokens) differs on both f16 tiers. The f32 tier matches.
* Both PTQ1_0 models: no difference.

In every case the greedy tokens and the prefill logits still match.

The cause is code that existed before this lane. `attn256PrefillGeom()` picks the head-dim 256 prefill tile (Bonsai-2 hybrid layers) as the first of BK 32, BK 16 that fits `maxComputeWorkgroupStorageSize`. `tileFits()` sends head-dim 128 models (Qwen3, Llama) to the tiled prefill kernel only when it fits; otherwise they take the general kernel. Bytes for each choice, from `research/receipts/floor_attn_geom_m1.json`:

| Kernel | Reduce | Geometry | Workgroup bytes | Fits 16384 | Fits 32768 |
| --- | --- | --- | --- | --- | --- |
| attn256 prefill (head_dim 256) | subgroup | BQ 8, BK 32 | 16640 | False | True |
| attn256 prefill (head_dim 256) | subgroup | BQ 8, BK 16 | 8320 | True | True |
| attn256 prefill (head_dim 256) | subgroup | BQ 4, BK 16 | 8320 | True | True |
| attn256 prefill (head_dim 256) | workgroup | BQ 8, BK 32 | 21248 | False | True |
| attn256 prefill (head_dim 256) | workgroup | BQ 8, BK 16 | 12928 | True | True |
| attn256 prefill (head_dim 256) | workgroup | BQ 4, BK 16 | 10880 | True | True |
| tiled prefill (head_dim 128) | subgroup | G 1, 2, 4, 8, 16 | 31488 | False | True |
| tiled prefill (head_dim 128) | workgroup | G 1, 2, 4, 8, 16 | 32512 | False | True |

At 16384 bytes the 2B Q2_0 drops from BK 32 to BK 16, so the online softmax folds keys in blocks of 16 instead of 32 and rounds differently once a prompt spans more than 16 keys. The dense models lose the tiled kernel on the f16 tiers. The f32 tier never uses the tiled kernel, which is why it matches. Both PTQ1_0 runs use the universal script's prompts (13 tokens at most), so the BK 16 and BK 32 merges see one block and agree.

The isolation runs settle it. With `FLOOR_ADAPTER_WG=1` the device keeps 128 MiB bindings, 256 MiB buffers and 8 storage buffers, so the embedding and head are still split exactly as at the floor, and only workgroup storage returns to 32768. Every SHA then matches FLOOR=0 on all 15 model and tier pairs, and 2B Q2_0 parity stays 12/12 on all tiers.

Making the floor bit-exact to the adapter would mean pinning attention to the floor geometry on every device, or adding a BK 16 path that merges in the BK 32 order. Both are attention kernel or selection changes, outside this lane. I did not make either.

## Gate 3: JS heap during loadGguf, and load time

Peak of `performance.memory.usedJSHeapSize` above the value right after `gc()`, polled every 2 ms during `loadGguf` (Chrome with `--enable-precise-memory-info --js-flags=--expose-gc`).

| Model | Tier | Before (4f14025) peak above base MB | Before load ms | FLOOR=0 peak above base MB | FLOOR=0 load ms | FLOOR=1 peak above base MB | FLOOR=1 load ms | FLOOR=1 base / peak / after MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ternary-Bonsai-2-2B Q2_0 | fast-sg32-f16 | 1063.3 | 4561.299999952316 | 154.8 | 3251.800000011921 | 154.5 | 3896.800000011921 | 3 / 157.5 / 153.4 |
| Ternary-Bonsai-2-2B Q2_0 | portable-wg-f16 | 577.6 | 7689.100000023842 | 125.2 | 4388.200000047684 | 121.8 | 3919.099999964237 | 4.2 / 126 / 121.2 |
| Ternary-Bonsai-2-2B Q2_0 | portable-wg-f32 | 763.3 | 5471.300000011921 | 131.6 | 3838.699999988079 | 123.2 | 3862.300000011921 | 4.3 / 127.5 / 126.8 |
| Ternary-Bonsai-2-4B PTQ1_0 | fast-sg32-f16 | 864.4 | 7866.799999952316 | 137.4 | 6318.5 | 137.2 | 6282.600000023842 | 2.9 / 140.1 / 140.1 |
| Ternary-Bonsai-2-4B PTQ1_0 | portable-wg-f16 | 768.1 | 7292.600000023842 | 107.8 | 6694.899999976158 | 108.7 | 6115.700000047684 | 4 / 112.7 / 112.7 |
| Ternary-Bonsai-2-4B PTQ1_0 | portable-wg-f32 | 742.6 | 7154.699999988079 | 114 | 6065.400000035763 | 115.1 | 7199.199999988079 | 4.1 / 119.1 / 119.1 |
| Ternary-Bonsai-2-2B PTQ1_0 | fast-sg32-f16 | 876.8 | 4103.300000011921 | 132.5 | 3473 | 137.1 | 3529 | 2.9 / 140 / 128.3 |
| Ternary-Bonsai-2-2B PTQ1_0 | portable-wg-f16 | 596.4 | 4230.099999964237 | 119.9 | 3356.300000011921 | 116.5 | 3572.5 | 4 / 120.5 / 83.9 |
| Ternary-Bonsai-2-2B PTQ1_0 | portable-wg-f32 | 677.9 | 4040.800000011921 | 100.2 | 3788.2000000476837 | 105.6 | 3463.900000035763 | 4.1 / 109.7 / 109.7 |
| Qwen3-1.7B Q4_K_M | fast-sg32-f16 | not run | not run | 106.2 | 3142.399999976158 | 94.2 | 2992.2000000476837 | 2.9 / 97.1 / 97.1 |
| Qwen3-1.7B Q4_K_M | portable-wg-f16 | not run | not run | 88.3 | 2879.099999964237 | 88.6 | 2888.899999976158 | 3.9 / 92.5 / 92.5 |
| Qwen3-1.7B Q4_K_M | portable-wg-f32 | not run | not run | 110.8 | 2747.199999988079 | 109.4 | 2874 | 3.9 / 113.3 / 81.2 |
| Llama-3.2-3B-Instruct Q4_K_M | fast-sg32-f16 | not run | not run | 165.6 | 6344.699999988079 | 154.3 | 4949.799999952316 | 2.9 / 157.2 / 157.2 |
| Llama-3.2-3B-Instruct Q4_K_M | portable-wg-f16 | not run | not run | 127.7 | 5003.299999952316 | 126.4 | 4515.5 | 3.9 / 130.3 / 130.3 |
| Llama-3.2-3B-Instruct Q4_K_M | portable-wg-f32 | not run | not run | 127.7 | 4523.399999976158 | 122.3 | 4775.5 | 4 / 126.3 / 110.4 |

The 80 MB target is missed on every model and tier. The highest peak above base in the new runs is 165.6 MB (Llama-3.2-3B, FLOOR=0, fast tier), under the 200 MB kill line. Load time is lower than the old code on every row that has a before run but one. That exception is the 4B PTQ1_0 f32 tier at the floor: 7199.199999988079 ms against 7154.699999988079 ms before.

Where the remaining heap goes, measured phase by phase in the same Chrome setup:

`floor_heap_phases_before_4f14025_bonsai2_2b_m1.json` (model Ternary-Bonsai-2-2B-Q2_0.gguf, deviceLimits adapter):

| Phase | Base MB | Peak MB | After MB | After gc MB |
| --- | --- | --- | --- | --- |
| parseGguf (header, metadata, tensor table) | 2.1 | 44.5 | 44.5 | 27.6 |
| ggufTokenizer build | 27.5 | 76.3 | 76.3 | 43.4 |
| loadGgufModel (header only) | 35.4 | 109.5 | 109.5 | 55.8 |
| full loadGguf | 27.5 | 1059.1 | 358.3 | 35.4 |

Full load: peak before the first weight upload 315.5 MB, peak during the weight phase 1059.1 MB, heap at the first weight 490.5 MB. Header bytes fetched 15728640. Dawn errors 0.

`floor_heap_phases_bonsai2_2b_floor_m1.json` (model Ternary-Bonsai-2-2B-Q2_0.gguf, deviceLimits floor):

| Phase | Base MB | Peak MB | After MB | After gc MB |
| --- | --- | --- | --- | --- |
| parseGguf (header, metadata, tensor table) | 2.1 | 44.4 | 44.4 | 27.6 |
| ggufTokenizer build | 27.5 | 76.2 | 76.2 | 43.4 |
| loadGgufModel (header only) | 35.4 | 109.4 | 109.4 | 55.8 |
| full loadGguf | 27.5 | 164.8 | 161.1 | 35.4 |

Full load: peak before the first weight upload 152.2 MB, peak during the weight phase 164.8 MB, heap at the first weight 134.5 MB. Header bytes fetched 15728640. Dawn errors 0.

`floor_heap_phases_bonsai2_4b_ptq1_floor_m1.json` (model Ternary-Bonsai-2-4B-PTQ1_0.gguf, deviceLimits floor):

| Phase | Base MB | Peak MB | After MB | After gc MB |
| --- | --- | --- | --- | --- |
| parseGguf (header, metadata, tensor table) | 2.1 | 41.6 | 41.6 | 27.6 |
| ggufTokenizer build | 27.6 | 76.3 | 76.3 | 43.4 |
| loadGgufModel (header only) | 35.5 | 91.3 | 91.3 | 56 |
| full loadGguf | 27.6 | 152.3 | 87.2 | 35.5 |

Full load: peak before the first weight upload 152.3 MB, peak during the weight phase 138.7 MB, heap at the first weight 126.4 MB. Header bytes fetched 15728640. Dawn errors 0.


With the streaming loader the weight phase stays close to the level the header and tokenizer already reached. The 2B Q2_0 floor run reaches 152.2 MB before the first weight upload and 164.8 MB during the weights. The 4B PTQ1_0 reaches 152.3 MB before and 138.7 MB during. The old code reached 1059.1 MB during the weight phase. Parsing the header alone (`parseGguf`, 15728640 header bytes fetched) peaks at 44.4 MB from a 2.1 MB base, and building the tokenizer takes the heap from 27.5 MB to 76.2 MB. That code lives in `reader.ts` and `tokenizer.ts`. Getting under 80 MB would take a lazy vocabulary or a streaming metadata parser there, and that is outside this lane.

## Gate 4: fast decode speed, FLOOR=0 against the old code

The 2B Q2_0 gate05 runs from the SHA tables, fast tier:

| Run | Decode tok/s | Median | Cold TTFT ms | Cached hit TTFT ms | Load avg before |
| --- | --- | --- | --- | --- | --- |
| before 4f14025 | 51.35236866111833, 51.2985792171967, 53.67430096950962 | 51.35236866111833 | 4852 | 744.6000000238419 | 6.64 5.52 4.35 |
| FLOOR=0 | 56.12859619677119, 55.9411885303966, 51.97561772052367 | 55.9411885303966 | 6564.800000011921 | 769.8000000119209 | 3.54 5.14 4.49 |
| FLOOR=1 | 32.33780306121682, 32.32029240577295, 35.71161468866417 | 32.33780306121682 | 6787.200000047684 | 1263 | 5.05 5.16 4.58 |
| FLOOR=1 + adapter workgroup bytes | 54.457845065820095, 51.9841053836535, 44.09557889876486 | 51.9841053836535 | 6546.300000011921 | 1061.300000011921 | 2.32 3.82 4.19 |

Interleaved fast-tier rounds (PERF_ONLY, one Chrome launch per row, rounds in rotated order):

| Round | Config | Decode tok/s (3 runs x 192 tokens) | Median | Cold TTFT ms | Load avg before | llama-server | Token SHA-256 (first 16) | Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1 | before 4f14025 | 34.71275648357708, 35.579233649307206, 30.333349214725427 | 34.71275648357708 | 8679.799999952316 | 4.12 4.36 4.05 | false | `14d5cc48c91cebc0` | `floor_perf_before_4f14025_bonsai2_2b_m1_r1.json` |
| r1 | FLOOR=0 | 35.04201372310654, 27.163864948520715, 34.40511573448617 | 34.40511573448617 | 8678.5 | 3.22 4.11 3.98 | false | `14d5cc48c91cebc0` | `floor_perf_off_bonsai2_2b_m1_r1.json` |
| r1 | FLOOR=1 | 30.814403717206808, 28.983747856411092, 29.74846195779145 | 29.74846195779145 | 7183.300000011921 | 3.45 3.95 3.93 | false | `14d5cc48c91cebc0` | `floor_perf_on_bonsai2_2b_m1_r1.json` |
| r2 | before 4f14025 | 35.73433115060804, 35.94346901538549, 33.01927565044515 | 35.73433115060804 | 8668 | 3.25 3.78 3.87 | false | `14d5cc48c91cebc0` | `floor_perf_before_4f14025_bonsai2_2b_m1_r2.json` |
| r2 | FLOOR=0 | 21.177748949484407, 22.901129469350018, 35.353348387657256 | 22.901129469350018 | 4488.699999988079 | 3.54 3.74 3.84 | false | `14d5cc48c91cebc0` | `floor_perf_off_bonsai2_2b_m1_r2.json` |
| r2 | FLOOR=1 | 56.67823971077816, 56.65470293338612, 56.64966188220013 | 56.65470293338612 | 4568.199999988079 | 2.07 3.33 3.68 | false | `14d5cc48c91cebc0` | `floor_perf_on_bonsai2_2b_m1_r2.json` |
| r3 | before 4f14025 | 30.840276432275342, 22.70970810296653, 25.602530763291227 | 25.602530763291227 | 4681.699999988079 | 2.06 2.9 3.47 | false | `14d5cc48c91cebc0` | `floor_perf_before_4f14025_bonsai2_2b_m1_r3.json` |
| r3 | FLOOR=0 | 50.256545191422184, 50.52910052910053, 49.174841018964145 | 50.256545191422184 | 4543.900000035763 | 3.15 3.06 3.48 | false | `14d5cc48c91cebc0` | `floor_perf_off_bonsai2_2b_m1_r3.json` |
| r3 | FLOOR=1 | 50.82355445538657, 51.34684660449161, 51.1118841815869 | 51.1118841815869 | 4607.699999988079 | 4.1 3.26 3.52 | false | `14d5cc48c91cebc0` | `floor_perf_on_bonsai2_2b_m1_r3.json` |
| r4 | FLOOR=0 | 49.89811379889366, 50.16678486050534, 50.15756302521008 | 50.15756302521008 | 4571.900000035763 | 4.59 3.46 3.58 | false | `14d5cc48c91cebc0` | `floor_perf_off_bonsai2_2b_m1_r4.json` |
| r4 | FLOOR=1 | 52.440832464067086, 53.462464311348974, 51.43118722584299 | 52.440832464067086 | 4616.699999988079 | 3.5 3.35 3.53 | false | `14d5cc48c91cebc0` | `floor_perf_on_bonsai2_2b_m1_r4.json` |
| r4 | before 4f14025 | 52.255752237112205, 54.04946516570753, 53.2152011592094 | 53.2152011592094 | 5110.699999988079 | 4.18 3.69 3.65 | false | `14d5cc48c91cebc0` | `floor_perf_before_4f14025_bonsai2_2b_m1_r4.json` |
| r5 | FLOOR=1 | 51.31236063707608, 51.50191446874079, 51.03949548410252 | 51.31236063707608 | 5310.599999964237 | 3.36 3.51 3.58 | false | `14d5cc48c91cebc0` | `floor_perf_on_bonsai2_2b_m1_r5.json` |
| r5 | before 4f14025 | 51.253153007776, 51.14062332638705, 51.43118722584299 | 51.253153007776 | 4525.099999964237 | 2.54 3.26 3.49 | false | `14d5cc48c91cebc0` | `floor_perf_before_4f14025_bonsai2_2b_m1_r5.json` |
| r5 | FLOOR=0 | 51.47554237973319, 51.23390557939914, 51.35651098351095 | 51.35651098351095 | 4583.5 | 2.89 3.27 3.48 | false | `14d5cc48c91cebc0` | `floor_perf_off_bonsai2_2b_m1_r5.json` |
| r6 | before 4f14025 | 51.279297661720754, 49.88377863124901, 51.04768013651457 | 51.04768013651457 | 4545.5 | 2.37 3.06 3.39 | false | `14d5cc48c91cebc0` | `floor_perf_before_4f14025_bonsai2_2b_m1_r6.json` |
| r6 | FLOOR=1 | 53.04818775170115, 50.5170726549775, 50.5732517808147 | 50.5732517808147 | 4607.699999988079 | 4.0 3.38 3.48 | false | `14d5cc48c91cebc0` | `floor_perf_on_bonsai2_2b_m1_r6.json` |
| r6 | FLOOR=0 | 54.041818747518825, 53.54189442978211, 53.36238929381831 | 53.54189442978211 | 4556.5 | 3.71 3.37 3.47 | false | `14d5cc48c91cebc0` | `floor_perf_off_bonsai2_2b_m1_r6.json` |

Pooled over every run listed above (computed here from the per-run values, not stored in one JSON):

| Config | Rounds | Runs | Median tok/s | Max tok/s | Min tok/s |
| --- | --- | --- | --- | --- | --- |
| before 4f14025 | r1 to r6 | 18 | 42.91 | 54.05 | 22.71 |
| FLOOR=0 | r1 to r6 | 18 | 50.16 | 54.04 | 21.18 |
| FLOOR=1 | r1 to r6 | 18 | 51.33 | 56.68 | 28.98 |
| before 4f14025 | r4 to r6 | 9 | 51.28 | 54.05 | 49.88 |
| FLOOR=0 | r4 to r6 | 9 | 51.36 | 54.04 | 49.9 |
| FLOOR=1 | r4 to r6 | 9 | 51.43 | 53.46 | 50.52 |

Rounds 1 and 2 and the first row of round 3 ran while other processes loaded the machine. All three configs swing there: the old code itself ran 25.6 tok/s median in round 3. I picked rounds 4 to 6 after seeing the data. In those rounds every run is above 49 tok/s, and each config ran once per round in a different order. Inside one round the old code and FLOOR=0 still differ by as much as 5.75% (round 4: 53.22 against 50.16 medians, rounded), in both directions. So on this machine a single run pair can't resolve a 1.5% gate. Pooled over 9 runs each, the old code and FLOOR=0 medians are within 0.2% of each other.

On the default path the engine issues the same dispatches as before. With an unsplit head, `headGemv()` calls `gemv()` exactly as `encodeHead` did. `dstStride` defaults to `rows`, the value it had. The embed gather adds one range compare per thread. Tokens, raw logits and prefill logits match the old code bit for bit (2B Q2_0, 4B PTQ1_0 and 2B PTQ1_0, all tiers).

## Tests

`npm run typecheck && npm test && node sdk/tests/run-node.mjs device-floor && node sdk/tests/run-node.mjs universal-quants && node sdk/tests/run-node.mjs ptq1-repack` exits 0.

* typecheck: clean.
* npm test: every suite passes. wave2-neural-draft 20/20, wave4-eagle3-feature 3/3, wave7a-deltanet 11/11, wave7b-qwen35-engine 15/15, wave9d-score-head 8, wave10c-rewind-deltanet 5, wave11a-eagle-q08 6, wave14a-gpuresident-spec 9, demo-security-hardware 8, mtp-native 18, portable-wgsl-tier 7, universal-gguf-small-models 16, ggml-gemm-bias-qwen35 14, q1-0-bonsai 12, bonsai2-ternary 14, live-lora-hotswap 14. wave14a-compact-tokenizer skips its one case because `weights/qwen3.5-2b-g32-d8-v64k-w8e/tokenizer.compact.json` is not on this machine. That local asset is outside this lane.
* device-floor: 8 passed, 0 failed. 15241 WGSL builds over 3 tiers and 20 GGML types. Max storage buffers 8, max workgroup bytes 15616. 45 generators named in engine.ts, 48 swept. The analyzer flags attn256 BK 32 (21248 B) and the f32 r1t2x16y8 GEMM tile (24576 B).
* universal-quants: 9 passed, 0 failed.
* ptq1-repack: 4 passed, 0 failed, 9 real tensors identical.

## Files

Receipts: every `research/receipts/floor_*.json` named above. Two temporary GGUFs (`/tmp/Qwen3-1.7B-Q4_K_M.gguf`, 1107409472 B, and `/tmp/Llama-3.2-3B-Instruct-Q4_K_M.gguf`, 2019377696 B) were deleted right after their receipts were saved.
