# Quantized hidden-state drift (sim4 vs fp32 vs bf16)

This folder holds the scripts behind one question: why did an EAGLE drafter trained on bf16 features lose most of its acceptance when it ran against the 4-bit WebGPU engine?

The answer we measured is that 4-bit weights move the target's hidden states a lot, and bf16 barely moves them at all. A drafter has to be trained on the features of the model it will actually draft for.

## What is in here

| file | what it does | hardware |
|---|---|---|
| `w12a_common.py` | EAGLE drafter block, group-32 4-bit quantizer, EAGL1 reader and writer, loader that puts the engine's exact g32 weights into a Hugging Face Qwen3.5-2B ("sim4"), greedy replay simulator | any |
| `w12a_confound_check.py` | CPU-only check: fp32 vs bf16 vs sim4 on identical token prefixes, plus fp32 greedy continuations | CPU, about 10 min, 4 threads |
| `w12a_gen.py` | stage 1: self-distilled transcripts and teacher-forced features under sim4 and bf16 | one CUDA GPU |
| `w12a_train.py` | stage 2: hot vocabulary, K=1..4 rollout training on sim4 features, replay eval, 4-bit EAGL1 export | one CUDA GPU |
| `prompts/public-prompts.jsonl` | 32 prompts written for this repo, 8 domains | |
| `receipts/` | the JSON receipts the numbers below come from (local paths removed) | |

Every path is a CLI flag. Nothing reads a hardcoded location.

```bash
pip install torch transformers safetensors numpy
# 1. Build the engine weights (see tools/README.md), then:
python research/quant-drift/w12a_confound_check.py \
  --engine-dir weights/qwen3.5-2b-g32-d8-v140k-broad \
  --prompts research/quant-drift/prompts/public-prompts.jsonl \
  --out-json my-confound.json --out-npz my-confound.npz
# 2. Drafter training (GPU):
python research/quant-drift/w12a_gen.py --engine-dir ENGINE --train-prompts train.jsonl --eval-prompts eval.jsonl --out OUT
python research/quant-drift/w12a_train.py --out OUT --select-set public_eval
```

The published numbers came from a larger prompt set (6 benchmark prompts plus 8 domains of synthetic and public prompts). That set isn't shipped here, so a run on `public-prompts.jsonl` reproduces the method and should land close to the receipts, not on them.

## Qwen3.5-2B (hybrid Gated DeltaNet + attention)

### The shipped weights, `qwen3.5-2b-g32-d8-v140k-broad`

Zero LoRA, GPTQ 4-bit g32 on a broad public corpus, int8 `down_proj`, 140,189 kept vocabulary rows. Measured on Dec 6, 2026 with `w12a_confound_check.py` on `prompts/public-prompts.jsonl` (24 selected prompts, 2,021 identical-prefix positions including 224 fp32-generated continuation tokens; fp32 reproduced its own greedy output 224/224). The earlier `v64k-w8e` build ran in the same CPU session with the same prompts, so the two rows compare directly. Receipts: `receipts/qwen35-2b-v140k-broad-drift-public-prompts.json` and `receipts/qwen35-2b-v64k-w8e-drift-public-prompts.json`.

| pair | mean cosine | mean rel L2 | argmax agreement |
|---|---:|---:|---:|
| bf16 vs fp32 | 0.9992 | 0.0314 | 98.17% |
| `v140k-broad` sim4 vs fp32 (shipped) | 0.8463 (p50 0.9504) | 0.4421 | 83.18% |
| `v64k-w8e` sim4 vs fp32 (LoRA merged, earlier build) | 0.7967 (p50 0.8978) | 0.5656 | 77.24% |
| `v140k-broad` sim4 vs fp32, continuations only (224) | 0.9812 | 0.1909 | 90.18% |
| `v64k-w8e` sim4 vs fp32, continuations only (224) | 0.9282 | 0.3700 | 82.59% |

On the shipped weights the drift is quantization alone. The `v64k-w8e` rows mix quantization with a merged job-scoring fine-tune, which moves the hidden states further. 99.90% of fp32's argmax tokens fall inside the 140K kept vocabulary.

On the exact 30 prompts behind the earlier 0.8667 figure (`p30`, NVIDIA L4, TF32 off), the shipped weights give 0.9261 cosine and 86.60% argmax against fp32 (`receipts/w22d-drift-v140k-broad-gpu.json`). In the same PyTorch 4-bit simulator (`receipts/w22d-scores-gsm8k-humaneval-3way.json`), they score 134/200 flex (126/200 strict) on GSM8K and 87/164 on HumanEval against 136/200 (128/200) and 88/164 in fp32, with 37 of 117,449 bf16 tokens falling outside the 140K keep list. See [QUALITY_DIAGNOSIS_SUMMARY.md](QUALITY_DIAGNOSIS_SUMMARY.md) for the Wave 22D tables and the earlier 64K vs 140K vs 248K vocabulary diagnosis.

### The earlier build, `qwen3.5-2b-g32-d8-v64k-w8e`

This is the run the drafter story started from, and where the older 0.8667 figure comes from. It used the fine-tuned `v64k-w8e` build, not the shipped clean base. Engine weights `qwen3.5-2b-g32-d8-v64k-w8e`: GPTQ 4-bit g32, int8 `down_proj`, 64K vocabulary, Wave 8E job-scoring LoRA merged. CPU, `float32`, 5,128 identical-prefix positions over 30 prompts from a larger set that isn't shipped, plus 256 fp32-generated continuation tokens (fp32 reproduced its own greedy output 256/256). Receipt: `receipts/qwen35-2b-sim4-vs-fp32-confound.json`.

| pair | mean cosine | mean rel L2 | argmax agreement |
|---|---:|---:|---:|
| bf16 vs fp32 | 0.9997 | 0.0193 | 98.81% |
| sim4 vs fp32 | 0.8667 (p50 0.9211) | 0.4721 | 75.99% |
| sim4 vs bf16 | 0.8665 | 0.4725 | 75.78% |
| bf16 vs fp32, continuations only (256) | 0.9999 | 0.0122 | 98.83% |
| sim4 vs fp32, continuations only (256) | 0.9061 | 0.4240 | 80.08% |

So bf16 is close to noiseless and almost all of the drift comes from the 4-bit weights. 99.24% of fp32's argmax tokens fall inside the 64K kept vocabulary.

A drafter retrained on sim4 features (`qwen35-2b-eagle-w12a-v8k.eagl1`, 25.93 MiB, 30.2 MB VRAM) then ran live in Chrome 158 on an Apple M1 (AC power), K=2, 2 reps per prompt. Receipt: `receipts/qwen35-2b-w12c-m1-live-v8k.json`.

| prompt | plain decode tok/s | with drafter tok/s | speedup |
|---|---:|---:|---:|
| json_autofill | 50.44 | 97.47 | 1.93x |
| cold_math | 53.00 | 93.22 | 1.76x |
| code_edit | 52.77 | 79.31 | 1.50x |
| cover_letter | 49.47 | 75.50 | 1.53x |
| essay | 52.98 | 66.73 | 1.26x |
| cold_general | 50.32 | 62.94 | 1.25x |
| mean | 51.50 | 79.20 | 1.54x |

Median drafter call at K=2: 1.5 ms. WGSL vs CPU parity: 8/8 chains, max relative hidden error 2.7e-6. Exactness gate: 72/72 runs produced the same token ids as plain greedy decode.

## Gemma 4 E2B (plain Transformer with per-layer embeddings)

The same check on a second architecture. 6,797 positions over 33 prompts, TF32 off. Receipt: `receipts/gemma4-e2b-drift.json`.

| pair | mean cosine | mean rel L2 | argmax agreement |
|---|---:|---:|---:|
| bf16 vs fp32 | 0.9998 | 0.0216 | 99.21% |
| ptq_sim4 (plain 4-bit g32 PTQ) vs fp32 | 0.9008 | 0.4444 | 82.42% |
| qat_mobile (Google's shipped 2/4/8-bit QAT checkpoint) vs fp32 | 0.4896 | 1.1847 | 78.28% |

The QAT checkpoint keeps most of the argmax decisions but turns the final-norm feature space a long way (cosine 0.49). That is why a drafter trained on bf16 features does badly against it.

A v8k drafter trained on `qat_mobile` features (`gemma4-e2b-eagle-w13b-v8k.eagl1`, 21.14 MiB) against the older bf16-trained drafter, offline replay on 8 held-out domains. Receipt: `receipts/gemma4-e2b-w13b-train-v8k.json`.

| | alpha1 | tau at K=4 |
|---|---:|---:|
| older bf16-trained drafter | 0.2002 | 1.252 |
| new qat-trained v8k drafter | 0.5738 | 2.048 |

tau went up in all 8 of 8 domains. Live on the M1 it stayed exact: 84/84 runs matched plain greedy by SHA-256, with 0 WebGPU errors and 0 device losses. Receipt: `receipts/gemma4-e2b-w13b-m1-live-webgpu.json`.

### It did not get faster on Gemma, and why

Wall clock on Gemma 4 E2B went down, to 0.39x to 0.80x of plain decode, even with live tau up to 2.472. The cause is the verify pass. Call `r` the cost of one multi-column verify pass divided by one plain decode step. Speedup is about `tau / (r + d/T)` where `d/T` is the drafter's share. On Gemma's current WebGPU verify path, `r` is about 2.06 at 2 columns and 3.47 at 4 columns. With `r` above 2 at 2 columns, no drafter can win there. On Qwen3.5-2B the fused verify kernel gets `r` near 1.25 (K=2) and 1.45 (K=3), which is why the same idea pays off on that engine. Better acceptance needs a cheap verify pass to turn into speed.

## Exactness, all waves

Live greedy runs on the M1 that matched plain decode token for token: 60 (rewindable DeltaNet) + 288 (EAGL1 wiring) + 144 (Qwen drafter v8k and v12k) + 84 (Gemma drafter) + 144 (GPU-resident rounds, `receipts/qwen35-2b-w14a-m1-gpuresident-run1.json` and `-run2-quiet.json`) = 720 of 720, 0 mismatches.

## Prior art

Rolling back a linear-attention state by replaying from saved inputs is known datacenter work in 2026: ReplaySSM (arXiv:2610.13778), SpecLA (arXiv:2607.16673), HybridSpec (arXiv:2611.04055) and TreeWY (arXiv:2608.20961). This repo is a browser WebGPU implementation of that pattern for Qwen3.5-2B, plus the drift measurements above. It is not the first rewindable DeltaNet.
