# Qwen3.5-2B quality diagnosis, vocabulary sweep and Wave 22D checks

This summary records two public measurement sets behind the shipped clean-base export (`qwen3.5-2b-g32-d8-v140k-broad`, SHA-256 `b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535`):

1. The Lane 15C Apple M1 diagnosis that traced two bugs in the older 64K build (`v64k-w8e`) and measured the speed cost of 64K vs 140K vs the full 248K vocabulary in one session.
2. The Wave 22D GPU drift and 3-way benchmark checks (`fp32` vs `bf16` vs `sim4`) on the shipped `v140k-broad` weights.

## 1. Why the earlier 64K build failed the demo JSON prompt (Lane 15C)

An earlier public build (`qwen3.5-2b-g32-d8-v64k-w8e`) merged a Wave 8E job-scoring LoRA before 4-bit GPTQ and trimmed the tied embedding and LM head to 64,000 rows. Live runs on Apple M1 (Chrome 158.0.8127.108, macOS 27.0.1, AC power, greedy decode, 3 rounds in fresh Chrome profiles, alternating order) isolated two separate defects:

- The merged LoRA caused the wrong JSON structure. `w8e` inserted a bare name string before each person object (8 array elements instead of 4). Removing the LoRA while keeping the same 64K vocabulary (`base64k`) restored a clean 4-object JSON array.
- The 64K vocabulary trim caused corrupted words. Because the engine can only emit kept rows, dropping common in-word merges forced awkward fallback spellings: `ouncil` (id 6480), `bour` (id 14937), `ristol` (id 39276) and `ergen` (id 160235) were absent from the 64K list. As a result, `w8e` emitted `"counctl treasurer"`, `base64k` emitted `"harbou master"` and `"councl treasurer"`, and intermediate frequency-ranked keep lists still broke `"Bergen"` into `"Bergene"` (80K) and `"Berg"` (96K).

Keeping every English, code and Latin-script token plus all special and byte tokens produced the 140,189-row keep list (`v140k`), which matched the full untrimmed 248,320-row export (`vfull`) byte for byte on all four demo prompts and passed the JSON extraction check 4/4.

## 2. Same-session 64K vs 140K vs full 248K speed sweep (Lane 15C, Apple M1)

All six variants ran in one M1 session with the same four demo prompts (greedy decode, 3 rounds each, alternating order) and the earlier `qwen35-2b-eagle-w12a-v8k.eagl1` drafter at K=2 with GPU-resident rounds (`gpuResident: 2, gpuResidentDepth: 2`). Every non-w8e variant shared all 307 non-embedding tensors byte for byte; rows beyond the base 64K set were quantized with round-to-nearest 4-bit g32 from the bf16 base weights.

| variant | vocab rows | plain mean tok/s | EAGL1 mean tok/s | EAGL1 exact | JSON check |
|---|---:|---:|---:|---|---|
| `w8e` (older LoRA build) | 64,000 | 52.06 | 88.90 | 12/12 | FAIL (8 elements, `"counctl treasurer"`) |
| `base64k` (no LoRA) | 64,000 | 52.62 | 83.95 | 12/12 | FAIL (`"harbou master"`, `"councl treasurer"`) |
| `v80k` (no LoRA) | 80,000 | 50.70 | 79.69 | 12/12 | FAIL (`"Bergene"`) |
| `v96k` (no LoRA) | 96,000 | 51.25 | 82.24 | 12/12 | FAIL (`"Berg"`) |
| `v140k` (no LoRA) | 140,189 | **49.35** | **79.46** | **12/12** | **PASS 4/4** |
| `vfull` (full untrimmed, no LoRA) | 248,320 | **44.85** | **72.91** | **12/12** | **PASS 4/4** |

Measured vocabulary speed deltas in that session:

- Full 248K (`vfull`) vs 140K (`v140k`): **9.1% slower plain** (44.85 vs 49.35 tok/s) and **8.2% slower with the drafter** (72.91 vs 79.46 tok/s). That lines up with the ~10% byte-arithmetic bound from the 108,131 dropped rows.
- 140K (`v140k`) vs 64K (`base64k`): 6.2% slower plain and 5.4% slower with the drafter.
- Full 248K (`vfull`) vs 64K (`base64k`): 14.8% slower plain and 13.2% slower with the drafter.

After Lane 15C, the shipped `qwen3.5-2b-g32-d8-v140k-broad` export recalibrated the full zero-LoRA base model with GPTQ on a broad public corpus (instead of mixing RTN rows onto a narrow-calibration body), which also fixed the TypeScript-stripped code refactor check from 5/7 to 7/7 in the Wave 0 shootout.

## 3. Wave 22D hidden-state drift and 3-way quality checks (`v140k-broad`)

Wave 22D evaluated the exact shipped `qwen3.5-2b-g32-d8-v140k-broad` weights loaded into a PyTorch 4-bit simulator (`sim4`) against `bf16` and `fp32` on an NVIDIA L4 with TF32 off.

### Hidden-state drift

Receipt: [`receipts/w22d-drift-v140k-broad-gpu.json`](receipts/w22d-drift-v140k-broad-gpu.json).

| prompt set | pair | positions | mean cosine | p50 cosine | argmax agreement |
|---|---|---:|---:|---:|---:|
| Matched 30 prompts (`p30`, same set behind the old 0.8667 figure) | `bf16` vs `fp32` | 5,128 | 0.9996 | 0.9999 | 98.09% |
| Matched 30 prompts (`p30`) | `sim4` vs `fp32` | 5,128 | **0.9261** | 0.9836 | **86.60%** |
| Matched 30 prompts (`p30`) | `sim4` vs `bf16` | 5,128 | 0.9260 | | 86.53% |
| Public 24 prompts (`pub24`, matches CPU confound receipt) | `sim4` vs `fp32` | 2,021 | 0.8463 | 0.9504 | 83.18% |

On the exact 30 prompts behind the withdrawn 0.8667 cosine and 75.99% argmax figures from the older LoRA build, the shipped clean base measures 0.9261 cosine and 86.60% argmax against `fp32`.

### Downstream benchmarks (GSM8K and HumanEval)

Receipt: [`receipts/w22d-scores-gsm8k-humaneval-3way.json`](receipts/w22d-scores-gsm8k-humaneval-3way.json). Greedy decode, 512-token generation cap across all three precisions.

| benchmark | `fp32` | `bf16` | `sim4` (shipped weights) | `sim4` vs `bf16` retention (McNemar p) | `sim4` vs `fp32` retention (McNemar p) |
|---|---:|---:|---:|---|---|
| GSM8K flex (n=200) | 136 / 200 (68.0%) | 135 / 200 (67.5%) | 134 / 200 (67.0%) | 99.26% (p = 1.00) | 98.53% (p = 0.88) |
| GSM8K strict (n=200) | 128 / 200 (64.0%) | 125 / 200 (62.5%) | 126 / 200 (63.0%) | 100.80% (p = 1.00) | 98.44% (p = 0.88) |
| HumanEval pass@1 (n=164) | 88 / 164 (53.66%) | 87 / 164 (53.05%) | 87 / 164 (53.05%) | 100.00% (p = 1.00) | 98.86% (p = 1.00) |

Out-of-vocabulary impact of the 140,189-token keep list across all 364 problems:

- In `bf16`, 37 of 117,449 generated tokens fell outside the 140K keep list (0.032%, occurring in 8 HumanEval problems and 0 GSM8K problems).
- In `fp32`, 37 of 115,902 generated tokens fell outside the 140K keep list (0.032%, 8 HumanEval problems and 0 GSM8K problems).
- Note that these downstream scores come from the PyTorch 4-bit simulator (`sim4`) running the exact shipped safetensors weights, not from a browser WebGPU run of all 364 problems.
