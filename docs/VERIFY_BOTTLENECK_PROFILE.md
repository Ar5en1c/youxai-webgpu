# Where the K+1 verify pass spends its time (Apple M1)

GPU-resident speculation at K = 2 runs 85.32 tok/s mean on the M1. Almost all of the rest is the verify pass, so this note times it kernel by kernel.

Setup: Apple M1, Chrome 158, AC power. Weights `qwen3.5-2b-g32-d8-v64k-w8e`, drafter `qwen35-2b-eagle-w12a-v8k.eagl1`, K = 2, so the verify pass runs C = 3 columns. Two prompts from the demo page (json at position 185, prose at position 91). Each of the 245 verify dispatches ran in its own timestamped compute pass, median of 5. The plain single-token step was profiled the same way. Receipt: `research/quant-drift/receipts/qwen35-2b-w14a-m1-verify-kernels.json`. Both GPU-resident generations in this run matched plain greedy decoding, with 0 WebGPU errors.

Chrome quantizes timestamps to 0.0655 ms, so small kernels read as 0 and the per-kernel figures are approximate. The sum of the per-kernel medians (21.50 to 21.76 ms) sits close to the whole pass timed in one go (20.64 to 20.97 ms).

## Per round

| Stage | json | prose |
| :--- | ---: | ---: |
| drafter chain, K = 2 | 0.86 | 0.84 |
| verify pass, C = 3 | 20.95 | 20.79 |
| accept | 0.01 | 0.02 |
| commit | 0.27 | 0.02 |
| replay | 0.59 | 0.84 |
| round total | 22.68 | 22.51 |
| plain single-token step, whole pass | 18.68 to 19.60 | 18.87 to 20.38 |

The verify pass is 92% of a round.

## Verify pass by kernel (ms)

| Kernel | Dispatches | json | prose | plain step (C = 1) |
| :--- | ---: | ---: | ---: | ---: |
| `g32-gemvw-swiglu-o16-c3-w128r4` (FFN gate and up, 4-bit) | 24 | 6.42 | 6.36 | 6.42 to 6.49 |
| `g32-gemvw8-add-c3-w256r4` (FFN down, int8) | 24 | 6.03 | 5.83 | 5.31 to 5.64 |
| `g32-gemvw-store-c3-w256r4` (input projections) | 24 | 4.19 | 4.33 | |
| `g32-gemvw-add-c3-w256r4` (output projections) | 24 | 1.57 | 1.57 | 0.98 |
| `g32-gemvw-store-c3-w64r8` (LM head, 64K rows) | 1 | 1.38 | 1.38 | |
| `a256-decode-u4` (full attention, 6 layers) | 18 | 1.11 | 1.05 | 0.39 |
| `delta-rec-split` (DeltaNet recurrence, 18 layers) | 18 | 0.98 | 0.92 | 0.46 to 0.52 |
| everything else | 112 | 0.07 | 0.07 | |

The plain step's input projections and LM head share one kernel family there (4.72 to 4.85 ms together, against 5.57 to 5.70 in the verify pass).

## The top two

1. FFN gate and up, `g32-gemvw-swiglu-o16-c3-w128r4`: 6.36 to 6.42 ms, about 30% of the pass. Those weights are 339.7 MB, so the kernel streams about 53 GB/s. It costs the same at C = 3 as at C = 1.
2. FFN down, `g32-gemvw8-add-c3-w256r4`: 5.83 to 6.03 ms, about 28% of the pass. The int8 down weights are 320.9 MB, about 53 to 55 GB/s. At C = 1 the same matrix takes 5.31 to 5.64 ms, so the extra columns add 0.2 to 0.7 ms here.

Together they read 660.6 MB of the 999 MB of weights and take about 57% of the verify pass. The M1's memory peak is 68.25 GB/s, so both already run at roughly 78% to 81% of it. They are bound by weight bandwidth, not by the extra columns.

## What 100 tok/s needs

At the measured mean tau of 1.934 tokens per round, 100 tok/s means a round of 19.34 ms or less. The stages around the verify pass take about 1.7 ms, which leaves the verify pass about 17.6 ms. That is faster than a plain single-token step today (18.7 ms at best in this run).

Timed as whole passes, three columns cost about 1.5 to 1.9 ms more than one. By kernel, the extra sits in attention (+0.7), the LM head and projections (+1.3 to 1.6), the DeltaNet recurrence (+0.4 to 0.5) and FFN down (+0.2 to 0.7). Per-kernel passes add their own overhead, which is why those parts sum to more than the whole-pass difference. Removing all of the extra would bring a round to about 20.9 ms, which at tau 1.934 is about 92 to 93 tok/s. It would not reach 100 on its own.

Two ways to get there from these numbers: read fewer FFN bytes per pass (the int8 down matrix alone is 320.9 MB), or raise acceptance. At today's 22.5 to 22.7 ms round, 100 tok/s needs a tau of about 2.25 to 2.27.
