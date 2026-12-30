# v0.5.0 fast verify receipt: row-first ternary verify kernel, K = 1 to 4 MTP drafts, automatic K

Branch `feat/fast-verify-k4-mtp`, on top of `e9d56d4` (`origin/main`). Code commits `c2ef248` and `f698579`. Every number is copied or computed from a JSON file in `research/receipts/`, named next to its table.

Machine: Apple M1, Chrome 159.0.8154.113, tier `fast-sg32-f16` unless a row says otherwise. Trunk `Ternary-Bonsai-2-4B-PTQ1_0.gguf` (949,549,920 B, SHA-256 `56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60`) plus the MTP side-load `Ternary-Bonsai-2-4B-MTP-Q4_0.sideload.gguf` (67,885,248 B, SHA-256 `a05b9b9c28051d249d18ca7c7c166f3b25247b75b1a32d85edb8bb154f48cf74`). llama-server was not running at the start or end of any run.

## Result

The 12 prompt suite now averages 57.92 tok/s with the default settings. The engine we started from gives 50.17 tok/s at K = 1 in the same runs, and 37.52 with drafting off. The median paired speedup is 1.538 over plain decoding and 1.156 over the old K = 1. All 12 outputs are SHA-256 equal across the old and new engines and every K.

The target was 65 to 90+ tok/s. The suite average misses it. With automatic K, one prompt of 12 passes 65 (`json-resume`, 70.4 tok/s), and with K fixed at 3 `math-word` reaches 65.6. On this M1 with these weights the suite average can't go far above 72 tok/s, for the reason given under "The wall".

| Gate | Result |
| --- | --- |
| Suite average of 65 tok/s or more | MISS. 57.92 with automatic K. The best fixed K is 2, at 56.82. |
| Cheaper K+1 column verify | PASS. The B = 4 pass went from 49.4 to 42.6 ms and B = 5 from 69.9 to 51.7 ms. |
| K = 2, 3, 4 pay off | PARTIAL. K = 2 beats the new K = 1 by 1.062 (median paired) and K = 3 by 1.043. K = 4 loses to it (0.949). |
| SHA-256 parity, fast tier | PASS. 12 of 12 prompts, 3 rounds, 8 arms. |
| SHA-256 parity, `deviceLimits: 'floor'` | PASS. 4 of 4 prompts, 2 rounds, 6 arms. |
| 2B `Q2_0` against llama.cpp token ids | PASS. 12 of 12 on each of the three tiers. |
| Errors | 0 console, 0 page, 0 device (Dawn), 0 WASM calls. |
| Offline checks | PASS. 28 of 28 Node suites, `check:facts` 79 of 79, `tsc` clean. |

## The brief's starting point needed a correction

The brief assumed the verify pass re-read the ternary weights for each column, and that K above 1 was missing. The shipped kernel (`ggmlQ2McWgsl`) already read each weight once for all columns, and the engine already accepted K = 1 to 4. The extra cost per column was arithmetic: one f32 multiply-add per weight per column, plus the 2-bit decode around it. So the work went into making each column cheaper.

## What changed

* `src/decoder/gguf/wgsl.ts`: `ggmlQ2McWgsl` now decodes one row at a time. Activations stay in f16 registers and the block scale is applied once per 16-weight word. Rows per thread are chosen by mode and column count. Passes wider than 6 columns are split into groups (`q2McGroups`), because past that point the registers spill.
* `ggmlQ4McWgsl` does the same job for the side-load's `Q4_0` matrices. Only the drafter uses it.
* `src/decoder/engine.ts` and `src/decoder/mtpModel.ts`: with `drafter: 'mtp'` and no `draft` value on a GGUF MTP layer, the engine picks K from 1 to 3 per batch from the acceptance it's seeing (`MtpAutoDraft`). Setting `draft` still fixes K.
* Rollback for K = 2 to 4 uses the existing GPU commit and replay pass. Its cost doesn't grow with K (2.2 to 2.3 ms).
* `sdk/tests/fast-verify-mtp.node.ts`: small-M parity, column groups, K = 2 to 4 rollback, automatic K.
* `scripts/profile-verify-chrome.mjs` and `scripts/bench-fast-verify-chrome.mjs`: the two Chrome harnesses behind the tables. The A/B script builds the old engine from `e9d56d4` with `git archive`, and both engines run in one page.

## Verify cost breakdown

`v050/verify_profile_old_m1.json` and `v050/verify_profile_new_m1.json`, run back to back. GPU timestamps, median of 5 passes, in ms. B is the number of verify columns, K + 1. "Draft" covers the MTP sync pass and the K - 1 draft steps after it. "Rollback" is commit plus replay.

| B | Engine | Plain step | Verify | Draft | Rollback | Verify / step | Round / step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | old | 27.9 | 30.7 | 2.8 | 2.2 | 1.10 | 1.28 |
| 2 | new | 25.3 | 27.8 | 2.3 | 2.2 | 1.10 | 1.27 |
| 3 | old | 25.9 | 40.6 | 6.0 | 2.2 | 1.57 | 1.88 |
| 3 | new | 25.7 | 34.9 | 4.6 | 2.2 | 1.36 | 1.62 |
| 4 | old | 27.3 | 49.4 | 9.8 | 2.3 | 1.81 | 2.26 |
| 4 | new | 28.4 | 42.6 | 7.5 | 2.3 | 1.50 | 1.84 |
| 5 | old | 27.3 | 69.9 | 13.7 | 2.2 | 2.56 | 3.14 |
| 5 | new | 27.6 | 51.7 | 10.4 | 2.3 | 1.88 | 2.34 |

The plain step uses the same amount of work in both engines but moved between 25.3 and 28.4 ms, so read the ratios as good to about 10%. B = 1 is the plain step. A round at K = 4 costs 2.34 steps, down from 3.14.

Inside the verify pass, by kernel family (ms per pass):

| Part | Old B2 | Old B3 | Old B4 | Old B5 | New B2 | New B3 | New B4 | New B5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ternary matmuls | 26.4 | 35.3 | 42.5 | 63.0 | 23.1 | 29.9 | 36.7 | 44.2 |
| DeltaNet recurrence | 2.5 | 2.7 | 3.0 | 3.2 | 2.4 | 2.8 | 3.3 | 3.4 |
| Attention | 1.0 | 1.4 | 1.8 | 2.2 | 1.0 | 1.4 | 1.8 | 2.2 |
| Hadamard and casts | 1.4 | 1.4 | 1.4 | 1.5 | 1.4 | 1.4 | 1.4 | 1.5 |
| F32 matmuls | 0.5 | 0.6 | 0.7 | 0.9 | 0.5 | 0.6 | 0.7 | 0.9 |

The ternary matmuls are 83% to 86% of the new verify pass. In the K = 4 draft chain the `Q4_0` matmuls fell from 9.7 to 6.2 ms.

B = 8 was measured one kernel at a time, since MTP never drafts 7 tokens. `v050_wordfold_c1_c5_m1.json` and `v050_wordfold_c6_c16_m1.json` hold those sweeps. For the 8192 x 2560 shape, 8 columns in one pass took 0.511 ms on the old kernel and 0.475 ms at the best row-first geometry. Two groups of 4 take about 0.36 ms (twice the 0.178 ms C = 4 time), which is why wide passes are split.

| Columns | Speedup on `store` matrices | Speedup on the fused SwiGLU |
| --- | --- | --- |
| 1 | 1.02 to 1.05 | 1.03 |
| 2 | 1.11 to 1.13 | 1.17 |
| 3 | 1.24 to 1.25 | 1.19 |
| 4 | 1.18 to 1.24 | 1.34 |
| 5 | 1.53 to 1.89 | 1.38 |

That table takes the fastest geometry in the sweep for each shape. The engine uses one geometry per mode and column count.

## Live A/B on the 12 prompt suite

`v050/final_m1_part1.json` to `final_m1_part6.json`. 12 prompts, 3 rounds, 128 tokens, greedy, arm order rotated every round, both engines in one page. Tok/s is the mean over prompts of each prompt's median. Speedups are medians of the 36 paired ratios. Tau is tokens per trunk pass.

| Arm | tok/s | Tau | vs new plain | vs old K = 1 |
| --- | ---: | ---: | ---: | ---: |
| Old, plain | 37.52 | 1.000 | | |
| Old, K = 1 | 50.17 | 1.852 | | 1.000 |
| New, plain | 37.48 | 1.000 | 1.000 | |
| New, K = 1 | 54.35 | 1.852 | 1.453 | 1.095 |
| New, K = 2 | 56.82 | 2.511 | 1.547 | 1.154 |
| New, K = 3 | 54.99 | 2.969 | 1.532 | 1.141 |
| New, K = 4 | 49.49 | 3.322 | 1.388 | 1.028 |
| New, automatic K (default) | 57.92 | 2.688 | 1.538 | 1.156 |

The old K = 1 is 1.348 over the old plain arm. New plain is 1.008 over old plain, so plain decoding didn't change speed. Automatic K over the new K = 1 is 1.063 (median) and 1.020 over a fixed K = 2.

Per prompt medians, tok/s:

| Prompt | Old K1 | New K1 | New K2 | New K3 | New K4 | Automatic | Automatic / plain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code-py` | 48.8 | 49.2 | 57.4 | 55.9 | 52.7 | 56.9 | 1.607 |
| `code-ts` | 49.3 | 53.9 | 51.4 | 47.1 | 40.5 | 52.2 | 1.344 |
| `json-resume` | 54.7 | 59.0 | 66.1 | 72.5 | 69.1 | 70.4 | 1.901 |
| `json-job` | 51.0 | 53.0 | 64.0 | 61.8 | 58.9 | 64.0 | 1.892 |
| `apply-form` | 51.9 | 56.7 | 60.3 | 59.8 | 52.2 | 62.7 | 1.674 |
| `apply-cover` | 48.2 | 52.7 | 49.7 | 45.0 | 37.8 | 51.9 | 1.359 |
| `rag-quote` | 49.4 | 54.6 | 59.2 | 57.6 | 52.7 | 58.1 | 1.534 |
| `rag-job` | 49.0 | 53.4 | 57.6 | 59.4 | 52.6 | 58.8 | 1.554 |
| `prose-tech` | 47.8 | 52.3 | 46.2 | 41.7 | 35.2 | 48.0 | 1.253 |
| `prose-story` | 43.3 | 47.9 | 45.2 | 37.0 | 30.6 | 47.6 | 1.234 |
| `math-word` | 55.1 | 60.7 | 64.1 | 65.6 | 61.1 | 64.7 | 1.660 |
| `math-algebra` | 53.6 | 59.0 | 60.6 | 56.5 | 50.6 | 59.6 | 1.507 |

What the average hides:

* Prose loses with many drafts. `prose-story` runs at 0.96x of plain at K = 3 and 0.80x at K = 4.
* Automatic K isn't always the best choice. On `prose-tech` it gave 48.0 tok/s against 52.3 for a fixed K = 1, a paired ratio of 0.916. It learns the acceptance rate during the run, so a 128 token answer pays for the learning.
* Its slowest prompt against the old K = 1 is 1.010, so no prompt got slower than before.
* On `code-py` the new plain arm measured 33.9 tok/s against 38.1 for the old one, with the same C = 1 work. That's noise on a shared machine, and it lifts the `code-py` ratio over plain.

## Floor, prompt lookup and other checks

`v050/floor_m1_part1.json` and `floor_m1_part2.json`: `deviceLimits: 'floor'` (16,384 B workgroup memory, 134,217,728 B bindings), 4 prompts, 2 rounds. All 6 arms are exact on 4 of 4.

| Arm | plain | K = 1 | K = 2 | K = 3 | K = 4 | Automatic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 38.56 | 56.08 | 58.54 | 57.12 | 52.44 | 59.63 |

These four prompts aren't the full suite, so don't compare 59.63 with 57.92.

`v050/lookup_m1.json`: prompt lookup with 7 drafts verifies 8 columns, so it gains too. The new engine is 1.069 over the old one (median paired, 4 prompts, 2 rounds, 4 of 4 exact). Against plain it went from 0.98 to 1.05 on `json-resume`, 1.06 to 1.10 on `apply-form`, 1.44 to 1.47 on `rag-quote` and 0.95 to 1.00 on `prose-tech`.

`v050/selftest_m1.json`: the GPU kernel self-test passes 372 of 372 on `fast-sg32-f16` and 357 of 357 on each portable tier.

`v050/parity_2b_llamacpp_m1.json`: the 2B matches llama.cpp on 12 of 12 prompts on each tier. The script hung on exit after writing that file and was stopped by the time limit.

## Killed: table lookup on the packed bytes

Reading `PTQ1_0` bytes straight into a lookup table in workgroup memory looked like the big win, since one byte covers five weights. It's bit-exact, and it's too slow where it matters. The patch is kept in `research/killed/ptq1-table-lookup-gemv.patch`.

* With f32 tables, C = 1 is up to 1.26x faster on wide matrices. C = 4 is 3.7 to 5.9 times slower than the old kernel (`v050/lut_kill_f32_m1.json`). Each column needs its own tables, so at C = 4 workgroup memory only has room for tables covering 2 weight words at a time, and they have to be rebuilt more often.
* f16 tables fit. The best C = 4 result is 1.04x, 1.05x and 0.86x of the old kernel on three shapes (`v050/lut_kill_f16_m1.json`), against 1.18x to 1.34x for the row-first kernel. They also carry a relative error of about 3e-4, so outputs would no longer be guaranteed equal to today's.
* The C = 1 gain can't be used alone. Plain decoding and verify have to come from one kernel family to stay bit-equal.

## The wall

A new K = 3 round takes about 54 ms (2.969 tokens at 54.99 tok/s). Suppose the extra ternary columns cost nothing at all. What's left is one pass over the weights (a 26.7 ms plain step), about 3.0 ms of extra DeltaNet and attention work, 7.5 ms of drafting, 2.3 ms of rollback and about 1.6 ms between GPU passes. That adds to about 41 ms, or 72 tok/s at the same acceptance. This is an estimate from the profile above, not a measurement.

Reaching a 90 tok/s average on this M1 needs a cheaper plain step, or an MTP head that is right more often. More verify work alone won't get there.

## Limits

* One machine. Nothing here ran on RTX, Intel or AMD hardware.
* `MTP_ROUND_COST`, the table automatic K uses, was measured on this M1 with the 4B. Another GPU can have a different best K. The output stays exact either way.
* The Mac was shared with other sessions doing CPU work. Load average was 2.4 to 6.3 at the start of the final parts. Each run held an exclusive GPU lock.
* The first take of part 3 (`apply-form`, `apply-cover`) partly ran after its lock had been released, so it was thrown out and run again. The six parts ran as six page loads.
* `v050/ab_m1_part1.json` to `ab_m1_part6.json` are an earlier A/B of `c2ef248` on a busier machine, before automatic K: old K = 1 47.60 tok/s, new K = 1 49.45, K = 2 53.34, K = 3 50.97, K = 4 46.17, 12 of 12 exact. The cost table came from that run.
* The suite uses 128 token answers.

## 100x Between-the-Lines Findings & Next-Order Bets

1. Acceptance is now worth more than kernels. Automatic K reached a tau of 3.56 on `json-resume` and 3.68 on `json-job`, against 1.71 on `prose-tech`. A better MTP head for prose would move the average more than another 10% off the verify pass.
2. The DeltaNet rollback is 2.2 ms every round at any K. Folding the replay into the next round's recurrence should save about 1.2 ms, near 3% of a K = 2 round. That is an estimate.
3. Weights sit on the GPU at 36 bytes per 128 weights, and the file has them at 28. A kernel that decodes the packed form without a table would read 22% fewer bytes. It would have to serve every column count to stay exact.
4. The f16 table kernel is 1.22x to 1.27x faster at C = 2 on two of three shapes. On 8192 x 2560 that's 1.27x against 1.13x for the row-first kernel. On the SwiGLU shape it's behind, 1.14x against 1.17x. A build that accepts new reference outputs could use it for plain and K = 1. It breaks today's SHA-256 parity, so it isn't in this branch.
5. Automatic K could time its own first rounds and replace the M1 cost table. That matters most on GPUs where wide verify is nearly free, because there K = 4 and above may win.
