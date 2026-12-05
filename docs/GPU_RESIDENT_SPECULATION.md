# GPU-resident speculative decoding on Qwen3.5-2B, and a 1.79 MB tokenizer

Two additions to the decoder engine:

1. GPU-resident EAGL1 speculation. Draft, verify, greedy accept and the DeltaNet commit or replay all run on the GPU. The engine records B rounds per `queue.submit` and reads back once per batch, optionally with two batches in flight. It is opt in: `generate(..., { drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 })`. Every existing path is unchanged when the option is absent.
2. A BPE-closure compactor for the 64K trimmed tokenizer: `tokenizer.json` goes from 12,807,982 to 1,793,290 bytes (11,014,692 bytes smaller), with identical ids on every prompt the shipped tokenizer encodes without a byte fallback.

Every live run matched plain greedy decoding token for token, with zero WebGPU validation errors.

## Speed (Apple M1, Chrome 158, AC power)

Weights `qwen3.5-2b-g32-d8-v64k-w8e`, drafter `qwen35-2b-eagle-w12a-v8k.eagl1`, K = 2 (C = 3 columns per verify pass), 6 prompts, 2 reps each. Run 2 was taken after waiting for the machine to go quiet. Receipts: `research/quant-drift/receipts/qwen35-2b-w14a-m1-gpuresident-run1.json` and `...-run2-quiet.json`.

| Setting | Run 1 mean tok/s | Run 2 mean tok/s | Run 2 ms per pass |
| :--- | ---: | ---: | ---: |
| plain greedy | 51.75 | 53.48 | 18.71 |
| drafter, host loop | 69.55 | 69.04 | 28.29 |
| GPU-resident B = 1 | 70.87 | | |
| GPU-resident B = 2 | 73.44 | | |
| GPU-resident B = 4 | 76.05 | 76.08 | 25.57 |
| GPU-resident B = 2, 2 in flight | 84.90 | 85.32 | 22.79 |
| GPU-resident B = 4, 2 in flight | 84.02 | 84.64 | 22.96 |

Per prompt, run 2, tok/s:

| Prompt | plain | host loop, earlier receipt | host loop, same session | GPU-resident B = 2, 2 in flight |
| :--- | ---: | ---: | ---: | ---: |
| json_autofill | 53.30 | 97.47 | 83.94 | 103.16 |
| cold_math | 53.73 | 93.22 | 81.09 | 100.39 |
| code_edit | 53.23 | 79.31 | 70.77 | 88.36 |
| cover_letter | 53.57 | 75.50 | 66.43 | 81.82 |
| essay | 53.45 | 66.73 | 55.98 | 70.28 |
| cold_general | 53.61 | 62.94 | 56.03 | 67.91 |
| mean | 53.48 | 79.20 | 69.04 | 85.32 |

Against the host loop in the same session that is +23.6%. Against the earlier host loop receipt (`qwen35-2b-w12c-m1-live-v8k.json`, 79.20 mean) it is +7.7%. That earlier number did not reproduce on the day. Six later runs of the unchanged host loop landed between 69.0 and 73.6 tok/s, two of them on a checkout without any of this code. The host loop pays two `mapAsync` round trips and three submits per pass, so it moves with whatever else the machine is doing. The GPU-resident loop held at 84.0 and 84.3 tok/s pooled across two sessions. Read the +7.7% as the conservative figure.

The mean is 85.32, short of 100. Two prompts pass 100 (json_autofill 103.16, cold_math 100.39). The rest of the gap is the verify pass itself, see [VERIFY_BOTTLENECK_PROFILE.md](VERIFY_BOTTLENECK_PROFILE.md).

## The indirect dispatch finding

The first version used `dispatchWorkgroupsIndirect` for the commit, the replay and the per-column attention grids, 72 indirect dispatches per round. Its output was exact, but each round cost about 7 ms more in Chrome, which validates every indirect dispatch. The shipped version uses plain `dispatchWorkgroups` everywhere. The commit and the replay are gated by uniform flags instead: the DeltaNet prep and recurrence kernels got opt-in `guard` builds that return at once when the replay length is 0 (the default builds are byte-identical to before). The attention grids are sized on the CPU for the furthest position the batch can reach; a flash-decode chunk past a column's last row loops zero times and the merge never reads it.

## How it works

`src/decoder/kernels/specResident.ts` holds the control block and four small kernels:

- spec-begin copies the feature row into the drafter's hidden input, writes the drafter's first token and writes the position into the recorded verify pass's uniforms.
- spec-ids builds `[lastTok, d1..dK]`. A draft outside the target vocabulary is fed as id 0 and kept raw, so it can never be accepted.
- spec-accept counts matching drafts, appends the accepted tokens to a 64 token out ring, advances the position, flags an end token and writes the gates: commit when every column was accepted, replay length `k` otherwise. A round that starts after an end token turns every gate off.
- spec-commit copies one DeltaNet layer's candidate state into the live state, gated by the commit flag.

`specAcceptRef`, `specIdsRef` and `specReadBatch` are the CPU mirror that the unit tests drive.

In `src/decoder/engine.ts`, `ensureGres` records once per drafter and K: the same verify pass as the host loop (same kernels, weights and scratch) with its position uniforms in 256 byte slots that spec-begin writes, the replay over C - 1 columns, and the 18 commit copies. Both conv parities are recorded and round r uses parity `par0 ^ (r & 1)`, so every bind group is static.

With depth 2 the next batch is queued before the current one is read, so the GPU never waits on the host. The per-batch reset leaves the end flag alone, so a batch queued behind an end token does nothing to the state. Batches still in flight after the last token are drained before `generate` returns. Tokens past `maxNewTokens` are real greedy tokens and are dropped. When two or more rounds ran after an end token, the second one rewrote the live conv ring, so the engine marks the DeltaNet state unusable and the next request starts from a reset or a snapshot.

`src/neuralDraft.ts` gained `gpuResidentIO()`, `encodeChain(pass, steps)` and `embedRowTable(vocab)` on the GPU drafter.

Batch size and depth: depth 1 with B = 1, 2, 4 gave 70.9, 73.4 and 76.1 tok/s. Depth 2 with B = 2 gave the best result, 85.3. B = 4 at depth 2 only adds wasted rounds after the end token (38 against 24 over 12 replies). Use `gpuResident: 2, gpuResidentDepth: 2`.

VRAM: 1,160,088,400 bytes live after warm-up with the GPU-resident objects built, about 0.3 MB more than without them.

## Exactness

| Run | Live runs | Token mismatches vs plain greedy | WebGPU errors |
| :--- | ---: | ---: | ---: |
| Run 1, 7 settings x 6 prompts x 2 reps | 84 | 0 | 0 |
| Run 2, 5 settings x 6 x 2 | 60 | 0 | 0 |

These 144 runs bring the recorded M1 total to 720 of 720 exact (576 before). Another 96 host loop A/B runs, taken to check the baseline noise, also matched. The verify kernel profile run added 2 more GPU-resident generations that matched plain greedy.

Offline, `sdk/tests/wave14a-gpuresident-spec.node.ts` (9 checks) drives `specAcceptRef` through the DeltaNet CPU oracle for every accept length k = 1..C, C = 2..5, batches of 1, 2, 4 and 8 rounds, mixed accept patterns and out-of-vocabulary drafts. State, live conv ring and every kept column's output match single-token decoding bit for bit.

## BPE-closure tokenizer

A trimmed model ships `vocab_keep.json`, but its `tokenizer.json` still carries all 248K entries and merges. Keeping only the kept tokens breaks BPE, because many kept tokens are built through intermediate tokens that the trim dropped. `scripts/compact-tokenizer-bpe-closure.py` keeps every kept token, every merge-tree ancestor of a kept token, and only the merges whose two halves and product are all in that set. Ids are unchanged, so `BpeTokenizer.setKeep(vocab_keep)` works on the output with no engine change.

On `qwen3.5-2b-g32-d8-v64k-w8e`: 63,974 kept tokens plus 3,553 ancestors, 67,271 merges, 26 added tokens, 1,793,290 bytes, sha256 `e9daf3447f798bcc9458ad731049ded0bd7dd1021fd49836aa3f09bdf68c86e3`. Running the script again reproduces that file byte for byte.

`scripts/verify-compact-tokenizer.mjs` loads both files through `BpeTokenizer.load` with `vocab_keep.json` applied, the way the decoder does. Receipt: `research/quant-drift/receipts/qwen35-2b-w14a-compact-tokenizer-verify.json`.

- Same ids on 206 of 206 prompts the shipped tokenizer encodes without a byte fallback, and on 10 of 10 chat-rendered bench prompts.
- Round trip 451 of 451, CJK and emoji included.
- Same end ids, and all 64,000 kept ids decode to the same bytes.
- 7.51% fewer prompt tokens than the shipped table, because a word the trim dropped now stops at kept subwords instead of falling back to single bytes.

The published audit used 426 held-out prompts that are not shipped in this repo. The script takes your own set with `--eval`. Prompts that hit a dropped word tokenize shorter than before, so their replies can differ from the shipped tokenizer's. Prompts without a dropped word are unaffected.

## Prior art

Rolling back linear-attention state by replaying saved inputs is known work: ReplaySSM (arXiv:2610.13778), SpecLA (arXiv:2607.16673), HybridSpec (arXiv:2611.04055) and TreeWY (arXiv:2608.20961). Keeping the draft, verify and accept loop on the device is the same idea that server engines use to avoid host round trips. This is a browser WebGPU version in plain WGSL.

## Reproduce

```
python3 scripts/compact-tokenizer-bpe-closure.py --dir weights/qwen3.5-2b-g32-d8-v64k-w8e
node scripts/verify-compact-tokenizer.mjs --dir weights/qwen3.5-2b-g32-d8-v64k-w8e [--eval your-prompts.jsonl]
node sdk/tests/run-node.mjs wave14a-gpuresident-spec
QWEN35_WEIGHTS=weights/qwen3.5-2b-g32-d8-v64k-w8e node sdk/tests/run-node.mjs wave14a-compact-tokenizer
```

The live numbers came from a Playwright bench script that is not part of this repo. The demo page runs the same `generate` options in your own browser.
