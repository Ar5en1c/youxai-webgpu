# Weight tools

The Gemma engine reads Google's QAT checkpoints as published. The decoder engine (`src/decoder`) reads a group-32 4-bit export that you make yourself. Nothing here uploads anything; it all runs on your own machine.

## export_g32.py

Needs Python with `torch`, `numpy` and `safetensors`, plus a local copy of the Hugging Face model in bf16.

```
python tools/export_g32.py HF_MODEL_DIR OUT_DIR
```

It writes `model.safetensors` (metadata `format: purrview-g32`: 4-bit codes, one f16 scale per 32 weights, round to nearest), copies the config, tokenizer and chat template files, and writes `export.json` with the per-layer error. The metadata records only the base name of `HF_MODEL_DIR`. Serve `OUT_DIR` over HTTP and pass its URL to `loadDecoder()` from `src/decoder`.

## Qwen3.5-2B (hybrid Gated DeltaNet) pipeline

| step | script | what it does |
|---|---|---|
| 1 | `scripts/calibrate-qwen35-gptq.py HF_DIR CODES.pt --text FILE ...` | optional GPTQ calibration on generic text you choose |
| 2 | `scripts/export-qwen35-g32.py HF_DIR OUT_DIR [--codes CODES.pt] [--down-bits 8]` | text-only g32 export, optional int8 `down_proj`, optional HF reference fixture (`--ref-dir`) |
| 3 | `scripts/trim-vocab-g32.py SRC_DIR OUT_DIR --target 64000` | exact vocabulary trim; kept rows are byte identical |
| test | `scripts/convert-down8-g32.py`, `scripts/test-export-down8.py` | lossless 8-bit repack used to test the int8 `down_proj` path |

The engine weights used for the published Qwen3.5-2B numbers are `qwen3.5-2b-g32-d8-v64k-w8e`: GPTQ 4-bit g32, int8 `down_proj`, 64K vocabulary. Mean weight rel MSE against bf16 is `0.01568`.

## gemma_tie_check.py

```
python3 tools/gemma_tie_check.py path/to/model.safetensors
```

Compares the `lm_head` tensors with the `embed_tokens` tensors byte for byte and prints the SHA-256 of the 256 KiB sample the loader's tie guard hashes.
