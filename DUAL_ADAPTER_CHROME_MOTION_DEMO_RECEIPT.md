# Dual adapter hot swap in live Chrome: one frozen Bonsai-2 2B trunk, three capabilities

Date: 2026-12-17. Local only, not pushed. Branch `feat/ggml-split-swiglu-prefill-speedup`.

## What was proven

One `Ternary-Bonsai-2-2B-Q2_0.gguf` trunk was loaded once into Chrome WebGPU on an Apple M1 (tier `fast-sg32-f16`). Both real Colab-trained HF PEFT adapters were loaded straight from disk with `loadLoraAdapter` and swapped live across three capabilities: General base (`null`), YouxAI Apply (`apply_r32`) and the Motion editorial video script compiler (`motion_r32`). Zero WASM calls, zero cloud APIs, zero weight conversion, zero trunk reloads (`loadGguf` calls: 1).

## Headline numbers

| Metric | Value |
|---|---|
| Peak live GPU memory | 807773392 B (770.4 MiB) |
| Trunk load | 3528 ms, one call |
| apply_r32 file | 62561656 B (59.66 MiB), 150 modules, rank 32, GPU 62530560 B, loaded in 505 ms |
| motion_r32 file | 62561656 B (59.66 MiB), 150 modules, rank 32, GPU 62530560 B, loaded in 459 ms |
| Decode tok/s, median over all 31 prompts | 46.0 (General 55.5, Apply base 55.3, Apply tuned 45.3, Motion 45.7) |
| Median TTFT | 2717 ms (prompts are 1.4k to 1.6k tokens for Apply and the Motion system prompt) |
| Hot swap, null to apply_r32 | 0.1 ms (timer resolution is 0.1 ms) |
| Hot swap, apply_r32 to motion_r32 | 0.0 ms |
| Hot swap, motion_r32 back to null | 0.1 ms |
| Steady swap, 1500 individually timed swaps | median 0.0 ms, p99 0.0 ms, max 0.1 ms |
| Batched 3000 swaps across all 3 states | 0.00013 ms per swap |
| Apply (locked score_bench, 4 prompts) | base 0/4 to apply_r32 4/4 |
| Motion in Chrome, motion_r32, 12 unseen briefs | compile_ok 11/12, right_scene 11/12, usable 11/12 |
| Motion in Chrome, null base, 3 of the same briefs | compile_ok 0/3, right_scene 0/3, usable 0/3 |
| Pixel and layout verifier on all 11 compiled Chrome scripts | layoutClean 11/11, barPropOk (<= 1%) 11/11 |
| Zero forgetting, null vs restored null, 4 General prompts | tokens SHA-256 bit exact 4/4, logits SHA-256 bit exact 4/4, max abs logit diff 0 |
| Errors | WASM calls 0, Dawn validation 0, device errors {"lostReason": null, "errors": []}, console 0, page 0, failed requests 0 |

General prompt pass count under the locked grader: 3/4 at Stage 1 and 3/4 at Stage 4 (the one failing prompt, `general_strict_json-001`, fails the same way before and after, so it is a base trait, not forgetting).

## Hashes and files

- GGUF `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/gate1/chrome_dual_demo/_model/Ternary-Bonsai-2-2B-Q2_0.gguf` (546689504 B): SHA-256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`
- apply_r32: `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/wave3-bonsai/adapters/bonsai2_2b_apply_r32/adapter_model.safetensors` SHA-256 `dccb3f49f916ffe4c59b72424fd4b89e38cfc774487278d493366e7c907768ff`, config SHA-256 `ef64dea8b8d24ceea4c52250678d021d419219edb1ee54771877072bbfe53968`
- motion_r32: `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/adapters/youxai_motion_bonsai2_2b_r32/adapter_model.safetensors` SHA-256 `46c338ccf3eb8fdd2be1146e9388104a63426a71ab8cb471af2487f57f1414db`, config SHA-256 `ef64dea8b8d24ceea4c52250678d021d419219edb1ee54771877072bbfe53968`
- Raw run log (outside the repo): `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/gate1/chrome_dual_demo/dual_adapter_chrome_run.json`
- Contact sheet: `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/gate1/chrome_dual_demo/chrome_live_motion_contact_sheet.png`
- Environment: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36, adapter {"vendor": "apple", "architecture": "metal-3", "device": "", "description": ""}
- M1 load average at start: [2.38, 3.12, 2.94]

## Stage 1 and Stage 4: General prompts, zero forgetting

| Prompt | Stage 1 tokens SHA-256 | Stage 4 tokens SHA-256 | Tokens | Stage 1 logits SHA-256 | Stage 4 logits SHA-256 | Logits | Max abs diff |
|---|---|---|---|---|---|---|---|
| general_strict_json-001 | `df7de74ee7b7d340f35a5a346039c24d8de374325a0d15e6a1773390781dbb41` | `df7de74ee7b7d340f35a5a346039c24d8de374325a0d15e6a1773390781dbb41` | exact | `855788a86ed958cf675f6694b646218a509b062da72fbfd586082b111b3bc872` | `855788a86ed958cf675f6694b646218a509b062da72fbfd586082b111b3bc872` | exact | 0 |
| general_code_python-001 | `9e4804bf524308ba7c7ad3c15c3b4f99aca84bdae056b920b4b77bb928fd1642` | `9e4804bf524308ba7c7ad3c15c3b4f99aca84bdae056b920b4b77bb928fd1642` | exact | `4d6accf174759eeacdd16f322e5f5f0faa36f13fcf1687da407ce4bb90c92ebe` | `4d6accf174759eeacdd16f322e5f5f0faa36f13fcf1687da407ce4bb90c92ebe` | exact | 0 |
| general_math_gsm-001 | `b415b8ed5e3e7299f011d66e2bd0524d2d08c25301c9774f72fb77857f1ca877` | `b415b8ed5e3e7299f011d66e2bd0524d2d08c25301c9774f72fb77857f1ca877` | exact | `336a9573e4ae689953ffb5205b638f48cd5e70b58350c3393d0ad96ded212e33` | `336a9573e4ae689953ffb5205b638f48cd5e70b58350c3393d0ad96ded212e33` | exact | 0 |
| general_ifeval-001 | `1c1dc0d9b1daa7b635317134e727ef07657d64234ef993df99f909dcbbaab001` | `1c1dc0d9b1daa7b635317134e727ef07657d64234ef993df99f909dcbbaab001` | exact | `0174eed148799fa8db0d2111b00947c83ad64f938044c5d52611187fe81fa34d` | `0174eed148799fa8db0d2111b00947c83ad64f938044c5d52611187fe81fa34d` | exact | 0 |

## Stage 2: Apply, base vs apply_r32 (locked scorer)

| Prompt | Base | New tokens | tok/s | apply_r32 | New tokens | tok/s |
|---|---|---|---|---|---|---|
| anti_hallucination-001 | fail | 40 | 56.0 | pass | 2 | 15.5 |
| jd_gap_json-001 | fail | 202 | 55.3 | pass | 133 | 45.4 |
| recruiter_outreach-001 | fail | 120 | 54.9 | pass | 109 | 45.3 |
| screening_qa-001 | fail | 82 | 54.3 | pass | 107 | 45.1 |

## Stage 3: Motion, 12 unseen briefs in Chrome (greedy, 768 max new tokens, training system prompt, thinking off)

Briefs were chosen by a fixed rule: the first brief of each family in `eval_briefs_120.json` (bars, versus, stat, hook, takeaway, timeline, flow, code_highlight) and the first line, unsupported, bars and versus brief in `gate0/briefs_60.json`. The first brief of a family is not cherry picked for difficulty either way.

| Brief | Split | Family | New tokens | tok/s | Scenes produced | compile_ok | right_scene | usable | Layout | Error |
|---|---|---|---|---|---|---|---|---|---|---|
| e041 | eval_120 | bars | 176 | 45.7 | hook, bars | True | True | True | clean | none |
| e066 | eval_120 | versus | 274 | 46.0 | hook, versus, bars, takeaway | True | True | True | clean | none |
| e016 | eval_120 | stat | 136 | 45.2 | hook, stat, takeaway | True | True | True | clean | none |
| e001 | eval_120 | hook | 192 | 45.6 | hook, bars, takeaway | True | True | True | clean | none |
| e081 | eval_120 | takeaway | 192 | 45.8 | hook, bars, takeaway | True | True | True | clean | none |
| e097 | eval_120 | timeline | 260 | 46.0 | hook, timeline | True | True | True | clean | none |
| e094 | eval_120 | flow | 236 | 45.7 | hook, flow, takeaway | True | True | True | clean | none |
| e103 | eval_120 | code_highlight | 199 | 45.6 | hook, code_highlight, takeaway | True | True | True | clean | none |
| c15 | gate0_briefs_60 | line | 278 | 45.7 | none | False | False | False | n/a | INVALID_SCENE |
| x01 | gate0_briefs_60 | unsupported | 81 | 44.9 | unsupported | True | True | True | clean | none |
| c01 | gate0_briefs_60 | bars | 200 | 45.5 | hook, bars | True | True | True | clean | none |
| c02 | gate0_briefs_60 | versus | 189 | 45.5 | hook, bars, takeaway | True | True | True | clean | none |

The one miss is `c15` (line family): the adapter output compiled to `INVALID_SCENE`. It is reported as is and counted in 11/12.

Same briefs on the untuned base (`activeLora = null`), live in Chrome:

| Brief | Family | New tokens | compile_ok | usable | Error |
|---|---|---|---|---|---|
| e041 | bars | 157 | False | False | JSON_PARSE_ERROR |
| e066 | versus | 256 | False | False | JSON_PARSE_ERROR |
| x01 | unsupported | 768 | False | False | JSON_PARSE_ERROR |

## Rendered 1080p Chrome-generated clips (real youxai-motion canvas renderer, ffmpeg libx264 crf 18, 1920x1080, 30 fps)

| Clip | Family | Frames | Seconds | MP4 SHA-256 |
|---|---|---|---|---|
| `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/gate1/chrome_dual_demo/chrome_live_bars_e041.mp4` | bars | 192 | 6.40 | `a0818e1f4882f095e894396cf2bc25d26f738aa99f5ec57914911e33d7da3554` |
| `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/gate1/chrome_dual_demo/chrome_live_versus_e066.mp4` | versus | 408 | 13.60 | `69fedc40c245af70e8f639d8db37af002762abe70dc56aa1b49e639aea370699` |
| `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/gate1/chrome_dual_demo/chrome_live_stat_e016.mp4` | stat | 282 | 9.40 | `dd2087c5a474054b0f607aebc273cbde43b3429e55860179d4c7122eaedc183b` |
| `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/gate1/chrome_dual_demo/chrome_live_timeline_e097.mp4` | timeline | 204 | 6.80 | `569083b63493e112c4a2ff396743a9517c15310aef325e402056cec709563889` |

Contact sheet (2x2 mid-clip frames taken from the MP4s, so some animations are mid-motion): `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/youxai-motion/gate1/chrome_dual_demo/chrome_live_motion_contact_sheet.png`

## Pixel verifier results, all compiled Chrome scripts

| Brief | layoutClean | barPropOk | offscreen | overlaps | barErrors |
|---|---|---|---|---|---|
| e041 | True | True | 0 | 0 | 0 |
| e066 | True | True | 0 | 0 | 0 |
| e016 | True | True | 0 | 0 | 0 |
| e001 | True | True | 0 | 0 | 0 |
| e081 | True | True | 0 | 0 | 0 |
| e097 | True | True | 0 | 0 | 0 |
| e094 | True | True | 0 | 0 | 0 |
| e103 | True | True | 0 | 0 | 0 |
| x01 | True | True | 0 | 0 | 0 |
| c01 | True | True | 0 | 0 | 0 |
| c02 | True | True | 0 | 0 | 0 |

## Caveats

- Swap latency is read with `performance.now()` at 0.1 ms resolution, so single swaps read 0.0 or 0.1 ms. The batched 3000 swap mean (0.00013 ms) is the better resolution number. Decode passes for a newly used state are recorded on first use, which a warmup covered before Stage 1 (first generate of 8 tokens per state: 288, 357, 330, 291 ms).
- The `Apply` check is 4 prompts, one per category. One tuned answer (`anti_hallucination-001`) is 2 tokens long and passes the locked grader; read it as a small sample, not a bench score.
- Motion numbers are 12 briefs, not the 120 brief Colab eval. They show the live Chrome path works end to end, not a new statistical estimate.
- The GGUF was re-downloaded from the public `prism-ml/Ternary-Bonsai-2-2B-gguf` repo because the earlier local copy was gone; its SHA-256 matches the one in the earlier real PEFT receipt.
- Script: `scripts/verify-dual-adapter-chrome.mjs`. Heavy outputs (MP4s, PNGs, raw JSON) live outside this repo.
