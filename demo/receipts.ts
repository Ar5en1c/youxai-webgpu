// SPDX-License-Identifier: Apache-2.0
// Generated from the JSON receipts in research/quant-drift/receipts. Do not edit by hand.
export const RECEIPTS = {
 "qwen": {
  "source": "research/quant-drift/receipts/qwen35-2b-w12c-m1-live-v8k.json",
  "machine": "Apple M1, Chrome 158, AC power",
  "drafter": "qwen35-2b-eagle-w12a-v8k.eagl1",
  "K": 2,
  "meanPlain": 51.5,
  "meanDraft": 79.19,
  "exactRuns": 72,
  "totalRuns": 72,
  "rows": [
   {
    "id": "json_autofill",
    "label": "JSON fill",
    "tokens": 169,
    "plainTokS": 50.44,
    "draftTokS": 97.47,
    "plainMsPerTok": 19.875,
    "draftMsPerTok": 10.265,
    "tau": 2.38,
    "speedup": 1.93
   },
   {
    "id": "cold_math",
    "label": "Math",
    "tokens": 200,
    "plainTokS": 53.0,
    "draftTokS": 93.22,
    "plainMsPerTok": 18.867,
    "draftMsPerTok": 10.732,
    "tau": 2.299,
    "speedup": 1.76
   },
   {
    "id": "code_edit",
    "label": "Code edit",
    "tokens": 300,
    "plainTokS": 52.77,
    "draftTokS": 79.31,
    "plainMsPerTok": 18.95,
    "draftMsPerTok": 12.665,
    "tau": 2.013,
    "speedup": 1.5
   },
   {
    "id": "cover_letter",
    "label": "Letter",
    "tokens": 209,
    "plainTokS": 49.47,
    "draftTokS": 75.5,
    "plainMsPerTok": 20.322,
    "draftMsPerTok": 13.245,
    "tau": 1.883,
    "speedup": 1.53
   },
   {
    "id": "essay",
    "label": "Essay",
    "tokens": 217,
    "plainTokS": 52.98,
    "draftTokS": 66.73,
    "plainMsPerTok": 18.873,
    "draftMsPerTok": 14.986,
    "tau": 1.607,
    "speedup": 1.26
   },
   {
    "id": "cold_general",
    "label": "General Q&A",
    "tokens": 112,
    "plainTokS": 50.32,
    "draftTokS": 62.94,
    "plainMsPerTok": 19.907,
    "draftMsPerTok": 15.919,
    "tau": 1.577,
    "speedup": 1.25
   }
  ]
 },
 "gemma": {
  "source": "research/quant-drift/receipts/gemma4-e2b-w13b-m1-live-webgpu.json",
  "totalRuns": 84,
  "mismatches": 0
 }
} as const;
