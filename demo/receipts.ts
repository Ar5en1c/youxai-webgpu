// SPDX-License-Identifier: Apache-2.0
// Generated from the JSON receipts in research/quant-drift/receipts. Do not edit by hand.
export const RECEIPTS = {
 "qwen": {
  "source": "research/quant-drift/receipts/qwen35-2b-w14a-m1-gpuresident-run2-quiet.json",
  "machine": "Apple M1, Chrome 158, AC power",
  "drafter": "qwen35-2b-eagle-w12a-v8k.eagl1",
  "K": 2,
  "gpuResident": 2,
  "gpuResidentDepth": 2,
  "meanPlain": 53.48,
  "meanDraft": 85.32,
  "meanHost": 69.04,
  "meanEarlierHost": 79.19,
  "earlierHostSource": "research/quant-drift/receipts/qwen35-2b-w12c-m1-live-v8k.json",
  "exactRuns": 60,
  "totalRuns": 60,
  "cumulativeExactRuns": 720,
  "cumulativeRuns": 720,
  "rows": [
   {
    "id": "json_autofill",
    "label": "JSON fill",
    "tokens": 169,
    "plainTokS": 53.3,
    "draftTokS": 103.16,
    "hostTokS": 83.94,
    "earlierHostTokS": 97.47,
    "plainMsPerTok": 18.761,
    "draftMsPerTok": 9.695,
    "tau": 2.38,
    "speedup": 1.94
   },
   {
    "id": "cold_math",
    "label": "Math",
    "tokens": 200,
    "plainTokS": 53.73,
    "draftTokS": 100.39,
    "hostTokS": 81.09,
    "earlierHostTokS": 93.22,
    "plainMsPerTok": 18.614,
    "draftMsPerTok": 9.961,
    "tau": 2.273,
    "speedup": 1.87
   },
   {
    "id": "code_edit",
    "label": "Code edit",
    "tokens": 300,
    "plainTokS": 53.23,
    "draftTokS": 88.36,
    "hostTokS": 70.77,
    "earlierHostTokS": 79.31,
    "plainMsPerTok": 18.788,
    "draftMsPerTok": 11.317,
    "tau": 2.013,
    "speedup": 1.66
   },
   {
    "id": "cover_letter",
    "label": "Letter",
    "tokens": 209,
    "plainTokS": 53.57,
    "draftTokS": 81.82,
    "hostTokS": 66.43,
    "earlierHostTokS": 75.5,
    "plainMsPerTok": 18.667,
    "draftMsPerTok": 12.222,
    "tau": 1.883,
    "speedup": 1.53
   },
   {
    "id": "essay",
    "label": "Essay",
    "tokens": 217,
    "plainTokS": 53.45,
    "draftTokS": 70.28,
    "hostTokS": 55.98,
    "earlierHostTokS": 66.73,
    "plainMsPerTok": 18.711,
    "draftMsPerTok": 14.227,
    "tau": 1.607,
    "speedup": 1.32
   },
   {
    "id": "cold_general",
    "label": "General Q&A",
    "tokens": 112,
    "plainTokS": 53.61,
    "draftTokS": 67.91,
    "hostTokS": 56.03,
    "earlierHostTokS": 62.94,
    "plainMsPerTok": 18.657,
    "draftMsPerTok": 14.725,
    "tau": 1.577,
    "speedup": 1.27
   }
  ]
 },
 "gemma": {
  "source": "research/quant-drift/receipts/gemma4-e2b-w13b-m1-live-webgpu.json",
  "totalRuns": 84,
  "mismatches": 0
 }
} as const;
