// SPDX-License-Identifier: Apache-2.0
// Generated from the Wave 14E same-day engine shootout receipt (Apple M1, Chrome 158, Qwen3.5-2B, 4 prompts x 3 rounds per
// engine, alternated sessions, greedy). Do not edit by hand. The sanitized summary ships at public/receipts/.
export const SHOOTOUT_META = {
 "lane": "Wave 14E",
 "date": "2026-12-05",
 "hw": "Apple M1",
 "chrome": "Google Chrome 158.0.8127.108",
 "os": "macOS 27.0.1 (26A434)",
 "rounds": 3,
 "exactPairs": 12,
 "exactMatches": 12,
 "vocabKept": 64000,
 "vocabFull": 248320,
 "speedupTurboVsTjs": 3.661,
 "speedupTurboVsWebllm": 5.541,
 "speedupBaseVsTjs": 2.135,
 "speedupBaseVsWebllm": 3.231
} as const;

export const SHOOTOUT_PROMPTS = [
 {
  "id": "json",
  "label": "JSON extraction",
  "max": 160,
  "promptTokens": 102
 },
 {
  "id": "math",
  "label": "Math derivation",
  "max": 200,
  "promptTokens": 46
 },
 {
  "id": "code",
  "label": "Code refactor",
  "max": 220,
  "promptTokens": 121
 },
 {
  "id": "prose",
  "label": "Technical prose",
  "max": 200,
  "promptTokens": 31
 }
] as const;

export const ENGINES = {
 "webllm": {
  "name": "WebLLM",
  "version": "0.2.89",
  "build": "Qwen3.5-2B-q4f16_1-MLC",
  "meanTokS": 15.13,
  "meanTtftMs": 453.6,
  "ramPeakMB": 3669.6,
  "ramPeakRangeMB": [
   3557.9,
   3669.6
  ],
  "jsBytes": 6134922,
  "wasmBytes": 7376211,
  "otherRuntimeBytes": 0,
  "weightBytes": 1072298012,
  "loadMs": [
   6126,
   5410,
   5511
  ],
  "perPrompt": {
   "json": {
    "tokS": 15.45,
    "ttftMs": 614.6,
    "tokens": 96,
    "stop": "stop"
   },
   "math": {
    "tokS": 15.02,
    "ttftMs": 306.1,
    "tokens": 200,
    "stop": "length"
   },
   "code": {
    "tokS": 14.97,
    "ttftMs": 680.8,
    "tokens": 42,
    "stop": "stop"
   },
   "prose": {
    "tokS": 15.07,
    "ttftMs": 212.8,
    "tokens": 188,
    "stop": "stop"
   }
  }
 },
 "tjs": {
  "name": "Transformers.js",
  "version": "4.3.2",
  "build": "Qwen3.5-2B-ONNX-OPT q4f16, ORT Web 1.31 WebGPU",
  "meanTokS": 22.9,
  "meanTtftMs": 349.8,
  "ramPeakMB": 5555.9,
  "ramPeakRangeMB": [
   5290.9,
   5555.9
  ],
  "jsBytes": 549808,
  "wasmBytes": 26861777,
  "otherRuntimeBytes": 212228,
  "weightBytes": 1402851671,
  "loadMs": [
   10065,
   7015,
   3580
  ],
  "perPrompt": {
   "json": {
    "tokS": 22.81,
    "ttftMs": 486.7,
    "tokens": 145,
    "stop": "eos"
   },
   "math": {
    "tokS": 22.78,
    "ttftMs": 257.5,
    "tokens": 200,
    "stop": "length"
   },
   "code": {
    "tokS": 23,
    "ttftMs": 487.8,
    "tokens": 84,
    "stop": "eos"
   },
   "prose": {
    "tokS": 23.01,
    "ttftMs": 167.2,
    "tokens": 127,
    "stop": "eos"
   }
  }
 },
 "base": {
  "name": "YouxAI WebGPU",
  "version": "base",
  "build": "plain greedy, g32 4-bit, 64K vocab",
  "meanTokS": 48.89,
  "meanTtftMs": 222.4,
  "ramPeakMB": 1821.3,
  "ramPeakRangeMB": [
   1808.8,
   1821.3
  ],
  "jsBytes": 253509,
  "wasmBytes": 0,
  "otherRuntimeBytes": 0,
  "weightBytes": 1012305735,
  "loadMs": [
   2536,
   2681,
   2433
  ],
  "perPrompt": {
   "json": {
    "tokS": 50.96,
    "ttftMs": 288.6,
    "tokens": 126,
    "stop": "eos"
   },
   "math": {
    "tokS": 49.56,
    "ttftMs": 155.2,
    "tokens": 200,
    "stop": "length"
   },
   "code": {
    "tokS": 47.68,
    "ttftMs": 291.9,
    "tokens": 69,
    "stop": "eos"
   },
   "prose": {
    "tokS": 47.35,
    "ttftMs": 153.7,
    "tokens": 106,
    "stop": "eos"
   }
  }
 },
 "turbo": {
  "name": "YouxAI WebGPU Turbo",
  "version": "turbo",
  "build": "EAGL1 K=2, GPU-resident 2x2",
  "meanTokS": 83.84,
  "meanTtftMs": 223.1,
  "ramPeakMB": 1821.3,
  "ramPeakRangeMB": [
   1808.8,
   1821.3
  ],
  "jsBytes": 253509,
  "wasmBytes": 0,
  "otherRuntimeBytes": 0,
  "weightBytes": 1039496727,
  "loadMs": [
   2536,
   2681,
   2433
  ],
  "perPrompt": {
   "json": {
    "tokS": 89.64,
    "ttftMs": 290.7,
    "tokens": 126,
    "stop": "eos",
    "tau": 2.1
   },
   "math": {
    "tokS": 99.54,
    "ttftMs": 154.4,
    "tokens": 200,
    "stop": "length",
    "tau": 2.439
   },
   "code": {
    "tokS": 85.38,
    "ttftMs": 291.8,
    "tokens": 69,
    "stop": "eos",
    "tau": 2.2258
   },
   "prose": {
    "tokS": 60.78,
    "ttftMs": 155.3,
    "tokens": 106,
    "stop": "eos",
    "tau": 1.5362
   }
  }
 }
} as const;

/** Each engine's real greedy output on the four prompts. YouxAI Turbo and base are byte identical (SHA-256). */
export const OUTPUTS: Record<'webllm' | 'tjs' | 'youxai', Record<string, string>> = {
 "webllm": {
  "json": "[{\"name\": \"Lena Ortiz\", \"role\": \"harbour master\", \"city\": \"Porto\"}, {\"name\": \"Sam Whitaker\", \"role\": \"ferry engineer\", \"city\": \"Bristol\"}, {\"name\": \"Priya Nair\", \"role\": \"council treasurer\", \"city\": \"Kochi\"}, {\"name\": \"Tomas Berg\", \"role\": \"marine biologist\", \"city\": \"Bergen\"}]",
  "math": "### Step 1: Derive the Formula for the Sum of the First $n$ Odd Numbers\n\nLet us define the sequence of the first $n$ odd numbers.\nThe first few odd numbers are: $1, 3, 5, 7, \\dots$\n\nThe $k$-th odd number can be expressed in terms of its position $k$ using the formula:\n$$a_k = 2k - 1$$\n\nWe want to find the sum of the first $n$ odd numbers, denoted as $S_n$:\n$$S_n = \\sum_{k=1}^{n} a_k = \\sum_{k=1}^{n} (2k - 1)$$\n\nWe can split this summation into two parts:\n$$S_n = 2\\sum_{k=1}^{n} k - \\sum_{k=1}^{n} 1$$\n\n1. ",
  "code": "```ts\nfunction f(u: any) {\n  const r = u ? u.active ? u.roles[0] : \"guest\" : null;\n  return r;\n}\n```",
  "prose": "A write-ahead log allows a database to recover after a crash by recording every change to the database before the transaction is actually committed to the main data files. This ensures that even if the system crashes, the log file remains intact and contains a complete, chronological record of all modifications. When the system restarts, it can read this log file to replay all pending changes, effectively restoring the database to the exact state it was in before the crash.\n\nFurthermore, this process guarantees data consistency and prevents corruption by ensuring that no uncommitted changes are lost. If a crash occurs, the database manager can compare the log file against the current state of the main database to identify any uncommitted transactions. It then either rolls back any changes that were not successfully written to the main files or commits them, ensuring that the final state of the database is logically correct and consistent, even if the system fails to write to the main files during the crash."
 },
 "tjs": {
  "json": "[\n  {\n    \"name\": \"Lena Ortiz\",\n    \"role\": \"harbour master\",\n    \"city\": \"Porto\"\n  },\n  {\n    \"name\": \"Sam Whitaker\",\n    \"role\": \"ferry engineer\",\n    \"city\": \"Bristol\"\n  },\n  {\n    \"name\": \"Priya Nair\",\n    \"role\": \"council treasurer\",\n    \"city\": \"Kochi\"\n  },\n  {\n    \"name\": \"Tomas Berg\",\n    \"role\": \"marine biologist\",\n    \"city\": \"Bergen\"\n  }\n]",
  "math": "### Step 1: Derive the Formula for the Sum of the First $n$ Odd Numbers\n\nLet us define the sequence of the first $n$ odd numbers as:\n$$1, 3, 5, 7, \\dots, (2n - 1)$$\n\nThe sum of this sequence, denoted as $S_n$, is:\n$$S_n = 1 + 3 + 5 + \\dots + (2n - 1)$$\n\n**Method: Pairing Terms**\n\nLet's try to pair the first term with the last term, the second term with the second-to-last term, and so on.\n\n1.  **First term ($a_1$):** $1$\n2.  **Last term ($a_n$):** $2n - 1$\n3.  **Sum of a pair:** $1 + (2n - 1) = 2n$\n\nNow,",
  "code": "```ts\nfunction getRole(u: any) {\n  if (!u) {\n    return null;\n  }\n\n  if (u.active) {\n    if (u.roles && u.roles.length > 0) {\n      return u.roles[0];\n    } else {\n      return \"guest\";\n    }\n  }\n\n  return null;\n}\n```",
  "prose": "A write-ahead log (WAL) ensures data durability by recording every write operation to the database before it is actually flushed to the main storage. This process creates a chronological sequence of changes that is independent of the main database files, allowing the system to safely replay these operations in order even if the main storage fails.\n\nWhen a crash occurs, the database manager can replay the write-ahead log to reconstruct the state of the database. By reading the log sequentially, the system can apply all pending changes to the main storage, ensuring that the database is in a consistent and complete state after the crash, effectively recovering all uncommitted work."
 },
 "youxai": {
  "json": "[\"Lena Ortiz\", {\"name\": \"Lena Ortiz\", \"role\": \"harbour master\", \"city\": \"Porto\"}, \"Sam Whitaker\", {\"name\": \"Sam Whitaker\", \"role\": \"ferry engineer\", \"city\": \"Bristol\"}, \"Priya Nair\", {\"name\": \"Priya Nair\", \"role\": \"counctl treasurer\", \"city\": \"Kochi\"}, \"Tomas Berg\", {\"name\": \"Tomas Berg\", \"role\": \"marine biologist\", \"city\": \"Bergen\"}]",
  "math": "### 1. Derive the formula for the sum of the first $n$ odd numbers\n\nThe $k$-th odd number is given by the formula:\n$$a_k = 2k - 1$$\n\nWe want to find the sum of the first $n$ odd numbers:\n$$S_n = \\sum_{k=1}^{n} a_k = \\sum_{k=1}^{n} (2k - 1)$$\n\nWe can split this sum into two parts:\n$$S_n = 2 \\sum_{k=1}^{n} k - \\sum_{k=1}^{n} 1$$\n\nUsing the standard summation formula:\n$$\\sum_{k=1}^{n} k = \\frac{n(n+1)}{2}$$\n$$\\sum_{k=1}^{n} 1 = n$$\n\nSubstituting these into the expression for $",
  "code": "function getRole(u: any) {\n  if (u) {\n    if (u.active) {\n      if (u.roles && u.roles.length > 0) {\n        return u.roles[0];\n      }\n      return \"guest\";\n    }\n  }\n  return null;\n}",
  "prose": "A write-ahead log (WAL) records every write operation before it is committed, ensuring that the database remains consistent even if the system crashes. When a crash occurs, the database manager can replay the logged transactions from the beginning, restoring the database to a consistent state.\n\nThe log also provides a recovery point: if the system recovers before the transaction is committed, the manager can skip the uncommitted part and continue from the last committed point, avoiding partial updates. This dual mechanism guarantees both full recovery and efficient recovery."
 }
};
