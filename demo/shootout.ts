// SPDX-License-Identifier: Apache-2.0
// Generated from the Wave 0 same-session engine shootout receipt (Apple M1, Chrome 158, Qwen3.5-2B, 4 prompts x 3 rounds per
// engine, alternated sessions, greedy; YouxAI on the zero-LoRA v140k-broad weights). Do not edit by hand. The sanitized summary ships at public/receipts/.
export const SHOOTOUT_META = {
 "lane": "Wave 0",
 "drafter": "qwen35-2b-w19a-bal-v8k.eagl1",
 "drafterSha256": "a06293c2b03649ee64e758351d952243117b16e9a10f31195751877a33aec624",
 "date": "2026-12-06",
 "hw": "Apple M1",
 "chrome": "Google Chrome 158.0.8127.108",
 "os": "macOS 27.0.1 (26A434)",
 "rounds": 3,
 "exactPairs": 12,
 "exactMatches": 12,
 "weights": "qwen3.5-2b-g32-d8-v140k-broad",
 "weightsSha256": "b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535",
 "vocabKept": 140189,
 "vocabFull": 248320,
 "speedupTurboVsTjs": 3.403,
 "speedupTurboVsWebllm": 5.473,
 "speedupTurboVsBase": 1.697,
 "speedupBaseVsTjs": 2.006,
 "speedupBaseVsWebllm": 3.226,
 "quality": {
  "youxai": {
   "json": "4/4",
   "jsonPass": true,
   "code": "7/7"
  },
  "tjs": {
   "json": "4/4",
   "jsonPass": true,
   "code": "7/7"
  },
  "webllm": {
   "json": "4/4",
   "jsonPass": true,
   "code": "3/7"
  }
 }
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
  "meanTokS": 14.75,
  "meanTtftMs": 448.5,
  "ramPeakMB": 3603.7,
  "ramPeakRangeMB": [
   3572.2,
   3603.7
  ],
  "jsBytes": 6134922,
  "wasmBytes": 7376211,
  "otherRuntimeBytes": 0,
  "weightBytes": 1072298012,
  "loadMs": [
   6734,
   4578,
   5831
  ],
  "perPrompt": {
   "json": {
    "tokS": 14.76,
    "ttftMs": 612.5,
    "tokens": 96,
    "stop": "stop"
   },
   "math": {
    "tokS": 14.73,
    "ttftMs": 306.1,
    "tokens": 200,
    "stop": "length"
   },
   "code": {
    "tokS": 14.8,
    "ttftMs": 669.9,
    "tokens": 42,
    "stop": "stop"
   },
   "prose": {
    "tokS": 14.7,
    "ttftMs": 205.5,
    "tokens": 188,
    "stop": "stop"
   }
  }
 },
 "tjs": {
  "name": "Transformers.js",
  "version": "4.3.2",
  "build": "Qwen3.5-2B-ONNX-OPT q4f16, ORT Web 1.31.0-dev.20260914-8d85527a0 WebGPU",
  "meanTokS": 23.72,
  "meanTtftMs": 347.1,
  "ramPeakMB": 5594.2,
  "ramPeakRangeMB": [
   5319.3,
   5594.2
  ],
  "jsBytes": 549808,
  "wasmBytes": 26861777,
  "otherRuntimeBytes": 212228,
  "weightBytes": 1402851671,
  "loadMs": [
   4583,
   3717,
   3080
  ],
  "perPrompt": {
   "json": {
    "tokS": 24.14,
    "ttftMs": 478.2,
    "tokens": 145,
    "stop": "eos"
   },
   "math": {
    "tokS": 23.58,
    "ttftMs": 257.3,
    "tokens": 200,
    "stop": "length"
   },
   "code": {
    "tokS": 23.91,
    "ttftMs": 483.7,
    "tokens": 84,
    "stop": "eos"
   },
   "prose": {
    "tokS": 23.26,
    "ttftMs": 169.2,
    "tokens": 127,
    "stop": "eos"
   }
  }
 },
 "base": {
  "name": "YouxAI WebGPU",
  "version": "base",
  "build": "plain greedy, g32 4-bit, 140K vocab, v140k-broad",
  "meanTokS": 47.58,
  "meanTtftMs": 224.8,
  "ramPeakMB": 2537.7,
  "ramPeakRangeMB": [
   2443.1,
   2537.7
  ],
  "jsBytes": 249276,
  "wasmBytes": 0,
  "otherRuntimeBytes": 0,
  "weightBytes": 1100574312,
  "loadMs": [
   2641,
   2872,
   2685
  ],
  "perPrompt": {
   "json": {
    "tokS": 46.83,
    "ttftMs": 291.1,
    "tokens": 96,
    "stop": "eos"
   },
   "math": {
    "tokS": 46.81,
    "ttftMs": 157.1,
    "tokens": 200,
    "stop": "length"
   },
   "code": {
    "tokS": 48.37,
    "ttftMs": 296.4,
    "tokens": 76,
    "stop": "eos"
   },
   "prose": {
    "tokS": 48.32,
    "ttftMs": 154.5,
    "tokens": 156,
    "stop": "eos"
   }
  }
 },
 "turbo": {
  "name": "YouxAI WebGPU Turbo",
  "version": "turbo",
  "build": "EAGL1 K=2, GPU-resident 2x2, v140k-broad",
  "meanTokS": 80.73,
  "meanTtftMs": 224.3,
  "ramPeakMB": 2537.7,
  "ramPeakRangeMB": [
   2443.1,
   2537.7
  ],
  "jsBytes": 249276,
  "wasmBytes": 0,
  "otherRuntimeBytes": 0,
  "weightBytes": 1127765304,
  "loadMs": [
   2641,
   2872,
   2685
  ],
  "perPrompt": {
   "json": {
    "tokS": 86.63,
    "ttftMs": 293.2,
    "tokens": 96,
    "stop": "eos",
    "tau": 2.1818
   },
   "math": {
    "tokS": 95.32,
    "ttftMs": 156.7,
    "tokens": 200,
    "stop": "length",
    "tau": 2.381
   },
   "code": {
    "tokS": 83.84,
    "ttftMs": 292.9,
    "tokens": 76,
    "stop": "eos",
    "tau": 2.1111
   },
   "prose": {
    "tokS": 57.15,
    "ttftMs": 154.2,
    "tokens": 156,
    "stop": "eos",
    "tau": 1.4312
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
  "json": "[{\"name\": \"Lena Ortiz\", \"role\": \"harbour master\", \"city\": \"Porto\"}, {\"name\": \"Sam Whitaker\", \"role\": \"ferry engineer\", \"city\": \"Bristol\"}, {\"name\": \"Priya Nair\", \"role\": \"council treasurer\", \"city\": \"Kochi\"}, {\"name\": \"Tomas Berg\", \"role\": \"marine biologist\", \"city\": \"Bergen\"}]",
  "math": "### Step 1: Derive the Formula for the Sum of the First $n$ Odd Numbers\n\nLet $S_n$ represent the sum of the first $n$ odd numbers. The sequence of the first $n$ odd numbers is:\n$$1, 3, 5, 7, \\dots, (2n-1)$$\n\n**Method 1: Using the Arithmetic Series Formula**\nThis is an arithmetic sequence where:\n*   The first term ($a_1$) is $1$.\n*   The last term ($a_n$) is $2n - 1$.\n*   The number of terms is $n$.\n\nThe sum of an arithmetic series is given by the formula:\n$$S_n = \\frac{n}{2} \\times (\\text{first term} + \\text{last term})$$\n\nSubstituting the values:\n$$S_n = \\frac{n}{2} \\times (",
  "code": "```ts\nfunction getRole(u: any): string | null {\n  if (!u) return null;\n\n  if (u.active) {\n    if (u.roles && u.roles.length > 0) {\n      return u.roles[0];\n    }\n    return \"guest\";\n  }\n\n  return null;\n}\n```",
  "prose": "A write-ahead log allows a database to recover after a crash by recording every write operation before it is actually flushed to the main data files. This ensures that the log contains a consistent, up-to-date snapshot of the database state even if the system fails partway through a transaction. When the database restarts, it first reads the log to replay all committed transactions, restoring the data to the correct state before attempting to apply any new writes.\n\nFurthermore, the log enables the database to handle partial failures gracefully by allowing it to discard uncommitted changes (aborts) without losing the integrity of the data that was already written. This mechanism guarantees that the database can always recover to a consistent point in time, ensuring that no partial or inconsistent data remains on disk after a crash."
 }
};
