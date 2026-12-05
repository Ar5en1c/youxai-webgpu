// Written from ./kernels/qgemvWide.ts (GEMV_WIDE_COLS and the round 7 cost ledger it records),
// ./kv.ts (the truncate primitive a rejected draft rewinds with), and the prompt lookup decoding
// idea as described in its own public write ups. No vendored bundle, no extracted kernel and no
// third party engine source was read.
//
// SPDX-License-Identifier: Apache-2.0
//
// Lookup and trained drafters share the same greedy acceptance loop. Neural drafters
// may resolve asynchronously on the target's GPU device. Throughput must be measured
// including their cost, verification and host synchronization. Numerical equivalence
// of the verifier is a separate requirement; see qgemvWide.ts's M1 GELU caveat.

/** The sequence a drafter reads. Prompt tokens first, then everything generated so far. */
export interface DraftContext {
  readonly tokens: readonly number[];
}

export interface Drafter {
  readonly name: string;
  /**
   * Propose up to `want` continuation tokens after the end of `tokens`, or an empty array when
   * this drafter has nothing to say. Failures propagate; they must not silently corrupt history.
   */
  propose(tokens: readonly number[], want: number): number[] | Promise<number[]>;
  /**
   * Called by runSpeculativeLoop after every pass that proposed something, with how many tokens
   * were offered and how many of them the model agreed with. Optional and advisory: a drafter
   * that adapts its lookahead or backs off on a cold workload listens here. It must not throw
   * and it must not change what `propose` returned for the pass that just ended.
   */
  onOutcome?(proposed: number, accepted: number): void;
  /**
   * Optional, for a drafter that reads the target's own final hidden state (EAGLE style). Called by
   * the engine before every `propose` with the executor's final-norm feature buffer and the byte
   * offset of the row that produced the last emitted token. The buffer is only valid until the next
   * target pass, so a drafter that keeps it must read it inside its next `propose`.
   */
  setTargetFeature?(buffer: GPUBuffer, byteOffset: number): void;
  /** Optional compatibility check before wiring `setTargetFeature` to a target executor. */
  assertTargetCompatible?(device: GPUDevice, hiddenSize: number): void;
}

/**
 * The longest suffix this drafter will try to match, and the shortest.
 *
 * Longer matches are likelier to be right and rarer. Trying long first and walking down is the
 * standard shape and it costs nothing here because the search is a backwards scan over an array of
 * numbers, which for a few thousand tokens is far below the 26 ms a decode token takes.
 */
export const LOOKUP_MAX_NGRAM = 8;
export const LOOKUP_MIN_NGRAM = 2;

/**
 * Prompt lookup drafting.
 *
 * Take the last n tokens of the sequence, find the most recent EARLIER occurrence of that same run,
 * and propose whatever followed it. Try the longest n first so a confident long match beats a
 * coincidental short one, and stop at the first n that matches anywhere.
 *
 * The scan runs backwards from the most recent occurrence, because in a transcript the nearest
 * repeat is the relevant one: the model is usually continuing the thing it just started, not the
 * thing it said four paragraphs ago.
 */
export function createLookupDrafter(
  maxNgram: number = LOOKUP_MAX_NGRAM,
  minNgram: number = LOOKUP_MIN_NGRAM,
): Drafter {
  const hi = Math.max(1, Math.trunc(maxNgram));
  const lo = Math.max(1, Math.min(hi, Math.trunc(minNgram)));
  return {
    name: `lookup-${lo}-${hi}`,
    propose(tokens, want) {
      const wanted = Math.max(0, Math.trunc(want));
      if (wanted === 0 || tokens.length < lo + 1) return [];
      for (let n = Math.min(hi, tokens.length - 1); n >= lo; n -= 1) {
        const from = tokens.length - n;
        // Start one before the suffix itself, so the suffix never matches its own position, and
        // walk backwards to the nearest earlier occurrence.
        for (let start = from - 1; start >= 0; start -= 1) {
          let same = true;
          for (let i = 0; i < n; i += 1) {
            if (tokens[start + i] !== tokens[from + i]) { same = false; break; }
          }
          if (!same) continue;
          const out: number[] = [];
          for (let i = 0; i < wanted; i += 1) {
            const next = tokens[start + n + i];
            // Stop at the end of what we have rather than padding with anything invented.
            if (next === undefined) break;
            out.push(next);
          }
          if (out.length > 0) return out;
        }
      }
      return [];
    },
  };
}

/** A drafter that never proposes, so the speculative loop degrades to the plain one. */
export function createNullDrafter(): Drafter {
  return { name: 'none', propose: () => [] };
}

/**
 * What a speculative run actually did, so a claim about it is a measurement rather than a hope.
 *
 * `acceptedDrafts / proposedDrafts` is the acceptance rate the 1.23x has to beat, and
 * `tokensPerPass` is the number that decides whether any of this was worth doing.
 */
export interface SpeculationStats {
  /** Verify passes run, each one weight stream. */
  passes: number;
  /**
   * Passes that ran a verify rather than a plain decode. This is the cost field: the wide kernel
   * is compiled at a fixed GEMV_WIDE_COLS and priced by that, not by how many of its columns
   * carried a real token, so every verify pass costs the same whatever the draft length was.
   */
  proposedDrafts: number;
  /** Draft tokens offered across every proposing pass. */
  draftedTokens: number;
  /** Draft tokens the model agreed with, each one a token the weight stream did not have to be re-read for. */
  acceptedDrafts: number;
  /** Tokens emitted across every pass. */
  tokens: number;
  /** Verify passes that rejected at least one drafted token. Optional so older literals still fit. */
  rejectedPasses?: number;
}

export function emptySpeculationStats(): SpeculationStats {
  return { passes: 0, proposedDrafts: 0, draftedTokens: 0, acceptedDrafts: 0, tokens: 0 };
}

/**
 * Tokens per verify pass. One means speculation bought nothing and the 1.23x was a pure loss.
 *
 * The break even against the round 7 ledger's 1.23x for two columns is a rate of about 0.23, so a
 * value below roughly 1.23 here means the drafter should be turned off for this workload rather
 * than tuned.
 */
export function tokensPerPass(stats: SpeculationStats): number {
  return stats.passes === 0 ? 0 : stats.tokens / stats.passes;
}

/**
 * Accepted draft tokens over offered draft tokens, or 0 when nothing was ever offered. This is the
 * number the break even is stated against: at two columns the wide kernel costs 1.23 weight
 * streams to emit up to 2 tokens, so the pass pays for itself above about 0.23.
 */
export function acceptanceRate(stats: SpeculationStats): number {
  return stats.draftedTokens === 0 ? 0 : stats.acceptedDrafts / stats.draftedTokens;
}

/**
 * The speedup this run earned against a plain decode, given the wide kernel's measured cost.
 *
 * `wideCost` is the ledger's figure for the column count in use: 1.23 for two columns on the M1
 * (kernels/qgemvWide.ts), 1.39 on a 5070 (lab-results/5070-gemv-sweep-sep04.json). Passes that
 * proposed nothing ran the one column kernel and cost 1.0.
 *
 * `streamFraction` is the share of a plain decode pass that is the weight stream, and it is the
 * parameter that stops this arithmetic from being an M1 fact dressed up as a general one. The wide
 * kernel makes the WEIGHT STREAM more expensive and leaves the rest of the pass alone: the same
 * norms, the same attention, the same gathers, the same argmax, the same per dispatch cost, all of
 * it amortised over more tokens instead of repeated. So a proposing pass costs
 * `(1 - streamFraction) + streamFraction * wideCost`, not `wideCost`.
 *
 * Why this matters rather than being a refinement. On the M1 the stream is about 58 percent of a
 * token and on a 5070 it is 29 percent, because that machine streams an order of magnitude faster
 * while the fixed costs barely move. Charging the whole pass at `wideCost`, which is what a
 * `streamFraction` of 1 does, says two columns need 39 percent acceptance to pay on a 5070. Charging
 * it honestly says 11 percent. The default is 1 so that an uninstrumented caller gets the
 * pessimistic answer rather than a flattering one.
 */
export function estimatedSpeedup(
  stats: SpeculationStats,
  wideCost: number,
  streamFraction = 1,
): number {
  if (stats.passes === 0) return 1;
  const f = Math.max(0, Math.min(1, streamFraction));
  const wide = stats.proposedDrafts;
  const narrow = stats.passes - wide;
  const cost = narrow * 1 + wide * ((1 - f) + f * wideCost);
  return cost === 0 ? 1 : stats.tokens / cost;
}

/** The break even acceptance rate: below this a proposing pass costs more than it saves. */
export function breakEvenAcceptance(wideCost: number, streamFraction = 1): number {
  const f = Math.max(0, Math.min(1, streamFraction));
  return (1 - f) + f * wideCost - 1;
}

/**
 * Measured price of a 2-column and 4-column verify pass on the M1, in weight streams
 * (`kernels/qgemvWide.ts`): 1.23× for 2 columns and 1.60× for 4 columns under the Wave 2 `tall`
 * layout (down from 2.35× under the earlier `classic` layout).
 */
export const WIDE_COST_M1 = Object.freeze({ 2: 1.23, 4: 1.6 } as const);

/**
 * A run's speculation numbers in one object, for a log line or a bench row.
 *
 * `widePasses` are the passes that ran a verify, `narrowPasses` the ones that ran a plain decode
 * because the drafter was silent. `meanAcceptedPerWidePass` is the average number of drafted tokens
 * the model agreed with per verify. `effectiveTokPerSec` needs `elapsedMs`, the wall clock of the
 * generation including the pipeline bubble the loop pays against runGreedyLoop's decodeAhead, and is
 * 0 without it. `estimatedSpeedup` and `breakEvenAcceptance` are the ledger arithmetic of
 * `estimatedSpeedup` and `breakEvenAcceptance` above, so they are the CEILING and not a reading.
 */
export interface SpeculationTelemetry {
  passes: number;
  narrowPasses: number;
  widePasses: number;
  draftedTokens: number;
  acceptedDrafts: number;
  rejectedPasses: number;
  tokens: number;
  acceptanceRate: number;
  tokensPerPass: number;
  meanAcceptedPerWidePass: number;
  effectiveTokPerSec: number;
  estimatedSpeedup: number;
  breakEvenAcceptance: number;
}

export function speculationTelemetry(
  stats: SpeculationStats,
  elapsedMs?: number,
  wideCost: number = WIDE_COST_M1[2],
  streamFraction = 1,
): SpeculationTelemetry {
  const widePasses = stats.proposedDrafts;
  const seconds = elapsedMs !== undefined && Number.isFinite(elapsedMs) && elapsedMs > 0 ? elapsedMs / 1000 : 0;
  return {
    passes: stats.passes,
    narrowPasses: stats.passes - widePasses,
    widePasses,
    draftedTokens: stats.draftedTokens,
    acceptedDrafts: stats.acceptedDrafts,
    rejectedPasses: stats.rejectedPasses ?? 0,
    tokens: stats.tokens,
    acceptanceRate: acceptanceRate(stats),
    tokensPerPass: tokensPerPass(stats),
    meanAcceptedPerWidePass: widePasses === 0 ? 0 : stats.acceptedDrafts / widePasses,
    effectiveTokPerSec: seconds > 0 ? stats.tokens / seconds : 0,
    estimatedSpeedup: estimatedSpeedup(stats, wideCost, streamFraction),
    breakEvenAcceptance: breakEvenAcceptance(wideCost, streamFraction),
  };
}

// ------------------------------------------------------------------------ suffix indexed lookup

function hashRun(tokens: readonly number[], from: number, n: number): number {
  let h = 2166136261;
  for (let i = 0; i < n; i += 1) h = Math.imul(h ^ tokens[from + i]!, 16777619);
  return h >>> 0;
}

/**
 * An incremental index of every n-gram of a growing token sequence, for n in [lo, hi].
 *
 * `createLookupDrafter` answers a query by scanning backwards over the whole history, which is O(N)
 * a decode step and, at 4K to 8K tokens of context, a visible share of a 20 to 30 ms token. This
 * index answers the same question, the nearest EARLIER occurrence of the longest matching suffix,
 * in O(hi) hashes and one chain walk, and it grows by O(hi) per appended token.
 *
 * Per n there is a map from a 32 bit run hash to the most recent end position, and a chain array
 * linking each end position to the previous one with the same hash. A hash hit is verified against
 * the real tokens before it is believed, so a collision never produces a wrong proposal and never
 * shadows an older true match: the walk continues down the chain. A query therefore returns exactly
 * what the brute force backwards scan returns, which the test file checks against it.
 *
 * `sync(tokens, upto)` makes the index cover `tokens[0, upto)`. The common case is the same array
 * grown by appends, which is trusted after an O(1) boundary and sample check (the contract of
 * DraftContext: prompt first, then everything generated, append only). Anything else, a different
 * array, a shorter one, or a sampled mismatch, is verified against the indexed copy, rewound to the
 * longest common prefix and extended, so a prompt reset or a rewind costs the diverged tail only.
 */
export class NgramSuffixIndex {
  readonly lo: number;
  readonly hi: number;
  /** How many times the indexed sequence had to be cut back because the history diverged. */
  rewinds = 0;
  private seq: number[] = [];
  private ref: readonly number[] | null = null;
  private readonly heads: Map<number, number>[];
  private readonly chains: number[][];
  private readonly hashes: number[][];

  constructor(lo: number, hi: number) {
    this.hi = Math.max(1, Math.trunc(hi));
    this.lo = Math.max(1, Math.min(this.hi, Math.trunc(lo)));
    const levels = this.hi - this.lo + 1;
    this.heads = Array.from({ length: levels }, () => new Map<number, number>());
    this.chains = Array.from({ length: levels }, () => []);
    this.hashes = Array.from({ length: levels }, () => []);
  }

  get length(): number { return this.seq.length; }

  clear(): void {
    this.seq = [];
    this.ref = null;
    for (const m of this.heads) m.clear();
    for (const c of this.chains) c.length = 0;
    for (const h of this.hashes) h.length = 0;
  }

  private push(token: number): void {
    const i = this.seq.length;
    this.seq.push(token);
    for (let level = 0; level < this.heads.length; level += 1) {
      const n = this.lo + level;
      if (i + 1 < n) {
        this.chains[level]!.push(-1);
        this.hashes[level]!.push(-1);
        continue;
      }
      const h = hashRun(this.seq, i - n + 1, n);
      const heads = this.heads[level]!;
      this.chains[level]!.push(heads.get(h) ?? -1);
      this.hashes[level]!.push(h);
      heads.set(h, i);
    }
  }

  private pop(): void {
    for (let level = 0; level < this.heads.length; level += 1) {
      const h = this.hashes[level]!.pop()!;
      const prev = this.chains[level]!.pop()!;
      if (h < 0) continue;
      if (prev < 0) this.heads[level]!.delete(h);
      else this.heads[level]!.set(h, prev);
    }
    this.seq.pop();
  }

  /** Cheap evidence that `tokens` still extends the indexed sequence: both ends and eight spread samples. */
  private boundaryHolds(tokens: readonly number[]): boolean {
    const len = this.seq.length;
    if (len === 0) return true;
    if (tokens.length < len) return false;
    const probe = (i: number): boolean => tokens[i] === this.seq[i];
    for (let i = Math.max(0, len - 4); i < len; i += 1) if (!probe(i)) return false;
    const stride = Math.max(1, Math.floor(len / 8));
    for (let i = 0; i < len; i += stride) if (!probe(i)) return false;
    return true;
  }

  /** Cover `tokens[0, upto)`. Rewinds first when the history diverged from what is indexed. */
  sync(tokens: readonly number[], upto: number): void {
    const target = Math.max(0, Math.min(upto, tokens.length));
    let common: number;
    if (this.ref === tokens && target >= this.seq.length && this.boundaryHolds(tokens)) {
      common = this.seq.length;
    } else {
      const limit = Math.min(this.seq.length, target);
      common = 0;
      while (common < limit && this.seq[common] === tokens[common]) common += 1;
    }
    if (common < this.seq.length) {
      this.rewinds += 1;
      while (this.seq.length > common) this.pop();
    }
    for (let i = this.seq.length; i < target; i += 1) this.push(tokens[i]!);
    this.ref = tokens;
  }

  /**
   * The end position of the nearest earlier occurrence of the last n tokens of `tokens`, or -1.
   * The index must already cover `tokens[0, tokens.length - 1)` so the suffix cannot match itself.
   */
  find(tokens: readonly number[], n: number): number {
    const level = n - this.lo;
    if (level < 0 || level >= this.heads.length) return -1;
    const L = tokens.length;
    if (n > L - 1) return -1;
    const from = L - n;
    let e = this.heads[level]!.get(hashRun(tokens, from, n)) ?? -1;
    const chain = this.chains[level]!;
    while (e >= 0) {
      let same = true;
      for (let k = 0; k < n; k += 1) {
        if (this.seq[e - n + 1 + k] !== tokens[from + k]) { same = false; break; }
      }
      if (same) return e;
      e = chain[e]!;
    }
    return -1;
  }
}

export interface AdaptiveLookupOptions {
  /** Longest suffix tried. Default LOOKUP_MAX_NGRAM. */
  maxNgram?: number;
  /** Shortest suffix tried. Default LOOKUP_MIN_NGRAM. */
  minNgram?: number;
  /** Lookahead the drafter starts at. Default 1, the width the shipped two column kernel carries. */
  initialK?: number;
  /** Lookahead floor after back off. Default 1. */
  minK?: number;
  /** Lookahead ceiling. Default 3, which is what a four column pass can verify. */
  maxK?: number;
  /** Consecutive fully accepted proposals before K steps up by one. Default 1. */
  rampAfter?: number;
  /** Consecutive proposals with ZERO accepted that trip the circuit breaker. Default 3. */
  missCooldownThreshold?: number;
  /** Passes the breaker stays open, proposing nothing. Default 8. */
  cooldownSteps?: number;
  /** A suffix match at least this long ends a cooldown early. Default 6. */
  highConfidenceNgram?: number;
}

export interface AdaptiveLookupState {
  currentK: number;
  consecutiveHits: number;
  consecutiveMisses: number;
  cooldownLeft: number;
  indexedLength: number;
  rewinds: number;
  calls: number;
  proposals: number;
  skipped: number;
}

export interface AdaptiveLookupDrafter extends Drafter {
  /** A snapshot of the drafter's adaptive state, for telemetry and for the tests. */
  state(): AdaptiveLookupState;
  /** Forget the index and the adaptive state, as if freshly created. */
  reset(): void;
}

/**
 * The adaptive, suffix indexed prompt lookup drafter.
 *
 * Same proposals as `createLookupDrafter` (the continuation of the nearest earlier occurrence of
 * the longest matching suffix) from the incremental `NgramSuffixIndex` instead of a backwards scan,
 * plus three controls that exist because a verify pass is not free:
 *
 *  - ADAPTIVE K. It starts at `initialK`, steps `currentK` up after `rampAfter` consecutive fully
 *    accepted proposals, halves it (floor, never below `minK`) on a proposal with nothing accepted,
 *    and on a partial acceptance settles at the accepted length. The loop caps every proposal by
 *    `maxColumns - 1` and the remaining budget anyway, so on the shipped two column kernel K stays 1
 *    whatever it ramps to; the ramp pays on a four column build.
 *  - A CIRCUIT BREAKER. `missCooldownThreshold` consecutive wasted proposals open it for
 *    `cooldownSteps` passes in which `propose` returns `[]`, so runSpeculativeLoop runs the plain
 *    decode path and an unrepeatable stretch of free text costs nothing but the index upkeep. A
 *    match of at least `highConfidenceNgram` tokens closes it early, because that is the shape of a
 *    real repeat (a quoted passage, a code block being echoed).
 *  - ZERO OVERHEAD WITHOUT A MATCH. No match returns `[]` at once, which is the plain decode path.
 *
 * Nothing here can change the emitted tokens: the loop accepts a draft token only where the model
 * itself chose it, so a drafter is a performance policy and never a correctness input.
 */
export function createAdaptiveLookupDrafter(options: AdaptiveLookupOptions = {}): AdaptiveLookupDrafter {
  const hi = Math.max(1, Math.trunc(options.maxNgram ?? LOOKUP_MAX_NGRAM));
  const lo = Math.max(1, Math.min(hi, Math.trunc(options.minNgram ?? LOOKUP_MIN_NGRAM)));
  const minK = Math.max(1, Math.trunc(options.minK ?? 1));
  const maxK = Math.max(minK, Math.trunc(options.maxK ?? 3));
  const initialK = Math.max(minK, Math.min(maxK, Math.trunc(options.initialK ?? 1)));
  const rampAfter = Math.max(1, Math.trunc(options.rampAfter ?? 1));
  const missThreshold = Math.max(1, Math.trunc(options.missCooldownThreshold ?? 3));
  const cooldownSteps = Math.max(0, Math.trunc(options.cooldownSteps ?? 8));
  const highConfidence = Math.max(lo, Math.trunc(options.highConfidenceNgram ?? 6));
  const index = new NgramSuffixIndex(lo, hi);
  let currentK = initialK;
  let hits = 0;
  let misses = 0;
  let cooldownLeft = 0;
  let calls = 0;
  let proposals = 0;
  let skipped = 0;

  const reset = (): void => {
    index.clear();
    index.rewinds = 0;
    currentK = initialK;
    hits = 0;
    misses = 0;
    cooldownLeft = 0;
    calls = 0;
    proposals = 0;
    skipped = 0;
  };

  return {
    name: `adaptive-lookup-${lo}-${hi}`,
    propose(tokens, want) {
      calls += 1;
      const wanted = Math.max(0, Math.trunc(want));
      const L = tokens.length;
      if (wanted === 0 || L < lo + 1) return [];
      // The index covers everything but the final token's own n-grams, so a suffix never finds itself.
      index.sync(tokens, L - 1);
      const floor = cooldownLeft > 0 ? Math.max(lo, highConfidence) : lo;
      let end = -1;
      for (let n = Math.min(hi, L - 1); n >= floor; n -= 1) {
        const e = index.find(tokens, n);
        if (e >= 0) { end = e; break; }
      }
      if (cooldownLeft > 0) {
        cooldownLeft -= 1;
        if (end < 0) { skipped += 1; return []; }
        // A long repeat reopens the breaker immediately.
        cooldownLeft = 0;
        misses = 0;
      }
      if (end < 0) return [];
      const k = Math.min(wanted, currentK);
      const out: number[] = [];
      for (let i = 0; i < k; i += 1) {
        const next = tokens[end + 1 + i];
        if (next === undefined) break;
        out.push(next);
      }
      if (out.length > 0) proposals += 1;
      return out;
    },
    onOutcome(proposed, accepted) {
      if (!(proposed > 0)) return;
      if (accepted >= proposed) {
        misses = 0;
        hits += 1;
        if (hits >= rampAfter) { currentK = Math.min(maxK, currentK + 1); hits = 0; }
      } else if (accepted <= 0) {
        hits = 0;
        currentK = Math.max(minK, Math.floor(currentK / 2));
        misses += 1;
        if (misses >= missThreshold) { cooldownLeft = cooldownSteps; misses = 0; }
      } else {
        hits = 0;
        misses = 0;
        currentK = Math.max(minK, Math.min(currentK, accepted));
      }
    },
    state: () => ({
      currentK, consecutiveHits: hits, consecutiveMisses: misses, cooldownLeft,
      indexedLength: index.length, rewinds: index.rewinds, calls, proposals, skipped,
    }),
    reset,
  };
}

/**
 * What a caller may pass where a drafter is wanted: a preset name, or any Drafter (a neural or MTP
 * drafter included). Standalone `resolveDrafter(undefined)` defaults to `'lookup'` for backwards
 * compatibility with callers of this helper; `Gemma4Mobile` explicitly passes `'adaptive-lookup'`
 * when `speculate: true` is enabled without a `drafter` override.
 */
export type DrafterSpec = 'lookup' | 'adaptive-lookup' | 'none' | Drafter;

export function resolveDrafter(spec?: DrafterSpec): Drafter {
  if (spec === undefined || spec === 'lookup') return createLookupDrafter();
  if (spec === 'adaptive-lookup') return createAdaptiveLookupDrafter();
  if (spec === 'none') return createNullDrafter();
  if (typeof spec === 'object' && spec !== null && typeof spec.propose === 'function' && typeof spec.name === 'string') {
    return spec;
  }
  throw new Error(`gemma4 engine: unknown drafter ${typeof spec === 'string' ? `'${spec}'` : 'value'}; use 'lookup', 'adaptive-lookup', 'none' or a Drafter`);
}

/**
 * THE SPECULATIVE LOOP.
 *
 * It is `runGreedyLoop` (plan.ts) with one substitution: where that loop runs one decode step per
 * token, this one runs one pass per group of tokens, and a pass is a verify when the drafter had
 * something to say and a plain decode when it did not. Everything else is held identical on
 * purpose, because the gate that matters is that the ids come out the same: the stop set is
 * checked before the yield at every site, a stop token is never yielded, the abort is consulted
 * once per pass, and the first token still comes from the prefill and runs no pass at all.
 *
 * WHY A DECODE AND NOT A ONE COLUMN VERIFY when the drafter is silent. The wide pipeline is
 * compiled at a fixed column count and named `-m${GEMV_WIDE_COLS}` (execute.ts), so a verify
 * carrying one real token still streams the weights through the wide kernel and still pays the
 * wide kernel's price. Falling back to `decode` is what keeps a silent drafter free, and it is why
 * `estimatedSpeedup` charges 1.0 to the passes that did not propose.
 *
 * THE ACCEPTANCE RULE. `verify([prev, ...draft], position)` answers with the model's own argmax
 * after each of those inputs, so `answer[j]` is the token that follows `answer[j - 1]` exactly when
 * `draft[j - 1]` was right. Walk `m` up while `answer[j] === draft[j]`; the pass then emits
 * `answer[0..m]`, which is `m + 1` tokens, and `answer[0]` alone is the plain greedy token for this
 * position whatever the drafter said. A wrong draft costs the pass and nothing else.
 *
 * WHAT THIS LOOP GIVES UP, WHICH THE LEDGER DOES NOT CHARGE IT FOR. The plain loop's fast path is
 * `decodeAhead`, which submits the step for position p + 1 before the token at p has been read
 * back, so the host's encoding overlaps the GPU's previous run (plan.ts). A verify pass cannot do
 * that: the draft for the next pass is a function of the tokens this one produced, so the host has
 * to see them first. Speculation therefore starts one pipeline bubble down against the loop it has
 * to beat, and `estimatedSpeedup` does not know about that bubble; it is arithmetic over the wide
 * kernel's price alone. TREAT IT AS THE CEILING, NOT THE READING. The reading is wall clock tokens
 * per second with the switch on against the same prompt with it off, which is what the bench does.
 *
 * WHAT THE HOST DOES WITH THE REJECTED ROWS. Nothing. The pass wrote KV rows for every input it
 * carried, accepted or not, but the transcript only takes the accepted ones, so the rows past its
 * length are what `runGreedyLoop`'s discarded lookahead step already leaves behind: written, past
 * the end, and treated as absent by the next prefill's rewind. `kv.ts`'s truncate is therefore not
 * needed on this path; the length is right because nothing wrong was ever appended.
 */
export async function* runSpeculativeLoop(options: {
  firstToken: number;
  maxNewTokens: number;
  eosIds: ReadonlySet<number>;
  startPosition: number;
  /** The prompt, which is the drafter's corpus. Generated tokens are appended as they are emitted. */
  history: readonly number[];
  /** The compiled column count of the wide kernel. A draft is at most this minus one. */
  maxColumns: number;
  isAborted: () => boolean;
  drafter: Drafter;
  decode: (prevToken: number, position: number) => Promise<number>;
  verify: (tokens: readonly number[], position: number) => Promise<number[]>;
  /** Fires for each token whose KV row is written and kept, in transcript order. */
  onAdvance?: (token: number, position: number) => void;
  /**
   * Fires once for a verify pass that rejected at least one drafted token, before that pass's
   * tokens are emitted, with the position one past the last KV row the transcript keeps. Rows from
   * there up to the pass's last input are written and rejected. The loop itself needs no rewind
   * (see the loop's note), so this is for a caller that wants to cut a cache back explicitly.
   */
  onRollback?: (validPosition: number) => void;
  /**
   * Fires before each `propose`, with the row of the target's final-norm output that produced the
   * last token in `history`: 0 right after the prefill or a plain decode, and the number of accepted
   * drafts after a verify pass (row j of a verify pass is the state after its j-th input). A neural
   * drafter reads that row as its hidden-state input.
   */
  onFeatureRow?: (row: number) => void;
  /** Filled in as the run goes, so a caller can read acceptance without waiting for the end. */
  stats?: SpeculationStats;
}): AsyncGenerator<{ token: number; index: number }, void, void> {
  const budget = Math.max(0, Math.floor(options.maxNewTokens));
  if (budget === 0 || options.isAborted()) return;
  if (options.eosIds.has(options.firstToken)) return;
  yield { token: options.firstToken, index: 0 };

  const stats = options.stats ?? emptySpeculationStats();
  // The prefill's token is not a pass, so it is not counted in `tokens`; tokensPerPass stays a
  // statement about the loop and not about the prompt.
  const history = options.history.slice();
  history.push(options.firstToken);

  // One column carries `prev`, so the draft gets the rest. The drafter's own n-gram limits are a
  // separate thing entirely: they bound how far back it looks, not how far forward it guesses.
  const maxDraft = Math.max(0, Math.floor(options.maxColumns) - 1);
  let prev = options.firstToken;
  let position = options.startPosition;
  let index = 1;
  options.onFeatureRow?.(0);

  while (index < budget) {
    if (options.isAborted()) return;
    // A pass emits one token plus one per accepted draft, so the draft is capped by what is left
    // of the budget. Without this an M wide pass could overshoot maxNewTokens.
    const want = Math.min(maxDraft, budget - index - 1);
    const proposal = want > 0 ? options.drafter.propose(history, want) : [];
    const draft = Array.isArray(proposal) ? proposal : await proposal;
    if (options.isAborted()) return;
    if (!Array.isArray(draft) || draft.length > want || draft.some(t => !Number.isInteger(t) || t < 0)) {
      throw new Error('gemma4 engine: invalid draft proposal');
    }
    stats.passes += 1;

    let answer: number[];
    if (draft.length > 0) {
      stats.proposedDrafts += 1;
      stats.draftedTokens += draft.length;
      answer = await options.verify([prev, ...draft], position);
      // An aborted verify answers empty. Anything else short is a contract break, not a state to
      // paper over, so it is reported rather than truncated into a plausible looking reply.
      if (answer.length === 0) return;
      if (answer.length !== draft.length + 1) {
        throw new Error(
          `gemma4 engine: a verify pass over ${draft.length + 1} positions answered ${answer.length}`,
        );
      }
    } else {
      answer = [await options.decode(prev, position)];
    }

    let matched = 0;
    while (matched < draft.length && answer[matched] === draft[matched]) matched += 1;
    stats.acceptedDrafts += matched;
    options.onFeatureRow?.(matched);
    if (draft.length > 0) {
      options.drafter.onOutcome?.(draft.length, matched);
      if (matched < draft.length) {
        stats.rejectedPasses = (stats.rejectedPasses ?? 0) + 1;
        options.onRollback?.(position + 1 + matched);
      }
    }

    // `prev`'s row is written and kept whatever the drafter said, so the transcript takes it before
    // any stop check: a run that ends here should still be able to reuse this prefix next turn.
    options.onAdvance?.(prev, position);
    for (let j = 0; j <= matched; j += 1) {
      const token = answer[j]!;
      if (options.eosIds.has(token)) return;
      yield { token, index };
      index += 1;
      stats.tokens += 1;
      history.push(token);
      // Every token before the last one this pass emitted was also an input the pass ran, so its
      // row is written; the last one is the next pass's input and is appended by that pass.
      if (j < matched) options.onAdvance?.(token, position + 1 + j);
      // The plain loop consults the abort once per token, so a consumer that aborts while a token
      // is being delivered must not be handed the rest of the pass.
      if (options.isAborted()) return;
    }
    prev = answer[matched]!;
    position += 1 + matched;
  }
}
