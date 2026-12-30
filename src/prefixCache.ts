// SPDX-License-Identifier: Apache-2.0
//
// STONE 1 (Nov 29 2026): a multi slot prefix KV cache.
//
// kv.ts keeps ONE live cache and one token list: it can extend or rewind the current conversation
// and nothing else. A second conversation, a RAG document that comes back after another one, a
// Best-of-N base prompt, a system prompt plus tool schemas shared by many requests: each of those
// re-prefills from position 0 the moment another prompt has been in the live cache. This module
// keeps compact, immutable SNAPSHOTS of K and V for named token prefixes beside the live cache, and
// copies one back into the live cache (positions 0..k-1) so prefill starts at k.
//
// PURE TYPESCRIPT. This file owns the bookkeeping (which tokens, which slot, what fits, what to
// evict) and talks to the GPU only through the structural `PrefixKvCopyBackend`, so Node tests run
// every rule against fake buffers. `createGpuPrefixCopyBackend` is the WebGPU implementation.
//
// WHY ANY PREFIX OF A SNAPSHOT IS EXACT. K and V of position p depend only on tokens 0..p: attention
// is causal in every layer (a sliding layer attends to fewer positions, never to later ones) and
// the live cache is addressed by absolute position, not by a ring. So the first k positions of a
// snapshot of length L >= k are, to the bit, what a fresh prefill of those k tokens would write,
// whatever tokens followed them. `matchPrefix` therefore returns the longest common prefix of the
// query and ANY slot, not only slots that are a whole prefix of the query. Two conditions the
// caller owns, because this module cannot see them:
//   1. Chunk invariance. The bit exactness above needs prefill kernels whose per position result does
//      not depend on how the prompt was cut into chunks. attention-prefill-mqa and the exact tiled
//      kernel are per (query, head) and satisfy it; the 256 key block kernel (attention-prefill-tiled)
//      starts its blocks at the first row of a tile and does not.
//   2. Bidirectional spans. A model that attends both ways inside a span (image tokens in some
//      models) cannot be cut inside that span. Pass `canCutAt` to veto those cut points.
//
// SNAPSHOT LAYOUT. One buffer per producer layer, compact: the K rows of positions 0..L-1, then the
// V rows of positions 0..L-1, each row `rowBytes[layer]` bytes. Not maxContext sized: a 512 token
// snapshot of the E2B f32 layout (36,864 B a position) is 18 MiB, not the 72 MiB of a 2K live
// cache, and the same snapshot of the q8_0 layout (1.125 B an element) is about 5 MiB. The live
// layout is the one kv.ts / kvQuant.ts describe: K row of position pos at pos * rowBytes, V region
// starting at maxContext * rowBytes; the snapshot V region starts at L * rowBytes, so a snapshot
// taken from a cache with one maxContext restores into a cache with another.
//
// MEMORY IS A HARD BUDGET. `maxBytes` and `maxSlots` are checked against a PLAN made before any
// buffer is touched: if the new snapshot cannot fit even after evicting every unpinned slot, nothing
// is evicted and nothing is allocated. Otherwise the victims (least recently used first, never a
// pinned slot) are destroyed, THEN the snapshot is allocated, so bytes in use never exceed maxBytes
// at any instant.

import { KV_ELEMENT_BYTES, type KvCacheDesc, type KvLayout } from './kv';

export const DEFAULT_PREFIX_MAX_BYTES = 256 * 1024 * 1024;
export const DEFAULT_PREFIX_MAX_SLOTS = 4;
export const DEFAULT_PREFIX_MIN_TOKENS = 16;

// ------------------------------------------------------------------------------------- layout

/** What the cache needs to know about the live KV cache: capacity and one row width per producer layer. */
export interface PrefixKvLayout {
  /** Positions the live cache holds; the V region of every live buffer starts at maxContext * rowBytes. */
  maxContext: number;
  /** Bytes of one position's K row, which is also the V row's width, for each producer layer. A multiple of 4. */
  rowBytes: readonly number[];
}

export function createPrefixKvLayout(maxContext: number, rowBytes: readonly number[]): PrefixKvLayout {
  if (!Number.isInteger(maxContext) || maxContext <= 0) throw new Error(`prefix cache: maxContext must be a positive integer, got ${maxContext}`);
  if (rowBytes.length === 0) throw new Error('prefix cache: the layout needs at least one producer layer');
  for (const [layer, b] of rowBytes.entries()) {
    if (!Number.isInteger(b) || b <= 0 || b % 4 !== 0) throw new Error(`prefix cache: layer ${layer} rowBytes must be a positive multiple of 4, got ${b}`);
  }
  return { maxContext, rowBytes: rowBytes.slice() };
}

/**
 * The layout of a kv.ts cache (f32 rows) or any KvLayout whose rows are another width: pass
 * `rowBytesOf` for a quantized layout, for instance `(d) => quantKvWordsPerRow(d.headDim) * 4`.
 */
export function prefixLayoutFromKvLayout(layout: KvLayout, rowBytesOf: (desc: KvCacheDesc) => number = (d) => d.headDim * KV_ELEMENT_BYTES): PrefixKvLayout {
  return createPrefixKvLayout(layout.maxContext, layout.caches.map(rowBytesOf));
}

/** Bytes of a compact snapshot of `tokens` positions: K and V of every layer. */
export function prefixSnapshotBytes(layout: PrefixKvLayout, tokens: number): number {
  let perPosition = 0;
  for (const b of layout.rowBytes) perPosition += 2 * b;
  return perPosition * tokens;
}

// ------------------------------------------------------------------------------------ backend

/** One contiguous byte copy between a snapshot buffer and a live KV buffer of one layer. */
export interface PrefixKvCopy<B> {
  layer: number;
  snapshot: B;
  snapshotOffset: number;
  liveOffset: number;
  bytes: number;
}

export type PrefixCopyFn<B> = (batch: readonly PrefixKvCopy<B>[]) => void;

/** The GPU side, structurally: allocate and free snapshot buffers, copy a batch in each direction. */
export interface PrefixKvCopyBackend<B> {
  /** A buffer of `bytes` (a multiple of 4) for one layer's snapshot. */
  allocate(layer: number, bytes: number, label: string): B;
  destroy(buffer: B): void;
  /** live KV -> snapshot, the whole batch in one submission. */
  copyFromLive: PrefixCopyFn<B>;
  /** snapshot -> live KV, the whole batch in one submission. */
  copyToLive: PrefixCopyFn<B>;
}

// ------------------------------------------------------------------------------------ the cache

export interface PrefixKvCacheOptions {
  /** Most snapshots held at once. Default 4. */
  maxSlots?: number;
  /** Most snapshot bytes held at once, strictly. Default 256 MiB. */
  maxBytes?: number;
  /** Shortest prefix worth saving or reusing. Default 16. */
  minPrefixTokens?: number;
  /** Reuse the first k positions of a longer snapshot (exact for causal attention). Default true. */
  allowPartialPrefix?: boolean;
  /** Tokens a match always leaves to prefill so the prompt still produces logits. Default 1. */
  leaveTokens?: number;
  /** Veto a cut after `k` reused tokens of `tokens` (a bidirectional span, a chat turn boundary you must keep whole). */
  canCutAt?: (tokens: readonly number[], k: number) => boolean;
  /**
   * Slots are valid only as a whole (a recurrent state, such as Qwen3.5's Gated DeltaNet, cannot be cut back to a shorter prefix).
   * A slot then matches only when ALL its tokens are a prefix of the query and leave at least `leaveTokens` to prefill, a longer
   * slot is never partially reused, a save is never superseded by a longer one, and only a slot of exactly the same length covers a
   * save. Default false: every existing cache behaves exactly as before.
   */
  exactSlots?: boolean;
  /**
   * Default admission / eviction policy for saves that omit `PrefixSaveOptions.admit`:
   * - 'always' (default): plain LRU eviction among unpinned slots (identical to 0.5.3; preserves full multi-turn and interleaved chat reuse).
   * - 'reuse': opt-in 2-tier scan-resistant LRU + 64-entry ghost ring for workloads with fixed warmed schemas and one-shot dynamic pages.
   */
  admit?: 'always' | 'reuse';
}

export interface PrefixSaveOptions {
  /** A label `invalidateByTag` can drop as a group: a document id, a user, a model revision. */
  tag?: string;
  /** Never evicted to make room. Dropped only by invalidate, invalidateByTag, clear or dispose. */
  pinned?: boolean;
  /** Free a slot of the same tag and pinning that this one extends (default true). */
  supersede?: boolean;
  /**
   * An isolation scope (the decoder engine stores the active LoRA adapter id here). A slot matches, covers and is superseded only inside its own scope, so KV
   * (and recurrent state) built under one adapter is never reused under another. Absent = the unscoped default every existing cache uses.
   */
  scope?: string;
  /**
   * Admission policy when eviction would have to drop a proven-reused or warmed slot:
   * - 'always' (default): evict probationary (never-reused) slots first, then LRU reused/warmed slots.
   * - 'reuse': scan-resistant admission for implicit per-request saves. Evicts probationary slots freely,
   *   but refuses to evict a reused/warmed slot on a first-seen prompt until that prompt is seen again.
   */
  admit?: 'always' | 'reuse';
  /** Mark this slot as explicitly warmed so scan-resistant eviction protects it alongside reused slots. */
  warmed?: boolean;
}

export type PrefixSaveResult =
  | { saved: true; slotId: number; tokens: number; bytes: number; evicted: number[]; superseded: number[] }
  /**
   * Not saved. 'covered': an existing slot already holds these tokens as a prefix (`slotId` is it).
   * 'too-short', 'too-long' (beyond the live cache), 'too-large' (over maxBytes alone),
   * 'no-capacity' (pinned slots leave no room), and 'scan-protected' (first-seen implicit save would
   * evict a reused or warmed slot) change nothing in the cache.
   */
  | { saved: false; reason: 'covered' | 'too-short' | 'too-long' | 'too-large' | 'no-capacity' | 'scan-protected'; slotId?: number };

export type PrefixCanSaveResult =
  | { canSave: true; willEvict: number }
  | { canSave: false; reason: 'covered' | 'too-short' | 'too-long' | 'too-large' | 'no-capacity' | 'scan-protected'; slotId?: number };

export interface PrefixMatchOptions {
  minPrefixTokens?: number;
  allowPartialPrefix?: boolean;
  leaveTokens?: number;
  /** Look up without counting a hit or miss and without refreshing the slot's recency. */
  peek?: boolean;
  /** Only slots saved with this exact scope (absent = only unscoped slots). */
  scope?: string;
}

export interface PrefixMatch {
  slotId: number;
  /** Longest common prefix of the query and the slot, before any cap. */
  matchedTokens: number;
  /** Positions to restore: the match capped by leaveTokens, a cut the caller allowed, and the slot's length. Prefill starts here. */
  reuseTokens: number;
  /** True when the whole slot is reused. */
  wholeSlot: boolean;
}

export interface PrefixSlotInfo {
  slotId: number;
  tokens: number;
  bytes: number;
  tag: string | undefined;
  pinned: boolean;
  lastUsed: number;
  hits: number;
}

export interface PrefixCacheStats {
  hits: number;
  misses: number;
  savedTokens: number;
  saves: number;
  rejected: number;
  evictions: number;
  invalidations: number;
  superseded: number;
  bytesUsed: number;
  maxBytes: number;
  slotCount: number;
  maxSlots: number;
}

interface Slot<B> {
  id: number;
  tokens: Int32Array;
  buffers: B[];
  bytes: number;
  tag: string | undefined;
  pinned: boolean;
  lastUsed: number;
  hits: number;
  warmed: boolean;
  scope: string | undefined;
}

const GHOST_RING_CAP = 64;

/** Fast deterministic 64-bit token sequence key for the scan-resistance ghost ring. */
function candidateKey(tokens: readonly number[], scope: string | undefined): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < tokens.length; i += 1) {
    const t = tokens[i] | 0;
    h1 = Math.imul(h1 ^ t, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (t + i * 31), 0x85ebca6b) >>> 0;
  }
  return `${scope ?? ''}|${tokens.length}|${h1.toString(16)}:${h2.toString(16)}`;
}

function commonPrefix(a: Int32Array, b: readonly number[]): number {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a[i] === b[i]) i += 1;
  return i;
}

function assertTokens(tokens: readonly number[], what: string): void {
  for (const t of tokens) {
    if (!Number.isInteger(t) || t < 0 || t > 0x7fffffff) throw new Error(`${what}: bad token id ${t}`);
  }
}

export class PrefixKvCache<B> {
  readonly layout: PrefixKvLayout;
  readonly maxSlots: number;
  readonly maxBytes: number;
  readonly defaultAdmit: 'always' | 'reuse';
  private readonly backend: PrefixKvCopyBackend<B>;
  private readonly minPrefixTokens: number;
  private readonly allowPartialPrefix: boolean;
  private readonly leaveTokens: number;
  private readonly canCutAt: ((tokens: readonly number[], k: number) => boolean) | undefined;
  private readonly exactSlots: boolean;
  private readonly slots = new Map<number, Slot<B>>();
  private readonly ghostOrder: string[] = [];
  private readonly ghostSet = new Set<string>();
  private nextId = 1;
  private tick = 0;
  private bytesUsed = 0;
  private disposed = false;
  private hits = 0;
  private misses = 0;
  private savedTokens = 0;
  private saves = 0;
  private rejected = 0;
  private evictions = 0;
  private invalidations = 0;
  private supersededCount = 0;

  constructor(layout: PrefixKvLayout, backend: PrefixKvCopyBackend<B>, options: PrefixKvCacheOptions = {}) {
    this.layout = createPrefixKvLayout(layout.maxContext, layout.rowBytes);
    this.backend = backend;
    this.maxSlots = options.maxSlots ?? DEFAULT_PREFIX_MAX_SLOTS;
    this.maxBytes = options.maxBytes ?? DEFAULT_PREFIX_MAX_BYTES;
    this.minPrefixTokens = options.minPrefixTokens ?? DEFAULT_PREFIX_MIN_TOKENS;
    this.allowPartialPrefix = options.allowPartialPrefix ?? true;
    this.leaveTokens = options.leaveTokens ?? 1;
    this.canCutAt = options.canCutAt;
    this.exactSlots = options.exactSlots === true;
    this.defaultAdmit = options.admit === 'reuse' ? 'reuse' : 'always';
    if (!Number.isInteger(this.maxSlots) || this.maxSlots < 1) throw new Error(`prefix cache: maxSlots must be a positive integer, got ${this.maxSlots}`);
    if (!Number.isInteger(this.maxBytes) || this.maxBytes < 1) throw new Error(`prefix cache: maxBytes must be a positive integer, got ${this.maxBytes}`);
    if (!Number.isInteger(this.minPrefixTokens) || this.minPrefixTokens < 1) throw new Error(`prefix cache: minPrefixTokens must be a positive integer, got ${this.minPrefixTokens}`);
    if (!Number.isInteger(this.leaveTokens) || this.leaveTokens < 0) throw new Error(`prefix cache: leaveTokens must be a non negative integer, got ${this.leaveTokens}`);
  }

  // ------------------------------------------------------------------------------- lookup

  /**
   * The slot that lets prefill start latest: the longest usable common prefix of `tokens` and any
   * slot (ties go to the most recently used). Null when no slot gives at least minPrefixTokens.
   * Counts a hit or a miss and refreshes the winner's recency unless `peek`.
   */
  matchPrefix(tokens: readonly number[], options: PrefixMatchOptions = {}): PrefixMatch | null {
    this.assertLive();
    assertTokens(tokens, 'prefix cache matchPrefix');
    const minTokens = options.minPrefixTokens ?? this.minPrefixTokens;
    const partial = options.allowPartialPrefix ?? this.allowPartialPrefix;
    const leave = options.leaveTokens ?? this.leaveTokens;
    let best: PrefixMatch | null = null;
    let bestUsed = -1;
    for (const slot of this.slots.values()) {
      if (slot.scope !== options.scope) continue;
      const lcp = commonPrefix(slot.tokens, tokens);
      if (this.exactSlots && (lcp !== slot.tokens.length || slot.tokens.length > tokens.length - leave)) continue;
      let usable = partial && !this.exactSlots ? lcp : (lcp === slot.tokens.length ? lcp : 0);
      usable = Math.min(usable, tokens.length - leave, this.layout.maxContext);
      if (this.canCutAt) while (usable >= minTokens && !this.canCutAt(tokens, usable)) usable -= 1;
      if (usable < minTokens) continue;
      if (best === null || usable > best.reuseTokens || (usable === best.reuseTokens && slot.lastUsed > bestUsed)) {
        best = { slotId: slot.id, matchedTokens: lcp, reuseTokens: usable, wholeSlot: usable === slot.tokens.length };
        bestUsed = slot.lastUsed;
      }
    }
    if (!options.peek) {
      if (best) {
        this.hits += 1;
        const hitSlot = this.slots.get(best.slotId);
        if (hitSlot) {
          hitSlot.hits += 1;
          hitSlot.lastUsed = ++this.tick;
        }
      } else this.misses += 1;
    }
    return best;
  }

  // -------------------------------------------------------------------------------- save

  /** Record a token sequence as previously seen in the scan-resistance ghost ring without saving it. */
  recordCandidate(tokens: readonly number[], scope?: string): void {
    this.assertLive();
    const key = candidateKey(tokens, scope);
    if (this.ghostSet.has(key)) return;
    if (this.ghostOrder.length >= GHOST_RING_CAP) {
      const oldest = this.ghostOrder.shift();
      if (oldest !== undefined) this.ghostSet.delete(oldest);
    }
    this.ghostOrder.push(key);
    this.ghostSet.add(key);
  }

  /** Dry-run admission and eviction check with zero side effects (no stats mutation, no GPU allocation). */
  canSave(tokens: readonly number[], options: PrefixSaveOptions = {}): PrefixCanSaveResult {
    this.assertLive();
    assertTokens(tokens, 'prefix cache canSave');
    const plan = this.planSave(tokens, options);
    if (!plan.ok) return { canSave: false, reason: plan.reason, ...(plan.slotId !== undefined ? { slotId: plan.slotId } : {}) };
    return { canSave: true, willEvict: plan.evictPlan.length };
  }

  private planSave(tokens: readonly number[], options: PrefixSaveOptions):
    | { ok: true; need: number; removed: Set<number>; evictPlan: Slot<B>[] }
    | { ok: false; reason: 'covered' | 'too-short' | 'too-long' | 'too-large' | 'no-capacity' | 'scan-protected'; slotId?: number } {
    const n = tokens.length;
    if (n < this.minPrefixTokens) return { ok: false, reason: 'too-short' };
    if (n > this.layout.maxContext) return { ok: false, reason: 'too-long' };
    for (const slot of this.slots.values()) {
      if (slot.scope !== options.scope) continue;
      if ((this.exactSlots ? slot.tokens.length === n : slot.tokens.length >= n) && commonPrefix(slot.tokens, tokens) === n) {
        return { ok: false, reason: 'covered', slotId: slot.id };
      }
    }
    const need = prefixSnapshotBytes(this.layout, n);
    if (need > this.maxBytes) return { ok: false, reason: 'too-large' };
    const supersede = this.exactSlots ? false : (options.supersede ?? true);
    const removed = new Set<number>();
    if (supersede) {
      for (const slot of this.slots.values()) {
        if (slot.scope === options.scope && slot.tag === options.tag && slot.pinned === (options.pinned ?? false) && slot.tokens.length < n && commonPrefix(slot.tokens, tokens) === slot.tokens.length) removed.add(slot.id);
      }
    }
    // Default ('always'): plain LRU among unpinned slots (identical to 0.5.3, preserves multi-turn and interleaved chat reuse).
    // Opt-in ('reuse'): 2-tier scan-resistant LRU (probationary unhit slots before reused/warmed slots) plus ghost-ring admission gate.
    const effectiveAdmit = options.admit ?? this.defaultAdmit;
    const useScanTiers = effectiveAdmit === 'reuse' || this.defaultAdmit === 'reuse';
    const tierOf = (s: Slot<B>) => (s.hits > 0 || s.warmed ? 1 : 0);
    const lru = [...this.slots.values()]
      .filter((s) => !s.pinned && !removed.has(s.id))
      .sort((a, b) => (useScanTiers ? (tierOf(a) - tierOf(b)) : 0) || (a.lastUsed - b.lastUsed));
    const evictPlan: Slot<B>[] = [];
    let slotCount = this.slots.size - removed.size;
    let bytes = this.bytesUsed;
    for (const id of removed) bytes -= this.slots.get(id)!.bytes;
    while (slotCount >= this.maxSlots || bytes + need > this.maxBytes) {
      const victim = lru.shift();
      if (!victim) return { ok: false, reason: 'no-capacity' };
      evictPlan.push(victim);
      slotCount -= 1;
      bytes -= victim.bytes;
    }
    if (effectiveAdmit === 'reuse' && evictPlan.some((v) => tierOf(v) > 0) && !this.ghostSet.has(candidateKey(tokens, options.scope))) {
      return { ok: false, reason: 'scan-protected' };
    }
    return { ok: true, need, removed, evictPlan };
  }

  /**
   * Snapshot the first `tokens.length` positions of the live KV cache as a new slot. PRECONDITION
   * (the caller's): the live cache holds valid K and V for exactly `tokens` at positions 0..n-1.
   * `copyFromLive` defaults to the backend's.
   */
  savePrefix(tokens: readonly number[], copyFromLive?: PrefixCopyFn<B>, options: PrefixSaveOptions = {}): PrefixSaveResult {
    this.assertLive();
    assertTokens(tokens, 'prefix cache savePrefix');
    const n = tokens.length;
    const plan = this.planSave(tokens, options);
    if (!plan.ok) {
      if (plan.reason === 'covered') {
        this.touch(plan.slotId!);
        return { saved: false, reason: 'covered', slotId: plan.slotId };
      }
      if (plan.reason === 'scan-protected') {
        this.recordCandidate(tokens, options.scope);
        return this.reject('scan-protected');
      }
      return this.reject(plan.reason);
    }
    const { need, removed, evictPlan } = plan;
    // When a longer prefix supersedes shorter prefix slot(s) in a dense cache, inherit protection (warmed / hits) so extending a warmed prompt never downgrades it.
    let inheritedWarmed = options.warmed === true;
    let inheritedHits = 0;
    for (const id of removed) {
      const old = this.slots.get(id);
      if (old) {
        if (old.warmed) inheritedWarmed = true;
        if (old.hits > inheritedHits) inheritedHits = old.hits;
      }
    }
    // Apply: free what the plan names, then allocate. Peak bytes stay under maxBytes.
    const evicted: number[] = [];
    for (const id of removed) { this.dropSlot(id); this.supersededCount += 1; }
    for (const victim of evictPlan) { this.dropSlot(victim.id); this.evictions += 1; evicted.push(victim.id); }
    const id = this.nextId;
    const buffers: B[] = [];
    try {
      for (let layer = 0; layer < this.layout.rowBytes.length; layer += 1) {
        buffers.push(this.backend.allocate(layer, 2 * n * this.layout.rowBytes[layer], `prefix-kv #${id} L${layer}`));
      }
      const batch: PrefixKvCopy<B>[] = [];
      for (let layer = 0; layer < buffers.length; layer += 1) {
        const r = this.layout.rowBytes[layer];
        batch.push({ layer, snapshot: buffers[layer], snapshotOffset: 0, liveOffset: 0, bytes: n * r });
        batch.push({ layer, snapshot: buffers[layer], snapshotOffset: n * r, liveOffset: this.layout.maxContext * r, bytes: n * r });
      }
      (copyFromLive ?? this.backend.copyFromLive)(batch);
    } catch (error) {
      for (const b of buffers) this.backend.destroy(b);
      throw error;
    }
    this.nextId += 1;
    this.slots.set(id, { id, tokens: Int32Array.from(tokens), buffers, bytes: need, tag: options.tag, pinned: options.pinned ?? false, lastUsed: ++this.tick, hits: inheritedHits, warmed: inheritedWarmed, scope: options.scope });
    this.bytesUsed += need;
    this.saves += 1;
    return { saved: true, slotId: id, tokens: n, bytes: need, evicted, superseded: [...removed] };
  }

  // ------------------------------------------------------------------------------- restore

  /**
   * Copy the first min(slot length, maxTokens) positions of a slot into the live KV cache at
   * position 0. Returns the token ids now valid in the live cache; the caller sets its host side
   * state (KvCacheState) to them and prefills from there.
   */
  restorePrefix(slotId: number, copyToLive?: PrefixCopyFn<B>, maxTokens?: number): { tokens: number[]; restored: number } {
    this.assertLive();
    const slot = this.slots.get(slotId);
    if (!slot) throw new Error(`prefix cache: no slot ${slotId}`);
    const L = slot.tokens.length;
    const n = Math.min(L, maxTokens ?? L);
    if (!Number.isInteger(n) || n < 1) throw new Error(`prefix cache: cannot restore ${maxTokens} tokens`);
    if (n > this.layout.maxContext) throw new Error(`prefix cache: slot ${slotId} has ${n} tokens to restore but the live cache holds ${this.layout.maxContext}`);
    const batch: PrefixKvCopy<B>[] = [];
    for (let layer = 0; layer < slot.buffers.length; layer += 1) {
      const r = this.layout.rowBytes[layer];
      // The snapshot V region starts at L * r (compact), the live one at maxContext * r.
      batch.push({ layer, snapshot: slot.buffers[layer], snapshotOffset: 0, liveOffset: 0, bytes: n * r });
      batch.push({ layer, snapshot: slot.buffers[layer], snapshotOffset: L * r, liveOffset: this.layout.maxContext * r, bytes: n * r });
    }
    (copyToLive ?? this.backend.copyToLive)(batch);
    this.touch(slotId);
    this.savedTokens += n;
    return { tokens: Array.from(slot.tokens.subarray(0, n)), restored: n };
  }

  // ------------------------------------------------------------------------- lifecycle

  /** Drop one slot, pinned or not. False when there is no such slot. */
  invalidate(slotId: number): boolean {
    this.assertLive();
    if (!this.slots.has(slotId)) return false;
    this.dropSlot(slotId);
    this.invalidations += 1;
    return true;
  }

  /** Drop every slot saved under `scope`. Returns how many. */
  invalidateByScope(scope: string): number {
    this.assertLive();
    let n = 0;
    for (const slot of [...this.slots.values()]) {
      if (slot.scope === scope) { this.dropSlot(slot.id); this.invalidations += 1; n += 1; }
    }
    return n;
  }

  /** Drop every slot carrying `tag`, pinned or not. Returns how many. */
  invalidateByTag(tag: string): number {
    this.assertLive();
    let n = 0;
    for (const slot of [...this.slots.values()]) {
      if (slot.tag === tag) { this.dropSlot(slot.id); this.invalidations += 1; n += 1; }
    }
    return n;
  }

  pin(slotId: number, pinned = true): void {
    this.assertLive();
    const slot = this.slots.get(slotId);
    if (!slot) throw new Error(`prefix cache: no slot ${slotId}`);
    slot.pinned = pinned;
  }

  /** Update metadata (pinned, tag, warmed) on an existing slot in place. Returns false when no such slot exists. */
  updateSlot(slotId: number, patch: { pinned?: boolean; tag?: string; warmed?: boolean }): boolean {
    this.assertLive();
    const slot = this.slots.get(slotId);
    if (!slot) return false;
    if (patch.pinned !== undefined) slot.pinned = patch.pinned;
    if (patch.tag !== undefined) slot.tag = patch.tag;
    if (patch.warmed !== undefined) slot.warmed = patch.warmed;
    slot.lastUsed = ++this.tick;
    return true;
  }

  /** Drop everything, pinned or not. The cache stays usable. */
  clear(): void {
    this.assertLive();
    for (const id of [...this.slots.keys()]) { this.dropSlot(id); this.invalidations += 1; }
    this.ghostOrder.length = 0;
    this.ghostSet.clear();
  }

  /** Drop everything and refuse further use. Idempotent. */
  dispose(): void {
    if (this.disposed) return;
    for (const id of [...this.slots.keys()]) this.dropSlot(id);
    this.ghostOrder.length = 0;
    this.ghostSet.clear();
    this.disposed = true;
  }

  // -------------------------------------------------------------------------- inspection

  slotInfo(): PrefixSlotInfo[] {
    return [...this.slots.values()].map((s) => ({ slotId: s.id, tokens: s.tokens.length, bytes: s.bytes, tag: s.tag, pinned: s.pinned, lastUsed: s.lastUsed, hits: s.hits }));
  }

  /** The token ids a slot holds. A copy. */
  slotTokens(slotId: number): number[] | undefined {
    const slot = this.slots.get(slotId);
    return slot ? Array.from(slot.tokens) : undefined;
  }

  stats(): PrefixCacheStats {
    return {
      hits: this.hits, misses: this.misses, savedTokens: this.savedTokens, saves: this.saves, rejected: this.rejected,
      evictions: this.evictions, invalidations: this.invalidations, superseded: this.supersededCount, bytesUsed: this.bytesUsed, maxBytes: this.maxBytes,
      slotCount: this.slots.size, maxSlots: this.maxSlots,
    };
  }

  // ----------------------------------------------------------------------------- private

  private assertLive(): void {
    if (this.disposed) throw new Error('prefix cache: used after dispose');
  }

  private touch(slotId: number): void {
    const slot = this.slots.get(slotId);
    if (slot) slot.lastUsed = ++this.tick;
  }

  private reject(reason: 'too-short' | 'too-long' | 'too-large' | 'no-capacity' | 'scan-protected'): PrefixSaveResult {
    this.rejected += 1;
    return { saved: false, reason };
  }

  private dropSlot(id: number): void {
    const slot = this.slots.get(id);
    if (!slot) return;
    this.slots.delete(id);
    this.bytesUsed -= slot.bytes;
    for (const b of slot.buffers) this.backend.destroy(b);
  }
}

// --------------------------------------------------------------------------------- WebGPU backend

/** The slice of GPUDevice the backend uses, so Node tests can hand it a fake. */
export interface PrefixGpuDevice<B> {
  createBuffer(descriptor: { size: number; usage: number; label?: string }): B;
  createCommandEncoder(descriptor?: { label?: string }): {
    copyBufferToBuffer(source: B, sourceOffset: number, destination: B, destinationOffset: number, size: number): void;
    finish(): unknown;
  };
  queue: { submit(commandBuffers: unknown[]): void };
}
/** The slice of GPUBuffer the backend needs to free one. */
export interface PrefixGpuBuffer { destroy(): void }

const GPU_COPY_SRC = 4;
const GPU_COPY_DST = 8;

/**
 * The snapshot backend over a WebGPU device. `getLiveKvBuffer(layer)` returns the live KV buffer of
 * producer layer `layer` (it must have COPY_SRC and COPY_DST usage). Every save or restore is one
 * command encoder and one submit; offsets and sizes are checked to be multiples of 4 and inside
 * both buffers' sizes when the buffers report one.
 */
export function createGpuPrefixCopyBackend<B extends PrefixGpuBuffer>(
  device: PrefixGpuDevice<B>,
  getLiveKvBuffer: (layer: number) => B,
): PrefixKvCopyBackend<B> {
  const check = (c: PrefixKvCopy<B>) => {
    if (c.bytes <= 0 || c.bytes % 4 || c.snapshotOffset % 4 || c.liveOffset % 4) {
      throw new Error(`prefix cache: copy of layer ${c.layer} is not 4 byte aligned (bytes ${c.bytes}, snapshot ${c.snapshotOffset}, live ${c.liveOffset})`);
    }
  };
  const run = (batch: readonly PrefixKvCopy<B>[], toLive: boolean) => {
    if (batch.length === 0) return;
    const encoder = device.createCommandEncoder({ label: toLive ? 'prefix-kv restore' : 'prefix-kv save' });
    for (const c of batch) {
      check(c);
      const live = getLiveKvBuffer(c.layer);
      if (toLive) encoder.copyBufferToBuffer(c.snapshot, c.snapshotOffset, live, c.liveOffset, c.bytes);
      else encoder.copyBufferToBuffer(live, c.liveOffset, c.snapshot, c.snapshotOffset, c.bytes);
    }
    device.queue.submit([encoder.finish()]);
  };
  return {
    allocate: (_layer, bytes, label) => device.createBuffer({ size: bytes, usage: GPU_COPY_SRC | GPU_COPY_DST, label }),
    destroy: (buffer) => buffer.destroy(),
    copyFromLive: (batch) => run(batch, false),
    copyToLive: (batch) => run(batch, true),
  };
}
