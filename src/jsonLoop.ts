// SPDX-License-Identifier: Apache-2.0
//
// Loop detection and truncated-JSON repair for `jsonMode` / `stopOnLoop`.
//
// WHY. A small model asked for one JSON object sometimes starts a list and then repeats one item until the token
// budget ends ("Data Pipelines", "Data Pipelines", ...). The scores that came before the list are already correct, but
// the object never closes, so a strict parse fails and the whole budget is burnt. Detecting a tail that is a cycle of
// token ids costs a few integer compares a step and runs on the host, on ids the loop already has.

/**
 * Length of the shortest cycle that the tail of `ids` repeats at least `minRepeats` times (and across at least `minSpan`
 * tokens, so a run of digits like `1000` is not a loop); 0 when there is none.
 */
export function findTailCycle(ids: readonly number[], minRepeats = 3, minSpan = 16, maxPeriod = 32): number {
  const n = ids.length;
  for (let p = 1; p <= maxPeriod; p++) {
    const need = Math.max(minRepeats, Math.ceil(minSpan / p)) * p;
    if (n < need) continue;
    let ok = true;
    for (let i = n - 1; i >= n - need + p; i--) if (ids[i] !== ids[i - p]) { ok = false; break; }
    if (ok) return p;
  }
  return 0;
}

/**
 * Cut a reply that ended inside an unfinished JSON object back to its last complete value and close what is open, so
 * `JSON.parse` accepts it. A partial string is dropped, a trailing comma or a key without a value is dropped, then the
 * open `]` / `}` are appended. Returns null when the text has no object start or the result still does not parse.
 * Text before the first `{` (a markdown fence) is kept as it is.
 */
export function repairTruncatedJson(text: string): string | null {
  const start = text.indexOf('{');
  if (start < 0) return null;
  let s = text.slice(0, text.length);
  for (let pass = 0; pass < 4; pass++) {
    const stack: string[] = [];
    let inStr = false, esc = false, strStart = -1;
    for (let i = start; i < s.length; i++) {
      const c = s[i];
      if (inStr) { if (esc) esc = false; else if (c === '\\') esc = true; else if (c === '"') inStr = false; continue; }
      if (c === '"') { inStr = true; strStart = i; } else if (c === '{') stack.push('}'); else if (c === '[') stack.push(']');
      else if (c === '}' || c === ']') { if (stack.pop() !== c) return null; }
    }
    if (inStr) { s = s.slice(0, strStart); continue; }
    const t = s.replace(/[\s,]+$/, '');
    if (t.endsWith(':')) { // a key with no value: drop the key
      const q = t.lastIndexOf('"', t.length - 3);
      if (q < 0) return null;
      s = t.slice(0, q); continue;
    }
    if (t !== s) { s = t; continue; }
    const out = s + stack.reverse().join('');
    try { JSON.parse(out.slice(start)); return out; } catch { return null; }
  }
  return null;
}

/** `text` without a leading markdown fence (three backticks, an optional language tag, whitespace). */
export function stripLeadingFence(text: string): string {
  return text.replace(/^\s*```[A-Za-z0-9_+.-]{0,24}[ \t]*\r?\n?/, '');
}

/** Tokens at the tail of `ids` that continue a cycle of period `p` (cutting this many leaves exactly one copy of the cycle). */
export function tailCycleExtent(ids: readonly number[], p: number): number {
  let i = ids.length - 1;
  while (i - p >= 0 && ids[i] === ids[i - p]) i--;
  return ids.length - 1 - i;
}

/**
 * Finds the point where any JSON array in a growing reply gets more than `max` items: feed the cumulative text, read
 * `cutAt` (the index of the comma that would start item max+1; -1 until then). A run-on list that never repeats
 * exactly (so `findTailCycle` misses it) and never closes is the other way a small model burns the token budget.
 */
export class ArrayItemCap {
  private fed = 0;
  private inStr = false;
  private esc = false;
  private stack: { arr: boolean; commas: number }[] = [];
  cutAt = -1;
  constructor(readonly max: number) {}
  update(text: string): boolean {
    for (let i = this.fed; i < text.length && this.cutAt < 0; i++) {
      const c = text[i];
      if (this.inStr) { if (this.esc) this.esc = false; else if (c === '\\') this.esc = true; else if (c === '"') this.inStr = false; continue; }
      if (c === '"') this.inStr = true;
      else if (c === '[') this.stack.push({ arr: true, commas: 0 });
      else if (c === '{') this.stack.push({ arr: false, commas: 0 });
      else if (c === ']' || c === '}') this.stack.pop();
      else if (c === ',') {
        const top = this.stack[this.stack.length - 1];
        if (top?.arr && ++top.commas >= this.max) this.cutAt = i;
      }
    }
    this.fed = text.length;
    return this.cutAt >= 0;
  }
}
