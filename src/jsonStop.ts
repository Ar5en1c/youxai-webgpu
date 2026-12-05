// SPDX-License-Identifier: Apache-2.0
//
// `stopOnJsonComplete`: end a generation as soon as the first top-level JSON object of the reply has closed.
//
// WHY. A model asked for one JSON object sometimes emits it twice (`{...}{...}`) or, after it, a stray token that
// never reaches EOS and runs to the token budget. Both fail a strict parse (`Extra data`) and the second one burns
// the whole budget. Stopping on the closing brace costs nothing on the GPU: the check is a character scan of the
// text that was already decoded for the caller.
//
// WHAT IT TRACKS. A small incremental scanner, fed the decoded text as it arrives, in pieces of any size:
//   - leading whitespace, then an optional markdown fence opening (three backticks, an optional language tag, then
//     whitespace) and more whitespace, then `{`; that `{` starts the object;
//   - inside the object: strings (a `"` opens one, `\` escapes the next character, an unescaped `"` closes it), so
//     braces and brackets inside strings never count; `{` / `[` push, `}` / `]` pop and must match;
//   - the reply is complete when the stack that started with the object's `{` becomes empty.
// It is deliberately conservative. A reply that does not begin with an object (a top-level array, prose before the
// object, a single backtick) or whose brackets do not nest ("{ ]") is ABANDONED: the scanner never reports done for it
// and generation runs as it always did. A top-level array like `[{...},{...}]` must never be cut after its first
// element, and prose around a valid object is the caller's business, so neither is touched.
//
// The text after the closing brace in the same token (`}\n`, a merged `}{`) is not part of the object:
// `endOffset` is the number of characters up to and including the brace, and `trimToJson` cuts decoded text there.

export class JsonCompleteTracker {
  private state: 'pre' | 'ticks' | 'lang' | 'after-fence' | 'object' | 'done' | 'abandoned' = 'pre';
  private ticks = 0;
  private langLen = 0;
  private stack: string[] = [];
  private inString = false;
  private escaped = false;
  private offset = 0;
  private end = -1;

  /** True once the first top-level object has closed. */
  get done(): boolean { return this.state === 'done'; }
  /** True when the reply cannot be tracked (not an object, or mismatched brackets): the scanner will never report done. */
  get abandoned(): boolean { return this.state === 'abandoned'; }
  /** Characters consumed up to and including the object's closing brace; -1 until done. */
  get endOffset(): number { return this.end; }
  /** Nesting depth of the object so far (0 before it opens and after it closes). */
  get depth(): number { return this.state === 'object' ? this.stack.length : 0; }

  reset(): void {
    this.state = 'pre'; this.ticks = 0; this.langLen = 0; this.stack = []; this.inString = false; this.escaped = false; this.offset = 0; this.end = -1;
  }

  /** Feed the next piece of decoded text. Returns `done`. Text after completion or abandonment is counted and ignored. */
  push(text: string): boolean {
    for (let i = 0; i < text.length; i++) {
      if (this.state === 'done' || this.state === 'abandoned') { this.offset += text.length - i; break; }
      this.step(text.charCodeAt(i));
      this.offset++;
    }
    return this.state === 'done';
  }

  private step(c: number): void {
    const ws = c === 0x20 || c === 0x0a || c === 0x0d || c === 0x09;
    switch (this.state) {
      case 'pre':
        if (ws) return;
        if (c === 0x60) { this.state = 'ticks'; this.ticks = 1; return; }
        if (c === 0x7b) { this.open(); return; }
        this.state = 'abandoned';
        return;
      case 'ticks':
        if (c !== 0x60) { this.state = 'abandoned'; return; }
        if (++this.ticks === 3) { this.state = 'lang'; this.langLen = 0; }
        return;
      case 'lang':
        if (c === 0x7b) { this.open(); return; }
        if (ws) { this.state = 'after-fence'; return; }
        // A language tag: letters, digits and a few separators, at most 24 characters.
        if (((c >= 0x41 && c <= 0x5a) || (c >= 0x61 && c <= 0x7a) || (c >= 0x30 && c <= 0x39) || c === 0x2d || c === 0x2b || c === 0x5f || c === 0x2e) && ++this.langLen <= 24) return;
        this.state = 'abandoned';
        return;
      case 'after-fence':
        if (ws) return;
        if (c === 0x7b) { this.open(); return; }
        this.state = 'abandoned';
        return;
      case 'object': {
        if (this.inString) {
          if (this.escaped) this.escaped = false;
          else if (c === 0x5c) this.escaped = true;
          else if (c === 0x22) this.inString = false;
          return;
        }
        if (c === 0x22) { this.inString = true; return; }
        if (c === 0x7b) { this.stack.push('}'); return; }
        if (c === 0x5b) { this.stack.push(']'); return; }
        if (c === 0x7d || c === 0x5d) {
          if (this.stack.pop() !== String.fromCharCode(c)) { this.state = 'abandoned'; return; }
          if (this.stack.length === 0) { this.state = 'done'; this.end = this.offset + 1; }
        }
        return;
      }
      default:
        return;
    }
  }

  private open(): void { this.state = 'object'; this.stack = ['}']; this.inString = false; this.escaped = false; }
}

/** `text` cut after the closing brace (what `endOffset` says); unchanged while the object is not complete. */
export function trimToJson(text: string, tracker: JsonCompleteTracker): string {
  return tracker.done && tracker.endOffset <= text.length ? text.slice(0, tracker.endOffset) : text;
}

/**
 * Feed a decoder that returns the cumulative text of the reply (one string that only grows): pushes the part not fed
 * yet, holding back a trailing U+FFFD (an incomplete UTF-8 sequence that a later token completes). Returns `done`.
 */
export class CumulativeJsonStop {
  readonly tracker = new JsonCompleteTracker();
  private fed = 0;
  /** Feed the full reply text so far; true once the first object has closed. */
  update(text: string): boolean {
    const stable = text.endsWith('�') ? text.length - 1 : text.length;
    if (stable > this.fed) { this.tracker.push(text.slice(this.fed, stable)); this.fed = stable; }
    return this.tracker.done;
  }
  trim(text: string): string { return trimToJson(text, this.tracker); }
}

/** A chunk of a streamed reply: its token, the new text, and the cumulative text. */
export interface JsonStopChunk { token: number; delta: string; text: string }

/**
 * Wrap a stream of `{ token, delta, text }` chunks (cumulative `text`): chunks pass through until the first top-level
 * object closes; that chunk is yielded with `text` and `delta` cut after the brace, then the source is closed with
 * `return()` (as a consumer that stops reading does, so the engine's own cleanup runs) and the stream ends.
 */
export async function* stopAtJsonComplete<C extends JsonStopChunk>(source: AsyncGenerator<C, void, void>): AsyncGenerator<C, void, void> {
  const stop = new CumulativeJsonStop();
  // Leaving the loop (the return below, a throw, or the consumer closing this stream) closes `source` through the
  // for-await's own iterator close, which runs the engine's finally blocks.
  for await (const chunk of source) {
    if (!stop.update(chunk.text)) { yield chunk; continue; }
    const text = stop.trim(chunk.text), cut = chunk.text.length - text.length;
    yield { ...chunk, text, delta: cut > 0 ? chunk.delta.slice(0, Math.max(0, chunk.delta.length - cut)) : chunk.delta };
    return;
  }
}
