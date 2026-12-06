// SPDX-License-Identifier: Apache-2.0
// The token tape: one tick per token at its arrival time. Lanes that are compared share tMax, so a faster run is a
// shorter tape.

/** Keep at most n entries, evenly spaced, always including the last. */
export function downsample(times: readonly number[], n = 400): number[] {
  if (times.length <= n) return [...times];
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(times[Math.round((i * (times.length - 1)) / (n - 1))]!);
  return out;
}

export function drawTape(c: CanvasRenderingContext2D, times: readonly number[], x: number, y: number,
  o: { width: number; height: number; tMax: number; ink: string; lane: string; playhead?: number; head?: string }): void {
  c.fillStyle = o.lane; c.fillRect(x, y, o.width, o.height);
  const tw = Math.max(2, o.width / 400);
  c.fillStyle = o.ink;
  const tMax = Math.max(1e-6, o.tMax);
  for (const t of downsample(times)) {
    const px = x + Math.min(1, t / tMax) * (o.width - tw);
    c.fillRect(px, y, tw, o.height);
  }
  if (o.playhead !== undefined) {
    c.fillStyle = o.head ?? o.ink;
    c.fillRect(x + Math.min(1, o.playhead / tMax) * o.width, y - 2, 1, o.height + 4);
  }
}

/** Arrival times paced from a measured TTFT and decode rate, for receipts that keep no per-token times. */
export function pacedTimes(ttftMs: number, tokS: number, n: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(ttftMs + (i * 1000) / tokS);
  return out;
}
