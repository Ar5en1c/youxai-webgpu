// SPDX-License-Identifier: Apache-2.0
// The hash plate: the 256 bits of a SHA-256 as a 16x16 grid of cells, most significant bit first, 16 per row.
// The run's real hash, so no two plates look the same.
import { rect } from './matrix';

export function bitsOf(hex64: string): boolean[] {
  const out: boolean[] = [];
  for (const ch of hex64.slice(0, 64).padEnd(64, '0')) {
    const n = parseInt(ch, 16) || 0;
    for (let b = 3; b >= 0; b--) out.push(((n >> b) & 1) === 1);
  }
  return out;
}

export function drawPlate(c: CanvasRenderingContext2D, hex64: string, x: number, y: number,
  o: { pitch: number; on: string; off: string; rows?: number; bad?: Set<number>; badInk?: string }): void {
  const bits = bitsOf(hex64), gap = Math.max(1, o.pitch * 0.18), cell = o.pitch - gap, r = Math.max(0.5, cell * 0.12);
  const rows = o.rows ?? 16;
  for (let i = 0; i < 256; i++) {
    const row = Math.floor(i / 16), col = i % 16;
    const lit = row < rows && bits[i];
    c.fillStyle = o.bad?.has(i) ? (o.badInk ?? o.on) : lit ? o.on : o.off;
    rect(c, x + col * o.pitch + gap / 2, y + row * o.pitch + gap / 2, cell, cell, r); c.fill();
  }
}

/** Indices of the bits that differ between two hashes. */
export function diffBits(a: string, b: string): number[] {
  const A = bitsOf(a), B = bitsOf(b), out: number[] = [];
  for (let i = 0; i < 256; i++) if (A[i] !== B[i]) out.push(i);
  return out;
}
