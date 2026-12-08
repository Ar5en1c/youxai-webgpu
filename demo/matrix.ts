// SPDX-License-Identifier: Apache-2.0
// The matrix readout: numbers drawn from 5x7 square cells on a fixed pitch. Every cell of the grid is drawn, lit or
// unlit, so the instrument has a face before it has a value. Ink cells are recorded values; vermilion cells come from
// this tab and carry a soft glow, like a lit segment. The hollow style is kept for the share card's projection.
// Redraws only on a state change, a resize or a theme switch. No loop at rest.

export type CellStyle = 'fill' | 'hollow';
export type Ink = 'signal' | 'ink';

const GLYPHS: Record<string, string[]> = {
  '0': ['.###.', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'],
  '1': ['..#..', '.##..', '..#..', '..#..', '..#..', '..#..', '.###.'],
  '2': ['.###.', '#...#', '....#', '...#.', '..#..', '.#...', '#####'],
  '3': ['.###.', '#...#', '....#', '..##.', '....#', '#...#', '.###.'],
  '4': ['...#.', '..##.', '.#.#.', '#..#.', '#####', '...#.', '...#.'],
  '5': ['#####', '#....', '####.', '....#', '....#', '#...#', '.###.'],
  '6': ['..##.', '.#...', '#....', '####.', '#...#', '#...#', '.###.'],
  '7': ['#####', '....#', '...#.', '..#..', '.#...', '.#...', '.#...'],
  '8': ['.###.', '#...#', '#...#', '.###.', '#...#', '#...#', '.###.'],
  '9': ['.###.', '#...#', '#...#', '.####', '....#', '...#.', '.##..'],
  'x': ['.....', '.....', '#...#', '.#.#.', '..#..', '.#.#.', '#...#'],
  '~': ['.....', '.....', '.#...', '#.#.#', '...#.', '.....', '.....'],
  '-': ['.....', '.....', '.....', '.###.', '.....', '.....', '.....'],
  '.': ['.', '.', '.', '.', '.', '.', '#'],
};

/** Columns a string takes, one empty column between glyphs. */
export function textCols(text: string): number {
  let n = 0;
  for (const ch of text) n += (GLYPHS[ch]?.[0]!.length ?? 0) + 1;
  return Math.max(0, n - 1);
}

/** Lit cells for a string, right aligned in a grid `cols` wide. */
export function litCells(text: string, cols: number): Set<number> {
  const lit = new Set<number>();
  let x = cols - textCols(text);
  for (const ch of text) {
    const g = GLYPHS[ch];
    if (!g) continue;
    const w = g[0]!.length;
    for (let r = 0; r < 7; r++) for (let c = 0; c < w; c++) if (g[r]![c] === '#' && x + c >= 0) lit.add(r * cols + x + c);
    x += w + 1;
  }
  return lit;
}

/** Readout format: one decimal under 1,000, none from 1,000 up, five glyph slots at most. */
export function readoutText(v: number | null, prefix = ''): string {
  if (v === null || !Number.isFinite(v)) return '';
  const s = v >= 1000 ? String(Math.round(v)) : (v + 1e-9).toFixed(1);
  return `${prefix}${s}`.slice(0, 6);
}

type Opts = { cell: number; gap: number; cols: number; on: string; off: string; style: CellStyle; glow?: string };

/** Draw a full grid with `text` lit, at (x, y). `alpha` per column drives the sweep. */
export function drawMatrix(c: CanvasRenderingContext2D, text: string, x: number, y: number, o: Opts, colAlpha?: (col: number) => number): void {
  const lit = litCells(text, o.cols);
  const pitch = o.cell + o.gap, r = Math.max(1, o.cell * 0.12);
  for (let row = 0; row < 7; row++) for (let col = 0; col < o.cols; col++) {
    const px = x + col * pitch, py = y + row * pitch;
    const on = lit.has(row * o.cols + col);
    const a = on ? (colAlpha ? colAlpha(col) : 1) : 0;
    c.globalAlpha = 1;
    c.fillStyle = o.off;
    rect(c, px, py, o.cell, o.cell, r); c.fill();
    if (a <= 0) continue;
    c.globalAlpha = a;
    if (o.style === 'fill') {
      if (o.glow) { c.shadowColor = o.glow; c.shadowBlur = o.cell * 1.1; }
      c.fillStyle = o.on; rect(c, px, py, o.cell, o.cell, r); c.fill();
      c.shadowBlur = 0; c.shadowColor = 'transparent';
    }
    else {
      const lw = Math.max(1.5, o.cell * 0.12);
      c.strokeStyle = o.on; c.lineWidth = lw;
      rect(c, px + lw / 2, py + lw / 2, o.cell - lw, o.cell - lw, r); c.stroke();
    }
  }
  c.globalAlpha = 1;
}

export function rect(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  c.beginPath();
  if (typeof c.roundRect === 'function') c.roundRect(x, y, w, h, r);
  else c.rect(x, y, w, h);
}

/** Read a colour token from the page. */
export function token(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888';
}

/** Re-run a draw function on theme change and on resize of `el`. */
export function redrawOn(el: Element, draw: () => void): void {
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  new ResizeObserver(draw).observe(el);
}

/** Size a canvas backing store to its CSS box at a device pixel ratio capped at 2; returns the CSS size. */
export function fitCanvas(cv: HTMLCanvasElement): { w: number; h: number; c: CanvasRenderingContext2D } {
  const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const c = cv.getContext('2d')!;
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h, c };
}

const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * A readout canvas. The grid fills the canvas width: pitch = width / cols, so the same module serves the hero
 * (27 columns), the console header and the card.
 */
export function mountReadout(cv: HTMLCanvasElement, o: { cols: number; gapRatio?: number; label?: (text: string) => string }) {
  let text = '', ink: Ink = 'ink', style: CellStyle = 'fill';
  let anim: { kind: 'sweep'; t0: number } | null = null, raf = 0;
  const draw = () => {
    const { w, c } = fitCanvas(cv);
    const pitch = w / o.cols, gap = Math.max(1, pitch * (o.gapRatio ?? 0.2)), cell = pitch - gap;
    c.clearRect(0, 0, cv.width, cv.height);
    const on = token(ink === 'signal' ? '--signal' : '--ink'), off = token('--cell-off');
    let colAlpha: ((col: number) => number) | undefined;
    if (anim) {
      const t = performance.now() - anim.t0, start = o.cols - textCols(text);
      colAlpha = (col) => Math.max(0, Math.min(1, (t - (col - start) * 24) / 90));
    }
    const glow = ink === 'signal' ? getComputedStyle(document.documentElement).getPropertyValue('--led-glow').trim() : '';
    drawMatrix(c, text, gap / 2, gap / 2, { cell, gap, cols: o.cols, on, off, style, glow }, colAlpha);
  };
  const tick = () => {
    draw();
    if (anim && performance.now() - anim.t0 < textCols(text) * 24 + 120) raf = requestAnimationFrame(tick);
    else { anim = null; draw(); }
  };
  redrawOn(cv, draw);
  return {
    set(t: string, k: Ink, s: CellStyle, animate: 'sweep' | 'none' = 'none'): void {
      cancelAnimationFrame(raf);
      const changed = t !== text || k !== ink || s !== style;
      text = t; ink = k; style = s;
      if (o.label) { cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', o.label(t)); }
      if (animate === 'sweep' && !reduced() && t) { anim = { kind: 'sweep', t0: performance.now() }; raf = requestAnimationFrame(tick); }
      else if (changed) { anim = null; draw(); }
    },
    redraw: draw,
  };
}
