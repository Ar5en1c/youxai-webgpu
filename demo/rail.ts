// SPDX-License-Identifier: Apache-2.0
// The log rail: tokens per second (or GB/s on the Probes tab) on a log axis, 10 to 1,000 (extended a decade if a mark falls outside). Recorded
// machines are ink ticks with a bracket from their slowest prompt to their fastest; a measured run is solid
// vermilion; a projection is a hollow vermilion bracket across its band. At most four labels.
import { fitCanvas, redrawOn, token } from './matrix';

export type RailMark = {
  id: string; label: string; value: number; lo?: number; hi?: number;
  kind: 'recorded' | 'measured' | 'projected'; emphasis?: boolean; faint?: boolean;
};

const PRIORITY = (m: RailMark) => (m.kind !== 'recorded' ? 0 : m.emphasis ? 1 : 2);

export function mountRail(cv: HTMLCanvasElement, o: { unit?: string } = {}) {
  let marks: RailMark[] = [];
  let unit = o.unit ?? 'tok/s';
  const draw = () => {
    const { w, h, c } = fitCanvas(cv);
    c.clearRect(0, 0, w, h);
    const ink = token('--ink'), ink2 = token('--ink-2'), ink3 = token('--ink-3'), rule = token('--rule-2'), signal = token('--signal');
    const vals = marks.flatMap((m) => [m.value, m.lo ?? m.value, m.hi ?? m.value]).filter((v) => v > 0);
    let lo = 10, hi = 1000;
    while (vals.some((v) => v < lo)) lo /= 10;
    while (vals.some((v) => v > hi)) hi *= 10;
    const L = 12, R = 12, axisY = Math.round(h * 0.56) + 0.5;
    const X = (v: number) => L + ((Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))) * (w - L - R);
    c.font = '500 12px "Geist Mono", ui-monospace, monospace';
    c.textBaseline = 'alphabetic';
    // Axis and ticks.
    c.strokeStyle = rule; c.lineWidth = 1;
    c.beginPath(); c.moveTo(L, axisY); c.lineTo(w - R, axisY); c.stroke();
    const ticks: number[] = [];
    for (let d = lo; d <= hi; d *= 10) { ticks.push(d); if (d * 3 < hi) ticks.push(d * 3); }
    c.fillStyle = ink3;
    for (const t of ticks) {
      const x = Math.round(X(t)) + 0.5;
      c.beginPath(); c.moveTo(x, axisY - 4); c.lineTo(x, axisY + 4); c.stroke();
      c.textAlign = t === lo ? 'left' : t === hi ? 'right' : 'center';
      c.fillText(t.toLocaleString('en-US'), x, h - 4);
    }
    c.textAlign = 'right';
    c.fillText(`${unit}, log`, w - R, 13);
    // Marks: brackets under the axis, ticks through it.
    const labelled = [...marks].sort((a, b) => PRIORITY(a) - PRIORITY(b)).slice(0, 4).map((m) => m.id);
    let above = true;
    for (const m of [...marks].sort((a, b) => PRIORITY(b) - PRIORITY(a))) {
      const col = m.kind === 'recorded' ? (m.faint ? ink3 : ink) : signal;
      const x = Math.round(X(m.value));
      if (m.lo && m.hi) {
        const x0 = X(m.lo), x1 = X(m.hi), by = axisY + 9;
        c.strokeStyle = col; c.lineWidth = 2;
        if (m.kind === 'projected') { c.strokeRect(x0, axisY - 7, Math.max(4, x1 - x0), 14); }
        else { c.beginPath(); c.moveTo(x0, by - 4); c.lineTo(x0, by); c.lineTo(x1, by); c.lineTo(x1, by - 4); c.stroke(); }
      }
      if (m.kind !== 'projected') { c.fillStyle = col; c.fillRect(x - 1, axisY - 8, 2 + (m.kind === 'measured' ? 2 : 0), 16); }
      if (!labelled.includes(m.id)) continue;
      c.fillStyle = m.kind === 'recorded' ? (m.faint ? ink3 : ink2) : token('--signal-ink');
      c.font = `${m.kind === 'recorded' ? 500 : 600} 12px "Geist", ui-sans-serif, system-ui, sans-serif`;
      c.textAlign = x < 60 ? 'left' : x > w - 60 ? 'right' : 'center';
      c.fillText(m.label, x, above ? axisY - 14 : axisY + 26);
      above = !above;
    }
    const what = unit === 'tok/s' ? 'tokens per second' : unit;
    cv.setAttribute('aria-label', marks.length ? `Log rail of ${what}: ${marks.map((m) => `${m.label} ${m.value.toFixed(1)}${m.kind === 'projected' ? ' projected' : ''}`).join(', ')}` : `Log rail of ${what}`);
  };
  cv.setAttribute('role', 'img');
  redrawOn(cv, draw);
  return { set(m: RailMark[], u?: string): void { marks = m; if (u) unit = u; draw(); } };
}
