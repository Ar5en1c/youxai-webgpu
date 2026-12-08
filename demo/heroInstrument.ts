// SPDX-License-Identifier: Apache-2.0
// The hero instrument panel: status row, 27x7 matrix readout, three label slots, the log rail and a footer that is
// the spec strip at rest, the 10 cell meter while probing and the verdict line after. Same size in every state, so
// nothing jumps. One sweep plays on load; after that it only changes when the visitor does something.
import board from './scoreboard.json';
import { mountReadout, readoutText } from './matrix';
import { mountRail, type RailMark } from './rail';
import { drawPlate } from './plate';
import { fitCanvas, token } from './matrix';
import { FACTS, factText, isCurrent, num } from './facts';
import type { HW } from './hardware';
import { statusLine } from './hardware';
import type { ProbeResult } from './gpuProbe';
import { BUDGET_MS, projBasis } from './gpuProbe';
import type { LiveRun } from './scoreboard';

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);

/** Rail marks for verified machines on the shipped weights, with their prompt spread. */
export function recordedMarks(mode: 'turbo' | 'plain' = 'turbo'): RailMark[] {
  return board.rows.filter(isCurrent).map((r, i) => {
    const pp = Object.values(r.perPrompt)
      .map((p) => (mode === 'plain' ? p.plainToks : p.turboToks))
      .filter((v): v is number => typeof v === 'number');
    const val = mode === 'plain' ? r.plainToks : r.turboToks;
    return { id: r.id, label: r.gpu, value: val, lo: Math.min(...pp), hi: Math.max(...pp), kind: 'recorded' as const, emphasis: i === 0 };
  });
}

export function mountHero() {
  const root = $('#inst');
  const readout = mountReadout($<HTMLCanvasElement>('#instReadout'), {
    cols: 27, label: (t) => `${t || 'no value'} ${$('#slotRead').textContent ?? ''}, ${$('#slotMach').textContent ?? ''}`,
  });
  const rail = mountRail($<HTMLCanvasElement>('#instRail'));
  const status = $('#instGpu'), pips = $('#instPips');
  const slot = (id: string, k: string, v: string) => { $(`#${id}K`).textContent = k; $(`#${id}`).textContent = v; };
  const foot = (mode: 'specs' | 'meter' | 'note') => {
    $('#instSpecs').hidden = mode !== 'specs'; $('#instMeter').hidden = mode !== 'meter'; $('#instNote').hidden = mode !== 'note';
  };
  const meterCells = $('#instMeter .cells');
  meterCells.innerHTML = '<i></i>'.repeat(10);
  const plate = $<HTMLCanvasElement>('#instPlate');
  let plateHex = '';
  const drawMini = () => {
    if (!plateHex) return;
    const { w, c } = fitCanvas(plate);
    c.clearRect(0, 0, w, w);
    drawPlate(c, plateHex, 0, 0, { pitch: w / 16, on: token('--ink'), off: token('--cell-off') });
  };
  new MutationObserver(drawMini).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  function rest(): void {
    root.dataset.state = 'rest';
    readout.set(readoutText(FACTS['rest.turbo']!.value as number), 'ink', 'fill', 'sweep');
    slot('slotRead', 'reading', 'tokens per second, mean of 4 prompts');
    slot('slotMach', 'machine', FACTS['rest.machine']!.display);
    slot('slotSrc', 'source', `recorded ${FACTS['rest.date']!.display}, ${FACTS['m1.exact']!.display} exact`);
    $('#slotSrc').dataset.fact = 'rest.turbo';
    plate.hidden = true;
    rail.set(recordedMarks('turbo'), 'tok/s');
    foot('specs');
  }

  return {
    rest,
    status(hw: HW): void {
      status.textContent = statusLine(hw);
      root.dataset.gpu = hw.ok ? 'ok' : hw.webgpu && hw.adapterOk ? 'probe-only' : 'none';
      const p: [string, boolean][] = hw.adapterOk ? [['f16', hw.f16], [hw.sgText || 'sg', hw.sg32 === true]] : [];
      pips.innerHTML = p.map(([k, on]) => `<span class="pip${on ? ' on' : ''}">${esc(k)}</span>`).join('');
    },
    probing(stage: string, text: string): void {
      root.dataset.state = 'probing';
      status.textContent = `${text}...`;
      foot('meter');
      $('#instMeter .stage').textContent = text;
      if (stage === 'adapter') {
        readout.set('', 'signal', 'fill');
        slot('slotRead', 'reading', 'GB/s streamed, 4-bit weights');
        slot('slotMach', 'machine', 'this GPU');
        slot('slotSrc', 'source', 'measured in this tab');
        delete $('#slotSrc').dataset.fact;
      }
    },
    /** One meter cell per second of the probe budget. */
    tick(elapsedMs: number): void {
      const total = Object.values(BUDGET_MS).reduce((s, v) => s + v, 0);
      const lit = Math.min(10, Math.floor((elapsedMs / total) * 10));
      meterCells.querySelectorAll('i').forEach((c, i) => { c.className = i < lit ? 'on' : i === lit ? 'live' : ''; });
    },
    value(gbs: number): void { readout.set(readoutText(gbs), 'signal', 'fill'); },
    probed(r: Extract<ProbeResult, { ok: true }>, hw: HW): void {
      root.dataset.state = 'probed';
      status.textContent = hw.name;
      const marks = recordedMarks(r.proj ? 'plain' : 'turbo');
      if (r.proj) {
        readout.set(readoutText(r.proj.mid, '~'), 'ink', 'hollow', 'sweep');
        slot('slotRead', 'reading', `${projBasis(r.proj.points)}, plain decode`);
        marks.push({ id: 'you', label: 'you', value: r.proj.mid, lo: r.proj.lo, hi: r.proj.hi, kind: 'projected' });
      } else {
        readout.set(readoutText(r.streamGBs), 'signal', 'fill', 'sweep');
        slot('slotRead', 'reading', 'GB/s streamed, 4-bit weights');
      }
      slot('slotMach', 'measured', `${num(r.streamGBs)} GB/s, ${num(r.computeGFlops, 0)} GFLOPS`);
      slot('slotSrc', 'verdict', hw.ok ? 'runs Qwen3.5-2B' : 'the test runs, Qwen3.5-2B doesn\'t yet');
      rail.set(marks, r.proj ? 'tok/s plain' : 'tok/s');
      foot('note');
      $('#instNote').textContent = r.proj
        ? `Your ${hw.name} streams ${num(r.streamGBs)} GB/s. That projects to about ${Math.round(r.proj.lo)} to ${Math.round(r.proj.hi)} tok/s for Qwen3.5-2B, an ${projBasis(r.proj.points)}, not a measurement. Launch the model to measure it, and submit your run to tighten the fit.`
        : `Known answer passed on 16 of 16 rows. No tok/s projection yet: it ships once two verified machines have run this test.${hw.ok ? '' : ` ${hw.why}`}`;
    },
    failed(msg: string): void {
      root.dataset.state = 'failed';
      readout.set('', 'ink', 'fill');
      foot('note');
      $('#instNote').textContent = msg;
    },
    verified(run: LiveRun): void {
      root.dataset.state = 'verified';
      readout.set(readoutText(run.turboToks), 'signal', 'fill', 'sweep');
      slot('slotRead', 'reading', `tokens per second, Turbo, ${run.promptLabel}`);
      slot('slotMach', 'machine', run.gpu);
      slot('slotSrc', 'source', `measured in this tab, SHA-256 exact, ${run.tokens} tokens`);
      delete $('#slotSrc').dataset.fact;
      plateHex = run.outputSha256; plate.hidden = false; drawMini();
      rail.set([...recordedMarks('turbo'), { id: 'live', label: 'you', value: run.turboToks, kind: 'measured' }], 'tok/s');
      foot('note');
      $('#instNote').textContent = `${num(run.plainToks)} tok/s plain, ${num(run.speedup, 2)}x with EAGL1. Same SHA-256 on both runs. Recorded reference: ${factText('rest.turbo')} on ${FACTS['rest.machine']!.display}.`;
    },
  };
}
