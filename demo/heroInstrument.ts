// SPDX-License-Identifier: Apache-2.0
// The hero instrument panel: status row, a mode and unit bar over the 27x7 matrix readout, three label slots, the log
// rail and a footer that is a caption at rest, the 10 cell meter while probing and one verdict sentence after. The
// big readout only ever displays measured values: recorded ink cells at rest, measured probe GB/s during and after the
// 10 s probe, and verified Turbo tok/s after a SHA-256 race. Plain tok/s projections stay in the estimate slot and on
// the log rail so the hero number never jumps from a measured value up to an estimate.
// Same size in every state, so nothing jumps. One sweep plays on load; after that it only changes when the visitor
// does something.
import board from './scoreboard.json';
import { mountReadout, readoutText } from './matrix';
import { mountRail, type RailMark } from './rail';
import { drawPlate } from './plate';
import { fitCanvas, token } from './matrix';
import { FACTS, factText, isCurrent, num, REST_ROW } from './facts';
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
  const modeEl = $('#instMode'), unitEl = $('#instUnit');
  const readout = mountReadout($<HTMLCanvasElement>('#instReadout'), {
    cols: 27, label: (t) => `${t || 'no value'} ${unitEl.textContent ?? ''}, ${(modeEl.textContent ?? '').toLowerCase()}, ${$('#slotMach').textContent ?? ''}`,
  });
  const rail = mountRail($<HTMLCanvasElement>('#instRail'));
  const status = $('#instGpu'), pips = $('#instPips');
  const slot = (id: string, k: string, v: string) => { $(`#${id}K`).textContent = k; $(`#${id}`).textContent = v; };
  /** The bar over the readout: what the number is, and its unit. Set before the readout so its label reads right. */
  const mode = (label: string, unit: string, basis = '') => {
    modeEl.textContent = label; unitEl.textContent = unit;
    if (basis) modeEl.title = basis; else modeEl.removeAttribute('title');
  };
  const foot = (which: 'specs' | 'meter' | 'note') => {
    $('#instSpecs').hidden = which !== 'specs'; $('#instMeter').hidden = which !== 'meter'; $('#instNote').hidden = which !== 'note';
  };
  const meterCells = $('#instMeter .cells');
  meterCells.innerHTML = '<i></i>'.repeat(10);
  const plate = $<HTMLCanvasElement>('#instPlate'), dot = $('#slotDot');
  let plateHex = '', gpuName = 'this GPU';
  const drawMini = () => {
    if (!plateHex || plate.hidden) return;
    const { w, c } = fitCanvas(plate);
    c.clearRect(0, 0, w, w);
    drawPlate(c, plateHex, 0, 0, { pitch: w / 16, on: token('--ink'), off: token('--cell-off') });
  };
  new MutationObserver(drawMini).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  /** The proof slot carries one mark at most: the SHA-256 plate after a verified race, a status dot after a probe. */
  const mark = (kind: 'none' | 'plate' | 'ok' | 'off', hex = '') => {
    plateHex = kind === 'plate' ? hex : '';
    plate.hidden = kind !== 'plate';
    dot.hidden = kind !== 'ok' && kind !== 'off';
    dot.dataset.s = kind === 'ok' ? 'ok' : 'off';
    drawMini();
  };
  const launch = '<a href="#playground">Launch Qwen3.5-2B</a>';

  function rest(): void {
    root.dataset.state = 'rest';
    mode('Recorded Turbo speed', 'tok/s');
    slot('slotRead', 'mode', `${REST_ROW.drafter === 'mtp' ? 'MTP' : 'EAGL1'}, 4-prompt mean`);
    slot('slotMach', 'hardware', FACTS['rest.machine']!.display);
    slot('slotSrc', 'proof', `${FACTS['rest.exact']!.display} SHA-256 exact`);
    $('#slotSrc').dataset.fact = 'rest.turbo';
    readout.set(readoutText(FACTS['rest.turbo']!.value as number), 'ink', 'fill', 'sweep');
    mark('none');
    rail.set(recordedMarks('turbo'), 'tok/s');
    foot('specs');
  }

  return {
    rest,
    status(hw: HW): void {
      status.textContent = statusLine(hw);
      if (hw.adapterOk) gpuName = hw.name;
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
        mode('Portable 4-bit probe', 'GB/s');
        slot('slotRead', 'test', '4-bit GEMV, no subgroups');
        slot('slotMach', 'hardware', gpuName);
        slot('slotSrc', 'download', `${factText('probe.download')}, runs in this tab`);
        delete $('#slotSrc').dataset.fact;
        readout.set('', 'signal', 'fill');
        // A probe after a verified race starts clean: no plate, no dot.
        mark('none');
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
      const compute = `${num(r.computeGFlops, 0)} GFLOPS, ${r.knownAnswer.rows}/${r.knownAnswer.rows} ok`;
      // Keep the giant readout on the measured GB/s from the probe so the number never jumps up to an estimate.
      mode(
        'Portable 4-bit probe',
        'GB/s',
        r.proj ? `Measured in this tab; projects ~${Math.round(r.proj.mid)} tok/s plain (${projBasis(r.proj.points)})` : 'Measured in this tab',
      );
      if (r.proj) {
        const turboEst = r.projTurbo ? `~${Math.round(r.projTurbo.mid)} Turbo, ` : '';
        slot('slotRead', 'est. 4-prompt mean', `${turboEst}~${Math.round(r.proj.mid)} plain tok/s`);
        marks.push({ id: 'you', label: 'you', value: r.proj.mid, lo: r.proj.lo, hi: r.proj.hi, kind: 'projected' });
      } else {
        slot('slotRead', 'check', `${r.knownAnswer.rows} of ${r.knownAnswer.rows} rows correct`);
      }
      slot('slotMach', 'compute', compute);
      slot('slotSrc', 'status', hw.ok ? 'Runs Qwen3.5-2B' : 'Test only for now');
      delete $('#slotSrc').dataset.fact;
      readout.set(readoutText(r.streamGBs), 'signal', 'fill');
      mark(hw.ok ? 'ok' : 'off');
      rail.set(marks, r.proj ? 'tok/s plain' : 'tok/s');
      foot('note');
      const lead = r.proj
        ? `Portable 4-bit probe (no subgroups); projects ~${Math.round(r.proj.mid)} plain${r.projTurbo ? ` and ~${Math.round(r.projTurbo.mid)} Turbo` : ''} tok/s (4-prompt mean).`
        : 'Measured with the portable 4-bit probe. No tok/s estimate yet without two calibrated machines.';
      $('#instNote').innerHTML = hw.ok
        ? `${lead} ${launch} for your real Turbo speed and a SHA-256 check.`
        : `${lead} ${esc(hw.why)}`;
    },
    failed(msg: string): void {
      root.dataset.state = 'failed';
      mode('No reading', '');
      readout.set('', 'ink', 'fill');
      mark('none');
      foot('note');
      $('#instNote').textContent = msg;
    },
    verified(run: LiveRun): void {
      root.dataset.state = 'verified';
      mode('Verified Turbo speed', 'tok/s', 'Same SHA-256 as plain decoding');
      slot('slotRead', 'speedup', `${num(run.speedup, 2)}x over plain`);
      slot('slotMach', 'hardware', run.gpu);
      slot('slotSrc', 'proof', 'Same SHA-256');
      delete $('#slotSrc').dataset.fact;
      readout.set(readoutText(run.turboToks), 'signal', 'fill', 'sweep');
      mark('plate', run.outputSha256);
      rail.set([...recordedMarks('turbo'), { id: 'live', label: 'you', value: run.turboToks, kind: 'measured' }], 'tok/s');
      foot('note');
      $('#instNote').innerHTML = `${num(run.plainToks)} tok/s plain and ${num(run.turboToks)} tok/s Turbo on ${esc(run.promptLabel)}, the same ${run.tokens} tokens. <a href="#raceShare">Share or submit this run</a>.`;
    },
  };
}
