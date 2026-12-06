// SPDX-License-Identifier: Apache-2.0
// The multi-model matrix under the shootout: every model the engine runs against every browser engine that runs it, on
// two GPUs and four prompt lengths, plain decode on both sides. Three pill switches pick GPU, context and metric; the
// table marks the fastest engine per model, rival failures and cells a rival didn't run. Data is the generated subset
// of the public receipt (multimodel.ts); the summary sentences come from facts.ts.
import { MATRIX as MX, matrixSummary, num } from './facts';

type Device = keyof typeof MX.devices;
type Metric = 'decode' | 'ttft';
type Cell = (typeof MX.cells)[number];
type Row = Cell['rows'][number];

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]!);
const tokensOf = (label: string) => (label.endsWith('K') ? Number(label.slice(0, -1)) * 1024 : Number(label));
const METRICS: { id: Metric; label: string; head: string }[] = [
  { id: 'decode', label: 'Decode tok/s', head: 'decode tok/s, higher is better' },
  { id: 'ttft', label: 'TTFT ms', head: 'first token ms, lower is better' },
];

export function mountMatrix(): void {
  const state: { device: Device; length: string; metric: Metric } = { device: 'm1', length: MX.lengths[0]!, metric: 'decode' };
  const devices = Object.keys(MX.devices) as Device[];

  const dates = MX.sweep.dates.replace(/^\d{4}-(\d{2})-(\d{2}) to \d{4}-(\d{2})-(\d{2})$/, (_m, m1, d1, _m2, d2) => `${monthName(m1)} ${Number(d1)} to ${Number(d2)}`);
  $('#mxLede').textContent = `Plain decoding on every engine, with no drafter. On the decoder models every engine runs a 4-bit build. `
    + `On Gemma 4, YouxAI runs Google's mixed-precision QAT checkpoints, LiteRT-LM runs Google's .litertlm web builds and the other engines run their own 4-bit builds. `
    + `Measured ${dates} on an ${MX.devices.m1.label} and an ${MX.devices.rtx5070.label}, on a pre-release multi-model branch of the engine. `
    + `Weights for 7 of the 9 models aren't hosted yet, so this matrix can't be rerun from the public repo today.`;

  const seg = (el: HTMLElement, items: { id: string; label: string }[], get: () => string, set: (v: string) => void) => {
    el.innerHTML = items.map((x) => `<button type="button" role="radio" data-v="${esc(x.id)}">${esc(x.label)}</button>`).join('');
    const sync = () => el.querySelectorAll<HTMLButtonElement>('button').forEach((b) => {
      const on = b.dataset.v === get();
      b.setAttribute('aria-checked', String(on));
      b.tabIndex = on ? 0 : -1;
    });
    el.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button');
      if (!b) return;
      set(b.dataset.v!); sync(); render();
    });
    el.addEventListener('keydown', (e) => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
      e.preventDefault();
      const ids = items.map((x) => x.id), i = ids.indexOf(get()), step = e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 1;
      set(ids[(i + step + ids.length) % ids.length]!); sync(); render();
      el.querySelector<HTMLButtonElement>('button[aria-checked="true"]')?.focus();
    });
    sync();
  };
  seg($('#mxGpu'), devices.map((d) => ({ id: d, label: MX.devices[d].label })), () => state.device, (v) => { state.device = v as Device; });
  seg($('#mxLen'), MX.lengths.map((l) => ({ id: l, label: l })), () => state.length, (v) => { state.length = v; });
  seg($('#mxMetric'), METRICS, () => state.metric, (v) => { state.metric = v as Metric; });

  const s = matrixSummary();
  $('#mxCall').innerHTML = `<p>${s.wins}</p><p>${s.leads}</p>`;

  function render(): void {
    const cells = MX.cells.filter((c) => c.device === state.device && c.length === state.length);
    const engines = MX.engines.filter((e) => cells.some((c) => c.rows.some((r) => r.engine === e.id)));
    const m = METRICS.find((x) => x.id === state.metric)!;
    const val = (r: Row): number | null => (state.metric === 'decode' ? r.decodeTps : r.ttftMs);
    const fmt = (v: number) => (state.metric === 'decode' ? num(v) : Math.round(v).toLocaleString('en-US'));
    const better = (a: number, b: number) => (state.metric === 'decode' ? a > b : a < b);

    const head = `<thead><tr><th>Model</th>${engines.map((e) => `<th class="n${e.id === 'ours' ? ' us' : ''}">${esc(e.short)}</th>`).join('')}</tr></thead>`;
    const body = MX.models.map((model) => {
      const c = cells.find((x) => x.model === model.id);
      if (!c) return '';
      const ours = c.rows.find((r) => r.engine === 'ours')!;
      const fastest = state.metric === 'decode' ? c.fastestDecode : c.fastestTtft;
      const lead = MX.engines.find((e) => e.id === fastest)!;
      const rivalBest = c.rows.filter((r) => r.engine !== 'ours' && r.status !== 'fail').map(val).filter((v): v is number => v !== null)
        .reduce<number | null>((a, v) => (a === null || better(v, a) ? v : a), null);
      const ratio = (a: number, b: number) => (state.metric === 'decode' ? a / b : b / a);
      let sub: string;
      if (fastest !== 'ours') sub = `<small class="rival-lead">${esc(lead.short)} fastest</small>`;
      else if (rivalBest !== null) sub = `<small>${num(ratio(val(ours)!, rivalBest), 2)}x the next engine</small>`;
      else sub = '<small>every rival failed</small>';
      const exact = 'exactMaxTokens' in model && tokensOf(state.length) > model.exactMaxTokens
        ? `<small>not exact past ${model.exactMaxTokens.toLocaleString('en-US')} positions (LongRoPE)</small>` : '';
      const tds = engines.map((e) => {
        const r = c.rows.find((x) => x.engine === e.id);
        const label = esc(e.short);
        if (!r) return `<td class="n na" data-l="${label}"><span class="mx-na">not run</span></td>`;
        if (r.status === 'fail') return `<td class="n fail" data-l="${label}"><span class="mx-fail">FAIL</span><small>${esc(r.failure ?? 'failed')}</small></td>`;
        const v = val(r)!, isBest = e.id === fastest;
        const note = isBest ? '<small>fastest</small>'
          : e.id === 'ours' ? '' : `<small>${num(ratio(val(ours)!, v), 2)}x ${better(v, val(ours)!) ? 'ahead' : 'behind'}</small>`;
        const part = r.status === 'partial' ? `<small class="mx-part" title="${esc(r.failure ?? '')}">partial: ${esc((r.failure ?? '').split('; ')[0]!)}</small>` : '';
        return `<td class="n${isBest ? ' best' : ''}${e.id === 'ours' ? ' us' : ''}" data-l="${label}"><b>${fmt(v)}</b>${note}${part}</td>`;
      }).join('');
      return `<tr class="${fastest !== 'ours' ? 'rival-row' : ''}"><th scope="row">${esc(model.name)}${sub}${exact}</th>${tds}</tr>`;
    }).join('');
    const table = $('#mxTable');
    table.innerHTML = `<caption class="sr">${esc(MX.devices[state.device].label)}, ${esc(state.length)} prompt tokens, ${esc(m.head)}</caption>${head}<tbody>${body}</tbody>`;
    $('#mxUnit').textContent = `${MX.devices[state.device].label}, ${state.length} prompt, ${m.head}`;
    $('#mxDev').textContent = `${MX.devices[state.device].detail}. Values are medians over sessions. YouxAI ran before and after every rival session.`;
  }
  render();
}

function monthName(mm: string): string {
  return ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][Number(mm) - 1] ?? mm;
}
