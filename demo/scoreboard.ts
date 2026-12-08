// SPDX-License-Identifier: Apache-2.0
// Hardware scoreboard: verified receipts from scoreboard.json on one log rail, then one row per GPU. A row measured on
// other weights than the page ships carries an "earlier weights" tag and sorts below current rows. Ranks appear only
// from ten verified rows. One wanted row lists the GPUs the board is missing, as an invitation. The Probes tab lists 10 second GPU test
// results (GB/s on the same log rail) and never mixes them with verified runs. Also builds the prefilled GitHub issues
// for a verified run (scoreboard.yml) and for a probe (probe.yml).
import board from './scoreboard.json';
import type { HW } from './hardware';
import { REPO_URL, DEMO_URL } from './config';
import { isCurrent, num } from './facts';
import { mountRail, type RailMark } from './rail';
import { gpuLabel, onGpuLabel } from './gpuName';
import type { ProbeResult } from './gpuProbe';

type PromptId = 'json' | 'math' | 'code' | 'prose';
type View = 'mean' | PromptId;
type Row = (typeof board.rows)[number];

/** A finished race on this GPU. Only runs with exact = true reach the board or the submit flow. */
export type LiveRun = {
  gpu: string; vendor: string; arch: string; os: string; browser: string;
  promptId: PromptId; promptLabel: string;
  plainToks: number; turboToks: number; speedup: number; ttftMs: number; tau: number; tokens: number;
  gpuResident: boolean; modelId: string; drafterSha256: string; outputSha256: string; exact: boolean; date: string;
  plainTimes: number[]; turboTimes: number[];
  /** The browser's own adapter string, when the visitor renamed their GPU. */
  adapter?: string;
};

/** A finished 10 second probe on this GPU, as the Probes tab, the probe card and probe.yml see it. */
export type LiveProbe = {
  gpu: string; adapter: string; vendor: string; arch: string; os: string; browser: string;
  streamGBs: number; computeGFlops: number; bufferMiB: number; knownAnswerRows: number;
  f16: boolean; subgroups: string; qwen35: boolean; projection: Extract<ProbeResult, { ok: true }>['proj']; date: string;
  /** 'tab' when measured in this tab, 'saved' when restored from this device. */
  from: 'tab' | 'saved';
};

const VIEWS: { id: View; label: string }[] = [
  { id: 'mean', label: 'Mean' }, { id: 'json', label: 'JSON' }, { id: 'math', label: 'Math' }, { id: 'code', label: 'Code' }, { id: 'prose', label: 'Prose' },
];
const VIEW_NAME: Record<View, string> = { mean: '4-prompt mean', json: 'JSON extraction', math: 'Math derivation', code: 'Code refactor', prose: 'Technical prose' };

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
const safeFence = (s: string) => s.replace(/```/g, '\\`\\`\\`');
const r2 = (x: number) => Math.round(x * 100) / 100;

type Line = { key: string; gpu: string; meta: string; turbo: number; plain: number | null; speedup: number | null; ttft: number | null; live: boolean; current: boolean; note: string; lo?: number; hi?: number };

function lineOf(row: Row, view: View): Line | null {
  const pp = view === 'mean' ? null : row.perPrompt[view];
  const turbo = pp ? pp.turboToks : row.turboToks;
  if (typeof turbo !== 'number') return null;
  const plain = pp ? pp.plainToks : row.plainToks;
  const spread = Object.values(row.perPrompt).map((p) => p.turboToks).filter((v): v is number => typeof v === 'number');
  return {
    // The drafter that made the row's Turbo number: the native MTP head, or EAGL1 on rows not re-run since the switch.
    key: row.id, gpu: row.gpu, meta: `${row.os}, ${row.browser}, ${row.drafter === 'mtp' ? 'native MTP' : 'EAGL1'} Turbo`,
    turbo, plain: typeof plain === 'number' ? plain : null,
    speedup: typeof plain === 'number' ? turbo / plain : view === 'mean' ? row.speedup : null,
    ttft: pp ? pp.ttftMs : row.ttftMs, live: false, current: isCurrent(row), note: row.note,
    lo: view === 'mean' && spread.length ? Math.min(...spread) : undefined, hi: view === 'mean' && spread.length ? Math.max(...spread) : undefined,
  };
}

function liveLine(run: LiveRun): Line {
  return {
    key: 'live', gpu: gpuLabel() || run.gpu, meta: `${run.os}, ${run.browser}, measured in this tab`,
    turbo: run.turboToks, plain: run.plainToks, speedup: run.speedup, ttft: run.ttftMs, live: true, current: true,
    note: `Measured in this tab, ${run.tokens} tokens, SHA-256 exact.`,
  };
}

/** Rows for one view: current weights first, fastest Turbo first, with the live run inserted. */
export function ranked(view: View, run: LiveRun | null): Line[] {
  const out = board.rows.map((r) => lineOf(r, view)).filter((l): l is Line => !!l);
  if (run && run.exact && (run.promptId === view)) out.push(liveLine(run));
  return out.sort((a, b) => Number(b.current) - Number(a.current) || b.turbo - a.turbo);
}

/** The JSON a maintainer pastes into scoreboard.json, minus the id and source they assign on merge. */
export function payloadOf(run: LiveRun) {
  return {
    gpu: run.gpu, ...(run.adapter && run.adapter !== run.gpu ? { adapter: run.adapter } : {}), vendor: run.vendor, arch: run.arch, os: run.os, browser: run.browser,
    prompt: run.promptId, plainToks: r2(run.plainToks), turboToks: r2(run.turboToks), speedup: r2(run.speedup),
    ttftMs: Math.round(run.ttftMs), tau: Number.isFinite(run.tau) ? Math.round(run.tau * 1000) / 1000 : null, tokens: run.tokens,
    gpuResident: run.gpuResident, modelId: run.modelId.slice(0, 200), drafterSha256: run.drafterSha256, outputSha256: run.outputSha256,
    verifiedSha256: run.exact, date: run.date, demo: DEMO_URL,
  };
}

/** Prefilled GitHub issue for the scoreboard form. Field ids match .github/ISSUE_TEMPLATE/scoreboard.yml. */
export function issueUrl(run: LiveRun): string {
  const p = payloadOf(run);
  const json = JSON.stringify(p, null, 2);
  const q = new URLSearchParams({
    template: 'scoreboard.yml',
    title: `[Scoreboard] ${run.gpu}, ${num(run.turboToks)} tok/s Turbo, ${run.promptLabel}`,
    gpu: run.gpu,
    vendor_arch: `${run.vendor || 'unknown'} / ${run.arch || '-'}`,
    os_browser: `${run.os} / ${run.browser}`,
    prompt: run.promptLabel,
    plain_toks: num(run.plainToks, 2),
    turbo_toks: num(run.turboToks, 2),
    speedup: num(run.speedup, 2),
    ttft_ms: String(Math.round(run.ttftMs)),
    tau: num(run.tau, 3),
    gpu_resident: run.gpuResident ? 'on' : 'off',
    model_id: p.modelId,
    drafter_sha256: run.drafterSha256,
    output_sha256: run.outputSha256,
    payload: json,
    // Used only if the form template can't be found (a fork without it, say).
    body: `Scoreboard submission from the YouxAI WebGPU demo.\n\n\`\`\`json\n${safeFence(json)}\n\`\`\`\n`,
  });
  return `${REPO_URL}/issues/new?${q.toString()}`;
}

/** The JSON a maintainer pastes into a row's probe field on merge. */
export function probePayloadOf(p: LiveProbe) {
  return {
    kind: 'probe', gpu: p.gpu, ...(p.adapter && p.adapter !== p.gpu ? { adapter: p.adapter } : {}), vendor: p.vendor, arch: p.arch,
    os: p.os, browser: p.browser, streamGBs: r2(p.streamGBs), computeGFlops: Math.round(p.computeGFlops), bufferMiB: p.bufferMiB,
    knownAnswer: `${p.knownAnswerRows}/${p.knownAnswerRows}`, f16: p.f16, subgroups: p.subgroups || 'none', qwen35: p.qwen35,
    projection: p.projection, date: p.date, demo: DEMO_URL,
  };
}

/** Prefilled GitHub issue for the probe form. Field ids match .github/ISSUE_TEMPLATE/probe.yml. */
export function probeIssueUrl(p: LiveProbe): string {
  const json = JSON.stringify(probePayloadOf(p), null, 2);
  const q = new URLSearchParams({
    template: 'probe.yml',
    title: `[Probe] ${p.gpu}, ${num(p.streamGBs)} GB/s, ${Math.round(p.computeGFlops)} GFLOPS`,
    gpu: p.gpu,
    adapter: p.adapter || p.gpu,
    vendor_arch: `${p.vendor || 'unknown'} / ${p.arch || '-'}`,
    os_browser: `${p.os} / ${p.browser}`,
    stream_gbs: num(p.streamGBs, 2),
    compute_gflops: String(Math.round(p.computeGFlops)),
    known_answer: `${p.knownAnswerRows}/${p.knownAnswerRows} rows`,
    features: `shader-f16 ${p.f16 ? 'yes' : 'no'}, subgroups ${p.subgroups || 'none'}, Qwen3.5-2B ${p.qwen35 ? 'runs' : 'not yet'}`,
    payload: json,
    body: `Probe submission from the YouxAI WebGPU demo.\n\n\`\`\`json\n${safeFence(json)}\n\`\`\`\n`,
  });
  return `${REPO_URL}/issues/new?${q.toString()}`;
}

type ProbeLine = { key: string; gpu: string; meta: string; gbs: number; gflops: number; rows: number; receipt: string | null; live: boolean; note: string };

/** Probe rows: committed receipts from scoreboard.json, then this device's own probe. Fastest stream first. */
export function probeLines(mine: LiveProbe | null): ProbeLine[] {
  const out: ProbeLine[] = [];
  for (const r of board.rows) {
    const pr = (r as Row & { probe?: { streamGBs: number; computeGFlops: number; date: string; receipt: string; source: string } }).probe;
    if (!pr) continue;
    const rows = /(\d+) of \1 rows/.exec(pr.source)?.[1];
    out.push({ key: r.id, gpu: r.gpu, meta: `${r.os}, ${r.browser}, ${pr.date}`, gbs: pr.streamGBs, gflops: pr.computeGFlops,
      rows: rows ? Number(rows) : 0, receipt: pr.receipt, live: false, note: pr.source });
  }
  if (mine) {
    out.push({ key: 'live', gpu: mine.gpu, meta: `${mine.os}, ${mine.browser}, ${mine.from === 'tab' ? 'measured in this tab' : `saved on this device, ${mine.date}`}`,
      gbs: mine.streamGBs, gflops: mine.computeGFlops, rows: mine.knownAnswerRows, receipt: null, live: true, note: 'Your own 10 second test. Submit it to add it to the map.' });
  }
  return out.sort((a, b) => b.gbs - a.gbs);
}

export function mountScoreboard() {
  const root = $('#scoreboard');
  const list = $('#sbList', root), views = $('#sbViews', root), cap = $('#sbCap', root), tabs = $('#sbTabs', root);
  const rail = mountRail($<HTMLCanvasElement>('#sbRail', root));
  let view: View = 'mean', tab: 'runs' | 'probes' = 'runs';
  let run: LiveRun | null = null;
  let hw: HW | null = null;
  let mine: LiveProbe | null = null;
  onGpuLabel(() => render());

  views.innerHTML = VIEWS.map((v) => `<button class="chip" type="button" role="radio" data-v="${v.id}" aria-checked="${v.id === view}">${v.label}</button>`).join('');
  views.querySelectorAll<HTMLButtonElement>('.chip').forEach((b) => b.addEventListener('click', () => { view = b.dataset.v as View; render(); }));
  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => { tab = b.dataset.l as 'runs' | 'probes'; render(); }));

  // Row dots share one log axis, 10 to 1,000 tok/s, so 15 and 700 both read.
  const pos = (v: number) => Math.max(0, Math.min(1, (Math.log10(v) - 1) / 2));

  function render(): void {
    views.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-checked', String((c as HTMLElement).dataset.v === view)));
    tabs.querySelectorAll('button').forEach((b) => b.setAttribute('aria-selected', String((b as HTMLElement).dataset.l === tab)));
    views.hidden = tab !== 'runs';
    if (tab === 'probes') {
      const pl = probeLines(mine);
      rail.set(pl.map((l, i) => ({ id: l.key, label: l.live ? 'you' : l.gpu, value: l.gbs, kind: l.live ? 'measured' : 'recorded', emphasis: i === 0 })), 'GB/s');
      list.innerHTML = pl.map((l) => `<li class="sb-row probe${l.live ? ' live' : ''}" title="${esc(l.note)}">
        <span class="sb-gpu"><b>${esc(l.live ? `Your ${gpuLabel()}` : l.gpu)}</b><small>${esc(l.meta)}</small></span>
        <span class="sb-dot" aria-hidden="true"><i style="left:${(pos(l.gbs) * 100).toFixed(2)}%"></i></span>
        <span class="sb-num sb-turbo"><b>${num(l.gbs)}</b><small>GB/s streamed</small></span>
        <span class="sb-rest">
          <span class="sb-num"><b>${Math.round(l.gflops).toLocaleString('en-US')}</b><small>GFLOPS</small></span>
          <span class="sb-num"><b>${l.rows ? `${l.rows}/${l.rows}` : 'pass'}</b><small>known answer</small></span>
          <span class="sb-num sb-src">${l.receipt ? `<a href="./${esc(l.receipt)}" target="_blank" rel="noopener">receipt</a>` : l.live ? '<a href="#yourCard" data-probe-card>your card</a>' : ''}</span>
        </span>
      </li>`).join('') + (mine ? '' : '<li class="sb-row wanted">Run the 10 second test above to add your GPU. It works on Intel, AMD, Safari and phones too, and downloads nothing.</li>');
      cap.innerHTML = 'Stream bandwidth from the 10 second GPU test, GB/s, log axis. A probe is a kernel measurement, not a model run, so probes never mix with verified runs.';
      return;
    }
    const lines = ranked(view, run);
    const marks: RailMark[] = lines.map((l, i) => ({ id: l.key, label: l.live ? 'you' : l.gpu, value: l.turbo, lo: l.lo, hi: l.hi, kind: l.live ? 'measured' : 'recorded', emphasis: i === 0, faint: !l.current }));
    rail.set(marks, 'tok/s');
    const showRank = lines.filter((l) => !l.live).length >= 10;
    list.innerHTML = lines.map((l, i) => {
      const cells = [
        l.plain !== null ? `<span class="sb-num"><b>${num(l.plain)}</b><small>plain</small></span>` : '',
        l.speedup !== null ? `<span class="sb-num"><b>${num(l.speedup, 2)}x</b><small>speedup</small></span>` : '',
        l.ttft !== null ? `<span class="sb-num"><b>${Math.round(l.ttft)}</b><small>first token, ms</small></span>` : '',
      ].join('');
      return `<li class="sb-row${l.live ? ' live' : ''}${l.current ? '' : ' earlier'}" title="${esc(l.note)}">
        <span class="sb-gpu"><b>${showRank ? `${i + 1}. ` : ''}${esc(l.live ? `Your ${l.gpu}` : l.gpu)}${l.current ? '' : '<span class="tag">earlier weights</span>'}</b><small>${esc(l.meta)}</small></span>
        <span class="sb-dot" aria-hidden="true"><i style="left:${(pos(l.turbo) * 100).toFixed(2)}%"></i></span>
        <span class="sb-num sb-turbo"><b>${num(l.turbo)}</b><small>tok/s Turbo</small></span>
        <span class="sb-rest">${cells}</span>
      </li>`;
    }).join('') + (board.wanted.length
      ? `<li class="sb-row wanted"><span class="wanted-k">Wanted</span><span class="wanted-list">${board.wanted.map((g) => `<span class="tag">${esc(g)}</span>`).join('')}</span><span class="wanted-go">Have one of these? <a href="#playground" data-go="race">Run the race.</a></span></li>`
      : '');
    const earlier = lines.filter((l) => !l.current && !l.live).map((l) => l.gpu);
    const yours = run && run.exact && run.promptId !== view ? ` Your run is on ${esc(run.promptLabel)}.` : !run && hw?.ok ? ` Your ${esc(gpuLabel())} isn't on the board yet.` : '';
    cap.innerHTML = `Turbo tok/s on <b>${VIEW_NAME[view]}</b>, log axis.${earlier.length ? ` ${esc(earlier.join(', '))} ran earlier weights.` : ''}${yours}`;
  }

  render();
  return {
    hardware(p: HW): void { hw = p; render(); },
    live(r: LiveRun): void { if (!r.exact) return; run = r; view = r.promptId; tab = 'runs'; render(); },
    /** This device's probe: measured now ('tab') or restored from localStorage ('saved'). */
    probe(p: LiveProbe): void { if (mine?.from === 'tab' && p.from === 'saved') return; mine = p; render(); },
    showProbes(): void { tab = 'probes'; render(); },
  };
}
