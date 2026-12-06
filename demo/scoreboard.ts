// SPDX-License-Identifier: Apache-2.0
// Hardware scoreboard: verified receipts from scoreboard.json on one log rail, then one row per GPU. A row measured on
// other weights than the page ships carries an "earlier weights" tag and sorts below current rows. Ranks appear only
// from ten verified rows. Wanted rows turn an empty board into an invitation. Also builds the prefilled GitHub issue
// for a verified run (Submit to scoreboard).
import board from './scoreboard.json';
import type { HW } from './hardware';
import { REPO_URL, DEMO_URL } from './config';
import { isCurrent, num } from './facts';
import { mountRail, type RailMark } from './rail';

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
};

const VIEWS: { id: View; label: string }[] = [
  { id: 'mean', label: 'Mean' }, { id: 'json', label: 'JSON' }, { id: 'math', label: 'Math' }, { id: 'code', label: 'Code' }, { id: 'prose', label: 'Prose' },
];
const VIEW_NAME: Record<View, string> = { mean: '4-prompt mean', json: 'JSON extraction', math: 'Math derivation', code: 'Code refactor', prose: 'Technical prose' };

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
const r2 = (x: number) => Math.round(x * 100) / 100;

type Line = { key: string; gpu: string; meta: string; turbo: number; plain: number | null; speedup: number | null; ttft: number | null; live: boolean; current: boolean; note: string; lo?: number; hi?: number };

function lineOf(row: Row, view: View): Line | null {
  const pp = view === 'mean' ? null : row.perPrompt[view];
  const turbo = pp ? pp.turboToks : row.turboToks;
  if (typeof turbo !== 'number') return null;
  const plain = pp ? pp.plainToks : row.plainToks;
  const spread = Object.values(row.perPrompt).map((p) => p.turboToks).filter((v): v is number => typeof v === 'number');
  return {
    key: row.id, gpu: row.gpu, meta: `${row.os}, ${row.browser}`,
    turbo, plain: typeof plain === 'number' ? plain : null,
    speedup: typeof plain === 'number' ? turbo / plain : view === 'mean' ? row.speedup : null,
    ttft: pp ? pp.ttftMs : row.ttftMs, live: false, current: isCurrent(row), note: row.note,
    lo: view === 'mean' && spread.length ? Math.min(...spread) : undefined, hi: view === 'mean' && spread.length ? Math.max(...spread) : undefined,
  };
}

function liveLine(run: LiveRun): Line {
  return {
    key: 'live', gpu: run.gpu, meta: `${run.os}, ${run.browser}, measured in this tab`,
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
    gpu: run.gpu, vendor: run.vendor, arch: run.arch, os: run.os, browser: run.browser,
    prompt: run.promptId, plainToks: r2(run.plainToks), turboToks: r2(run.turboToks), speedup: r2(run.speedup),
    ttftMs: Math.round(run.ttftMs), tau: Number.isFinite(run.tau) ? Math.round(run.tau * 1000) / 1000 : null, tokens: run.tokens,
    gpuResident: run.gpuResident, modelId: run.modelId, drafterSha256: run.drafterSha256, outputSha256: run.outputSha256,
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
    model_id: run.modelId,
    drafter_sha256: run.drafterSha256,
    output_sha256: run.outputSha256,
    payload: json,
    // Used only if the form template can't be found (a fork without it, say).
    body: `Scoreboard submission from the YouxAI WebGPU demo.\n\n\`\`\`json\n${json}\n\`\`\`\n`,
  });
  return `${REPO_URL}/issues/new?${q.toString()}`;
}

export function mountScoreboard() {
  const root = $('#scoreboard');
  const list = $('#sbList', root), views = $('#sbViews', root), cap = $('#sbCap', root), tabs = $('#sbTabs', root);
  const rail = mountRail($<HTMLCanvasElement>('#sbRail', root));
  let view: View = 'mean', tab: 'runs' | 'probes' = 'runs';
  let run: LiveRun | null = null;
  let hw: HW | null = null;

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
      rail.set([]);
      list.innerHTML = '<li class="sb-row wanted">No probe submissions yet. Probe results are projections from a 10 second kernel test, so they stay on this list and never mix with verified runs.</li>';
      cap.textContent = '';
      return;
    }
    const lines = ranked(view, run);
    const marks: RailMark[] = lines.map((l, i) => ({ id: l.key, label: l.live ? 'you' : l.gpu, value: l.turbo, lo: l.lo, hi: l.hi, kind: l.live ? 'measured' : 'recorded', emphasis: i === 0, faint: !l.current }));
    rail.set(marks);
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
    }).join('') + board.wanted.map((g) => `<li class="sb-row wanted">No verified run on ${esc(g)} yet. Have one? <a href="#playground" data-go="race">Run the race.</a></li>`).join('');
    const earlier = lines.filter((l) => !l.current && !l.live).map((l) => l.gpu);
    const yours = run && run.exact && run.promptId !== view ? ` Your run is on ${esc(run.promptLabel)}.` : !run && hw?.ok ? ` Your ${esc(hw.name)} isn't on the board yet.` : '';
    cap.innerHTML = `Turbo tok/s on <b>${VIEW_NAME[view]}</b>, log axis.${earlier.length ? ` ${esc(earlier.join(', '))} ran the earlier 64K vocabulary weights; its clean base receipt isn't committed yet.` : ''}${yours}`;
  }

  render();
  return {
    hardware(p: HW): void { hw = p; render(); },
    live(r: LiveRun): void { if (!r.exact) return; run = r; view = r.promptId; tab = 'runs'; render(); },
  };
}
