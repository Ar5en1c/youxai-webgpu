// SPDX-License-Identifier: Apache-2.0
// Hardware scoreboard: verified receipts from scoreboard.json, ranked by Turbo tok/s, plus a live row for
// this tab that slots in once a race here ends with matching SHA-256 hashes. Also builds the prefilled
// GitHub issue (Submit to Scoreboard) and the X post (Share on X) for that run.
import board from './scoreboard.json';
import type { Probe } from './playground';
import { REPO_URL } from './config';

export const DEMO_URL = 'https://ar5en1c.github.io/youxai-webgpu/demo/';

type PromptId = 'json' | 'math' | 'code' | 'prose';
type View = 'mean' | PromptId;
type Row = (typeof board.rows)[number];

/** A finished race on this GPU. Only runs with exact = true reach the board or the submit flow. */
export type LiveRun = {
  gpu: string; vendor: string; arch: string; os: string; browser: string;
  promptId: PromptId; promptLabel: string;
  plainToks: number; turboToks: number; speedup: number; ttftMs: number; tau: number; tokens: number;
  gpuResident: boolean; modelId: string; drafterSha256: string; outputSha256: string; exact: boolean; date: string;
};

const VIEWS: { id: View; label: string }[] = [
  { id: 'mean', label: 'Mean' }, { id: 'json', label: 'JSON' }, { id: 'math', label: 'Math' }, { id: 'code', label: 'Code' }, { id: 'prose', label: 'Prose' },
];
const VIEW_NAME: Record<View, string> = { mean: '4-prompt mean', json: 'JSON extraction', math: 'Math derivation', code: 'Code refactor', prose: 'Technical prose' };

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
// The 1e-9 nudge rounds a half like 76.05 up, as written in the receipts, instead of down from its binary value.
const num = (x: number | null | undefined, d = 1) => (x !== null && x !== undefined && Number.isFinite(x) ? (x + Math.sign(x) * 1e-9).toFixed(d) : '-');
const r2 = (x: number) => Math.round(x * 100) / 100;

type Line = { key: string; gpu: string; meta: string; turbo: number; plain: number | null; speedup: number | null; ttft: number | null; live: boolean; note: string };

function lineOf(row: Row, view: View): Line | null {
  const pp = view === 'mean' ? null : row.perPrompt[view];
  const turbo = pp ? pp.turboToks : row.turboToks;
  if (!Number.isFinite(turbo)) return null;
  const plain = pp ? pp.plainToks : row.plainToks;
  return {
    key: row.id, gpu: row.gpu, meta: `${row.arch.replace(/-/g, ' ')} · ${row.os} · ${row.browser}`,
    turbo, plain, speedup: plain ? turbo / plain : view === 'mean' ? row.speedup : null,
    ttft: pp ? pp.ttftMs : row.ttftMs, live: false, note: row.note,
  };
}

function liveLine(run: LiveRun): Line {
  return {
    key: 'live', gpu: run.gpu,
    meta: [run.arch !== '-' && !run.gpu.toLowerCase().includes(run.arch.toLowerCase()) ? run.arch : '', run.os, run.browser].filter(Boolean).join(' · '),
    turbo: run.turboToks, plain: run.plainToks, speedup: run.speedup, ttft: run.ttftMs, live: true,
    note: `Measured in this tab, ${run.tokens} tokens, SHA-256 exact.`,
  };
}

/** Rows for one view, fastest Turbo first, with the live run inserted at its rank. */
export function ranked(view: View, run: LiveRun | null): Line[] {
  const out = board.rows.map((r) => lineOf(r, view)).filter((l): l is Line => !!l);
  if (run && run.exact && run.promptId === view) out.push(liveLine(run));
  return out.sort((a, b) => b.turbo - a.turbo);
}

/** Where a verified run lands among the receipts on its own prompt: 1-based rank and field size. */
export function rankOf(run: LiveRun): { rank: number; of: number } {
  const list = ranked(run.promptId, run);
  return { rank: list.findIndex((l) => l.live) + 1, of: list.length };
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
    title: `[Scoreboard] ${run.gpu} · ${num(run.turboToks)} tok/s Turbo · ${run.promptLabel}`,
    gpu: run.gpu,
    vendor_arch: `${run.vendor || 'unknown'} / ${run.arch}`,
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

export function shareText(run: LiveRun): string {
  return `Qwen3.5-2B running locally in ${run.browser.split(' ')[0]} on my ${run.gpu}: ${num(run.turboToks)} tok/s with EAGL1 speculative decoding, `
    + `${num(run.speedup, 2)}x plain greedy. Both runs gave the same ${run.tokens} tokens, checked by SHA-256.\n\nTry it on your GPU: ${DEMO_URL}`;
}

export function shareUrl(run: LiveRun): string {
  return `https://x.com/intent/tweet?${new URLSearchParams({ text: shareText(run) }).toString()}`;
}

export function mountScoreboard() {
  const root = $('#scoreboard');
  const list = $('#sbList', root), tabs = $('#sbViews', root), cap = $('#sbCap', root);
  let view: View = 'mean';
  let run: LiveRun | null = null;
  let hw: Probe | null = null;

  tabs.innerHTML = VIEWS.map((v) => `<button class="chip" type="button" role="radio" data-v="${v.id}" aria-checked="${v.id === view}">${v.label}</button>`).join('');
  tabs.querySelectorAll<HTMLButtonElement>('.chip').forEach((b) => b.addEventListener('click', () => { view = b.dataset.v as View; render(); }));

  function render(): void {
    tabs.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-checked', String((c as HTMLElement).dataset.v === view)));
    const lines = ranked(view, run);
    const max = Math.max(...lines.map((l) => l.turbo), 1);
    list.innerHTML = lines.map((l, i) => `
      <li class="sb-row${l.live ? ' live' : ''}" title="${esc(l.note)}">
        <span class="sb-rank">${i + 1}</span>
        <span class="sb-gpu"><b>${esc(l.live ? 'Your GPU (this tab)' : l.gpu)}</b><small>${esc(l.live ? `${l.gpu} · ${l.meta}` : l.meta)}</small></span>
        <span class="sb-bar" aria-hidden="true"><i style="--w:${(l.turbo / max).toFixed(4)}"></i></span>
        <span class="sb-num sb-turbo"><b>${num(l.turbo)}</b><small>tok/s Turbo</small></span>
        <span class="sb-num"><b>${num(l.plain)}</b><small>plain</small></span>
        <span class="sb-num"><b>${l.speedup ? `${num(l.speedup, 2)}x` : '-'}</b><small>speedup</small></span>
        <span class="sb-num"><b>${l.ttft !== null ? Math.round(l.ttft) : '-'}</b><small>TTFT ms</small></span>
      </li>`).join('');
    const pending = !run && hw?.ok ? ` Your ${esc(hw.adapter)} isn't on the board yet.` : '';
    cap.innerHTML = `Ranked by Turbo tok/s on <b>${VIEW_NAME[view]}</b>.${run && run.exact && run.promptId !== view ? ` Your run is on ${esc(run.promptLabel)}.` : pending}`;
  }

  render();
  return {
    hardware(p: Probe): void { hw = p; render(); },
    live(r: LiveRun): void {
      if (!r.exact) return;
      run = r; view = r.promptId; render();
    },
  };
}
