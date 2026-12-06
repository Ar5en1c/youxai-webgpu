// SPDX-License-Identifier: Apache-2.0
// The playground: a multi-turn local chat with a live telemetry HUD, and the SHA-256 exactness race
// (plain greedy vs Turbo on the same prompt, token id streams hashed and compared).
import type { DecoderEngine, DecoderMessage } from '../src/decoder';
import { ENGINES, SHOOTOUT_META as M } from './shootout';
import { downloadReceipt } from './card';
import { issueUrl, shareUrl, rankOf, type LiveRun } from './scoreboard';

export type Probe = { ok: boolean; why: string; hint?: string; webgpu: boolean; f16: boolean | null; adapter: string; vendor: string; arch: string };

const K = 2;
// GPU-resident rounds: B draft/verify/accept rounds per submit, with D batches in flight (the recorded M1 setting).
const GPU_RESIDENT = { gpuResident: 2, gpuResidentDepth: 2 } as const;
const CHAT_MAX_NEW = 512;
const MAX_CONTEXT = 4096; // matches loadDecoder({ maxContext }) in main.ts
const DRAFT_SLACK = 16; // Turbo verifies a few positions past the last accepted token
const PROMPT_BUDGET = MAX_CONTEXT - CHAT_MAX_NEW - DRAFT_SLACK;
// Past this many characters a message can't fit even at the best case of ~4 characters per token, so it's refused before tokenizing.
const HARD_CHARS = PROMPT_BUDGET * 6;

// The shootout prompts, byte for byte, so a race on your GPU compares straight with the M1 receipt.
export const PROMPTS = [
  { id: 'json', label: 'JSON extraction', chip: 'Extract JSON', max: 160, text: 'Extract every person from this text as a JSON array of objects with keys name, role and city. Return only JSON.\n\nAt the harbour meeting, Lena Ortiz (harbour master, Porto) opened the session. Sam Whitaker, a ferry engineer from Bristol, reported on the new engines. Priya Nair, the council treasurer from Kochi, presented the budget, and Tomas Berg (marine biologist, Bergen) closed with the survey results.' },
  { id: 'math', label: 'Math derivation', chip: 'Derive Math', max: 200, text: 'Derive the formula for the sum of the first n odd numbers, then use it to compute the sum of the first 25 odd numbers. Show each step.' },
  { id: 'code', label: 'Code refactor', chip: 'Refactor Code', max: 220, text: 'Refactor this function to use early returns and clearer names. Keep the behavior identical and return only the code.\n\n```ts\nfunction f(u: any) {\n  let r = null;\n  if (u) {\n    if (u.active) {\n      if (u.roles && u.roles.length > 0) {\n        r = u.roles[0];\n      } else {\n        r = "guest";\n      }\n    }\n  }\n  return r;\n}\n```' },
  { id: 'prose', label: 'Technical prose', chip: 'Explain WAL', max: 200, text: 'Explain in two short paragraphs how a write-ahead log lets a database recover after a crash.' },
] as const;

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const fmt = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '-');
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
const today = () => new Date().toISOString().slice(0, 10);

async function sha256Hex(data: BufferSource): Promise<string> {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(h, (b) => b.toString(16).padStart(2, '0')).join('');
}

function agent(): { browser: string; os: string } {
  const ua = navigator.userAgent;
  const m = ua.match(/Edg\/(\d+)/) ?? ua.match(/Chrome\/(\d+)/) ?? ua.match(/Firefox\/(\d+)/) ?? ua.match(/Version\/(\d+).*Safari/);
  const name = /Edg\//.test(ua) ? 'Edge' : /Chrome\//.test(ua) ? 'Chrome' : /Firefox\//.test(ua) ? 'Firefox' : /Safari\//.test(ua) ? 'Safari' : 'Browser';
  const os = /Mac OS X/.test(ua) ? 'macOS' : /Windows/.test(ua) ? 'Windows' : /Android/.test(ua) ? 'Android' : /iPhone|iPad/.test(ua) ? 'iOS' : /Linux/.test(ua) ? 'Linux' : 'Unknown OS';
  return { browser: `${name}${m ? ` ${m[1]}` : ''}`, os };
}
const browserName = () => { const a = agent(); return `${a.browser} · ${a.os}`; };

type Opts = { onRate: (tokS: number) => void; onBusy: (busy: boolean) => void; onVerified: (run: LiveRun) => void; theme: () => 'dark' | 'light' };
type Gen = { ids: number[]; text: string; texts: string[]; times: number[]; ttft: number; tps: number; net: number; stop: string; tau: number };

export function mountPlayground(o: Opts) {
  let engine: DecoderEngine | null = null;
  let meta = { modelId: '', drafterSha: '' };
  let hw: Probe | null = null;
  let busy = false, stopFlag = false, racing = false;
  const history: DecoderMessage[] = [];
  const thread = $('#thread'), msg = $<HTMLTextAreaElement>('#msg'), send = $<HTMLButtonElement>('#send');
  const turbo = $<HTMLInputElement>('#turbo'), gres = $<HTMLInputElement>('#gres');

  // ----------------------------------------------------------------------------- tabs
  const tabs = $('#pgTabs');
  const tab = (t: 'chat' | 'race') => {
    tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === t)));
    $('#paneChat').hidden = t !== 'chat'; $('#paneRace').hidden = t !== 'race';
    $('#console').dataset.tab = t;
  };
  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => tab(b.dataset.tab as 'chat' | 'race')));

  // --------------------------------------------------------------------------- shared
  // Count network requests the page starts while a reply is generating: the "cloud calls" readout.
  const resources = () => performance.getEntriesByType('resource').length;

  async function generate(messages: DecoderMessage[], max: number, useTurbo: boolean, onTok: (g: Gen) => void): Promise<Gen> {
    const eng = engine!;
    const opts = useTurbo ? { draft: K, drafter: 'eagle' as const, ...(gres.checked ? GPU_RESIDENT : {}) } : { draft: 0 };
    eng.lastEagleStats = null;
    const g: Gen = { ids: [], text: '', texts: [], times: [], ttft: NaN, tps: 0, net: 0, stop: '', tau: NaN };
    const r0 = resources();
    const t0 = performance.now();
    for await (const ch of eng.generate(messages, { maxNewTokens: max, ...opts })) {
      const t = performance.now() - t0;
      if (!g.ids.length) g.ttft = t;
      g.times.push(t); g.ids.push(ch.token); g.text = ch.text; g.texts.push(ch.text);
      const n = g.ids.length;
      if (n > 1) g.tps = ((n - 1) / (t - g.times[0]!)) * 1000;
      g.net = resources() - r0;
      onTok(g);
      if (stopFlag) break;
    }
    const st = eng.lastEagleStats as DecoderEngine['lastEagleStats']; // set by the generator above
    if (st && st.passes) g.tau = st.tokens / st.passes;
    g.stop = eng.lastStopReason ?? '';
    g.net = resources() - r0;
    return g;
  }

  function setBusy(b: boolean): void {
    busy = b; o.onBusy(b);
    send.classList.toggle('stop', b);
    send.setAttribute('aria-label', b ? 'Stop' : 'Send');
    send.innerHTML = b ? '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="4" y="4" width="8" height="8" rx="1.5"/></svg>'
      : '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 13V3M3.5 7.5 8 3l4.5 4.5"/></svg>';
    send.disabled = !engine || (!b && !msg.value.trim());
    // During a race the race button turns into its Stop button.
    const rb = $<HTMLButtonElement>('#race');
    rb.disabled = !engine || (b && !racing);
    rb.classList.toggle('stop', b && racing);
    $('.bl-main', rb).textContent = b && racing ? 'Stop race' : 'Start race';
    $('#starters').querySelectorAll<HTMLButtonElement>('button').forEach((x) => { x.disabled = !engine || b; });
  }

  // ----------------------------------------------------------------------------- chat
  $('#starters').innerHTML = PROMPTS.map((p, i) => `<button type="button" class="starter" data-i="${i}" disabled>${p.chip}</button>`).join('');
  $('#starters').querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => {
    if (busy || !engine) return;
    void ask(PROMPTS[Number(b.dataset.i)]!.text);
  }));

  const hud = (g: Gen | null, live: boolean) => {
    $('#hudTps').textContent = g && g.ids.length > 1 ? fmt(g.tps, 1) : '-';
    $('#hudTtft').textContent = g && Number.isFinite(g.ttft) ? String(Math.round(g.ttft)) : '-';
    $('#hudN').textContent = g ? String(g.ids.length) : '-';
    $('#hudNet').textContent = g ? String(g.net) : '0';
    $('#hud').classList.toggle('live', live);
  };

  function bubble(role: 'user' | 'assistant', text: string): HTMLElement {
    $('#empty').hidden = true;
    const el = document.createElement('div');
    el.className = `msg ${role}`;
    el.innerHTML = role === 'user' ? '<div class="body"></div>' : '<div class="who">Qwen3.5-2B · local</div><div class="body"></div><div class="meta"></div>';
    $('.body', el).textContent = text;
    thread.append(el);
    thread.scrollTop = thread.scrollHeight;
    return el;
  }

  /** Token-aware trim: drop the oldest turns until the rendered prompt plus the reply fits the context. Null if the newest turn alone doesn't. */
  function trimmed(): { msgs: DecoderMessage[] } | { tooLong: number } {
    const newest = history[history.length - 1]!;
    if (newest.content.length > HARD_CHARS) return { tooLong: NaN };
    const out = history.slice();
    for (;;) {
      const n = engine!.encodePrompt(out).length;
      if (n <= PROMPT_BUDGET) return { msgs: out };
      if (out.length === 1) return { tooLong: n };
      out.splice(0, out.length > 2 ? 2 : 1);
    }
  }

  async function ask(text: string): Promise<void> {
    if (!engine || busy || !text.trim()) return;
    history.push({ role: 'user', content: text });
    const fit = trimmed();
    if ('tooLong' in fit) {
      // Leave the draft in the box so it can be cut down, and say how far over it is.
      history.pop();
      const over = Number.isFinite(fit.tooLong) ? `about ${fit.tooLong.toLocaleString()} tokens` : `${text.length.toLocaleString()} characters`;
      const el = bubble('assistant', `That message is ${over}. The model in this tab holds ${MAX_CONTEXT.toLocaleString()} tokens, `
        + `${CHAT_MAX_NEW} of them kept for the reply, so a message can be up to about ${PROMPT_BUDGET.toLocaleString()} tokens. `
        + 'That\'s roughly 10,000 characters of English, and fewer for Chinese, Japanese or Korean text. Shorten it and send again.');
      el.classList.add('note');
      $('.meta', el).textContent = 'Nothing was sent to the GPU.';
      return;
    }
    bubble('user', text);
    msg.value = ''; grow();
    const el = bubble('assistant', ''), body = $('.body', el);
    el.classList.add('streaming');
    stopFlag = false; setBusy(true); hud(null, true);
    const useTurbo = turbo.checked;
    try {
      const g = await generate(fit.msgs, CHAT_MAX_NEW, useTurbo, (g) => {
        body.textContent = g.text;
        hud(g, true); o.onRate(g.tps);
        const near = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
        if (near) thread.scrollTop = thread.scrollHeight;
      });
      history.push({ role: 'assistant', content: g.text });
      const mode = useTurbo ? `Turbo${gres.checked ? ' · GPU-resident' : ''}${Number.isFinite(g.tau) ? ` · tau ${fmt(g.tau, 2)}` : ''}` : 'Plain greedy';
      $('.meta', el).textContent = `${fmt(g.tps, 1)} tok/s · TTFT ${Math.round(g.ttft)} ms · ${g.ids.length} tokens · ${mode} · ${g.net} network calls${stopFlag ? ' · stopped' : g.stop === 'length' ? ' · hit the token limit' : ''}`;
      hud(g, false);
    } catch (e) {
      history.pop();
      el.classList.add('err');
      body.textContent = `Generation failed: ${e instanceof Error ? e.message : String(e)}`;
      hud(null, false);
    } finally {
      el.classList.remove('streaming');
      o.onRate(0); setBusy(false);
      msg.focus({ preventScroll: true });
    }
  }

  const grow = () => { msg.style.height = 'auto'; msg.style.height = `${Math.min(180, msg.scrollHeight)}px`; send.disabled = !engine || (!busy && !msg.value.trim()); };
  msg.addEventListener('input', grow);
  msg.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) void ask(msg.value); }
  });
  $('#composer').addEventListener('submit', (e) => {
    e.preventDefault();
    if (busy) { stopFlag = true; return; }
    void ask(msg.value);
  });
  $('#newChat').addEventListener('click', () => {
    if (busy) return;
    history.length = 0;
    thread.querySelectorAll('.msg').forEach((m) => m.remove());
    $('#empty').hidden = false; hud(null, false);
  });
  gres.disabled = !turbo.checked;
  turbo.addEventListener('change', () => { gres.disabled = !turbo.checked; });

  // ----------------------------------------------------------------------------- race
  let promptIdx = 1;
  let last: { a: Gen; b: Gen; same: boolean; hash: string; run: LiveRun } | null = null;
  const rp = $('#racePrompts');
  rp.innerHTML = PROMPTS.map((p, i) => `<button class="chip" type="button" role="radio" aria-checked="${i === promptIdx}" data-i="${i}">${p.label}</button>`).join('');
  rp.querySelectorAll<HTMLButtonElement>('.chip').forEach((b) => b.addEventListener('click', () => {
    promptIdx = Number(b.dataset.i);
    rp.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-checked', String(c === b)));
  }));
  const setStat = (lane: HTMLElement, k: string, v: string) => { const el = lane.querySelector<HTMLElement>(`[data-k="${k}"]`); if (el) el.textContent = v; };

  async function race(): Promise<void> {
    if (!engine || busy) return;
    const A = $('#laneA'), B = $('#laneB'), ex = $('#exact');
    last = null;
    ex.textContent = ''; ex.className = 'exact'; $('#you').hidden = true;
    for (const l of [A, B]) { l.querySelectorAll('dd').forEach((d) => { d.textContent = '-'; }); $('.rl-out', l).textContent = ''; }
    const p = PROMPTS[promptIdx]!;
    const msgs: DecoderMessage[] = [{ role: 'user', content: p.text }];
    stopFlag = false; racing = true; setBusy(true);
    const resident = gres.checked;
    try {
      const run = (lane: HTMLElement, t: boolean) => generate(msgs, p.max, t, (g) => {
        $('.rl-out', lane).textContent = g.text;
        if (g.ids.length > 1) setStat(lane, 'tps', fmt(g.tps, 1));
        setStat(lane, 'n', String(g.ids.length));
        if (Number.isFinite(g.ttft)) setStat(lane, 'ttft', String(Math.round(g.ttft)));
        o.onRate(g.tps);
      });
      const a = await run(A, false);
      if (stopFlag) { stopped(); return; }
      const b = await run(B, true);
      // A stopped stream is shorter than the full answer, so comparing hashes would cry wolf.
      if (stopFlag) { stopped(); return; }
      setStat(B, 'speedup', a.tps ? `${fmt(b.tps / a.tps, 2)}x` : '-');
      setStat(B, 'tau', fmt(b.tau, 2));
      const [ha, hb] = await Promise.all([sha256Hex(new Uint32Array(a.ids)), sha256Hex(new Uint32Array(b.ids))]);
      const same = ha === hb && a.ids.length === b.ids.length;
      ex.className = `exact ${same ? 'ok' : 'bad'}`;
      ex.innerHTML = same
        ? `<b>SHA-256 exact match.</b> Both runs produced the same ${a.ids.length} token ids. <code>${ha.slice(0, 16)}...</code>`
        : `<b>Mismatch.</b> The two runs differ (SHA-256 ${ha.slice(0, 12)} vs ${hb.slice(0, 12)}). Please report this with your GPU and browser.`;
      const ag = agent();
      const runInfo: LiveRun = {
        gpu: gpuName(), vendor: hw?.vendor ?? '', arch: hw?.arch ?? '-', os: ag.os, browser: ag.browser,
        promptId: p.id, promptLabel: p.label, plainToks: a.tps, turboToks: b.tps, speedup: a.tps ? b.tps / a.tps : NaN,
        ttftMs: b.ttft, tau: b.tau, tokens: b.ids.length, gpuResident: resident,
        modelId: meta.modelId, drafterSha256: meta.drafterSha, outputSha256: ha, exact: same, date: today(),
      };
      last = { a, b, same, hash: ha, run: runInfo };
      if (same) o.onVerified(runInfo);
      showYou();
    } catch (e) {
      ex.className = 'exact bad';
      ex.textContent = `Run failed: ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      racing = false;
      o.onRate(0); setBusy(false);
    }

    function stopped(): void {
      ex.className = 'exact stopped';
      ex.innerHTML = '<b>Race stopped by user.</b> Nothing was compared. Start the race again to get a SHA-256 verdict.';
    }
  }
  $('#race').addEventListener('click', () => {
    if (racing) { stopFlag = true; return; }
    void race();
  });

  const gpuName = () => {
    const raw = hw?.adapter && hw.adapter !== 'none' ? hw.adapter : 'Your GPU';
    return raw === 'GPU (name hidden)' ? `GPU (${hw?.arch && hw.arch !== '-' ? hw.arch : 'name hidden'})` : raw;
  };
  const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'gpu';
  const m1 = (id: string) => ({ plain: ENGINES.base.perPrompt[id as 'json'], turbo: ENGINES.turbo.perPrompt[id as 'json'] });

  function showYou(): void {
    if (!last) return;
    const { a, b, same, run } = last, p = PROMPTS[promptIdx]!;
    const el = $('#you');
    const rk = same ? rankOf(run) : null;
    el.innerHTML = `<div class="you-c"><p class="you-k">Your GPU · ${esc(p.label)}${rk ? ` · rank ${rk.rank} of ${rk.of} on the scoreboard` : ''}</p>
        <p class="you-v"><b>${fmt(b.tps, 1)}</b> tok/s Turbo on <span>${esc(gpuName())}</span></p>
        <p class="you-s">plain ${fmt(a.tps, 1)} tok/s · ${a.tps ? `${fmt(b.tps / a.tps, 2)}x speedup` : '-'} · TTFT ${Math.round(b.ttft)} ms · tau ${fmt(b.tau, 2)} · ${same ? 'SHA-256 exact' : 'streams differ'}</p></div>
      <div class="you-act">
        <button class="btn-launch sm" type="button" data-dl><span class="bl-main">Download PNG receipt</span><span class="bl-sub">1200x675</span></button>
        <a class="btn-ghost" data-submit target="_blank" rel="noopener"${same ? ` href="${esc(issueUrl(run))}"` : ' aria-disabled="true"'}>Submit to Scoreboard</a>
        <a class="btn-ghost" data-share target="_blank" rel="noopener"${same ? ` href="${esc(shareUrl(run))}"` : ' aria-disabled="true"'}>Share on X</a>
      </div>
      ${same ? '<p class="you-tip">Attach the PNG receipt to your post or issue. The issue already carries the token hash that proves the run.</p>' : ''}`;
    if (!same) el.querySelectorAll<HTMLAnchorElement>('[aria-disabled]').forEach((x) => { x.tabIndex = -1; x.title = 'Needs a SHA-256 exact match'; });
    el.hidden = false;
    $('[data-dl]', el).addEventListener('click', () => {
      const rkLine = rk ? `rank ${rk.rank} of ${rk.of} on ${p.label}` : undefined;
      void downloadReceipt({
        kind: 'live', prompt: p.label, tokens: b.ids.length, plainTps: a.tps, specTps: b.tps, tau: b.tau,
        gpu: gpuName(), browser: browserName(), exact: same,
        exactLine: same ? `sha256 ${last!.hash.slice(0, 24)}... · ${a.ids.length} token ids identical` : 'the two token streams differ, please report it',
        date: `LIVE · ${today()}`,
        board: rkLine,
      }, o.theme(), `youxai-webgpu-receipt-${slug(gpuName())}-${today()}.png`);
    });
  }

  $('#dlRecorded').addEventListener('click', () => {
    const p = PROMPTS[promptIdx]!, ref = m1(p.id);
    void downloadReceipt({
      kind: 'recorded', prompt: p.label, tokens: ref.turbo.tokens, plainTps: ref.plain.tokS, specTps: ref.turbo.tokS, tau: ref.turbo.tau ?? NaN,
      gpu: 'Apple M1 (AC power)', browser: 'Chrome 158 · macOS', exact: true,
      exactLine: `${M.exactMatches}/${M.exactPairs} same-session M1 runs matched plain greedy by SHA-256`,
      date: `LANE 17A · ${M.date}`, stamp: 'M1 · L17A',
    }, o.theme(), `youxai-webgpu-receipt-m1-${p.id}.png`);
  });

  return {
    tab,
    focus: () => msg.focus({ preventScroll: true }),
    hardware(p: Probe): void {
      hw = p;
      // GPU-resident rounds start off on NVIDIA until the pending fix for that path ships; the toggle still works.
      if (/nvidia/i.test(`${p.vendor} ${p.adapter}`)) {
        gres.checked = false;
        const n = $('#hudNote'); n.hidden = false;
        n.textContent = 'GPU-resident rounds start off on NVIDIA while a fix for that path is pending. Turn it on to compare.';
      }
    },
    ready(eng: DecoderEngine, m: { modelId: string; drafterSha: string }): void {
      engine = eng; meta = m;
      msg.disabled = false;
      setBusy(false);
      $('#boot').classList.add('done');
    },
  };
}
