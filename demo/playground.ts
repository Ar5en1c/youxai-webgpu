// SPDX-License-Identifier: Apache-2.0
// The playground: a multi-turn local chat with a live telemetry HUD, and the SHA-256 exactness race
// (plain greedy vs Turbo on the same prompt, token id streams hashed and compared).
import type { DecoderEngine, DecoderMessage } from '../src/decoder';
import { ENGINES, SHOOTOUT_META as M } from './shootout';
import { downloadReceipt } from './card';

export type Probe = { ok: boolean; why: string; webgpu: boolean; f16: boolean | null; adapter: string; vendor: string; arch: string };

const K = 2;
// GPU-resident rounds: B draft/verify/accept rounds per submit, with D batches in flight (the recorded M1 setting).
const GPU_RESIDENT = { gpuResident: 2, gpuResidentDepth: 2 } as const;
const CHAT_MAX_NEW = 512;
const HISTORY_CHARS = 9000; // keeps prompt + reply well inside the 4096 token context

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

function browserName(): string {
  const ua = navigator.userAgent;
  const m = ua.match(/Edg\/(\d+)/) ?? ua.match(/Chrome\/(\d+)/) ?? ua.match(/Firefox\/(\d+)/) ?? ua.match(/Version\/(\d+).*Safari/);
  const name = /Edg\//.test(ua) ? 'Edge' : /Chrome\//.test(ua) ? 'Chrome' : /Firefox\//.test(ua) ? 'Firefox' : /Safari\//.test(ua) ? 'Safari' : 'Browser';
  const os = /Mac OS X/.test(ua) ? 'macOS' : /Windows/.test(ua) ? 'Windows' : /Android/.test(ua) ? 'Android' : /iPhone|iPad/.test(ua) ? 'iOS' : /Linux/.test(ua) ? 'Linux' : '';
  return `${name}${m ? ` ${m[1]}` : ''}${os ? ` · ${os}` : ''}`;
}

type Opts = { onRate: (tokS: number) => void; onBusy: (busy: boolean) => void; theme: () => 'dark' | 'light' };
type Gen = { ids: number[]; text: string; texts: string[]; times: number[]; ttft: number; tps: number; net: number; stop: string; tau: number };

export function mountPlayground(o: Opts) {
  let engine: DecoderEngine | null = null;
  let hw: Probe | null = null;
  let busy = false, stopFlag = false;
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
    $<HTMLButtonElement>('#race').disabled = !engine || b;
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

  function trimmed(): DecoderMessage[] {
    // Drop the oldest turns until the transcript fits the budget; the newest user turn always stays.
    const out = history.slice();
    while (out.length > 1 && out.reduce((s, m) => s + m.content.length, 0) > HISTORY_CHARS) out.splice(0, out.length > 2 ? 2 : 1);
    return out;
  }

  async function ask(text: string): Promise<void> {
    if (!engine || busy || !text.trim()) return;
    history.push({ role: 'user', content: text });
    bubble('user', text);
    msg.value = ''; grow();
    const el = bubble('assistant', ''), body = $('.body', el);
    el.classList.add('streaming');
    stopFlag = false; setBusy(true); hud(null, true);
    const useTurbo = turbo.checked;
    try {
      const g = await generate(trimmed(), CHAT_MAX_NEW, useTurbo, (g) => {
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
  let last: { a: Gen; b: Gen; same: boolean; hash: string } | null = null;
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
    ex.textContent = ''; ex.className = 'exact'; $('#you').hidden = true;
    for (const l of [A, B]) { l.querySelectorAll('dd').forEach((d) => { d.textContent = '-'; }); $('.rl-out', l).textContent = ''; }
    const p = PROMPTS[promptIdx]!;
    const msgs: DecoderMessage[] = [{ role: 'user', content: p.text }];
    stopFlag = false; setBusy(true);
    try {
      const run = (lane: HTMLElement, t: boolean) => generate(msgs, p.max, t, (g) => {
        $('.rl-out', lane).textContent = g.text;
        if (g.ids.length > 1) setStat(lane, 'tps', fmt(g.tps, 1));
        setStat(lane, 'n', String(g.ids.length));
        if (Number.isFinite(g.ttft)) setStat(lane, 'ttft', String(Math.round(g.ttft)));
        o.onRate(g.tps);
      });
      const a = await run(A, false);
      const b = await run(B, true);
      setStat(B, 'speedup', a.tps ? `${fmt(b.tps / a.tps, 2)}x` : '-');
      setStat(B, 'tau', fmt(b.tau, 2));
      const [ha, hb] = await Promise.all([sha256Hex(new Uint32Array(a.ids)), sha256Hex(new Uint32Array(b.ids))]);
      const same = ha === hb && a.ids.length === b.ids.length;
      ex.className = `exact ${same ? 'ok' : 'bad'}`;
      ex.innerHTML = same
        ? `<b>SHA-256 exact match.</b> Both runs produced the same ${a.ids.length} token ids. <code>${ha.slice(0, 16)}...</code>`
        : `<b>Mismatch.</b> The two runs differ (SHA-256 ${ha.slice(0, 12)} vs ${hb.slice(0, 12)}). Please report this with your GPU and browser.`;
      last = { a, b, same, hash: ha };
      showYou();
    } catch (e) {
      ex.className = 'exact bad';
      ex.textContent = `Run failed: ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      o.onRate(0); setBusy(false);
    }
  }
  $('#race').addEventListener('click', () => { void race(); });

  const gpuName = () => {
    const raw = hw?.adapter && hw.adapter !== 'none' ? hw.adapter : 'Your GPU';
    return raw === 'GPU (name hidden)' ? `GPU (${hw?.arch && hw.arch !== '-' ? hw.arch : 'name hidden'})` : raw;
  };
  const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'gpu';
  const m1 = (id: string) => ({ plain: ENGINES.base.perPrompt[id as 'json'], turbo: ENGINES.turbo.perPrompt[id as 'json'] });

  function showYou(): void {
    if (!last) return;
    const { a, b, same } = last, p = PROMPTS[promptIdx]!, ref = m1(p.id);
    const el = $('#you');
    el.innerHTML = `<div class="you-c"><p class="you-k">Your GPU vs Apple M1 · ${esc(p.label)}</p>
        <p class="you-v"><b>${fmt(b.tps, 1)}</b> tok/s Turbo on <span>${esc(gpuName())}</span></p>
        <p class="you-s">${fmt(b.tps / ref.turbo.tokS, 2)}x the M1 Turbo run (${fmt(ref.turbo.tokS, 2)} tok/s) · plain ${fmt(a.tps, 1)} vs ${fmt(ref.plain.tokS, 2)} on M1 · ${same ? 'SHA-256 exact' : 'streams differ'}</p></div>
      <button class="btn-launch sm" type="button" data-dl><span class="bl-main">Download PNG receipt</span><span class="bl-sub">1200x675</span></button>`;
    el.hidden = false;
    $('[data-dl]', el).addEventListener('click', () => {
      void downloadReceipt({
        kind: 'live', prompt: p.label, tokens: b.ids.length, plainTps: a.tps, specTps: b.tps, tau: b.tau,
        gpu: gpuName(), browser: browserName(), exact: same,
        exactLine: same ? `sha256 ${last!.hash.slice(0, 24)}... · ${a.ids.length} token ids identical` : 'the two token streams differ, please report it',
        date: `LIVE · ${today()}`,
        vsM1: `${fmt(b.tps / ref.turbo.tokS, 2)}x the M1 Turbo run (${fmt(ref.turbo.tokS, 2)} tok/s)`,
      }, o.theme(), `youxai-webgpu-receipt-${slug(gpuName())}-${today()}.png`);
    });
  }

  $('#dlRecorded').addEventListener('click', () => {
    const p = PROMPTS[promptIdx]!, ref = m1(p.id);
    void downloadReceipt({
      kind: 'recorded', prompt: p.label, tokens: ref.turbo.tokens, plainTps: ref.plain.tokS, specTps: ref.turbo.tokS, tau: ref.turbo.tau ?? NaN,
      gpu: 'Apple M1 (AC power)', browser: 'Chrome 158 · macOS', exact: true,
      exactLine: `${M.exactMatches}/${M.exactPairs} same-session M1 runs matched plain greedy by SHA-256`,
      date: `WAVE 14E · ${M.date}`, stamp: 'M1 · W14E',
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
    ready(eng: DecoderEngine): void {
      engine = eng;
      msg.disabled = false;
      setBusy(false);
      $('#boot').classList.add('done');
    },
  };
}
