// SPDX-License-Identifier: Apache-2.0
// The console, shown once the engine is ready: a multi-turn local chat with a live matrix readout and token tape in
// the header, and the Verify flow (plain decoding, then Turbo, then both token streams hashed with SHA-256 and drawn
// as 16x16 plates that merge when they match). The four shootout prompts stay one click away in chat: as cards on
// an empty thread, then as a pill strip over the composer. Verify is three step cards that light up in turn, with
// the live speedup on the Turbo card. A verified race ends in a green proof line and the share sheet.
import type { DecoderEngine, DecoderMessage } from '../src/decoder';
import { ENGINES, SHOOTOUT_META as M } from './shootout';
import { cardName, drawCard, type CardData } from './card';
import { issueUrl, payloadOf, type LiveRun } from './scoreboard';
import { mountShareSheet, verifiedText } from './share';
import { gpuLabel } from './gpuName';
import { mountReadout, readoutText, fitCanvas, token, redrawOn } from './matrix';
import { drawTape } from './tape';
import { drawPlate, diffBits } from './plate';
import { agent, type HW } from './hardware';
import { num } from './facts';
import { MODEL_CONFIG, type DrafterKind } from './model';

const K = MODEL_CONFIG.K;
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
  { id: 'json', label: 'JSON extraction', chip: 'JSON', max: 160, text: 'Extract every person from this text as a JSON array of objects with keys name, role and city. Return only JSON.\n\nAt the harbour meeting, Lena Ortiz (harbour master, Porto) opened the session. Sam Whitaker, a ferry engineer from Bristol, reported on the new engines. Priya Nair, the council treasurer from Kochi, presented the budget, and Tomas Berg (marine biologist, Bergen) closed with the survey results.' },
  { id: 'math', label: 'Math derivation', chip: 'Math', max: 200, text: 'Derive the formula for the sum of the first n odd numbers, then use it to compute the sum of the first 25 odd numbers. Show each step.' },
  { id: 'code', label: 'Code refactor', chip: 'Code', max: 220, text: 'Refactor this function to use early returns and clearer names. Keep the behavior identical and return only the code.\n\n```ts\nfunction f(u: any) {\n  let r = null;\n  if (u) {\n    if (u.active) {\n      if (u.roles && u.roles.length > 0) {\n        r = u.roles[0];\n      } else {\n        r = "guest";\n      }\n    }\n  }\n  return r;\n}\n```' },
  { id: 'prose', label: 'Technical prose', chip: 'Prose', max: 200, text: 'Explain in two short paragraphs how a write-ahead log lets a database recover after a crash.' },
] as const;

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const today = () => new Date().toISOString().slice(0, 10);

async function sha256Hex(data: BufferSource): Promise<string> {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(h, (b) => b.toString(16).padStart(2, '0')).join('');
}

type Opts = { onBusy: (busy: boolean) => void; onVerified: (run: LiveRun) => void; onDeviceLost?: (reason: string) => void; theme: () => 'dark' | 'light' };
type Gen = { ids: number[]; text: string; times: number[]; ttft: number; tps: number; net: number; stop: string; tau: number };

export function mountPlayground(o: Opts) {
  let engine: DecoderEngine | null = null;
  let meta: { modelId: string; drafterSha: string; drafterKind: DrafterKind } = { modelId: '', drafterSha: '', drafterKind: 'mtp' };
  let hw: HW | null = null;
  let busy = false, stopFlag = false, racing = false, replies = 0;
  const history: DecoderMessage[] = [];
  const thread = $('#thread'), msg = $<HTMLTextAreaElement>('#msg'), send = $<HTMLButtonElement>('#send');
  const turbo = $<HTMLInputElement>('#turbo'), gres = $<HTMLInputElement>('#gres');
  const readout = mountReadout($<HTMLCanvasElement>('#conReadout'), { cols: 23, label: (t) => `${t || 'idle'} tokens per second` });

  // ----------------------------------------------------------------------------- header tape
  const tapeCv = $<HTMLCanvasElement>('#conTape');
  let tapeTimes: number[] = [], tapeLive = false;
  const drawConTape = () => {
    const { w, h, c } = fitCanvas(tapeCv);
    c.clearRect(0, 0, w, h);
    const last = tapeTimes[tapeTimes.length - 1] ?? 0;
    drawTape(c, tapeTimes, 0, 0, { width: w, height: h, tMax: Math.max(2000, last * 1.1), ink: token(tapeLive ? '--signal' : '--ink-2'), lane: token('--well'), playhead: tapeLive ? last : undefined, head: token('--signal') });
  };
  redrawOn(tapeCv, drawConTape);

  // ----------------------------------------------------------------------------- tabs
  const tabs = $('#pgTabs');
  const tab = (t: 'chat' | 'race') => {
    tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === t)));
    $('#paneChat').hidden = t !== 'chat'; $('#paneRace').hidden = t !== 'race';
    $('#console').dataset.tab = t;
    if (t === 'race') redrawLanes();
  };
  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => tab(b.dataset.tab as 'chat' | 'race')));

  // Count network requests the page starts while a reply is generating.
  const resources = () => performance.getEntriesByType('resource').length;

  async function generate(messages: DecoderMessage[], max: number, useTurbo: boolean, onTok: (g: Gen) => void): Promise<Gen> {
    const eng = engine!;
    // The native MTP head always runs GPU-resident (its rounds live on the GPU); EAGL1 follows the toggle.
    const mtp = meta.drafterKind === 'mtp';
    const opts = !useTurbo ? { draft: 0 } : mtp ? { draft: K, drafter: 'mtp' as const, ...GPU_RESIDENT }
      : { draft: K, drafter: 'eagle' as const, ...(gres.checked ? GPU_RESIDENT : {}) };
    eng.lastEagleStats = null;
    const g: Gen = { ids: [], text: '', times: [], ttft: NaN, tps: 0, net: 0, stop: '', tau: NaN };
    const r0 = resources();
    const t0 = performance.now();
    let shown = 0;
    tapeTimes = g.times; tapeLive = true;
    for await (const ch of eng.generate(messages, { maxNewTokens: max, ...opts })) {
      const t = performance.now() - t0;
      if (!g.ids.length) g.ttft = t;
      g.times.push(t); g.ids.push(ch.token); g.text = ch.text;
      const n = g.ids.length;
      if (n > 1) g.tps = ((n - 1) / (t - g.times[0]!)) * 1000;
      g.net = resources() - r0;
      onTok(g);
      // Header readout and tape, at most 8 times a second.
      if (t - shown > 125) { shown = t; if (n > 1) readout.set(readoutText(g.tps), 'signal', 'fill'); drawConTape(); }
      if (stopFlag) break;
    }
    const st = eng.lastEagleStats as DecoderEngine['lastEagleStats'];
    if (st && st.passes) g.tau = st.tokens / st.passes;
    g.stop = eng.lastStopReason ?? '';
    g.net = resources() - r0;
    tapeLive = false;
    if (g.ids.length > 1) readout.set(readoutText(g.tps), 'signal', 'fill');
    drawConTape();
    return g;
  }

  function setBusy(b: boolean): void {
    busy = b; o.onBusy(b);
    send.classList.toggle('stop', b);
    send.setAttribute('aria-label', b ? 'Stop' : 'Send');
    send.innerHTML = b ? '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="4" y="4" width="8" height="8" rx="1.5"/></svg>'
      : '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 13V3M3.5 7.5 8 3l4.5 4.5"/></svg>';
    send.disabled = !engine || (!b && !msg.value.trim());
    const rb = $<HTMLButtonElement>('#race');
    rb.disabled = !engine || (b && !racing);
    rb.classList.toggle('stop', b && racing);
    $('.key-l', rb).textContent = b && racing ? 'Stop' : 'Start race';
    document.querySelectorAll<HTMLButtonElement>('#starters button, #quickPills button').forEach((x) => { x.disabled = !engine || b; });
  }

  // ----------------------------------------------------------------------------- chat
  $('#starters').innerHTML = PROMPTS.map((p, i) => `<button type="button" class="starter" data-i="${i}"><b>${p.label}</b><span>${p.text.split('\n')[0]}</span></button>`).join('');
  // The same four prompts as pills over the composer, shown once the thread has a message and the cards are gone.
  $('#quickPills').innerHTML = PROMPTS.map((p, i) => `<button type="button" class="pill-btn" data-i="${i}" title="${p.label}">${p.chip}</button>`).join('');
  document.querySelectorAll<HTMLButtonElement>('#starters button, #quickPills button').forEach((b) => b.addEventListener('click', () => {
    if (busy || !engine) return;
    void ask(PROMPTS[Number(b.dataset.i)]!.text);
  }));

  const hud = (g: Gen | null) => {
    $('#hudTtft').textContent = g && Number.isFinite(g.ttft) ? `${Math.round(g.ttft)} ms` : '';
    $('#hudN').textContent = g ? String(g.ids.length) : '';
    $('#hudNet').textContent = g ? String(g.net) : '0';
  };

  function bubble(role: 'user' | 'assistant', text: string): HTMLElement {
    $('#empty').hidden = true; $('#quick').hidden = false;
    const el = document.createElement('div');
    el.className = `msg ${role}`;
    el.innerHTML = role === 'user' ? '<div class="body"></div>' : '<div class="who">Qwen3.5-2B, local</div><div class="body"></div><div class="meta"></div>';
    $('.body', el).textContent = text;
    thread.append(el);
    thread.scrollTop = thread.scrollHeight;
    return el;
  }

  /** Token-aware trim: drop the oldest turns until the rendered prompt plus the reply fits the context. */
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
    stopFlag = false; setBusy(true); hud(null);
    const useTurbo = turbo.checked;
    try {
      const g = await generate(fit.msgs, CHAT_MAX_NEW, useTurbo, (g) => {
        body.textContent = g.text;
        hud(g);
        const near = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
        if (near) thread.scrollTop = thread.scrollHeight;
      });
      history.push({ role: 'assistant', content: g.text });
      const mode = useTurbo ? `Turbo, ${meta.drafterKind === 'mtp' ? 'native MTP' : 'EAGL1'}${meta.drafterKind === 'mtp' || gres.checked ? ', GPU-resident' : ''}` : 'plain decoding';
      $('.meta', el).textContent = `${num(g.tps)} tok/s, first token ${Math.round(g.ttft)} ms, ${g.ids.length} tokens, ${mode}, ${g.net} network requests${stopFlag ? ', stopped' : g.stop === 'length' ? ', hit the token limit' : ''}`;
      hud(g);
      replies++;
      if (replies === 1) $('#nudge').hidden = false;
    } catch (e) {
      history.pop();
      const lostReason = engine?.deviceErrors().lostReason;
      if (lostReason) { o.onDeviceLost?.(lostReason); return; }
      el.classList.add('err');
      body.textContent = `Generation failed: ${e instanceof Error ? e.message : String(e)}`;
      hud(null);
    } finally {
      el.classList.remove('streaming');
      setBusy(false);
      if (engine) msg.focus({ preventScroll: true });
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
    $('#empty').hidden = false; $('#quick').hidden = true; hud(null);
  });
  const syncGres = () => {
    const mtp = meta.drafterKind === 'mtp';
    if (mtp) gres.checked = true;
    gres.disabled = !turbo.checked || mtp;
    gres.closest('label')?.setAttribute('title', mtp ? 'The native MTP head always runs GPU-resident.' : 'Run draft, verify and accept rounds on the GPU.');
  };
  syncGres();
  turbo.addEventListener('change', syncGres);

  // ----------------------------------------------------------------------------- verify
  let promptIdx = 1;
  let lanes: { a: number[]; b: number[] } = { a: [], b: [] };
  let plates: { a: string; b: string; bad: number[] } | null = null;
  const rp = $('#racePrompts');
  rp.innerHTML = PROMPTS.map((p, i) => `<button class="chip" type="button" role="radio" aria-checked="${i === promptIdx}" data-i="${i}">${p.label}</button>`).join('');
  rp.querySelectorAll<HTMLButtonElement>('.chip').forEach((b) => b.addEventListener('click', () => {
    if (busy) return;
    promptIdx = Number(b.dataset.i);
    rp.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-checked', String(c === b)));
  }));
  const A = $('#laneA'), B = $('#laneB'), C = $('#laneC');
  const setLane = (lane: HTMLElement, tps: string, metaText: string) => {
    $('[data-k="tps"]', lane).textContent = tps; $('[data-k="unit"]', lane).textContent = tps ? 'tok/s' : ''; $('[data-k="meta"]', lane).textContent = metaText;
  };
  // Each step card is idle, running, done, ok or bad; the stylesheet lights the active one.
  const step = (lane: HTMLElement, s: 'idle' | 'run' | 'done' | 'ok' | 'bad') => { lane.dataset.s = s; };
  const speedup = (x: number | null) => {
    const el = $('[data-k="x"]', B);
    el.hidden = x === null || !Number.isFinite(x);
    if (!el.hidden) el.textContent = `${num(x, 2)}x`;
  };
  const CMP_IDLE = 'Both token streams are hashed here.';

  // Both tapes share one time axis, so Turbo is visibly shorter.
  function redrawLanes(): void {
    const tMax = Math.max(1000, lanes.a[lanes.a.length - 1] ?? 0, lanes.b[lanes.b.length - 1] ?? 0);
    for (const [el, times, ink] of [[A, lanes.a, '--ink'], [B, lanes.b, '--signal']] as const) {
      const cv = $<HTMLCanvasElement>('canvas', el);
      if (!cv.getBoundingClientRect().width) continue;
      const { w, h, c } = fitCanvas(cv);
      c.clearRect(0, 0, w, h);
      drawTape(c, times, 0, 0, { width: w, height: h, tMax, ink: token(ink), lane: token('--well') });
    }
    drawPlates(16);
  }
  function drawPlates(rows: number): void {
    for (const [id, hex] of [['#plateA', plates?.a ?? ''], ['#plateB', plates?.b ?? '']] as const) {
      const cv = $<HTMLCanvasElement>(id);
      if (!cv.getBoundingClientRect().width) continue;
      const { w, c } = fitCanvas(cv);
      c.clearRect(0, 0, w, w);
      const inner = w - 6;
      drawPlate(c, hex || '0'.repeat(64), 0, 0, { pitch: inner / 16, on: token('--ink'), off: token('--cell-off'), rows: hex ? rows : 0, bad: plates && plates.bad.length ? new Set(plates.bad) : undefined, badInk: token('--bad') });
    }
  }
  redrawOn($('#paneRace'), redrawLanes);

  async function race(): Promise<void> {
    if (!engine || busy) return;
    const ex = $('#exact'), share = $('#raceShare'), pl = $('.plates');
    ex.textContent = ''; ex.className = 'exact'; share.innerHTML = '';
    pl.classList.remove('merged', 'apart'); plates = null; lanes = { a: [], b: [] };
    $('#raceOut').textContent = ''; $('#raceOutB').textContent = ''; $('#bothOut').hidden = true;
    setLane(A, '', ''); setLane(B, '', ''); speedup(null);
    step(A, 'run'); step(B, 'idle'); step(C, 'idle');
    $('#cmpNote').textContent = CMP_IDLE;
    redrawLanes();
    const p = PROMPTS[promptIdx]!;
    const msgs: DecoderMessage[] = [{ role: 'user', content: p.text }];
    stopFlag = false; racing = true; setBusy(true);
    const resident = meta.drafterKind === 'mtp' || gres.checked;
    let lastDraw = 0;
    try {
      const run = (lane: HTMLElement, t: boolean, key: 'a' | 'b') => generate(msgs, p.max, t, (g) => {
        lanes[key] = g.times;
        if (key === 'a') $('#raceOut').textContent = g.text;
        const now = performance.now();
        if (now - lastDraw > 125) {
          lastDraw = now;
          setLane(lane, g.ids.length > 1 ? num(g.tps) : '', `${g.ids.length} tokens`);
          if (key === 'b' && plainTps && g.ids.length > 8) speedup(g.tps / plainTps);
          redrawLanes();
        }
      });
      let plainTps = 0;
      const a = await run(A, false, 'a');
      if (stopFlag) { stopped(); return; }
      plainTps = a.tps;
      const aEnd = a.times.length ? a.times[a.times.length - 1]! : 0;
      setLane(A, num(a.tps), `${a.ids.length} tokens in ${num(aEnd / 1000, 1)} s`);
      step(A, 'done'); step(B, 'run');
      const b = await run(B, true, 'b');
      if (stopFlag) { stopped(); return; }
      const bEnd = b.times.length ? b.times[b.times.length - 1]! : 0;
      setLane(B, num(b.tps), `${b.ids.length} tokens in ${num(bEnd / 1000, 1)} s`);
      speedup(a.tps ? b.tps / a.tps : null);
      step(B, 'done'); step(C, 'run');
      $('#cmpNote').textContent = 'Hashing both token streams...';
      $('#raceOutB').textContent = b.text; $('#bothOut').hidden = false;
      redrawLanes();
      const [ha, hb] = await Promise.all([sha256Hex(new Uint32Array(a.ids)), sha256Hex(new Uint32Array(b.ids))]);
      const same = ha === hb && a.ids.length === b.ids.length;
      plates = { a: ha, b: hb, bad: same ? [] : diffBits(ha, hb) };
      // Fill the plates row by row, then merge or stay apart.
      const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (reduce) drawPlates(16);
      else for (let r = 1; r <= 16; r++) { drawPlates(r); await new Promise((res) => setTimeout(res, 30)); }
      pl.classList.add(same ? 'merged' : 'apart');
      step(C, same ? 'ok' : 'bad');
      $('#cmpNote').textContent = same ? `Identical, bit for bit: ${ha.slice(0, 8)}` : `${diffBits(ha, hb).length} of 256 bits differ`;
      ex.className = `exact ${same ? 'ok' : 'bad'}`;
      ex.innerHTML = same
        ? `<span class="ex-mark" aria-hidden="true"><svg viewBox="0 0 16 16"><path d="M3.5 8.5 6.5 11.5 12.5 4.5"/></svg></span><span class="ex-t"><b>Same SHA-256</b><span>Turbo produced the same ${a.ids.length} tokens as plain decoding, at ${num(a.tps ? b.tps / a.tps : NaN, 2)}x the speed.</span></span><code>${ha.slice(0, 16)}</code>`
        : '<span class="ex-t"><b>The hashes differ</b><span>Please report this with your GPU and browser.</span></span>';
      const ag = agent();
      const runInfo: LiveRun = {
        gpu: gpuName(), vendor: hw?.vendor ?? '', arch: hw?.arch ?? '', os: ag.os, browser: ag.browser,
        promptId: p.id, promptLabel: p.label, plainToks: a.tps, turboToks: b.tps, speedup: a.tps ? b.tps / a.tps : NaN,
        ttftMs: b.ttft, tau: b.tau, tokens: b.ids.length, gpuResident: resident,
        modelId: meta.modelId, drafterSha256: meta.drafterSha, outputSha256: ha, exact: same, date: today(),
        plainTimes: a.times, turboTimes: b.times,
      };
      if (same) {
        o.onVerified(runInfo);
        mountShareSheet(share, (gpu) => {
          const named: LiveRun = { ...runInfo, gpu, adapter: hw?.adapterOk ? hw.name : undefined };
          const card: CardData = { kind: 'verified', gpu, browser: ag.browser, os: ag.os, prompt: `${p.chip} prompt`, tokens: b.ids.length,
            plainTps: a.tps, turboTps: b.tps, plainTimes: a.times, turboTimes: b.times, sha256: ha, date: runInfo.date, drafter: meta.drafterKind === 'mtp' ? 'native MTP' : 'EAGL1' };
          return { card, text: verifiedText(b.tps, ag.browser, gpu), json: payloadOf(named), issue: issueUrl(named) };
        });
      }
    } catch (e) {
      const lostReason = engine?.deviceErrors().lostReason;
      if (lostReason) { o.onDeviceLost?.(lostReason); return; }
      ex.className = 'exact bad';
      ex.textContent = `Run failed: ${e instanceof Error ? e.message : String(e)}`;
      for (const l of [A, B, C]) if (l.dataset.s === 'run') step(l, 'idle');
    } finally {
      racing = false;
      setBusy(false);
    }

    function stopped(): void {
      ex.className = 'exact stopped';
      ex.textContent = 'Stopped. Nothing was compared.';
      for (const l of [A, B, C]) if (l.dataset.s === 'run') step(l, 'idle');
      speedup(null);
    }
  }
  $('#race').addEventListener('click', () => {
    if (racing) { stopFlag = true; return; }
    void race();
  });

  const gpuName = () => (hw?.adapterOk ? gpuLabel() : 'Your GPU');

  $('#dlRecorded').addEventListener('click', async () => {
    try {
      const p = PROMPTS[promptIdx]!;
      const plain = ENGINES.base.perPrompt[p.id], tb = ENGINES.turbo.perPrompt[p.id];
      const card: CardData = { kind: 'recorded', gpu: M.hw, browser: 'Chrome 158', os: 'macOS', prompt: `${p.chip} prompt`, tokens: tb.tokens,
        plainTps: plain.tokS, turboTps: tb.tokS, plainTtftMs: plain.ttftMs, turboTtftMs: tb.ttftMs, date: M.date, receipt: 'wave0' };
      const cv = await drawCard(card, o.theme(), 2);
      cv.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob), a = document.createElement('a');
        a.href = url; a.download = cardName(card); document.body.append(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 2000);
      }, 'image/png');
    } catch { /* canvas export failed */ }
  });

  return {
    tab,
    focus: () => msg.focus({ preventScroll: true }),
    hardware(p: HW): void {
      hw = p;
      $('#conDev').textContent = p.adapterOk ? p.name : 'No usable WebGPU adapter';
      // GPU-resident rounds start off on NVIDIA until the pending fix for that path ships; the toggle still works.
      if (/nvidia/i.test(`${p.vendor} ${p.name}`) && meta.drafterKind !== 'mtp') {
        gres.checked = false;
        const n = $('#hudNote'); n.hidden = false;
        n.textContent = 'GPU-resident rounds start off on NVIDIA while a fix for that path is pending. Turn it on to compare.';
      }
    },
    ready(eng: DecoderEngine, m: { modelId: string; drafterSha: string; drafterKind: DrafterKind }): void {
      engine = eng; meta = m;
      syncGres();
      $('#laneB .s3-sub').textContent = m.drafterKind === 'mtp' ? 'native MTP head' : 'EAGL1 drafter';
      setBusy(false);
      readout.set('', 'signal', 'fill');
      drawConTape();
    },
    reset(): void {
      engine = null; stopFlag = true; racing = false;
      setBusy(false);
    },
  };
}
