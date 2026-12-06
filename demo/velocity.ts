// SPDX-License-Identifier: Apache-2.0
// Engine Velocity Stage: replays the Lane 17A same-session shootout for one prompt. Each lane streams that engine's real
// recorded output, starting at its measured TTFT and paced at its measured decode rate for that prompt.
// The text is revealed in proportion to the token count (the receipt keeps the final text, not per-token
// text). A canvas trace draws tokens against wall-clock time for all three engines.
import { ENGINES, OUTPUTS, SHOOTOUT_META as M, SHOOTOUT_PROMPTS } from './shootout';

type Key = 'youxai' | 'tjs' | 'webllm';
type Lane = { key: Key; ttft: number; rate: number; n: number; text: string; done: number; el: HTMLElement };

const LANES: { key: Key; src: 'turbo' | 'tjs' | 'webllm' }[] = [
  { key: 'youxai', src: 'turbo' }, { key: 'tjs', src: 'tjs' }, { key: 'webllm', src: 'webllm' },
];
const ORDER = ['math', 'json', 'code', 'prose'] as const;
const SHORT: Record<string, string> = { json: 'JSON', math: 'Math', code: 'Code', prose: 'Prose' };
const NAMES: Record<Key, string> = { youxai: 'YouxAI WebGPU', tjs: 'Transformers.js', webllm: 'WebLLM' };

const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const fmt = (x: number, d = 1) => (Number.isFinite(x) ? (x + Math.sign(x) * 1e-9).toFixed(d) : '-');

export function mountVelocity(host: HTMLElement, onRate: (tokS: number) => void): { pause: (p: boolean) => void } {
  const tabs = $('.vs-tabs', host), cv = $<HTMLCanvasElement>('.vs-trace canvas', host), clock = $('.vs-clock', host);
  const call = $('.vs-call', host), replayBtn = $('.vs-replay', host);
  const ctx = cv.getContext('2d')!;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let idx = 0, lanes: Lane[] = [], t0 = 0, raf = 0, hold = 0, paused = false, inView = true, calledOut = false;
  let pal = { ink: '#f4f2ec', muted: '#7e7d78', line: 'rgba(244,242,236,.08)', hot: '#e85d2a', mid: '#a7adb8', low: '#6d7380' };

  tabs.innerHTML = ORDER.map((id, i) => `<button type="button" role="tab" aria-selected="${i === 0}" data-id="${id}">${SHORT[id]}</button>`).join('');
  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => { idx = ORDER.indexOf(b.dataset.id as typeof ORDER[number]); start(); }));
  replayBtn.addEventListener('click', () => start());

  // Footer: the four-prompt means, the headline the stage exists to show.
  const rows = [
    { k: 'YouxAI WebGPU Turbo', v: ENGINES.turbo.meanTokS, c: 'hot' },
    { k: 'YouxAI WebGPU base', v: ENGINES.base.meanTokS, c: 'warm' },
    { k: 'Transformers.js', v: ENGINES.tjs.meanTokS, c: 'mid' },
    { k: 'WebLLM', v: ENGINES.webllm.meanTokS, c: 'low' },
  ];
  $('.vs-means', host).innerHTML = rows.map((r) => `<div class="vm ${r.c}"><span class="vm-k">${r.k}</span>`
    + `<span class="vm-t"><i style="--w:${(r.v / ENGINES.turbo.meanTokS).toFixed(4)}"></i></span><b>${fmt(r.v, 1)}</b></div>`).join('');
  $('.vs-x', host).innerHTML = `<span>Plain vs plain <b>${fmt(M.speedupBaseVsTjs, 2)}x</b> Transformers.js, <b>${fmt(M.speedupBaseVsWebllm, 2)}x</b> WebLLM</span>`
    + `<span>Turbo vs plain <b>${fmt(M.speedupTurboVsTjs, 2)}x</b> Transformers.js, <b>${fmt(M.speedupTurboVsWebllm, 2)}x</b> WebLLM</span>`;

  const readPal = () => {
    const cs = getComputedStyle(document.documentElement), g = (v: string) => cs.getPropertyValue(v).trim();
    pal = { ink: g('--ink'), muted: g('--muted'), line: g('--line'), hot: g('--signal'), mid: g('--lane-mid'), low: g('--lane-low') };
  };
  new MutationObserver(() => { readPal(); draw(now()); }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  const size = () => {
    const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  new ResizeObserver(() => { size(); draw(now()); }).observe(cv);

  const now = () => (performance.now() - t0) / 1000;
  const count = (l: Lane, t: number) => (t < l.ttft ? 0 : Math.min(l.n, 1 + Math.floor((t - l.ttft) * l.rate)));

  function start(): void {
    cancelAnimationFrame(raf); clearTimeout(hold);
    const id = ORDER[idx]!;
    tabs.querySelectorAll('button').forEach((b) => b.setAttribute('aria-selected', String((b as HTMLElement).dataset.id === id)));
    const p = SHOOTOUT_PROMPTS.find((q) => q.id === id)!;
    $('.vs-m', host).textContent = `${p.label} · recorded on ${M.hw} · Chrome 158 · same prompt, greedy`;
    lanes = LANES.map(({ key, src }) => {
      const pp = ENGINES[src].perPrompt[id];
      const el = $(`.vl[data-e="${key}"]`, host);
      const ttft = pp.ttftMs / 1000, rate = pp.tokS;
      return { key, ttft, rate, n: pp.tokens, text: OUTPUTS[key][id] ?? '', done: ttft + (pp.tokens - 1) / rate, el };
    });
    for (const l of lanes) {
      $('.vl-meta', l.el).textContent = `0 / ${l.n} tok · TTFT ${Math.round(l.ttft * 1000)} ms`;
      l.el.classList.remove('fin');
    }
    call.textContent = ''; calledOut = false;
    t0 = performance.now();
    if (reduce) { t0 -= Math.max(...lanes.map((l) => l.done)) * 1000 + 50; paint(now()); return; }
    raf = requestAnimationFrame(tick);
  }

  function tick(): void {
    const t = now();
    paint(t);
    const end = Math.max(...lanes.map((l) => l.done));
    if (t < end + 0.05) { if (!paused && inView) raf = requestAnimationFrame(tick); return; }
    onRate(0);
    hold = window.setTimeout(() => { if (!paused && inView) { idx = (idx + 1) % ORDER.length; start(); } }, 3200);
  }

  function paint(t: number): void {
    let live = 0;
    for (const l of lanes) {
      const k = count(l, t), fin = t >= l.done;
      const shown = l.text.slice(0, Math.round((l.text.length * k) / l.n));
      const pre = $('.vl-text', l.el);
      if (pre.textContent !== shown) pre.textContent = shown;
      const rate = k > 1 ? Math.min(l.rate, (k - 1) / Math.max(1e-3, t - l.ttft)) : 0;
      $('.vl-rate b', l.el).textContent = fin ? fmt(l.rate, 1) : k ? fmt(rate, 1) : '0.0';
      $('.vl-rate', l.el).dataset.state = fin ? 'done' : k ? 'run' : 'pre';
      ($('.vl-bar i', l.el) as HTMLElement).style.transform = `scaleX(${(k / l.n).toFixed(4)})`;
      $('.vl-meta', l.el).textContent = fin ? `${l.n} tok in ${fmt(l.done, 2)} s · TTFT ${Math.round(l.ttft * 1000)} ms` : `${k} / ${l.n} tok · TTFT ${Math.round(l.ttft * 1000)} ms`;
      l.el.classList.toggle('fin', fin);
      if (!fin && k) live = Math.max(live, rate);
    }
    onRate(live);
    clock.textContent = `t ${fmt(Math.min(t, Math.max(...lanes.map((l) => l.done))), 2)} s`;
    const y = lanes[0]!;
    if (!calledOut && t >= y.done) {
      calledOut = true;
      const pct = (l: Lane) => Math.round((count(l, y.done) / l.n) * 100);
      call.innerHTML = `<b>YouxAI done in ${fmt(y.done, 2)} s.</b> Transformers.js is at ${pct(lanes[1]!)}%, WebLLM at ${pct(lanes[2]!)}%.`;
    }
    draw(t);
  }

  function draw(t: number): void {
    const r = cv.getBoundingClientRect(), W = r.width, H = r.height;
    if (!lanes.length || W < 2) return;
    ctx.clearRect(0, 0, W, H);
    const end = Math.max(...lanes.map((l) => l.done)) * 1.03, top = Math.max(...lanes.map((l) => l.n));
    const L = 34, R = 10, T = 10, B = 20;
    const X = (s: number) => L + (s / end) * (W - L - R), Y = (n: number) => H - B - (n / top) * (H - T - B);
    ctx.font = '500 10px "Geist Mono", ui-monospace, monospace'; ctx.textBaseline = 'middle';
    ctx.strokeStyle = pal.line; ctx.lineWidth = 1; ctx.fillStyle = pal.muted;
    for (let i = 0; i <= 4; i++) {
      const n = (top * i) / 4, y = Math.round(Y(n)) + 0.5;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - R, y); ctx.stroke();
      ctx.textAlign = 'right'; ctx.fillText(String(Math.round(n)), L - 6, y);
    }
    const step = end > 10 ? 2 : 1;
    ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
    for (let s = 0; s <= end; s += step) ctx.fillText(`${s}s`, X(s), H - 4);
    const col: Record<Key, string> = { youxai: pal.hot, tjs: pal.mid, webllm: pal.low };
    for (const l of [...lanes].reverse()) {
      const path = (until: number) => {
        ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(Math.min(until, l.ttft)), Y(0));
        if (until > l.ttft) { const u = Math.min(until, l.done); ctx.lineTo(X(u), Y(count(l, u))); }
      };
      ctx.setLineDash([2, 4]); ctx.globalAlpha = 0.28; ctx.strokeStyle = col[l.key]; ctx.lineWidth = 1;
      path(l.done); ctx.stroke();
      ctx.setLineDash([]); ctx.globalAlpha = 1; ctx.lineWidth = l.key === 'youxai' ? 2.2 : 1.6;
      path(t); ctx.stroke();
      const u = Math.min(t, l.done), hx = X(u), hy = Y(count(l, u));
      ctx.fillStyle = col[l.key]; ctx.beginPath(); ctx.arc(hx, hy, l.key === 'youxai' ? 3.6 : 2.8, 0, Math.PI * 2); ctx.fill();
    }
    const tx = X(Math.min(t, end / 1.03));
    ctx.strokeStyle = pal.muted; ctx.globalAlpha = 0.35; ctx.beginPath(); ctx.moveTo(tx + 0.5, T); ctx.lineTo(tx + 0.5, H - B); ctx.stroke(); ctx.globalAlpha = 1;
  }

  const io = new IntersectionObserver(([e]) => {
    const was = inView; inView = !!e?.isIntersecting;
    if (inView && !was && !paused && !reduce) { if (now() > Math.max(...lanes.map((l) => l.done)) + 0.05) start(); else { cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); } }
    if (!inView) onRate(0);
  }, { threshold: 0.15 });
  io.observe(host);

  readPal(); size(); start();
  return {
    pause: (p: boolean) => {
      paused = p;
      if (p) { cancelAnimationFrame(raf); clearTimeout(hold); onRate(0); } else start();
    },
  };
}

export const ENGINE_NAMES = NAMES;
