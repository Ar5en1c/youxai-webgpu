// SPDX-License-Identifier: Apache-2.0
// Telemetry field behind the opening stage: a square-pixel dot matrix with two slow interference waves,
// a cursor lens, and a sweep line whose speed follows the token rate the page is producing (the recorded
// race or a live chat). One canvas, no images, paused when hidden or scrolled away.

type Field = { velocity: (tokS: number) => void; destroy: () => void };

export function mountField(cv: HTMLCanvasElement): Field {
  const c = cv.getContext('2d', { alpha: true });
  if (!c) return { velocity: () => {}, destroy: () => {} };
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const STEP = 22;
  let w = 0, h = 0, dpr = 1, raf = 0, on = true, visible = true;
  let mx = -1e4, my = -1e4, lensX = -1e4, lensY = -1e4, lensA = 0;
  let target = 0, vel = 0, sweep = 0, t0 = performance.now(), last = t0;
  let ink = '244,242,236', hot = '232,93,42';

  const colors = () => {
    const cs = getComputedStyle(document.documentElement);
    const rgb = (v: string, fb: string) => {
      const m = cs.getPropertyValue(v).trim().match(/^#([0-9a-f]{6})$/i);
      if (!m) return fb;
      const n = parseInt(m[1]!, 16);
      return `${(n >> 16) & 255},${(n >> 8) & 255},${n & 255}`;
    };
    ink = rgb('--ink', ink); hot = rgb('--signal', hot);
  };

  const size = () => {
    const r = cv.getBoundingClientRect();
    dpr = Math.min(1.75, window.devicePixelRatio || 1);
    w = Math.max(1, Math.round(r.width)); h = Math.max(1, Math.round(r.height));
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
  };

  const frame = (now: number) => {
    const dt = Math.min(64, now - last) / 1000; last = now;
    const t = (now - t0) / 1000;
    vel += (target - vel) * Math.min(1, dt * 2.2);
    const e = Math.min(1, vel / 110); // 0 idle, 1 at about 110 tok/s
    sweep = (sweep + dt * (60 + 520 * e)) % (w + 240);
    lensX += (mx - lensX) * Math.min(1, dt * 7); lensY += (my - lensY) * Math.min(1, dt * 7);
    lensA += ((mx > -1e3 ? 1 : 0) - lensA) * Math.min(1, dt * 4);
    c.clearRect(0, 0, w, h);
    const sx = sweep - 120;
    const cols = Math.ceil(w / STEP) + 1, rows = Math.ceil(h / STEP) + 1;
    const ox = (w - (cols - 1) * STEP) / 2, oy = (h - (rows - 1) * STEP) / 2;
    const spd = 0.35 + 1.4 * e;
    for (let j = 0; j < rows; j++) {
      const y = oy + j * STEP;
      for (let i = 0; i < cols; i++) {
        const x = ox + i * STEP;
        // Two crossing waves give a slow moire; the lens adds a ring that follows the cursor.
        let f = Math.sin(x * 0.011 + t * spd) * Math.cos(y * 0.017 - t * spd * 0.62) * 0.5
          + Math.sin((x + y) * 0.006 - t * spd * 0.45) * 0.5;
        const dx = x - lensX, dy = y - lensY, d2 = dx * dx + dy * dy;
        let lens = 0;
        if (lensA > 0.01 && d2 < 52000) {
          const d = Math.sqrt(d2);
          lens = Math.exp(-d2 / 16000) * lensA;
          f += Math.sin(d * 0.07 - t * 4.2) * lens * 0.9;
        }
        const sd = x - sx;
        const trail = sd < 0 && sd > -200 ? 1 + sd / 200 : 0;
        const a = 0.05 + Math.max(0, f) * (0.11 + 0.12 * e) + lens * 0.16 + trail * (0.12 + 0.3 * e);
        const s = 1 + Math.max(0, f) * 0.9 + lens * 1.1 + trail * 0.8;
        const isHot = (f > 0.82 && e > 0.05) || trail > 0.86 || (lens > 0.55 && f > 0.4);
        c.fillStyle = `rgba(${isHot ? hot : ink},${Math.min(0.75, a * (isHot ? 1.7 : 1)).toFixed(3)})`;
        c.fillRect(x - s / 2, y - s / 2, s, s);
      }
    }
    // The sweep: one hairline with a faint leading glow.
    if (e > 0.02) {
      const g = c.createLinearGradient(sx - 60, 0, sx + 2, 0);
      g.addColorStop(0, `rgba(${hot},0)`); g.addColorStop(1, `rgba(${hot},${(0.06 + 0.1 * e).toFixed(3)})`);
      c.fillStyle = g; c.fillRect(sx - 60, 0, 62, h);
      c.fillStyle = `rgba(${hot},${(0.25 + 0.35 * e).toFixed(3)})`; c.fillRect(sx, 0, 1, h);
    }
    if (on && visible && !reduce.matches) raf = requestAnimationFrame(frame);
  };

  const start = () => {
    cancelAnimationFrame(raf);
    last = performance.now();
    if (reduce.matches) { frame(last); return; }
    if (on && visible) raf = requestAnimationFrame(frame);
  };

  const host = cv.parentElement ?? cv;
  const move = (ev: PointerEvent) => { const r = cv.getBoundingClientRect(); mx = ev.clientX - r.left; my = ev.clientY - r.top; };
  const leave = () => { mx = -1e4; my = -1e4; };
  host.addEventListener('pointermove', move, { passive: true });
  host.addEventListener('pointerleave', leave);
  const ro = new ResizeObserver(() => { size(); if (reduce.matches || !on || !visible) frame(performance.now()); });
  ro.observe(cv);
  const io = new IntersectionObserver(([en]) => { visible = !!en?.isIntersecting; start(); });
  io.observe(cv);
  const vis = () => { on = document.visibilityState === 'visible'; start(); };
  document.addEventListener('visibilitychange', vis);
  const mo = new MutationObserver(() => { colors(); if (reduce.matches) frame(performance.now()); });
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  reduce.addEventListener?.('change', start);
  colors(); size(); start();

  return {
    velocity: (tokS: number) => { target = Math.max(0, tokS); },
    destroy: () => {
      cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); mo.disconnect();
      host.removeEventListener('pointermove', move); host.removeEventListener('pointerleave', leave);
      document.removeEventListener('visibilitychange', vis);
    },
  };
}
