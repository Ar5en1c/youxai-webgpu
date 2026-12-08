// SPDX-License-Identifier: Apache-2.0
// The share sheet: the card preview on the left (the same canvas the PNG comes from), actions on the right. The PNG
// is rendered as soon as the result exists and kept, so the clipboard and share calls run inside the click with
// nothing awaited before them. Post on X is a real anchor (never preventDefault'ed) that also copies the card. A GPU
// name field sits on top: renaming redraws the card and rewrites the post text and the prefilled issue. Copy card,
// Post on X and Submit are the three keys; Save PNG and Copy result JSON are quiet links under them.
import { cardBlob, cardName, drawCard, type CardData } from './card';
import { DEMO_URL } from './config';
import { projBasis } from './gpuProbe';
import { gpuLabel, gpuPresets, gpuReported, gpuVendor, isGeneric, onGpuLabel, setGpuLabel } from './gpuName';

export type ShareInput = { card: CardData; text: string; json: unknown; issue?: string | null; issueLabel?: string };

const esc = (s: string) => s.replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]!);
const theme = (): 'dark' | 'light' => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
const num1 = (x: number) => (x + 1e-9).toFixed(1);

/** Post text for a verified race, from the copy deck. */
export function verifiedText(turbo: number, browser: string, gpu: string): string {
  return `Qwen3.5-2B at ${num1(turbo)} tok/s in a ${browser.split(' ')[0]} tab on my ${gpu}. No server, and the output is checked by SHA-256.\n\nTest your GPU: ${DEMO_URL}`;
}

/** Post text for a probe, from the copy deck. The projection sentence appears only when there is a projection. */
export function probeText(gpu: string, gbs: number, mid: number | null, points: number | null = null): string {
  const lead = `My ${gpu} streams ${num1(gbs)} GB/s in a 10 second WebGPU test.`;
  const basis = points ? ` (${projBasis(points)})` : '';
  const proj = mid !== null ? ` That projects to about ${Math.round(mid)} tok/s for Qwen3.5-2B in a browser tab${basis}.` : '';
  return `${lead}${proj}\n\nTest yours: ${DEMO_URL}`;
}

export const xIntent = (text: string) => `https://x.com/intent/tweet?${new URLSearchParams({ text }).toString()}`;

function save(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

let sheetSeq = 0;
const mounted = new WeakMap<HTMLElement, () => void>();

/**
 * Mount the sheet. `build` returns the card, post text, JSON and issue URL for a GPU name; the sheet calls it again
 * whenever the visitor renames their GPU, so the card, the X post and the scoreboard issue always carry one name.
 */
export function mountShareSheet(host: HTMLElement, build: (gpu: string) => ShareInput): { blob: () => Blob | null; dispose: () => void } {
  mounted.get(host)?.();
  const life = new AbortController();
  let blob: Blob | null = null;
  let input = build(gpuLabel());
  let seq = 0;
  const id = `gp${++sheetSeq}`;
  const canCopy = typeof ClipboardItem !== 'undefined' && !!navigator.clipboard?.write
    && (typeof ClipboardItem.supports !== 'function' || ClipboardItem.supports('image/png'));
  const reported = gpuReported() || gpuLabel();
  const options = gpuPresets(gpuVendor()).map((g) => `<option value="${esc(g)}"></option>`).join('');
  host.innerHTML = `
    <div class="sheet">
      <figure class="sheet-card"><canvas aria-label="Share card preview"></canvas></figure>
      <div class="sheet-act">
        <div class="gpu-pick">
          <label for="${id}">GPU name on the card</label>
          <div class="gpu-pick-row">
            <input id="${id}" type="text" list="${id}l" value="${esc(gpuLabel())}" maxlength="48" autocomplete="off" spellcheck="false" enterkeyhint="done" aria-describedby="${id}h">
            <button class="linkish" type="button" data-a="gpu-reset"${gpuLabel() === reported ? ' hidden' : ''}>Reset</button>
          </div>
          <datalist id="${id}l">${options}</datalist>
          <small id="${id}h">${isGeneric(reported) ? `Your browser says "${esc(reported)}". Pick your chip so the card names it.` : `Your browser says "${esc(reported)}".`}</small>
        </div>
        ${canCopy ? '<button class="key" type="button" data-a="copy"><span class="key-l">Copy card</span><span class="key-s">PNG to the clipboard</span></button>' : ''}
        <button class="key ghost" type="button" data-a="share" hidden><span class="key-l">Share</span></button>
        <a class="key ghost" data-a="x" target="_blank" rel="noopener" href="${esc(xIntent(input.text))}"><span class="key-l">Post on X</span></a>
        <a class="key ghost" data-a="submit" target="_blank" rel="noopener" href="${esc(input.issue ?? '#')}"${input.issue ? '' : ' hidden'}><span class="key-l">${esc(input.issueLabel ?? 'Submit to scoreboard')}</span><span class="key-s">prefilled GitHub issue</span></a>
        <div class="sheet-more">
          <button class="linkish" type="button" data-a="save">Save PNG</button>
          <button class="linkish" type="button" data-a="json">Copy result JSON</button>
        </div>
        <p class="sheet-note" role="status"></p>
      </div>
    </div>`;
  const cv = host.querySelector('canvas')!, note = host.querySelector<HTMLElement>('.sheet-note')!;
  const fig = host.querySelector<HTMLElement>('.sheet-card')!;
  const field = host.querySelector<HTMLInputElement>(`#${id}`)!, reset = host.querySelector<HTMLButtonElement>('[data-a="gpu-reset"]')!;
  const xa = host.querySelector<HTMLAnchorElement>('[data-a="x"]')!, sub = host.querySelector<HTMLAnchorElement>('[data-a="submit"]')!;
  const say = (t: string) => { note.textContent = t; };
  const flash = () => { fig.classList.add('copied'); setTimeout(() => fig.classList.remove('copied'), 400); };
  const name = () => cardName(input.card);

  const render = async () => {
    const mine = ++seq;
    const t = theme();
    try {
      const [preview, b] = await Promise.all([drawCard(input.card, t, 2), cardBlob(input.card, t)]);
      if (mine !== seq) return; // a newer name or theme already started a render
      cv.width = preview.width; cv.height = preview.height;
      cv.getContext('2d')!.drawImage(preview, 0, 0);
      blob = b;
      const file = new File([b], name(), { type: 'image/png' });
      const sh = host.querySelector<HTMLButtonElement>('[data-a="share"]')!;
      let shareable = false;
      try { shareable = !!(navigator.canShare && navigator.canShare({ files: [file] })); } catch { shareable = false; }
      sh.hidden = !shareable;
    } catch {
      if (mine !== seq) return;
      say('Could not render the PNG card in this browser.');
    }
  };
  void render();
  const themeObs = new MutationObserver(() => { void render(); });
  themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  // Renaming: rebuild everything from the new name, then redraw. Links update at once; the PNG follows a frame later.
  const apply = (gpu: string) => {
    input = build(gpu);
    xa.href = xIntent(input.text);
    sub.hidden = !input.issue;
    sub.href = input.issue ?? '#';
    reset.hidden = gpu === reported;
    if (document.activeElement !== field && field.value !== gpu) field.value = gpu;
    blob = null;
    void render();
  };
  const off = onGpuLabel(apply);
  let typing = 0;
  field.addEventListener('input', () => { clearTimeout(typing); typing = window.setTimeout(() => setGpuLabel(field.value), 160); });
  field.addEventListener('change', () => { clearTimeout(typing); setGpuLabel(field.value); field.value = gpuLabel(); });
  field.addEventListener('keydown', (e) => { if (e.key === 'Enter') field.blur(); });

  const copyCard = (then: string): void => {
    if (!blob) { say('The card is still rendering. Try again in a moment.'); return; }
    const b = blob;
    navigator.clipboard.write([new ClipboardItem({ 'image/png': b })]).then(() => { flash(); say(then); }, () => {
      save(b, name());
      say('This page can\'t write images to the clipboard here, so the card was saved as a PNG instead.');
    });
  };

  host.addEventListener('click', (e) => {
    const el = (e.target as HTMLElement).closest<HTMLElement>('[data-a]');
    if (!el) return;
    const a = el.dataset.a;
    if (a === 'copy') {
      copyCard('Copied.');
      const l = el.querySelector('.key-l'); if (l) { l.textContent = 'Copied'; setTimeout(() => { l.textContent = 'Copy card'; }, 2000); }
    } else if (a === 'gpu-reset') {
      setGpuLabel(reported); field.value = gpuLabel();
    } else if (a === 'x') {
      if (canCopy) copyCard('Copied. Paste it into your post.');
      else if (blob) { save(blob, name()); say('Saved the card as a PNG. Attach it to your post.'); }
    } else if (a === 'save') {
      if (blob) save(blob, name());
    } else if (a === 'share') {
      if (!blob) return;
      const file = new File([blob], name(), { type: 'image/png' });
      navigator.share({ files: [file], text: input.text }).catch(() => { /* dismissed */ });
    } else if (a === 'json') {
      navigator.clipboard?.writeText(JSON.stringify(input.json, null, 2)).then(() => say('Result JSON copied.'), () => say('The clipboard is blocked here.'));
    }
  }, { signal: life.signal });
  const dispose = () => { off(); themeObs.disconnect(); life.abort(); seq++; mounted.delete(host); };
  mounted.set(host, dispose);
  return { blob: () => blob, dispose };
}
