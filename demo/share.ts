// SPDX-License-Identifier: Apache-2.0
// The share sheet: the card preview on the left (the same canvas the PNG comes from), actions on the right. The PNG
// is rendered as soon as the result exists and kept, so the clipboard and share calls run inside the click with
// nothing awaited before them. Post on X is a real anchor (never preventDefault'ed) that also copies the card.
import { cardBlob, cardName, drawCard, type CardData } from './card';
import { DEMO_URL } from './config';

export type ShareInput = { card: CardData; text: string; json: unknown; issue?: string | null };

const esc = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]!);
const theme = (): 'dark' | 'light' => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
const num1 = (x: number) => (x + 1e-9).toFixed(1);

/** Post text for a verified race, from the copy deck. */
export function verifiedText(turbo: number, browser: string, gpu: string): string {
  return `Qwen3.5-2B at ${num1(turbo)} tok/s in a ${browser.split(' ')[0]} tab on my ${gpu}. No server, and the output is checked by SHA-256.\n\nTest your GPU: ${DEMO_URL}`;
}

/** Post text for a probe, from the copy deck. The projection sentence appears only when there is a projection. */
export function probeText(gpu: string, gbs: number, mid: number | null): string {
  const lead = `My ${gpu} streams ${num1(gbs)} GB/s in a 10 second WebGPU test.`;
  const proj = mid !== null ? ` That projects to about ${Math.round(mid)} tok/s for Qwen3.5-2B in a browser tab.` : '';
  return `${lead}${proj}\n\nTest yours: ${DEMO_URL}`;
}

export const xIntent = (text: string) => `https://x.com/intent/tweet?${new URLSearchParams({ text }).toString()}`;

function save(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function mountShareSheet(host: HTMLElement, input: ShareInput): { blob: () => Blob | null } {
  let blob: Blob | null = null;
  const canCopy = typeof ClipboardItem !== 'undefined' && !!navigator.clipboard?.write
    && (typeof ClipboardItem.supports !== 'function' || ClipboardItem.supports('image/png'));
  const name = cardName(input.card);
  host.innerHTML = `
    <div class="sheet">
      <figure class="sheet-card"><canvas aria-label="Share card preview"></canvas></figure>
      <div class="sheet-act">
        ${canCopy ? '<button class="key" type="button" data-a="copy"><span class="key-l">Copy card</span><span class="key-s">PNG to the clipboard</span></button>' : ''}
        <button class="key ghost" type="button" data-a="share" hidden><span class="key-l">Share</span></button>
        <a class="key ghost" data-a="x" target="_blank" rel="noopener" href="${esc(xIntent(input.text))}"><span class="key-l">Post on X</span></a>
        <button class="key ghost" type="button" data-a="save"><span class="key-l">Save PNG</span></button>
        ${input.issue ? `<a class="key ghost" data-a="submit" target="_blank" rel="noopener" href="${esc(input.issue)}"><span class="key-l">Submit to scoreboard</span><span class="key-s">prefilled GitHub issue</span></a>` : ''}
        <button class="key ghost" type="button" data-a="json"><span class="key-l">Copy result JSON</span></button>
        <p class="sheet-note" role="status"></p>
      </div>
    </div>`;
  const cv = host.querySelector('canvas')!, note = host.querySelector<HTMLElement>('.sheet-note')!;
  const fig = host.querySelector<HTMLElement>('.sheet-card')!;
  const say = (t: string) => { note.textContent = t; };
  const flash = () => { fig.classList.add('copied'); setTimeout(() => fig.classList.remove('copied'), 400); };

  const render = async () => {
    const t = theme();
    const [preview, b] = await Promise.all([drawCard(input.card, t, 2), cardBlob(input.card, t)]);
    cv.width = preview.width; cv.height = preview.height;
    cv.getContext('2d')!.drawImage(preview, 0, 0);
    blob = b;
    const file = new File([b], name, { type: 'image/png' });
    const sh = host.querySelector<HTMLButtonElement>('[data-a="share"]')!;
    sh.hidden = !(navigator.canShare && navigator.canShare({ files: [file] }));
  };
  void render();
  new MutationObserver(() => { void render(); }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  const copyCard = (then: string): void => {
    if (!blob) { say('The card is still rendering. Try again in a moment.'); return; }
    const b = blob;
    navigator.clipboard.write([new ClipboardItem({ 'image/png': b })]).then(() => { flash(); say(then); }, () => {
      save(b, name);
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
    } else if (a === 'x') {
      if (canCopy) copyCard('Copied. Paste it into your post.');
      else if (blob) { save(blob, name); say('Saved the card as a PNG. Attach it to your post.'); }
    } else if (a === 'save') {
      if (blob) save(blob, name);
    } else if (a === 'share') {
      if (!blob) return;
      const file = new File([blob], name, { type: 'image/png' });
      navigator.share({ files: [file], text: input.text }).catch(() => { /* dismissed */ });
    } else if (a === 'json') {
      navigator.clipboard?.writeText(JSON.stringify(input.json, null, 2)).then(() => say('Result JSON copied.'), () => say('The clipboard is blocked here.'));
    }
  });
  return { blob: () => blob };
}
