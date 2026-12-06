// SPDX-License-Identifier: Apache-2.0
// Checks the weight host before the engine touches it, and turns raw failures into messages a visitor
// can act on. The engine parses config.json straight from the response, so a 401 page from the host
// used to surface as "Unexpected token 'I', "Invalid us"... is not valid JSON".

export class LoadError extends Error {
  constructor(message: string, readonly hint: string) { super(message); this.name = 'LoadError'; }
}

/**
 * The hybrid Qwen3.5 kernels (DeltaNet recurrence, head_dim 256 attention) need WebGPU subgroups that are exactly
 * 32 lanes wide, and the engine checks that with a known answer test at load. A newer driver doesn't change the
 * subgroup width, so the message says which hardware works today instead of suggesting an update.
 */
export const SUBGROUP_HINT = 'Qwen3.5 needs 32-lane WebGPU subgroups. Today that means Apple Silicon or an NVIDIA GPU in desktop Chrome or Edge. '
  + 'Intel GPUs, 64-wide AMD GPUs, Safari and iOS aren\'t supported yet. The recorded race and receipts on this page still work.';

const URL_HINT = 'Check the ?model= and ?drafter= values in the page URL, or the fields under Weights location.';

function statusHint(status: number): string {
  if (status === 401 || status === 403) return `The repo is private, gated, misspelled or not uploaded yet. ${URL_HINT}`;
  if (status === 404) return `Nothing is published at that path. ${URL_HINT}`;
  if (status === 429) return 'The host is rate limiting this browser. Wait a minute and try again.';
  if (status >= 500) return 'The weight host is having trouble right now. Try again in a few minutes.';
  return URL_HINT;
}

const STATUS_TEXT: Record<number, string> = { 400: 'Bad Request', 401: 'Unauthorized', 403: 'Forbidden', 404: 'Not Found', 408: 'Timeout', 429: 'Too Many Requests', 500: 'Server Error', 502: 'Bad Gateway', 503: 'Unavailable', 504: 'Gateway Timeout' };

const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]', '::1']);
const TRUSTED_HOSTS = new Set(['huggingface.co', ...LOOPBACK_HOSTS]);

/** True for huggingface.co or loopback hosts used in local testing. */
export function isTrustedWeightHost(url: URL): boolean {
  return TRUSTED_HOSTS.has(url.hostname.toLowerCase());
}

/**
 * Validate a weight or drafter URL before fetching. Allows HTTPS everywhere and plain HTTP only for
 * loopback or same-host local testing; rejects embedded credentials and non-HTTP(S) schemes.
 */
export function validateRemoteUrl(raw: string, what: string): URL {
  let u: URL;
  try { u = new URL(raw); } catch {
    throw new LoadError(`Invalid ${what} URL.`, URL_HINT);
  }
  if (u.username || u.password) {
    throw new LoadError(`The ${what} URL cannot include credentials.`, URL_HINT);
  }
  const host = u.hostname.toLowerCase();
  const pageHost = typeof location !== 'undefined' ? location.hostname.toLowerCase() : '';
  const httpOk = LOOPBACK_HOSTS.has(host) || (!!pageHost && host === pageHost && location.protocol === 'http:');
  if (u.protocol !== 'https:' && !(u.protocol === 'http:' && httpOk)) {
    throw new LoadError(`The ${what} URL must use https:// (http:// is only allowed for localhost).`, URL_HINT);
  }
  return u;
}

function hostOf(url: string): string {
  try { return new URL(url).host; } catch { return url; }
}

async function reach(url: string, what: string, init?: RequestInit, get: typeof fetch = fetch): Promise<Response> {
  try { return await get(url, init); } catch (e) {
    if (init?.signal?.aborted || (e instanceof DOMException && e.name === 'AbortError')) throw e;
    throw new LoadError(`Could not reach ${hostOf(url)} for the ${what}.`,
      'The browser blocked the request or the network dropped. Check your connection, any content blocker, and the URL.');
  }
}

/** Fetch and parse config.json, failing with the HTTP status and a hint instead of a JSON parse error. */
export async function checkModel(base: string, get: typeof fetch = fetch, signal?: AbortSignal): Promise<{ arch: string }> {
  validateRemoteUrl(base, 'model');
  const res = await reach(`${base}/config.json`, 'model config', signal ? { signal } : undefined, get);
  if (!res.ok) {
    throw new LoadError(`The weight host answered HTTP ${res.status}${STATUS_TEXT[res.status] ? ` ${STATUS_TEXT[res.status]}` : ''} for config.json.`, statusHint(res.status));
  }
  const text = await res.text();
  let cfg: Record<string, unknown>;
  try { cfg = JSON.parse(text) as Record<string, unknown>; } catch {
    const peek = text.replace(/\s+/g, ' ').trim().slice(0, 40);
    throw new LoadError(`config.json came back as something other than JSON ("${peek}").`, `That's usually a login or error page from the host. ${URL_HINT}`);
  }
  const arch = String((cfg.architectures as string[] | undefined)?.[0] ?? (cfg.text_config as { model_type?: string } | undefined)?.model_type ?? cfg.model_type ?? 'unknown');
  return { arch };
}

/** HEAD the drafter so a missing file fails before a 1 GB download, not after. */
export async function checkDrafter(url: string, signal?: AbortSignal): Promise<number> {
  validateRemoteUrl(url, 'drafter');
  const res = await reach(url, 'drafter', signal ? { method: 'HEAD', signal } : { method: 'HEAD' });
  if (res.status === 405 || res.status === 501) return NaN; // host does not do HEAD; the real fetch will tell
  if (!res.ok) throw new LoadError(`The drafter host answered HTTP ${res.status}${STATUS_TEXT[res.status] ? ` ${STATUS_TEXT[res.status]}` : ''}.`, statusHint(res.status));
  return Number(res.headers.get('content-length') ?? NaN);
}

/**
 * Wrap a fetch so the listed optional files under base answer 404 locally instead of going to the host.
 * The tokenizer probes generation_config.json on every load, and a real 404 always lands in the console.
 */
export function skipAbsent(base: string, names: readonly string[], f: typeof fetch): typeof fetch {
  const skip = new Set(names.map((n) => `${base}/${n}`));
  if (!skip.size) return f;
  return ((input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    return skip.has(url) ? Promise.resolve(new Response(null, { status: 404, statusText: 'Not Found' })) : f(input, init);
  }) as typeof fetch;
}

/** Read a response body with byte progress, for the drafter download. */
export async function readWithProgress(res: Response, onBytes: (loaded: number, total: number) => void, signal?: AbortSignal): Promise<Uint8Array<ArrayBuffer>> {
  const total = Number(res.headers.get('content-length') ?? NaN);
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const onAbort = () => { void reader.cancel().catch(() => {}); };
  signal?.addEventListener('abort', onAbort, { once: true });
  const parts: Uint8Array[] = []; let loaded = 0;
  try {
    for (;;) {
      if (signal?.aborted) throw new DOMException('Download cancelled', 'AbortError');
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); loaded += value.byteLength; onBytes(loaded, total);
    }
  } finally {
    signal?.removeEventListener('abort', onAbort);
  }
  const out = new Uint8Array(loaded); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.byteLength; }
  return out;
}

/** Any error from the load path, as a headline and a hint. */
export function explain(e: unknown): { msg: string; hint: string } {
  if (e instanceof LoadError) return { msg: e.message, hint: e.hint };
  if (e instanceof DOMException && e.name === 'AbortError') {
    return { msg: 'Download cancelled.', hint: 'Press Load model to start again.' };
  }
  const raw = e instanceof Error ? e.message : String(e);
  if (/aborted|cancelled/i.test(raw)) {
    return { msg: 'Download cancelled.', hint: 'Press Load model to start again.' };
  }
  if (/not valid JSON|Unexpected token|JSON\.parse/i.test(raw)) {
    return { msg: 'A model file came back as something other than JSON.', hint: `The host probably sent a login or error page. ${URL_HINT}` };
  }
  if (/Failed to fetch|NetworkError|network|Load failed/i.test(raw)) {
    return { msg: 'The download stopped partway.', hint: 'The network dropped or the host closed the connection. Press Retry to start the download again.' };
  }
  const http = /fetch failed (\d{3})|HTTP (\d{3})/.exec(raw);
  if (http) { const s = Number(http[1] ?? http[2]); return { msg: `The weight host answered HTTP ${s}.`, hint: statusHint(s) }; }
  if (/subgroup/i.test(raw)) return { msg: 'This GPU can\'t run the hybrid Qwen3.5 kernels yet.', hint: SUBGROUP_HINT };
  if (/out of memory|OutOfMemory|allocation/i.test(raw)) return { msg: 'The GPU ran out of memory while loading.', hint: 'The model needs about 1.2 GB of GPU memory. Close other GPU heavy tabs and try again.' }; // fact-ok: sizing hint, not a measurement
  if (/SHA-256 mismatch/i.test(raw)) return { msg: 'The drafter file did not match its SHA-256.', hint: 'The download was altered or is a different version. Check the drafter URL and hash under Weights location.' };
  return { msg: raw, hint: 'If this keeps happening, open an issue on GitHub with your GPU and browser.' };
}
