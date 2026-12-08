// SPDX-License-Identifier: Apache-2.0
// Native MTP verification page: drives this repo's own engine (src/, bundled by bench/mtp/build.mjs) for bench/mtp/run.mjs.
// Window API: __ready, __info(), __load(cfg), __dispose(), __render(text), __promptLen(msgs), __clear(), __gen(req).
// Timing is the scoreboard rule: tok/s = (n - 1) / (t_last_token - t_first_token); time to first token = TTFT.
import { loadDecoder, decodeEagleModel, type DecoderEngine, type DecoderMessage } from '../../src/decoder';

const w = window as any;
let engine: DecoderEngine | null = null;

async function sha256Hex(data: BufferSource): Promise<string> {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(h, (b) => b.toString(16).padStart(2, '0')).join('');
}

w.__info = async () => {
  const a = await (navigator as any).gpu.requestAdapter({ powerPreference: 'high-performance' });
  const i = a?.info ?? {};
  return { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description, ua: navigator.userAgent };
};

w.__load = async (cfg: { model: string; eagle: string; eagleSha: string; mtp: string; mtpSha: string; prefixCache?: boolean }) => {
  const t0 = performance.now();
  engine = await loadDecoder(cfg.model, { maxContext: 4096, prefillChunk: 512, ...(cfg.prefixCache ? { prefixCache: true } : {}) });
  const tW = performance.now();
  const eb = new Uint8Array(await (await fetch(cfg.eagle)).arrayBuffer());
  const eSha = await sha256Hex(eb);
  if (eSha !== cfg.eagleSha) throw Error(`EAGL1 SHA-256 mismatch ${eSha}`);
  const eagleVram = engine.attachEagle(decodeEagleModel(eb), { initialK: 2, minK: 2, maxK: 2, missCooldownThreshold: 1e9, cooldownSteps: 0, reuseHidden: true });
  await engine.eagleDrafter?.ready;
  const mb = new Uint8Array(await (await fetch(cfg.mtp)).arrayBuffer());
  const mSha = await sha256Hex(mb);
  if (mSha !== cfg.mtpSha) throw Error(`MTP head SHA-256 mismatch ${mSha}`);
  const mtp = await engine.attachMtp(mb);
  const tD = performance.now();
  await engine.warmup();
  return { loadWeightsMs: Math.round(tW - t0), draftersMs: Math.round(tD - tW), eagleSha: eSha, eagleVram, mtpSha: mSha, mtpBytes: mb.byteLength, mtp,
    prefixCache: !!cfg.prefixCache, vram: engine.vramReport() };
};

w.__dispose = () => { engine?.dispose(); engine = null; };
w.__render = (text: string) => (engine as any).tok.chatPrompt([{ role: 'user', content: text }]);
w.__promptLen = (msgs: DecoderMessage[]) => engine!.encodePrompt(msgs).length;
w.__clear = () => { engine!.clearPrefixCache(); engine!.reset(); };

type GenReq = { msgs?: DecoderMessage[]; ids?: number[]; max: number; mode: 'd0' | 'eagle' | 'mtp'; savePrefixTokens?: number };
w.__encode = (msgs: DecoderMessage[]) => engine!.encodePrompt(msgs);
w.__gen = async (p: GenReq) => {
  const e = engine!;
  const ids: number[] = [], times: number[] = [];
  let text = '';
  e.lastEagleStats = null; e.lastStats = null; e.lastMtpInfo = null;
  const opts = p.mode === 'd0' ? { draft: 0 }
    : p.mode === 'eagle' ? { draft: 2, drafter: 'eagle' as const, gpuResident: 2, gpuResidentDepth: 2 }
    : { draft: 2, drafter: 'mtp' as const, gpuResident: 2, gpuResidentDepth: 2 };
  const promptIds = p.ids ?? e.encodePrompt(p.msgs!);
  const promptTokens = promptIds.length;
  const extra = p.savePrefixTokens !== undefined ? { savePrefixTokens: p.savePrefixTokens } : {};
  const t0 = performance.now();
  for await (const ch of e.generateIds(promptIds.slice(), { maxNewTokens: p.max, ...opts, ...extra })) { times.push(performance.now()); ids.push(ch.token); text = ch.text; }
  const n = ids.length, ttftMs = times[0] - t0, decodeMs = n > 1 ? times[n - 1] - times[0] : 0;
  const es = e.lastEagleStats as DecoderEngine['lastEagleStats'];
  return {
    mode: p.mode, promptTokens, reusedTokens: e.lastReusedTokens, nTokens: n, ids, text, stop: e.lastStopReason,
    ttftMs: +ttftMs.toFixed(1), decodeMs: +decodeMs.toFixed(1), tokPerSec: n > 1 && decodeMs > 0 ? +(((n - 1) / decodeMs) * 1000).toFixed(3) : 0,
    idsSha256: await sha256Hex(new Uint32Array(ids)),
    tau: es && es.passes ? +(es.tokens / es.passes).toFixed(4) : null,
    stats: es ? { passes: es.passes, tokens: es.tokens, drafted: es.eagleDrafted, accepted: es.eagleAccepted, kHist: es.kHist ?? null, batches: es.batches, noopRounds: es.noopRounds, overshootTokens: es.overshootTokens } : null,
    mtpInfo: e.lastMtpInfo,
  };
};

w.__ready = true;
