// SPDX-License-Identifier: Apache-2.0
// Adapter detection: the GPU's name as well as Chrome allows, its capability flags, and whether Qwen3.5-2B runs on
// it. Free and instant: no device, no GPU work. The 10 second probe (gpuProbe.ts) needs only `webgpu`.
import { SUBGROUP_HINT } from './loader';
import { isSubgroupSizeSupported } from '../src/decoder/engine';

export type KernelTier = 'fast-sg32-f16' | 'portable-wg-f16' | 'portable-wg-f32';

export type HW = {
  webgpu: boolean; adapterOk: boolean;
  /** Best display name: "Apple M1", "NVIDIA (Blackwell)", ... */
  name: string; vendor: string; arch: string;
  f16: boolean; subgroups: boolean; sg32: boolean | null; sgText: string; maxBufferMiB: number;
  /** Kernel tier selected for Qwen3.5-2B on this adapter. */
  tier?: KernelTier;
  /** Qwen3.5-2B runs here. */
  ok: boolean; why: string; hint?: string;
  browser: string; os: string; phone: boolean;
};

const VENDOR: Record<string, string> = { nvidia: 'NVIDIA', amd: 'AMD', intel: 'Intel', apple: 'Apple', qualcomm: 'Qualcomm', arm: 'Arm' };
const cap = (s: string) => s.replace(/(^|[-\s])([a-z])/g, (_m, p, c) => `${p}${c.toUpperCase()}`).replace(/-/g, ' ');

export function agent(): { browser: string; os: string; phone: boolean } {
  const ua = navigator.userAgent;
  const m = ua.match(/Edg\/(\d+)/) ?? ua.match(/Chrome\/(\d+)/) ?? ua.match(/Firefox\/(\d+)/) ?? ua.match(/Version\/(\d+).*Safari/);
  const name = /Edg\//.test(ua) ? 'Edge' : /Chrome\//.test(ua) ? 'Chrome' : /Firefox\//.test(ua) ? 'Firefox' : /Safari\//.test(ua) ? 'Safari' : 'Browser';
  const ipad = /Macintosh/.test(ua) && navigator.maxTouchPoints > 1;
  const os = /iPhone|iPad|iPod/.test(ua) || ipad ? 'iOS' : /Mac OS X/.test(ua) ? 'macOS' : /Windows/.test(ua) ? 'Windows' : /Android/.test(ua) ? 'Android' : /Linux/.test(ua) ? 'Linux' : 'an unknown OS';
  const phone = /iPhone|iPod|Android.*Mobile|Mobile Safari/.test(ua);
  return { browser: `${name}${m ? ` ${m[1]}` : ''}`, os, phone };
}

const NO_WEBGPU_HINT = 'Try desktop Chrome or Edge on Apple Silicon or an NVIDIA GPU. The recorded race and receipts on this page still work.';
const stripCtrl = (s: string) => s.replace(/[\u0000-\u001f\u007f-\u009f]/g, '').trim();

/** Name an adapter from its info. Chrome often reports only "nvidia" and "blackwell"; Safari reports "apple" / "apple". */
export function adapterName(info: GPUAdapterInfo | undefined): string {
  const vendorRaw = info?.vendor ? stripCtrl(info.vendor) : '';
  const archRaw = info?.architecture ? stripCtrl(info.architecture) : '';
  const v = vendorRaw ? (VENDOR[vendorRaw.toLowerCase()] ?? cap(vendorRaw)) : '';
  const d = stripCtrl(info?.description || info?.device || '');
  if (d) {
    if (v === 'Apple' && d.toLowerCase() === 'apple') return 'Apple GPU';
    return v && !d.toLowerCase().includes(v.toLowerCase()) ? `${v} ${d}` : d;
  }
  if (v && archRaw) {
    // Apple reports the family as the architecture ("metal-3"); the chip name isn't exposed.
    return v === 'Apple' ? 'Apple GPU' : `${v} (${cap(archRaw)})`;
  }
  return v || 'GPU (name hidden)';
}

export async function detect(): Promise<HW> {
  const a = agent();
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  const base: HW = { webgpu: !!gpu, adapterOk: false, name: 'No WebGPU', vendor: '', arch: '', f16: false, subgroups: false, sg32: null, sgText: '', maxBufferMiB: 0, ok: false, why: '', ...a };
  if (!gpu) return { ...base, why: 'This browser has no WebGPU.', hint: NO_WEBGPU_HINT };
  let adapter: GPUAdapter | null = null;
  try { adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch { adapter = null; }
  if (!adapter) return { ...base, name: 'No GPU adapter', why: 'WebGPU is present but no GPU adapter was granted.', hint: NO_WEBGPU_HINT };
  try {
    const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
    const sg = info as (GPUAdapterInfo & { subgroupMinSize?: number; subgroupMaxSize?: number }) | undefined;
    const subgroups = adapter.features.has('subgroups');
    const sgMin = Number(sg?.subgroupMinSize), sgMax = Number(sg?.subgroupMaxSize);
    const sgKnown = Number.isFinite(sgMin) && sgMin > 0 && Number.isFinite(sgMax) && sgMax > 0;
    const sg32 = !subgroups ? false : sgKnown ? isSubgroupSizeSupported(sgMin, sgMax) : null;
    const out: HW = {
      ...base, adapterOk: true, name: adapterName(info), vendor: stripCtrl(info?.vendor ?? ''), arch: stripCtrl(info?.architecture ?? ''),
      f16: adapter.features.has('shader-f16'), subgroups, sg32,
      sgText: sgKnown ? (sgMin === sgMax ? `sg${sgMin}` : `sg${sgMin}-${sgMax}`) : subgroups ? 'sg' : '',
      maxBufferMiB: Math.floor(Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize) / 2 ** 20),
    };
    // iOS Safari (WebKit mobile) is not verified with the hybrid kernels yet.
    // Desktop macOS Safari 26+ with WebGPU runs cleanly on the portable-wg-f16 / portable-wg-f32 tiers.
    if (a.os === 'iOS') {
      return { ...out, why: 'iOS browsers are not verified for Qwen3.5 yet.', hint: SUBGROUP_HINT };
    }
    if (!out.f16) {
      return { ...out, ok: true, tier: 'portable-wg-f32', why: 'WebGPU is ready (portable f32 kernel tier; no shader-f16).' };
    }
    if (!subgroups) {
      return { ...out, ok: true, tier: 'portable-wg-f16', why: 'WebGPU is ready (portable workgroup f16 kernel tier; no subgroups).' };
    }
    if (sg32 === false) {
      const lanes = sgKnown && sgMin !== sgMax
        ? `variable ${sgMin} to ${sgMax} lane`
        : `${out.sgText.replace('sg', '')}-lane`;
      return { ...out, ok: true, tier: 'portable-wg-f16', why: `WebGPU is ready (portable workgroup f16 kernel tier for ${lanes} subgroups).` };
    }
    return { ...out, ok: true, tier: 'fast-sg32-f16', why: 'WebGPU with shader-f16 and subgroups is ready.' };
  } catch {
    return { ...base, name: 'No GPU adapter', why: 'Could not read WebGPU adapter capabilities.', hint: NO_WEBGPU_HINT };
  }
}

/** The status row sentence from the copy deck. */
export function statusLine(hw: HW): string {
  if (!hw.webgpu || !hw.adapterOk) return 'This browser has no WebGPU. The recorded runs below still play.';
  return hw.ok ? `${hw.name}. Ready for Qwen3.5-2B.` : `${hw.name}. The 10 s test works here. Qwen3.5-2B doesn't yet.`;
}
