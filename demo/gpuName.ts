// SPDX-License-Identifier: Apache-2.0
// The GPU name printed on cards, posts and scoreboard submissions. Chrome often reports only "Apple GPU" on Apple
// Silicon or "NVIDIA (Blackwell)" on Windows, so the visitor can name their chip once. The browser's own string stays
// in every JSON payload as `adapter`, so a maintainer can always see what the browser said. The label is kept in
// localStorage per adapter string: a different GPU starts from its own browser name again.

const KEY = 'yx-gpu-label';
const MAX = 48;

const PRESETS: Record<string, string[]> = {
  apple: ['Apple M1', 'Apple M1 Pro', 'Apple M1 Max', 'Apple M1 Ultra', 'Apple M2', 'Apple M2 Pro', 'Apple M2 Max', 'Apple M2 Ultra',
    'Apple M3', 'Apple M3 Pro', 'Apple M3 Max', 'Apple M3 Ultra', 'Apple M4', 'Apple M4 Pro', 'Apple M4 Max', 'Apple M5'],
  nvidia: ['NVIDIA GeForce RTX 5090', 'NVIDIA GeForce RTX 5080', 'NVIDIA GeForce RTX 5070 Ti', 'NVIDIA GeForce RTX 5070', 'NVIDIA GeForce RTX 5060',
    'NVIDIA GeForce RTX 4090', 'NVIDIA GeForce RTX 4080', 'NVIDIA GeForce RTX 4070', 'NVIDIA GeForce RTX 4060', 'NVIDIA GeForce RTX 3090',
    'NVIDIA GeForce RTX 3080', 'NVIDIA GeForce RTX 3070', 'NVIDIA GeForce RTX 3060'],
  amd: ['AMD Radeon RX 9070 XT', 'AMD Radeon RX 7900 XTX', 'AMD Radeon RX 7800 XT', 'AMD Radeon RX 7600', 'AMD Radeon 890M', 'AMD Radeon 780M'],
  intel: ['Intel Arc B580', 'Intel Arc A770', 'Intel Arc 140V', 'Intel Iris Xe Graphics', 'Intel UHD Graphics'],
  qualcomm: ['Qualcomm Adreno X1-85'],
};

/** Presets with the adapter's own vendor first. */
export function gpuPresets(vendor: string): string[] {
  const v = vendor.toLowerCase();
  const first = Object.keys(PRESETS).find((k) => v.includes(k));
  return [...(first ? PRESETS[first]! : []), ...Object.entries(PRESETS).filter(([k]) => k !== first).flatMap(([, list]) => list)];
}

/** A name the browser gave without the chip: "Apple GPU", "NVIDIA (Blackwell)", "GPU (name hidden)". */
export const isGeneric = (name: string): boolean => /^apple gpu$|\(|name hidden|^your gpu$|^gpu$/i.test(name.trim());

/** Trim, drop control, bidi override and markup characters, collapse spaces, cap the length. */
export function cleanLabel(s: string): string {
  return s.replace(/[\u0000-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069<>'"`\\]/g, '').replace(/\s+/g, ' ').trim().slice(0, MAX);
}

let reported = '';
let vendor = '';
let label = '';
const subs = new Set<(name: string) => void>();

/** Called once the adapter is detected. Restores a label saved for this same adapter string. */
export function initGpuName(browserName: string, adapterVendor: string): void {
  reported = browserName; vendor = adapterVendor;
  label = '';
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? 'null') as { reported?: string; label?: string } | null;
    if (saved && saved.reported === browserName && typeof saved.label === 'string') label = cleanLabel(saved.label);
  } catch { /* private mode or bad JSON */ }
  subs.forEach((f) => f(gpuLabel()));
}

/** The name to print: the visitor's label, or the browser's. */
export const gpuLabel = (): string => label || reported || 'Your GPU';
export const gpuReported = (): string => reported;
export const gpuVendor = (): string => vendor;

export function setGpuLabel(s: string): void {
  const next = cleanLabel(s);
  const v = next === reported ? '' : next;
  if (v === label) return;
  label = v;
  try {
    if (label) localStorage.setItem(KEY, JSON.stringify({ reported, label }));
    else localStorage.removeItem(KEY);
  } catch { /* private mode */ }
  subs.forEach((f) => f(gpuLabel()));
}

export function onGpuLabel(f: (name: string) => void): () => void {
  subs.add(f);
  return () => subs.delete(f);
}
