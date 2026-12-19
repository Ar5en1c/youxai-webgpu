// SPDX-License-Identifier: Apache-2.0
// v0.4: keep exportPrefix() blobs in the browser's Origin Private File System, so a prefix survives the tab. One file per key under the
// `youxai-prefix-state` directory. Every call degrades cleanly where OPFS is missing (Node, older browsers, some private modes): save and delete
// return false and load returns null, nothing throws for a missing API.

export const PREFIX_OPFS_DIR = 'youxai-prefix-state';

type Dir = FileSystemDirectoryHandle;

/** True when this environment has an OPFS root (navigator.storage.getDirectory). */
export function hasOpfs(): boolean {
  const s = (globalThis as { navigator?: { storage?: { getDirectory?: unknown } } }).navigator?.storage;
  return typeof s?.getDirectory === 'function';
}

/** A key becomes a file name: letters, digits, '.', '_' and '-' are kept, anything else is %XX escaped, so distinct keys never collide. */
export function prefixOpfsFileName(key: string): string {
  if (typeof key !== 'string' || key.length === 0) throw Error('prefix OPFS: a key is a non-empty string');
  if (key.length > 200) throw Error('prefix OPFS: a key is at most 200 characters');
  const bytes = new TextEncoder().encode(key);
  let out = '';
  for (const b of bytes) {
    const c = String.fromCharCode(b);
    out += /[A-Za-z0-9._-]/.test(c) && b < 128 ? c : `%${b.toString(16).toUpperCase().padStart(2, '0')}`;
  }
  if (out === '.' || out === '..') out = out.replace(/\./g, '%2E');
  return `${out}.yxpf`;
}

async function dir(create: boolean): Promise<Dir | null> {
  if (!hasOpfs()) return null;
  try {
    const root = await (globalThis as unknown as { navigator: { storage: { getDirectory(): Promise<Dir> } } }).navigator.storage.getDirectory();
    return await root.getDirectoryHandle(PREFIX_OPFS_DIR, { create });
  } catch (e) {
    if (!create && (e as DOMException)?.name === 'NotFoundError') return null;
    throw e;
  }
}

/** Write `blob` under `key` (replacing any earlier file). False when there is no OPFS here. */
export async function savePrefixToOpfs(key: string, blob: Uint8Array): Promise<boolean> {
  const name = prefixOpfsFileName(key);
  const d = await dir(true);
  if (!d) return false;
  const fh = await d.getFileHandle(name, { create: true });
  const w = await (fh as FileSystemFileHandle & { createWritable(o?: { keepExistingData?: boolean }): Promise<FileSystemWritableFileStream> }).createWritable({ keepExistingData: false });
  try {
    await w.write(blob as unknown as FileSystemWriteChunkType);
    await w.close();
  } catch (e) { await w.abort().catch(() => {}); throw e; }
  return true;
}

/** The bytes saved under `key`, or null when there is no such file or no OPFS. */
export async function loadPrefixFromOpfs(key: string): Promise<Uint8Array | null> {
  const name = prefixOpfsFileName(key);
  const d = await dir(false);
  if (!d) return null;
  let fh: FileSystemFileHandle;
  try { fh = await d.getFileHandle(name); } catch (e) { if ((e as DOMException)?.name === 'NotFoundError') return null; throw e; }
  const f = await fh.getFile();
  return new Uint8Array(await f.arrayBuffer());
}

/** Remove the file of `key`. False when it did not exist or there is no OPFS. */
export async function deletePrefixFromOpfs(key: string): Promise<boolean> {
  const name = prefixOpfsFileName(key);
  const d = await dir(false);
  if (!d) return false;
  try { await d.removeEntry(name); return true; } catch (e) { if ((e as DOMException)?.name === 'NotFoundError') return false; throw e; }
}

/** Keys of every saved prefix (decoded back from the file names). Empty without OPFS. */
export async function listPrefixesInOpfs(): Promise<string[]> {
  const d = await dir(false);
  if (!d) return [];
  const out: string[] = [];
  for await (const [name] of (d as unknown as { entries(): AsyncIterable<[string, FileSystemHandle]> }).entries()) {
    if (!name.endsWith('.yxpf')) continue;
    const enc = name.slice(0, -5), bytes: number[] = [];
    for (let i = 0; i < enc.length; i++) {
      if (enc[i] === '%') { bytes.push(parseInt(enc.slice(i + 1, i + 3), 16)); i += 2; } else bytes.push(enc.charCodeAt(i));
    }
    out.push(new TextDecoder().decode(new Uint8Array(bytes)));
  }
  return out.sort();
}
