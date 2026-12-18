// SPDX-License-Identifier: Apache-2.0
// Whole-row slicing of one GGML weight matrix for a device whose limits cannot hold it in one buffer or one binding.
//
// A WebGPU 1.0 floor device grants maxStorageBufferBindingSize 134,217,728 and maxBufferSize 268,435,456. The embedding table and the
// output head of most small models are larger than the first (Ternary-Bonsai-2-2B Q2_0: 248,320 rows x 640 B = 158,924,800 B) and some
// are larger than the second (Llama-3.2-3B Q6_K: 128,256 rows x 2,544 B = 326,283,264 B). Rows of a GGML matrix are independent runs of
// whole blocks, so the matrix is cut between rows: each slice is its own GPUBuffer, the head GEMV runs once per slice into the slice's
// part of the logits, and the embedding gather runs once per slice with the slice's [rowStart, rowEnd).
//
// The arithmetic follows ../../tableSplit.ts (planTableSplit): rowsPerSlice = floor(min(maxStorageBufferBindingSize, maxBufferSize) / rowBytes),
// then rounded DOWN to a multiple of 64. 64 keeps the head GEMV's destination binding offset (row0 * 4 B) on the 256 B
// minStorageBufferOffsetAlignment and keeps every slice start on a whole tile of the Q2 / Q1 multi-row GEMV (R = 8). A matrix that fits
// is ONE slice that starts at row 0, so a device with room for it (the M1 grants 4 GiB) builds exactly what it always built.

/** Slice starts are multiples of this many rows (256 B of f32 logits). */
export const ROW_SPLIT_ALIGN = 64;

export interface RowSplitLimits {
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
}

export interface RowSlice {
  /** First row of the slice in the whole matrix. */
  row0: number;
  rows: number;
  /** Byte offset of the slice in the whole (GPU layout) matrix, row0 * rowBytes. */
  byteOffset: number;
  bytes: number;
}

export interface RowSplitPlan {
  rows: number;
  /** Bytes of one row in the GPU layout (after repackForGpu). */
  rowBytes: number;
  totalBytes: number;
  /** min(maxStorageBufferBindingSize, maxBufferSize). */
  limitBytes: number;
  /** Rows per slice (every slice but the last has exactly this many). */
  rowsPerSlice: number;
  slices: RowSlice[];
  /** True when the whole matrix is one slice. */
  single: boolean;
}

/** WebGPU 1.0 specification defaults: what a device gets when requestDevice names no requiredLimits. */
export const WEBGPU_FLOOR_LIMITS = {
  maxStorageBufferBindingSize: 134_217_728,
  maxBufferSize: 268_435_456,
  maxStorageBuffersPerShaderStage: 8,
  maxComputeWorkgroupStorageSize: 16_384,
  maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256,
  maxComputeWorkgroupsPerDimension: 65_535,
  minStorageBufferOffsetAlignment: 256,
} as const;

/** Plan the whole-row slices of a `rows` x `rowBytes` matrix under `lim`. Throws when 64 rows do not fit one binding. */
export function planRowSplit(rows: number, rowBytes: number, lim: RowSplitLimits): RowSplitPlan {
  if (!(Number.isInteger(rows) && rows > 0)) throw Error(`rowSplit: rows must be a positive integer, got ${rows}`);
  if (!(Number.isInteger(rowBytes) && rowBytes > 0 && rowBytes % 4 === 0)) throw Error(`rowSplit: rowBytes must be a positive multiple of 4, got ${rowBytes}`);
  const limitBytes = Math.min(Math.trunc(lim.maxStorageBufferBindingSize), Math.trunc(lim.maxBufferSize));
  const totalBytes = rows * rowBytes;
  if (totalBytes <= limitBytes) {
    return { rows, rowBytes, totalBytes, limitBytes, rowsPerSlice: rows, slices: [{ row0: 0, rows, byteOffset: 0, bytes: totalBytes }], single: true };
  }
  const fit = Math.floor(limitBytes / rowBytes);
  const rowsPerSlice = fit - (fit % ROW_SPLIT_ALIGN);
  if (rowsPerSlice < ROW_SPLIT_ALIGN) {
    throw Error(`rowSplit: ${ROW_SPLIT_ALIGN} rows of ${rowBytes} B do not fit a ${limitBytes} B storage binding`);
  }
  const slices: RowSlice[] = [];
  for (let row0 = 0; row0 < rows; row0 += rowsPerSlice) {
    const n = Math.min(rowsPerSlice, rows - row0);
    slices.push({ row0, rows: n, byteOffset: row0 * rowBytes, bytes: n * rowBytes });
  }
  return { rows, rowBytes, totalBytes, limitBytes, rowsPerSlice, slices, single: false };
}
