// SPDX-License-Identifier: Apache-2.0
// Plain-sentence errors for youxai-webgpu: every hard failure explains why the machine cannot run a model
// in one plain sentence and names what will work instead. Technical details stay in `.detail` for bug reports.

export type EngineErrorCode =
  | 'NO_WEBGPU'
  | 'NO_ADAPTER'
  | 'DEVICE_LOST'
  | 'OUT_OF_MEMORY'
  | 'BUFFER_LIMIT'
  | 'WORKGROUP_LIMIT'
  | 'SELF_TEST_FAILED'
  | 'NAN_OUTPUT'
  | 'GPU_TIMEOUT'
  | 'UNSUPPORTED_MODEL'
  | 'UNSUPPORTED_QUANT'
  | 'CONTEXT_EXCEEDED'
  | 'STORAGE_QUOTA'
  | 'FILE_CHANGED'
  | 'DISPOSED'
  | 'NETWORK'
  | 'VALIDATION';

export class EngineError extends Error {
  readonly code: EngineErrorCode;
  readonly reason: string;
  readonly suggestion: string;
  readonly detail?: string;

  constructor(code: EngineErrorCode, reason: string, suggestion: string, detail?: string) {
    super(`${reason} ${suggestion}`);
    this.name = 'EngineError';
    this.code = code;
    this.reason = reason;
    this.suggestion = suggestion;
    if (detail) this.detail = detail;
  }
}

const fmtMiB = (bytes: number): string => `${Math.round(bytes / 1048576)} MiB`;

export function noWebGpuError(): EngineError {
  return new EngineError(
    'NO_WEBGPU',
    'No WebGPU adapter is available because this browser does not have WebGPU turned on.',
    'Open this page in desktop Chrome, Edge, Firefox, or Safari 26+ with WebGPU enabled.',
  );
}

export function noAdapterError(detail?: string): EngineError {
  return new EngineError(
    'NO_ADAPTER',
    'WebGPU is available, but this browser could not find a working graphics adapter.',
    'Turn on hardware acceleration in browser settings, update your graphics driver, or try Chrome or Edge.',
    detail,
  );
}

export function deviceLostError(detail?: string): EngineError {
  return new EngineError(
    'DEVICE_LOST',
    'The GPU reset or disconnected while running the model.',
    'Reload the engine to recover; on a slow GPU or Windows laptop, use a smaller prompt or model to stay under the 2 second GPU reset limit.',
    detail,
  );
}

export function outOfMemoryError(detail?: string): EngineError {
  return new EngineError(
    'OUT_OF_MEMORY',
    'This GPU ran out of memory while loading or running the model.',
    'Close other GPU-heavy tabs, lower maxContext, or try a smaller model such as SmolLM2-360M or Qwen3-0.6B.',
    detail,
  );
}

export function bufferLimitError(needBytes: number, limitBytes: number, tensorName?: string): EngineError {
  const what = tensorName ? `Model tensor ${tensorName}` : 'This model';
  return new EngineError(
    'BUFFER_LIMIT',
    `${what} needs a ${fmtMiB(needBytes)} GPU buffer, but this device only allows ${fmtMiB(limitBytes)}.`,
    'Try a smaller or more strongly quantized model (such as SmolLM2-360M Q4_0 or Qwen3-0.6B Q4_K_M), or a browser with larger WebGPU buffer limits.',
    `need=${needBytes} limit=${limitBytes}${tensorName ? ` tensor=${tensorName}` : ''}`,
  );
}

export function workgroupLimitError(detail?: string): EngineError {
  return new EngineError(
    'WORKGROUP_LIMIT',
    'This GPU has a smaller compute workgroup limit than these model kernels require.',
    'Try a smaller model or a browser that exposes standard WebGPU 1.0 compute limits (16 KB workgroup memory and 256 invocations).',
    detail,
  );
}

export function selfTestFailedError(detail?: string): EngineError {
  return new EngineError(
    'SELF_TEST_FAILED',
    'This GPU returned wrong math results on the engine self-test across all kernel tiers.',
    'Update your graphics driver or try another WebGPU browser on this machine so wrong answers are not produced.',
    detail,
  );
}

export function nanOutputError(where: string, detail?: string): EngineError {
  return new EngineError(
    'NAN_OUTPUT',
    `The GPU produced invalid (NaN) numbers during ${where}, so generation stopped instead of printing garbage.`,
    'Reload with precision: "f32" and reduce: "workgroup", or switch browsers or update your graphics driver.',
    detail,
  );
}

export function gpuTimeoutError(timeoutMs: number, where: string): EngineError {
  const secs = Math.round(timeoutMs / 1000);
  return new EngineError(
    'GPU_TIMEOUT',
    `The GPU did not finish ${where} within ${secs} seconds.`,
    'Close heavy GPU apps, shorten the prompt, or switch to a smaller model.',
    `timeoutMs=${timeoutMs} stage=${where}`,
  );
}

export function contextExceededError(needTokens: number, maxContext: number): EngineError {
  return new EngineError(
    'CONTEXT_EXCEEDED',
    `This prompt and reply need ${needTokens} tokens, which exceeds the ${maxContext} token context limit.`,
    'Shorten the prompt, ask for fewer output tokens, or reload the engine with a larger maxContext.',
    `need=${needTokens} maxContext=${maxContext}`,
  );
}

export function unsupportedModelError(arch: string, supported: readonly string[]): EngineError {
  return new EngineError(
    'UNSUPPORTED_MODEL',
    `Model architecture "${arch}" is not supported by this engine.`,
    `Try a supported GGUF architecture instead (${supported.join(', ')}).`,
    `arch=${arch}`,
  );
}

export function unsupportedQuantError(quantName: string): EngineError {
  return new EngineError(
    'UNSUPPORTED_QUANT',
    `Weight quantization format "${quantName}" is not supported by this engine.`,
    'Use a standard Q4_K_M, Q4_0, Q5_0, Q6_K, Q8_0, Q1_0, or Q2_0 GGUF build of the model instead.',
    `quant=${quantName}`,
  );
}

export function storageQuotaError(needBytes?: number, freeBytes?: number, detail?: string): EngineError {
  const sizes = typeof needBytes === 'number' && typeof freeBytes === 'number'
    ? `This model needs about ${fmtMiB(needBytes)} of browser storage, but only about ${fmtMiB(Math.max(0, freeBytes))} is free.`
    : 'This browser does not have enough free storage quota to save this model.';
  return new EngineError(
    'STORAGE_QUOTA',
    sizes,
    'Delete an older cached model with deleteCachedModel(), free disk space, or load with cache: "none".',
    detail ?? (typeof needBytes === 'number' ? `need=${needBytes} free=${freeBytes ?? 'unknown'}` : undefined),
  );
}

/** Check an f32 output array for NaN or Infinity so invalid GPU math never slips through silently. */
export function assertFiniteFloat32(values: ArrayLike<number>, where: string): void {
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (!Number.isFinite(v)) {
      throw nanOutputError(where, `non-finite value ${String(v)} at index ${i}`);
    }
  }
}

/** Normalize raw WebGPU, network, or runtime errors into a plain-sentence EngineError. */
export function fileChangedError(url: string, detail?: string): EngineError {
  return new EngineError(
    'FILE_CHANGED',
    `The model file at ${url} changed on the server while it was downloading, so the partial download was discarded instead of mixing two versions.`,
    'Retry the load, or pin the URL to an immutable commit or revision.',
    detail,
  );
}

export function classifyEngineError(err: unknown): EngineError {
  if (err instanceof EngineError) return err;
  const raw = err instanceof Error ? err.message : String(err);
  if (/no WebGPU adapter/i.test(raw)) return noAdapterError(raw);
  if (/out of memory|OutOfMemory|failed to allocate|allocation failed/i.test(raw)) return outOfMemoryError(raw);
  if (/device.*lost|GPUDevice.*lost|destroyed|TDR/i.test(raw)) return deviceLostError(raw);
  if (/maxBufferSize|maxStorageBufferBindingSize|storage binding|buffer.*size.*exceed/i.test(raw)) {
    return new EngineError(
      'BUFFER_LIMIT',
      'This model needs a larger GPU buffer than this browser and graphics chip allow.',
      'Try a smaller or more strongly quantized model (such as SmolLM2-360M Q4_0 or Qwen3-0.6B Q4_K_M).',
      raw,
    );
  }
  if (/maxComputeWorkgroupStorageSize|maxComputeInvocationsPerWorkgroup|workgroup/i.test(raw)) return workgroupLimitError(raw);
  if (/context \d+ exceeds \d+/i.test(raw)) {
    const m = /context (\d+) exceeds (\d+)/i.exec(raw);
    if (m) return contextExceededError(Number(m[1]), Number(m[2]));
  }
  if (/QuotaExceededError|quota.*exceeded|not enough.*space|NS_ERROR_DOM_QUOTA_REACHED/i.test(raw)) {
    return storageQuotaError(undefined, undefined, raw);
  }
  if (/Failed to fetch|NetworkError|Load failed|HTTP \d{3}|fetch failed/i.test(raw)) {
    return new EngineError(
      'NETWORK',
      'The model download failed before all weights arrived.',
      'Check your internet connection or any content blocker, then try loading again.',
      raw,
    );
  }
  return new EngineError(
    'VALIDATION',
    'The WebGPU engine hit an unexpected graphics error.',
    'Try reloading with precision: "f32" and reduce: "workgroup", or switch to Chrome or Edge.',
    raw,
  );
}
