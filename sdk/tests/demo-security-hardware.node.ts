// SPDX-License-Identifier: Apache-2.0
// Offline regression tests for demo hardware detection parity with the decoder engine,
// Hugging Face URL override allowlist / custom-weights labeling, and GPUDevice cleanup on failed loads.
import { isSubgroupSizeSupported, Qwen3Engine } from '../../src/decoder/engine';
import { detect, statusLine } from '../../demo/hardware';
import {
  isTrustedWeightUrl,
  isTrustedWeightHost,
  isCustomWeightConfig,
  parseWeightParams,
  modelIdOf,
  formatReadyStatus,
} from '../../demo/loader';
import { MODEL_CONFIG, DEFAULT_MODEL, DEFAULT_DRAFTER } from '../../demo/model';
import { calibration, project } from '../../demo/gpuProbe';
import board from '../../demo/scoreboard.json';

let failed = 0, passed = 0;
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try {
    await fn();
    passed += 1;
    console.log(`PASS  ${name}`);
  } catch (e) {
    failed += 1;
    console.error(`FAIL  ${name}: ${e instanceof Error ? e.message : String(e)}`);
  }
}
function assert(c: unknown, m: string): asserts c { if (!c) throw new Error(m); }

async function withNavigator<T>(nav: Record<string, unknown>, fn: () => Promise<T>): Promise<T> {
  const prev = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', { value: nav, configurable: true, writable: true });
  try {
    return await fn();
  } finally {
    if (prev) Object.defineProperty(globalThis, 'navigator', prev);
    else delete (globalThis as Record<string, unknown>).navigator;
  }
}

function makeAdapter(opts: {
  vendor: string;
  architecture?: string;
  description?: string;
  features?: string[];
  subgroupMinSize?: number;
  subgroupMaxSize?: number;
  device?: Record<string, unknown>;
}) {
  const feats = new Set(opts.features ?? ['shader-f16', 'subgroups']);
  return {
    features: { has: (f: string) => feats.has(f) },
    info: {
      vendor: opts.vendor,
      architecture: opts.architecture ?? '',
      device: '',
      description: opts.description ?? '',
      subgroupMinSize: opts.subgroupMinSize,
      subgroupMaxSize: opts.subgroupMaxSize,
    },
    limits: {
      maxBufferSize: 1024 * 1024 * 1024,
      maxStorageBufferBindingSize: 1024 * 1024 * 1024,
      maxStorageBuffersPerShaderStage: 10,
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
    },
    requestDevice: async () => opts.device ?? {
      features: { has: () => false },
      addEventListener: () => {},
      lost: new Promise(() => {}),
      destroy: () => {},
    },
  };
}

const CHROME_UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36';

export async function main(_args: string[] = []): Promise<number> {
  await check('subgroups: Intel 8..32 routes to portable-wg-f16 tier in both engine rule and demo detect()', async () => {
    assert(isSubgroupSizeSupported(8, 32) === false, 'engine should reject 8..32 for fast sg32 path');
    const adapter = makeAdapter({ vendor: 'intel', architecture: 'gen-12lp', subgroupMinSize: 8, subgroupMaxSize: 32 });
    const hw = await withNavigator(
      { userAgent: CHROME_UA, maxTouchPoints: 0, gpu: { requestAdapter: async () => adapter } },
      () => detect(),
    );
    assert(hw.adapterOk === true, 'adapterOk');
    assert(hw.sg32 === false, `expected sg32=false, got ${hw.sg32}`);
    assert(hw.ok === true, `expected ok=true for Intel portable tier, got ${hw.ok}`);
    assert(hw.tier === 'portable-wg-f16', `expected portable-wg-f16 tier for Intel, got ${hw.tier}`);
    assert(hw.sgText === 'sg8-32', `expected sg8-32, got ${hw.sgText}`);
    assert(hw.why.includes('portable workgroup f16') && hw.why.includes('variable 8 to 32 lane subgroups'), `unexpected why: ${hw.why}`);
    assert(statusLine(hw) === 'Intel (Gen 12lp). Ready for Qwen3.5-2B.', `unexpected statusLine: ${statusLine(hw)}`);
  });

  await check('subgroups: Apple/NVIDIA 32..32 picks fast-sg32-f16, AMD 64..64 picks portable-wg-f16, no-f16 picks portable-wg-f32', async () => {
    assert(isSubgroupSizeSupported(32, 32) === true, '32..32 should pass');
    assert(isSubgroupSizeSupported(64, 64) === false, '64..64 should fail');
    const nv = makeAdapter({ vendor: 'nvidia', architecture: 'blackwell', subgroupMinSize: 32, subgroupMaxSize: 32 });
    const hwNv = await withNavigator(
      { userAgent: CHROME_UA, maxTouchPoints: 0, gpu: { requestAdapter: async () => nv } },
      () => detect(),
    );
    assert(hwNv.ok === true && hwNv.sg32 === true && hwNv.tier === 'fast-sg32-f16', 'NVIDIA 32..32 should be fast-sg32-f16');
    assert(statusLine(hwNv) === 'NVIDIA (Blackwell). Ready for Qwen3.5-2B.', `statusLine: ${statusLine(hwNv)}`);

    const amd = makeAdapter({ vendor: 'amd', architecture: 'rdna-3', subgroupMinSize: 64, subgroupMaxSize: 64 });
    const hwAmd = await withNavigator(
      { userAgent: CHROME_UA, maxTouchPoints: 0, gpu: { requestAdapter: async () => amd } },
      () => detect(),
    );
    assert(hwAmd.ok === true && hwAmd.sg32 === false && hwAmd.tier === 'portable-wg-f16', 'AMD 64..64 should route to portable-wg-f16');
    assert(hwAmd.why.includes('64-lane subgroups'), `unexpected AMD why: ${hwAmd.why}`);

    const noF16 = makeAdapter({ vendor: 'intel', architecture: 'gen-11', features: [] });
    const hwNoF16 = await withNavigator(
      { userAgent: CHROME_UA, maxTouchPoints: 0, gpu: { requestAdapter: async () => noF16 } },
      () => detect(),
    );
    assert(hwNoF16.ok === true && hwNoF16.f16 === false && hwNoF16.tier === 'portable-wg-f32', 'adapter without shader-f16 should route to portable-wg-f32');
  });

  await check('subgroups: demo detect() agrees with engine isSubgroupSizeSupported() across ranges', async () => {
    const cases: [number, number, boolean][] = [
      [4, 4, false],
      [8, 16, false],
      [8, 32, false],
      [16, 32, false],
      [32, 32, true],
      [32, 64, false],
      [64, 64, false],
    ];
    for (const [min, max, expectSg32] of cases) {
      assert(isSubgroupSizeSupported(min, max) === expectSg32, `engine rule mismatch for ${min}..${max}`);
      const adapter = makeAdapter({ vendor: 'nvidia', subgroupMinSize: min, subgroupMaxSize: max });
      const hw = await withNavigator(
        { userAgent: CHROME_UA, maxTouchPoints: 0, gpu: { requestAdapter: async () => adapter } },
        () => detect(),
      );
      const expectTier = expectSg32 ? 'fast-sg32-f16' : 'portable-wg-f16';
      assert(hw.sg32 === expectSg32 && hw.ok === true && hw.tier === expectTier, `demo mismatch for ${min}..${max}: sg32=${hw.sg32} ok=${hw.ok} tier=${hw.tier}`);
    }
    // Unreported subgroup bounds stay null in demo (deferred to engine runtime self-test).
    assert(isSubgroupSizeSupported(undefined, undefined) === true, 'unreported sgMin defers to self-test');
    const unknownAdapter = makeAdapter({ vendor: 'apple', architecture: 'metal-3' });
    const hwUnknown = await withNavigator(
      { userAgent: CHROME_UA, maxTouchPoints: 0, gpu: { requestAdapter: async () => unknownAdapter } },
      () => detect(),
    );
    assert(hwUnknown.sg32 === null && hwUnknown.ok === true && hwUnknown.tier === 'fast-sg32-f16', 'unreported bounds should defer to self-test');
  });

  await check('urls: allowlist accepts /Ar5en1c/<repo>/resolve/main and loopback, rejects third-party HF repos, PR SHAs, refs/pr, and traversal', () => {
    const allowed = [
      DEFAULT_MODEL,
      DEFAULT_DRAFTER,
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main/model.safetensors',
      'https://huggingface.co/Ar5en1c/other-repo/resolve/main',
      'http://localhost:5310/weights',
      'http://127.0.0.1:8080/qwen3.5-2b-g32-d8-v140k-broad',
      'http://[::1]:8000/weights',
    ];
    for (const raw of allowed) {
      const u = new URL(raw);
      assert(isTrustedWeightUrl(u) && isTrustedWeightHost(u), `should allow ${raw}`);
    }

    const blocked = [
      'https://huggingface.co/attacker/evil-qwen/resolve/main',
      'https://huggingface.co/attacker/evil-qwen/resolve/main/d.eagl1',
      'https://huggingface.co/Ar5en1c-evil/repo/resolve/main',
      'https://huggingface.co/ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main',
      'https://huggingface.co/Ar5en1c/',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/0123456789abcdef0123456789abcdef01234567/model.safetensors',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/0123456789abcdef0123456789abcdef01234567',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/refs/pr/1/model.safetensors',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/refs%2Fpr%2F1/model.safetensors',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/raw/0123456789abcdef0123456789abcdef01234567/model.safetensors',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/MAIN/model.safetensors',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main?download=true',
      'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main#frag',
      'http://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main',
      'https://huggingface.co/Ar5en1c/../attacker/evil/resolve/main',
      'https://huggingface.co/Ar5en1c/%2e%2e/attacker/evil/resolve/main',
      'https://huggingface.co/Ar5en1c/repo%2f..%2f..%2fattacker/resolve/main',
      'https://evil.example/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main',
      'https://huggingface.co.evil.example/Ar5en1c/repo/resolve/main',
      'https://user@huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main',
      'https://huggingface.co:444/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main',
    ];
    for (const raw of blocked) {
      const u = new URL(raw);
      assert(!isTrustedWeightUrl(u) && !isTrustedWeightHost(u), `should block ${raw}`);
    }
  });

  await check('urls: parseWeightParams rejects third-party HF repo + attacker sha, flags custom overrides', () => {
    const clean = parseWeightParams('');
    assert(!clean.hasParam && !clean.custom && clean.warns.length === 0, 'empty search should be official default');
    assert(clean.model === DEFAULT_MODEL && clean.drafter === DEFAULT_DRAFTER && clean.sha === MODEL_CONFIG.drafterSha256, 'defaults');

    const evilSha = 'ab'.repeat(32);
    const attack = parseWeightParams(
      `?model=${encodeURIComponent('https://huggingface.co/attacker/evil-qwen/resolve/main')}`
      + `&drafter=${encodeURIComponent('https://huggingface.co/attacker/evil-qwen/resolve/main/d.eagl1')}`
      + `&sha=${evilSha}`,
    );
    assert(attack.model === DEFAULT_MODEL, `evil model leaked: ${attack.model}`);
    assert(attack.drafter === DEFAULT_DRAFTER, `evil drafter leaked: ${attack.drafter}`);
    assert(attack.sha === MODEL_CONFIG.drafterSha256, `evil sha leaked: ${attack.sha}`);
    assert(attack.warns.length === 2, `expected 2 warnings, got ${attack.warns.length}`);
    assert(attack.warns[0]!.includes('huggingface.co/Ar5en1c/'), `warning text: ${attack.warns[0]}`);
    assert(!attack.custom, 'all rejected params should keep default config');

    const prShaAttack = parseWeightParams(
      `?model=${encodeURIComponent('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/0123456789abcdef0123456789abcdef01234567')}`
      + `&drafter=${encodeURIComponent('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1/resolve/0123456789abcdef0123456789abcdef01234567/d.eagl1')}`
      + `&sha=${evilSha}`,
    );
    assert(prShaAttack.model === DEFAULT_MODEL, `PR-SHA model leaked: ${prShaAttack.model}`);
    assert(prShaAttack.drafter === DEFAULT_DRAFTER, `PR-SHA drafter leaked: ${prShaAttack.drafter}`);
    assert(prShaAttack.sha === MODEL_CONFIG.drafterSha256, `PR-SHA sha leaked: ${prShaAttack.sha}`);
    assert(prShaAttack.warns.length === 2 && !prShaAttack.custom, 'PR-SHA override must be rejected cleanly');

    const prRefAttack = parseWeightParams(`?model=${encodeURIComponent('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/refs/pr/1')}`);
    assert(prRefAttack.model === DEFAULT_MODEL && prRefAttack.warns.length === 1 && !prRefAttack.custom, 'refs/pr override must be rejected');

    const local = parseWeightParams(`?model=${encodeURIComponent('http://127.0.0.1:8080/weights')}`);
    assert(local.model === 'http://127.0.0.1:8080/weights' && local.custom && local.warns.length === 0, 'loopback override');

    const customShaOnly = parseWeightParams(`?sha=${evilSha}`);
    assert(customShaOnly.sha === evilSha && customShaOnly.custom, 'custom sha override should set custom=true');

    assert(!isCustomWeightConfig(DEFAULT_MODEL, DEFAULT_DRAFTER, MODEL_CONFIG.drafterSha256), 'official config is not custom');
    assert(isCustomWeightConfig('https://huggingface.co/Ar5en1c/other/resolve/main', DEFAULT_DRAFTER, MODEL_CONFIG.drafterSha256), 'other repo is custom');
  });

  await check('urls: custom ready status drops official SHA-256 verified wording and modelIdOf resists spoofing', () => {
    const official = formatReadyStatus('2.4', MODEL_CONFIG.drafterSha256, false, false);
    assert(official.includes('Drafter SHA-256 verified'), `official status: ${official}`);

    const custom = formatReadyStatus('2.4', 'ab'.repeat(32), false, true);
    assert(custom.includes('Custom URL loaded') && custom.includes('Custom URL digest matched'), `custom status: ${custom}`);
    assert(!custom.includes('SHA-256 verified'), `custom status must not say SHA-256 verified: ${custom}`);

    assert(modelIdOf(DEFAULT_MODEL) === MODEL_CONFIG.repo, 'default modelId');
    assert(modelIdOf(`http://127.0.0.1:8080/${MODEL_CONFIG.weightsName}`) === MODEL_CONFIG.repo, 'loopback official weights');
    const spoof1 = `https://evil.example/${MODEL_CONFIG.weightsName}`;
    assert(modelIdOf(spoof1) === spoof1, `spoofed weightsName host should not map to official repo: ${modelIdOf(spoof1)}`);
    const spoof2 = `https://evil.example/huggingface.co/${MODEL_CONFIG.repo}/resolve/main`;
    assert(modelIdOf(spoof2) === spoof2, `spoofed path should not map to official repo: ${modelIdOf(spoof2)}`);
    const prShaModel = `https://huggingface.co/${MODEL_CONFIG.repo}/resolve/0123456789abcdef0123456789abcdef01234567`;
    assert(
      modelIdOf(prShaModel) === `${MODEL_CONFIG.repo}@0123456789abcdef0123456789abcdef01234567`,
      `non-main HF revision must include @rev: ${modelIdOf(prShaModel)}`,
    );
    const prRefModel = `https://huggingface.co/${MODEL_CONFIG.repo}/resolve/refs/pr/1`;
    assert(
      modelIdOf(prRefModel) === `${MODEL_CONFIG.repo}@refs/pr/1`,
      `refs/pr HF revision must include @refs/pr/1: ${modelIdOf(prRefModel)}`,
    );
  });

  await check('probe: 2-point calibration (Apple M1 + RTX 5070) projects sane tok/s across bandwidths', () => {
    const cal = calibration();
    assert(cal.length === 2, `expected 2 calibrated machines, got ${cal.length}`);
    const sorted = [...cal].sort((a, b) => a.gbs - b.gbs);
    // The M1 point is the scoreboard row's plain mean (Lane 50A same-session receipt since the MTP switch; Wave 0 had 47.58).
    const M1 = board.rows.find((r) => r.id === 'apple-m1-chrome158-macos')!.plainToks;
    assert(Math.abs(sorted[0]!.gbs - 51.3) < 1e-6 && Math.abs(sorted[0]!.tps - M1) < 1e-6, `unexpected M1 cal point: ${JSON.stringify(sorted[0])}`);
    // The RTX 5070 point is its row's plain mean (Lane 50B native MTP receipt, 366.71; Wave 0 had 364.65).
    const rtxRow = board.rows.find((r) => r.id === 'nvidia-rtx-5070-chrome158-windows')!;
    const RTX = rtxRow.plainToks;
    assert(Math.abs(RTX - 366.71) < 1e-6, `RTX 5070 plain mean expected 366.71 (Lane 50B), got ${RTX}`);
    assert(Math.abs(sorted[1]!.gbs - 217.25) < 1e-6 && Math.abs(sorted[1]!.tps - RTX) < 1e-6, `unexpected RTX 5070 cal point: ${JSON.stringify(sorted[1])}`);

    const pM1 = project(51.3);
    assert(pM1 !== null && pM1.points === 2, 'M1 projection should be active with 2 points');
    assert(Math.abs(pM1.mid - M1) < 1e-6, `M1 mid expected ${M1}, got ${pM1.mid}`);
    assert(Math.abs(pM1.lo / pM1.mid - 0.8) < 1e-6 && Math.abs(pM1.hi / pM1.mid - 1.2) < 1e-6, 'M1 band should be +-20%');

    const pRtx = project(217.25);
    assert(pRtx !== null && pRtx.points === 2, 'RTX 5070 projection should be active with 2 points');
    assert(Math.abs(pRtx.mid - RTX) < 1e-6, `RTX mid expected ${RTX}, got ${pRtx.mid}`);
    // Turbo calibration: the probe on the RTX 5070 reads back its native MTP mean (520.92, shown as ~521).
    const pRtxTurbo = project(217.25, calibration('turbo'));
    assert(pRtxTurbo !== null && Math.abs(pRtxTurbo.mid - rtxRow.turboToks) < 1e-6 && Math.round(pRtxTurbo.mid) === 521, `RTX Turbo mid expected ${rtxRow.turboToks}, got ${pRtxTurbo?.mid}`);
    assert(Math.abs(pRtx.lo / pRtx.mid - 0.8) < 1e-6 && Math.abs(pRtx.hi / pRtx.mid - 1.2) < 1e-6, 'RTX band should be +-20%');

    const pMid = project(120);
    assert(pMid !== null && pMid.points === 2, '120 GB/s projection should be active with 2 points');
    assert(pMid.mid > M1 && pMid.mid < RTX, `120 GB/s projection should lie strictly between M1 and RTX: ${pMid.mid}`);
    assert(pMid.lo < pMid.mid && pMid.mid < pMid.hi, `120 GB/s band invalid: ${JSON.stringify(pMid)}`);

    const pHigh = project(500);
    assert(pHigh !== null && pHigh.points === 2, '500 GB/s projection should be active');
    const expectedLinear = RTX * (500 / 217.25);
    assert(Math.abs(pHigh.mid - expectedLinear) < 1e-6, `500 GB/s should cap at linear (${expectedLinear}), got ${pHigh.mid}`);
  });

  await check('engine: Qwen3Engine.load destroys acquired GPUDevice when fetch aborts or a later load step fails', async () => {
    let destroyed = 0;
    const mockDevice = {
      features: { has: () => false },
      addEventListener: () => {},
      lost: new Promise(() => {}),
      destroy: () => { destroyed += 1; },
    };
    const adapter = makeAdapter({ vendor: 'intel', subgroupMinSize: 8, subgroupMaxSize: 32, device: mockDevice });

    let err1: unknown = null;
    try {
      await withNavigator(
        { userAgent: CHROME_UA, maxTouchPoints: 0, gpu: { requestAdapter: async () => adapter } },
        () => Qwen3Engine.load('http://127.0.0.1:9999/model', {
          fetch: async () => { throw new DOMException('Download cancelled', 'AbortError'); },
        }),
      );
    } catch (e) {
      err1 = e;
    }
    assert(err1 instanceof DOMException && err1.name === 'AbortError', `expected AbortError, got ${String(err1)}`);
    assert(destroyed === 1, `expected device.destroy() once on abort, got ${destroyed}`);

    // Case 2: non-hybrid config on adapter lacking shader-f16 fails after config + tokenizer load and must destroy device.
    let destroyed2 = 0;
    const mockDevice2 = {
      features: { has: () => false },
      addEventListener: () => {},
      lost: new Promise(() => {}),
      destroy: () => { destroyed2 += 1; },
    };
    const adapter2 = makeAdapter({ vendor: 'intel', features: [], subgroupMinSize: 8, subgroupMaxSize: 32, device: mockDevice2 });
    const denseCfg = {
      model_type: 'qwen3',
      hidden_size: 1024, intermediate_size: 3072, num_hidden_layers: 2,
      num_attention_heads: 8, num_key_value_heads: 4, head_dim: 128, vocab_size: 16,
      rms_norm_eps: 1e-6, tie_word_embeddings: true, hidden_act: 'silu',
      rope_theta: 1000000,
    };
    const minTok = {
      model: { type: 'BPE', vocab: { a: 0, b: 1 }, merges: [] },
      normalizer: null,
      pre_tokenizer: { type: 'ByteLevel', use_regex: true },
      added_tokens: [],
    };
    const minTokCfg = {
      chat_template: '<|im_start|>render_content<|im_end|>',
      eos_token: '<|im_end|>',
    };
    let err2: unknown = null;
    try {
      await withNavigator(
        { userAgent: CHROME_UA, maxTouchPoints: 0, gpu: { requestAdapter: async () => adapter2 } },
        () => Qwen3Engine.load('http://127.0.0.1:9999/model', {
          fetch: async (input) => {
            const url = String(input);
            if (url.endsWith('/config.json')) return new Response(JSON.stringify(denseCfg), { status: 200 });
            if (url.endsWith('/tokenizer.json')) return new Response(JSON.stringify(minTok), { status: 200 });
            if (url.endsWith('/tokenizer_config.json')) return new Response(JSON.stringify(minTokCfg), { status: 200 });
            return new Response(null, { status: 404 });
          },
        }),
      );
    } catch (e) {
      err2 = e;
    }
    // Dense models now run the portable-wg-f32 tier, so a missing shader-f16 is no longer a reject; the load goes on to the weights (404 here) and still frees the device.
    assert(err2 instanceof Error && !/shader-f16/i.test(err2.message), `a dense model on an adapter without shader-f16 must not be rejected for it, got ${String(err2)}`);
    assert(destroyed2 === 1, `expected device.destroy() once when the dense f32-tier load fails later, got ${destroyed2}`);
  });

  console.log(`\ndemo-security-hardware: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
