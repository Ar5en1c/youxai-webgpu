# WebGPU Driver and Browser Bugs + Windows RTX 5070 Runbook

This document tracks every driver or browser issue observed while testing `youxai-webgpu` across browsers, GPU tiers, and software adapters, together with the smallest standalone HTML reproducer for each and the exact steps to run the Windows RTX 5070 verification later (when the Windows PC is free).

Nothing here has been filed upstream yet. All upstream reports wait for Kuldeep's approval.

## 1. Driver and Browser Bugs Found

### Bug 1: NVIDIA D3D12 `subgroupAdd` miscompile after a divergent store
- Platform: Windows 11, Chrome / Edge (Dawn D3D12 / FXC-DXC backend), NVIDIA GeForce RTX 5070 (Blackwell).
- Symptom: Placing a divergent branch with a write before `subgroupAdd()` inside a 32-lane reduction shader caused incorrect subgroup sums on D3D12 while passing on Apple Metal.
- Engine fix: Kept subgroup reductions uniform across active lanes and strengthened `SUBGROUP_SELFTEST_WGSL` in `src/decoder/engine.ts` to test a divergent branch before `subgroupAdd` plus `@builtin(subgroup_size) == 32u` at startup. Any GPU that fails automatically cascades to `portable-wg-f16`.
- Minimal reproducer: [nvidia-d3d12-subgroup-add.html](./driver-bugs/nvidia-d3d12-subgroup-add.html)

### Bug 2: Non-32 or variable subgroup widths on CPU/iGPU adapters
- Platform: Chrome SwiftShader (`subgroupMinSize: 4`, `subgroupMaxSize: 4`), Linux Mesa lavapipe (AVX2 8-wide subgroups), Intel Gen/Xe (SIMD8/16/32), AMD RDNA (wave32/64).
- Symptom: Any shader assuming 32 lanes per subgroup silently produces wrong math when the driver schedules 4-, 8-, 16-, or 64-lane subgroups. Worse, some drivers leave `adapter.info.subgroupMinSize` undefined.
- Engine fix:
  1. `openDevice()` requires explicit `subgroupMinSize === 32 && subgroupMaxSize === 32` for known variable-subgroup vendors (`intel`, `amd`, `qualcomm`, `arm`, `mali`, `adreno`, `llvmpipe`, `lavapipe`, `swiftshader`, `mesa`).
  2. `SUBGROUP_SELFTEST_WGSL` explicitly checks `@builtin(subgroup_size) == 32u` and compares every lane's sum/max/shuffle/xor output against CPU ground truth.
  3. `runTierSelfTest()` verifies workgroup-memory reduction + 4-bit nibble unpack + f16/f32 math before trusting any tier, cascading `fast-sg32-f16 -> portable-wg-f16 -> portable-wg-f32 -> SELF_TEST_FAILED`.
- Minimal reproducer: [subgroup-width-probe.html](./driver-bugs/subgroup-width-probe.html)

### Bug 3: Playwright WebKit macOS omits `navigator.gpu` while native Safari 27.0.1 exposes full WebGPU
- Platform: macOS on Apple M1, Playwright WebKit 26.4 vs native Safari 27.0.1.
- Symptom: Playwright's bundled WebKit build exposes `navigator.gpu === undefined`, whereas real macOS Safari 27.0.1 exposes WebGPU (`shader-f16`, 2 GiB max buffer, 32 KiB workgroup storage, no `subgroups`) and passes 357/357 kernel self-tests (`0.5.0-rc.2`, was 339/339 before `ggmlQ4McWgsl`) plus exact token parity across SmolLM2-360M, Qwen3-0.6B, Qwen3.5-0.8B, and `fit-0.8b`.
- Engine / demo fix: Enabled desktop macOS Safari WebGPU in `demo/hardware.ts` (keeping iOS blocked) and normalized Safari's `apple / apple` adapter info to `Apple GPU`. Automated CI tests on macOS must test native Safari via loopback autorun rather than relying on Playwright WebKit for WebGPU coverage.

### Bug 4: Firefox macOS WebGPU headless / CLI automation failures
- Platform: macOS on Apple M1, Playwright Firefox 148 Nightly and native Firefox 162.0.2.
- Symptom: Playwright Firefox 148 Nightly fails to launch with macOS sandbox error `sandbox_extension_issue_file_to_process failed ... Operation not permitted`. Native `/Applications/Firefox.app` (162.0.2) launched from a CLI subprocess prints `Firefox GPU Helper: Failure on line 688 in function id scheduleApplicationNotification: noErr == _LSModifyNo` followed by `Error received in message reply handler: Connection invalid` and stalls before executing the page script.
- Status: Interactive macOS Firefox WebGPU and Windows Firefox WebGPU remain to be verified manually in an interactive desktop session (see runbook below).

### Bug 5: Linux `chrome-headless-shell` overrides `VK_ICD_FILENAMES` / `VK_DRIVER_FILES` with built-in SwiftShader
- Platform: Ubuntu Colab CPU VM, Playwright HeadlessChrome 161, Mesa `mesa-vulkan-drivers` (`lvp_icd.x86_64.json`).
- Symptom: Even with `VK_ICD_FILENAMES` and `VK_DRIVER_FILES` pointed to `/usr/share/vulkan/icd.d/lvp_icd.x86_64.json` and Playwright's bundled `vk_swiftshader_icd.json` renamed, `chrome-headless-shell` with `--use-angle=vulkan --disable-vulkan-surface` still exposed Chromium's internal 4-wide SwiftShader adapter (`subgroupMinSize: 4`, `subgroupMaxSize: 4`) rather than Mesa `llvmpipe` (AVX2 8-wide).
- Impact: Still exercised the non-32 subgroup rejection path (`observedSgSizes: [4]`, `subgroupSelfTest: false`, auto-routed to `portable-wg-f32`, `108/108` self-test PASS, exact SmolLM2 tokens), and triggered our 60 s `GPU_TIMEOUT` guard cleanly instead of hanging. True 8-wide Mesa `llvmpipe` requires full non-headless Chromium under `xvfb-run` and remains listed as unproven until run there.

### Bug 6: Chromium Dawn `GPUAdapter` single-use consumption across tier probes
- Platform: Chrome 159 / Edge 159 (WebGPU spec compliant, sharp edge for diagnostic pages).
- Symptom: Calling `adapter.requestDevice()` a second time on the same `GPUAdapter` throws `InvalidStateError: GPUAdapter is "consumed"`.
- Fix: Every multi-tier diagnostic probe (`scripts/intel-gpu-test-app.ts`, `scripts/bench-lavapipe-colab.sh`) requests a fresh `navigator.gpu.requestAdapter()` before each `requestDevice()`.

---

## 2. Exact Steps to Run on the Windows RTX 5070 PC Later

Do not run these until the Windows RTX 5070 PC is idle.

### Step A: Sync `release/0.5.0` locally on the Windows PC
```powershell
cd C:\Users\<user>\gemma4-webgpu-engine-oss-release
git fetch origin
git checkout release/0.5.0
npm ci
npm run typecheck
npm test
```

### Step B: Run the NVIDIA D3D12 reproducer and subgroup width probe in Chrome & Edge
```powershell
npx vite --port 5311 --strictPort
# Open in Chrome and Edge:
#   http://127.0.0.1:5311/docs/driver-bugs/nvidia-d3d12-subgroup-add.html
#   http://127.0.0.1:5311/docs/driver-bugs/subgroup-width-probe.html
# Confirm verdict is PASS (or capture exact mismatch JSON if D3D12 regresses).
```

### Step C: Run the full Chrome + Edge + Firefox + feature-ablation coverage matrix
```powershell
# Download small GGUF models to C:\Temp\youxai-anygpu-models (or reuse existing local GGUFs)
# Then run the matrix harness:
node scripts/bench-any-gpu-matrix.mjs --rows=chrome-default,edge-default,firefox-native,chrome-no-subgroups,chrome-no-f16,chrome-sg-intel-8-32,chrome-sg-amd-32-64,chrome-sg-amd-64-64,chrome-floor-limits,chrome-small-wg-f32 --out=research/receipts/any_gpu_rtx5070_windows.json
```

### Step D: Verify Windows WDDM 2-second TDR safety on all 3 tiers
1. Open the standalone test file `youxai-gpu-test.html` directly from `file://` in Chrome and Edge on Windows.
2. Press **Start Test** (tests `fast-sg32-f16`, `portable-wg-f16`, `portable-wg-f32`, SmolLM2-360M Q4_0 1K prefill, Qwen3.5-0.8B 1K prefill, and `fit-0.8b` scorer on all 3 tiers).
3. Verify in the saved JSON report:
   - `verdict === "PASS"`
   - `gpuSubmits.submitsOver2000ms === 0`
   - `gpuSubmits.submitsOver1500ms === 0`
   - `lostReason === null` on every model and tier.

### Step E: Test the Speed Test page (`demo/speedtest.html`) and record the RTX 5070 row
```powershell
npm run dev:demo
# Open http://127.0.0.1:5310/speedtest.html in Chrome and Edge.
# Run SmolLM2-360M Q4_0 and Qwen3.5-0.8B Q4_K_M.
# Click "Copy PR row JSON" and add the verified RTX 5070 rows to demo/speedtest-leaderboard.json.
```

### Step F: Ternary-Bonsai-2-4B ternary self-test, 12-prompt parity, and K = 1..4 MTP calibration
`0.5.0-rc.2` keeps a conservative NVIDIA MTP default (`K = 1`, auto 1 to 2) until the RTX 5070 runs the rewritten ternary verify kernels (`ggmlQ2McWgsl`) and K = 1..4 timings live. Run these before raising NVIDIA's default K or quoting any RTX 5070 `0.5.0` numbers:
```powershell
# 1. Full 372/357/357 kernel self-test (including ternary Q2_0/PQ2_0/PTQ1_0 and Q4_0 multi-column) + 3-round A/B
node scripts/bench-release-050-ab.mjs --out=research/receipts/v050_rtx5070_ab.json --browsers=chrome

# 2. Live E1 tight-context + EOS empty-round GPU check on Ternary-Bonsai-2-4B + Q4_0 MTP side-load
node scripts/verify-v050-mtp-eos-chrome.mjs C:\Temp\Ternary-Bonsai-2-4B-PTQ1_0.gguf C:\Temp\Ternary-Bonsai-2-4B-MTP-Q4_0.sideload.gguf research/receipts/v050_rtx5070_mtp_eos.json

# 3. Full 12-prompt MTP suite (plain, auto, and explicit K = 1..4) to calibrate MTP_ROUND_COST_NVIDIA
$env:ROUNDS = "3"
$env:NTOK = "128"
$env:ARMS = "old0,old1,new0,newd,new1,new2,new3,new4"
node scripts/bench-fast-verify-chrome.mjs C:\Temp\Ternary-Bonsai-2-4B-PTQ1_0.gguf C:\Temp\Ternary-Bonsai-2-4B-MTP-Q4_0.sideload.gguf research/receipts/v050/rtx5070_m12.json
```
