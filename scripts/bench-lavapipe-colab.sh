#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run youxai-webgpu coverage on Linux Mesa lavapipe (AVX2 8-wide subgroups) on a 0-unit Colab CPU VM.
# Uses Python playwright directly on the Colab VM (no Node/npm version mismatch).
# ALWAYS claim `colab` on the board first, and never touch any other Colab session.
# Usage: bash scripts/bench-lavapipe-colab.sh --go
set -euo pipefail

GO="${1:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
COLAB="${COLAB:-$HOME/.local/bin/colab}"
SESSION="anygpu-lavapipe-cpu"
OUT="$REPO/research/receipts/any_gpu_lavapipe_linux.json"

echo "Plan: start 0-unit Colab CPU session ($SESSION), install Mesa lavapipe + Python Playwright Chromium, run SmolLM2-360M + Qwen3.5-0.8B coverage + 8-wide subgroup self-test, save receipt to $OUT, stop ONLY $SESSION."
if [ "$GO" != "--go" ]; then
  echo "Dry run only. Claim colab on the board first, then pass --go."
  exit 0
fi

TMP="$(mktemp -d)"
CFG="$TMP/colab.json"
cleanup() {
  trap - EXIT INT TERM HUP
  for i in 1 2 3; do
    "$COLAB" --config "$CFG" stop -s "$SESSION" >/dev/null 2>&1 || true
    sleep 2
    if ! "$COLAB" --config "$CFG" sessions 2>/dev/null | grep -q "$SESSION"; then
      echo "Confirmed session $SESSION stopped."
      break
    fi
  done
  rm -rf "$TMP"
}
trap cleanup EXIT INT TERM HUP

npx --no-install esbuild "$REPO/src/decoder/index.ts" --bundle --format=esm --platform=browser --target=es2022 --outfile="$TMP/decoder.mjs"

cat > "$TMP/run_lavapipe.py" <<'PY'
import http.server, json, os, re, socketserver, subprocess, sys, threading, time

os.makedirs("/content/lavapipe", exist_ok=True)
def sh(cmd, check=True):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, check=False)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r

sh("apt-get update -qq && apt-get install -y -qq mesa-vulkan-drivers vulkan-tools libvulkan1")
sh("vulkaninfo --summary 2>&1 | head -n 40", check=False)
sh("ls -la /usr/share/vulkan/icd.d/", check=False)
sh("pip install -q playwright && playwright install chromium && playwright install-deps chromium")

models = {
    "smollm2": "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf",
    "qwen35": "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
}
for k, url in models.items():
    dst = f"/content/lavapipe/{k}.gguf"
    if not os.path.exists(dst):
        sh(f"curl -sL -o {dst} '{url}'")

FILES = {
    "/decoder.mjs": ("/content/decoder.mjs", "application/javascript"),
    "/smollm2.gguf": ("/content/lavapipe/smollm2.gguf", "application/octet-stream"),
    "/qwen35.gguf": ("/content/lavapipe/qwen35.gguf", "application/octet-stream"),
}
HTML = b"""<!doctype html><html><body><script type="module">
import * as dec from '/decoder.mjs';
window.__dec = dec;
window.__ready = true;
</script></body></html>"""

class RangeHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(HTML)))
            self.end_headers()
            self.wfile.write(HTML)
            return
        if p not in FILES:
            self.send_response(404); self.end_headers(); return
        fpath, ct = FILES[p]
        size = os.path.getsize(fpath)
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d+)-(\d*)", rng)
            s = int(m.group(1))
            e = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            n = e - s + 1
            self.send_response(206)
            self.send_header("Content-Type", ct)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {s}-{e}/{size}")
            self.send_header("Content-Length", str(n))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            with open(fpath, "rb") as f:
                f.seek(s)
                left = n
                while left > 0:
                    chunk = f.read(min(1024 * 1024, left))
                    if not chunk: break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            with open(fpath, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk: break
                    self.wfile.write(chunk)

class ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

srv = ThreadingServer(("127.0.0.1", 0), RangeHandler)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{port}"

from playwright.async_api import async_playwright

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village by the sea,",
    "Explain what a hash table is in one sentence:",
    "2 + 2 = 4, 3 + 3 = 6, 4 + 4 =",
]

env = dict(os.environ)
for cand in ["/usr/share/vulkan/icd.d/lvp_icd.x86_64.json", "/usr/share/vulkan/icd.d/lvp_icd.json"]:
    if os.path.exists(cand):
        env["VK_ICD_FILENAMES"] = cand
        env["VK_DRIVER_FILES"] = cand
        break
# Hide Chromium's bundled SwiftShader ICD on this ephemeral VM so Dawn loads Mesa lavapipe (AVX2 8-wide subgroups).
sh("find /root/.cache/ms-playwright -name 'vk_swiftshader_icd.json' -exec mv {} {}.disabled \\;", check=False)

EVAL_JS = r"""
async ({ base, prompts }) => {
  const dec = window.__dec;
  const out = { userAgent: navigator.userAgent, adapter: null, subgroupSelfTest: null, observedSgSizes: null, selfTest: null, models: {} };
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
    ?? await navigator.gpu?.requestAdapter({ forceFallbackAdapter: true });
  if (!adapter) return { ...out, error: 'no WebGPU adapter on lavapipe' };
  const info = adapter.info || {};
  out.adapter = {
    vendor: info.vendor || '', architecture: info.architecture || '', device: info.device || '', description: info.description || '',
    isFallbackAdapter: Boolean(adapter.isFallbackAdapter ?? info.isFallbackAdapter ?? false),
    subgroupMinSize: info.subgroupMinSize ?? null, subgroupMaxSize: info.subgroupMaxSize ?? null,
    features: [...adapter.features].sort(),
    limits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
    },
  };
  if (adapter.features.has('subgroups')) {
    const sgA = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
      ?? await navigator.gpu?.requestAdapter({ forceFallbackAdapter: true });
    if (sgA) {
      const sgDev = await sgA.requestDevice({ requiredFeatures: ['subgroups'] });
      out.subgroupSelfTest = await dec.runSubgroupSelfTest(sgDev);
      try {
        const code = 'enable subgroups; @group(0) @binding(0) var<storage, read_write> out: array<u32>; @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) l: u32, @builtin(subgroup_size) s: u32) { out[l] = s; }';
        const p = sgDev.createComputePipeline({ layout: 'auto', compute: { module: sgDev.createShaderModule({ code }), entryPoint: 'main' } });
        const b = sgDev.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const st = sgDev.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const bg = sgDev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: b } }] });
        const enc = sgDev.createCommandEncoder();
        const pass = enc.beginComputePass(); pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        enc.copyBufferToBuffer(b, 0, st, 0, 256);
        sgDev.queue.submit([enc.finish()]);
        await st.mapAsync(GPUMapMode.READ);
        out.observedSgSizes = [...new Set(new Uint32Array(st.getMappedRange().slice(0)))].sort((a, b) => a - b);
        st.unmap(); b.destroy(); st.destroy();
      } catch (e) { out.observedSgSizes = String(e); }
      sgDev.destroy();
    }
  }
  console.log('ADAPTER:', JSON.stringify(out.adapter), 'sgSelfTest:', out.subgroupSelfTest, 'observedSg:', out.observedSgSizes);
  if (/swiftshader/i.test(String(out.adapter.architecture) + ' ' + String(out.adapter.description))) {
    out.error = 'Chromium fell back to SwiftShader instead of Mesa lavapipe';
    return out;
  }
  const dv = await dec.Qwen3Engine.openDevice({});
  const naturalTier = !dv.hasF16 ? 'portable-wg-f32' : dv.reduce === 'subgroup' ? 'fast-sg32-f16' : 'portable-wg-f16';
  console.log('OPEN_DEVICE:', naturalTier, dv.reduceWhy, dv.precisionWhy);
  const rows = await dec.verifyGgmlKernels(dv.device, { xf16: dv.hasF16, reduce: dv.reduce, types: [2, 8, 12, 14], mixed: [[12, 14]] });
  dv.device.destroy();
  const fails = rows.filter((r) => !r.ok);
  out.selfTest = { naturalTier, reduce: dv.reduce, reduceWhy: dv.reduceWhy, precisionWhy: dv.precisionWhy, passed: rows.length - fails.length, total: rows.length, ok: fails.length === 0, failNames: fails.slice(0, 5).map((f) => f.name) };
  console.log('SELFTEST:', JSON.stringify(out.selfTest));

  for (const [key, maxPrompts, maxToks] of [['smollm2', 5, 3], ['qwen35', 2, 2]]) {
    const mr = { loadOk: false, tier: null, runs: [], error: null };
    try {
      const t0 = performance.now();
      const eng = await dec.loadGguf(`${base}/${key}.gguf`, { maxContext: 64, gpuTimeoutMs: 240000 });
      mr.loadMs = Number((performance.now() - t0).toFixed(1));
      mr.loadOk = true;
      mr.tier = eng.adapterInfo.tier;
      mr.adapterInfo = { ...eng.adapterInfo };
      console.log('LOADED:', key, mr.tier, mr.loadMs + 'ms');
      for (let i = 0; i < maxPrompts; i++) {
        eng.reset();
        const ids = eng.tok.encodeRawPrompt(prompts[i]);
        const s0 = performance.now(); let tFirst = 0; const o = [];
        for await (const ch of eng.generateIds(ids, { maxNewTokens: maxToks })) { if (!o.length) tFirst = performance.now(); o.push(ch.token); }
        const tEnd = performance.now();
        const runRow = { i, ids: o, text: eng.tok.decode(o), ttftMs: Number((tFirst - s0).toFixed(1)), decodeToks: o.length > 1 ? Number((((o.length - 1) * 1000) / (tEnd - tFirst)).toFixed(3)) : 0 };
        mr.runs.push(runRow);
        console.log('RUN:', key, i, JSON.stringify(runRow));
      }
      mr.dawnErrors = eng.deviceErrors().errors;
      mr.lostReason = eng.deviceErrors().lostReason;
      eng.dispose();
    } catch (e) { mr.error = String(e && e.message ? e.message : e); }
    out.models[key] = mr;
  }
  return out;
}
"""

async def _run_pw():
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=[
                "--enable-unsafe-webgpu",
                "--enable-features=Vulkan",
                "--use-angle=vulkan",
                "--disable-vulkan-surface",
                "--ignore-gpu-blocklist",
                "--disable-gpu-sandbox",
                "--no-sandbox",
            ],
            env=env,
        )
        page = await browser.new_page()
        page.on("console", lambda m: print("[CHROME]", m.text, flush=True))
        page.on("pageerror", lambda e: print("[PAGEERR]", e, flush=True))
        page.set_default_timeout(600000)
        await page.goto(base, wait_until="domcontentloaded")
        await page.wait_for_function("() => window.__ready === true")
        res = await page.evaluate(EVAL_JS, {"base": base, "prompts": PROMPTS})
        await browser.close()
        return res

res = await _run_pw()

srv.shutdown()
with open("/content/lavapipe/result.json", "w") as f:
    json.dump(res, f, indent=2)
print("SUMMARY:", json.dumps({
    "adapter": res.get("adapter", {}).get("description"),
    "sg": [res.get("adapter", {}).get("subgroupMinSize"), res.get("adapter", {}).get("subgroupMaxSize")],
    "observedSgSizes": res.get("observedSgSizes"),
    "subgroupSelfTest": res.get("subgroupSelfTest"),
    "selfTest": res.get("selfTest"),
    "models": {k: {"loadOk": v.get("loadOk"), "tier": v.get("tier"), "runs": len(v.get("runs", [])), "err": v.get("error")} for k, v in res.get("models", {}).items()},
}, indent=2), flush=True)
print("LAVAPIPE_DONE", flush=True)
PY

"$COLAB" --config "$CFG" new -s "$SESSION"
"$COLAB" --config "$CFG" upload -s "$SESSION" "$TMP/decoder.mjs" /content/decoder.mjs
"$COLAB" --config "$CFG" exec -s "$SESSION" --timeout 900 -f "$TMP/run_lavapipe.py"
mkdir -p "$(dirname "$OUT")"
"$COLAB" --config "$CFG" download -s "$SESSION" /content/lavapipe/result.json "$OUT"
echo "Saved lavapipe receipt -> $OUT"
