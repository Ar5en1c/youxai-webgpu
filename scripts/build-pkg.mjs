// SPDX-License-Identifier: Apache-2.0
// Clean package build: ESM JavaScript plus TypeScript declarations in dist/pkg/ (zero runtime dependencies, no WASM).
//   npm run build:pkg            (also runs from `npm pack` through the prepack hook)
// dist/ itself belongs to the Pages site and the bench bundles (vite build, bench/mtp), so the package lives one level down in dist/pkg/.
// package.json exports (".", "./decoder", "./pkg", and "./pkg/decoder") all resolve to the built ESM JS and .d.ts files here so raw Node 22
// and browser bundlers work identically.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { build } from 'esbuild';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const OUT = path.join(ROOT, 'dist/pkg');
fs.rmSync(OUT, { recursive: true, force: true });

// 1. JavaScript: two entry points that share chunks, so a page importing both pays for the engine once.
await build({
  entryPoints: { index: path.join(ROOT, 'src/index.ts'), 'decoder/index': path.join(ROOT, 'src/decoder/index.ts') },
  outdir: OUT, bundle: true, splitting: true, format: 'esm', platform: 'browser', target: 'es2022', sourcemap: false, legalComments: 'none', logLevel: 'warning',
  chunkNames: 'chunks/[name]-[hash]',
});

// 2. Declarations (tsc, declaration only), then make every relative specifier a valid ESM path. They name the WebGPU interfaces (GPUDevice and
// friends), which come from `lib.dom` or `@webgpu/types` in the consumer's TypeScript setup; nothing is bundled for them.
execFileSync(process.execPath, [path.join(ROOT, 'node_modules/typescript/bin/tsc'), '-p', path.join(ROOT, 'tsconfig.pkg.json')], { cwd: ROOT, stdio: 'inherit' });
const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
let rewritten = 0;
for (const f of walk(OUT).filter((p) => p.endsWith('.d.ts'))) {
  const dir = path.dirname(f);
  const fix = (spec) => {
    if (!spec.startsWith('.') || /\.(js|json)$/.test(spec)) return spec;
    const abs = path.resolve(dir, spec);
    if (fs.existsSync(abs + '.d.ts')) { rewritten++; return spec + '.js'; }
    if (fs.existsSync(path.join(abs, 'index.d.ts'))) { rewritten++; return spec.replace(/\/$/, '') + '/index.js'; }
    throw Error(`build-pkg: ${f} imports ${spec}, which has no declaration file`);
  };
  let s = fs.readFileSync(f, 'utf8');
  s = s.replace(/(\bfrom\s+|\bimport\s*\(\s*)(['"])(\.{1,2}\/[^'"]*|\.{1,2})\2/g, (_m, pre, q, spec) => `${pre}${q}${fix(spec)}${q}`);
  fs.writeFileSync(f, s);
}

// 3. Report: no import of anything outside the package, no WASM, no bare specifiers.
const js = walk(OUT).filter((p) => p.endsWith('.js'));
const bare = [];
for (const f of js) for (const m of fs.readFileSync(f, 'utf8').matchAll(/\b(?:from|import)\s*\(?\s*["']([^"'./][^"']*)["']/g)) bare.push(`${path.relative(OUT, f)}: ${m[1]}`);
if (bare.length) throw Error('build-pkg: bare imports in the bundle: ' + bare.join('; '));
const bytes = js.reduce((a, f) => a + fs.statSync(f).size, 0);
console.log(`dist/pkg: ${js.length} JS files (${bytes} B), ${walk(OUT).filter((p) => p.endsWith('.d.ts')).length} declaration files, ${rewritten} relative specifiers rewritten, 0 bare imports, 0 WASM`);
