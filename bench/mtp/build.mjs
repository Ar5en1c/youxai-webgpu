// SPDX-License-Identifier: Apache-2.0
// Bundle bench/mtp/page.ts with this repo's engine (src/) into dist/mtp-bench/ (run after `npm run build`, which empties dist/).
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import fs from 'node:fs';
import { build } from 'esbuild';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const OUT = path.join(ROOT, 'dist/mtp-bench');
fs.mkdirSync(OUT, { recursive: true });
await build({ entryPoints: [path.join(ROOT, 'bench/mtp/page.ts')], bundle: true, format: 'esm', target: 'es2022', minify: false, outfile: path.join(OUT, 'page.js'), logLevel: 'warning', platform: 'browser' });
fs.writeFileSync(path.join(OUT, 'page.html'), '<!doctype html><html><head><meta charset="utf-8"><title>MTP bench</title></head><body><pre id="log">MTP bench</pre><script type="module" src="./page.js"></script></body></html>');
console.log('built', path.relative(ROOT, path.join(OUT, 'page.js')), fs.statSync(path.join(OUT, 'page.js')).size, 'bytes');
