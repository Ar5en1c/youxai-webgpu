import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// The draft race demo is its own Vite root. GitHub Pages serves it from /<repo>/demo/
// (the workflow sets DEMO_BASE and DEMO_OUT); locally it builds to dist-demo/.
const root = fileURLToPath(new URL('.', import.meta.url));
export default defineConfig({
  root,
  base: process.env.DEMO_BASE ?? './',
  build: { target: 'es2022', outDir: process.env.DEMO_OUT ?? fileURLToPath(new URL('../dist-demo', import.meta.url)), emptyOutDir: true },
});
