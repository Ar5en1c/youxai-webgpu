import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { loadFacts, fillPlaceholders } from '../scripts/demo-facts-lib.mjs';

// The demo is its own Vite root. GitHub Pages serves it from /<repo>/demo/
// (the workflow sets DEMO_BASE and DEMO_OUT); locally it builds to dist-demo/.
// Every number in index.html is a {{fact}} placeholder, filled here from demo/facts.ts.
const root = fileURLToPath(new URL('.', import.meta.url));
const facts = () => ({
  name: 'youxai-facts',
  async transformIndexHtml(html) {
    const { FACTS, factText } = await loadFacts();
    return fillPlaceholders(html, FACTS, factText);
  },
});
export default defineConfig({
  root,
  base: process.env.DEMO_BASE ?? './',
  define: { __BUILD__: JSON.stringify(process.env.GITHUB_SHA ?? 'dev') },
  plugins: [facts()],
  build: {
    target: 'es2022',
    outDir: process.env.DEMO_OUT ?? fileURLToPath(new URL('../dist-demo', import.meta.url)),
    emptyOutDir: true,
    rollupOptions: {
      input: {
        index: fileURLToPath(new URL('./index.html', import.meta.url)),
        speedtest: fileURLToPath(new URL('./speedtest.html', import.meta.url)),
      },
    },
  },
});
