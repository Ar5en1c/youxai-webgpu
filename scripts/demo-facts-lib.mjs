// SPDX-License-Identifier: Apache-2.0
// Loads demo/facts.ts in Node (bundled with esbuild, no TypeScript runtime needed) and fills {{key}} placeholders.
// Used by the demo Vite config at build time and by scripts/check-demo-facts.mjs.
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const factsEntry = fileURLToPath(new URL('../demo/facts.ts', import.meta.url));
const modelEntry = fileURLToPath(new URL('../demo/model.ts', import.meta.url));

async function loadTsModule(entry) {
  const out = await build({ entryPoints: [entry], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent' });
  const code = out.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}

/** The FACTS registry and factText() from demo/facts.ts. */
export function loadFacts() { return loadTsModule(factsEntry); }

/** MODEL_CONFIG and helpers from demo/model.ts. */
export function loadModelConfig() { return loadTsModule(modelEntry); }

const PLACEHOLDER = /\{\{([a-z0-9.]+)(?:\|(v))?\}\}/gi;

/** Replace {{key}} with the fact's text (value and unit) and {{key|v}} with the bare value. Throws on an unknown key. */
export function fillPlaceholders(html, facts, factText) {
  return html.replace(PLACEHOLDER, (_m, key, mode) => {
    if (!facts[key]) throw new Error(`index.html names an unknown fact: ${key}`);
    return mode === 'v' ? facts[key].display : factText(key);
  });
}
