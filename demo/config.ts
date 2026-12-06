// SPDX-License-Identifier: Apache-2.0
// Brand, repo and address names in one place. Renaming the GitHub repo is a one-line edit to REPO_SLUG.
export const REPO_SLUG = 'Ar5en1c/youxai-webgpu';
export const REPO_URL = `https://github.com/${REPO_SLUG}`;
export const repoPath = (path: string, branch = 'main') => `${REPO_URL}/tree/${branch}/${path}`;

/** Canonical address. Share links and og:url point here from every host, the Hugging Face Space included. */
export const DEMO_URL = 'https://ar5en1c.github.io/youxai-webgpu/demo/';
/** The address printed on the share card: the canonical one without the protocol. */
export const CARD_URL = DEMO_URL.replace(/^https:\/\//, '').replace(/\/$/, '');

declare const __BUILD__: string;
export const BUILD: string = typeof __BUILD__ === 'string' ? __BUILD__ : 'dev';

export const BRAND = 'YouxAI Labs';
export const PRODUCT = 'YouxAI WebGPU';
export const AUTHOR = 'Kuldeep Singh';
