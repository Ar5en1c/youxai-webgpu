// SPDX-License-Identifier: Apache-2.0
// Brand and repo names in one place. Renaming the GitHub repo is a one-line edit to REPO_SLUG.
export const REPO_SLUG = 'Ar5en1c/gemma4-webgpu-engine';
export const REPO_URL = `https://github.com/${REPO_SLUG}`;
export const repoPath = (path: string, branch = 'main') => `${REPO_URL}/tree/${branch}/${path}`;

export const BRAND = 'YouxAI Labs';
export const PRODUCT = 'Speculative WebGPU Runtime';
export const AUTHOR = 'Kuldeep Singh';
