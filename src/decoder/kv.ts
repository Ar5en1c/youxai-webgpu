// SPDX-License-Identifier: Apache-2.0
// KV cache capacity. scripts/prefill-parity/server.mjs rewrites the line below at serve time (KV_MAX),
// exactly as for the E2B arms, so both arms of a campaign get the same capacity.
export const DEFAULT_MAX_CONTEXT = 2048;
