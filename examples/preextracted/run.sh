#!/usr/bin/env bash
# Generic runner for a PRE-EXTRACTED IR staged in examples/<EXAMPLE_NAME>/<QUANT>/generated
# (graph.json, weights.npz, io.npz): the extract stage is skipped because the IR is on disk.
# Copy to examples/<EXAMPLE_NAME>/run.sh. Env as in examples/_run_lib.sh. (octo-numerics; same
# body as the racing-nets example runner it replaces.)
set -euo pipefail
export MB_DRIFT_ATOL="${MB_DRIFT_ATOL:-0}"
MODEL_NAME="${MODEL_NAME:-model}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
source "${REPO_ROOT}/examples/_run_lib.sh"
