#!/usr/bin/env bash
# Moonshine Tiny ENCODER, stock per-tensor int8 (recipe r1: p99.9 pooled, GELU-aware, 16 speech calibration samples), output pinned to the q16 grid, 2.0 s window
# (hw-suite H14f P4-fs FireSim variant, fs-moonshine split encoder / decoder units). The int8 IR is NOT extracted here:
# it comes from /scratch/dima/hw_suite_fsmoon/q16/W2.0 (scripts/q16_extract.sh, enc_extract_pt.py, dec_extract.sh) and is
# copied into int8/generated before this runs; _run_lib.sh skips extract when graph.json / weights.npz / io.npz are present.
set -euo pipefail
MODEL_NAME=moonshine_enc_pt
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
export MB_DRIFT_ATOL="${MB_DRIFT_ATOL:-2}"
source "${REPO_ROOT}/examples/_run_lib.sh"
