#!/usr/bin/env bash
# Moonshine Tiny ASR (encoder + cross prologue + 12-step unrolled decoder, 2.0 s window; hw-suite H14f P4-fs FireSim
# variant). The int8 IR is NOT extracted here: it comes from the fs-moonshine work dir's scripts/extract_moon.py
# (calibration recipe + lm_head ranges) and is copied into int8/generated before this runs; _run_lib.sh skips extract
# when graph.json / weights.npz / io.npz are present. Shared body in _run_lib.sh.
set -euo pipefail
MODEL_NAME=moonshine_tiny
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
export MB_DRIFT_ATOL="${MB_DRIFT_ATOL:-2}"
source "${REPO_ROOT}/examples/_run_lib.sh"
