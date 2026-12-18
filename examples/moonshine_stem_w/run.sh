#!/usr/bin/env bash
# Moonshine Tiny encoder stem alone (fp32; hw-suite fs-moonshine recipe C: fp32 stem on Saturn + int8 body). 2.0 s window.
set -euo pipefail
MODEL_NAME=moonshine_stem_w
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
export MB_DRIFT_ATOL="${MB_DRIFT_ATOL:-2}"
source "${REPO_ROOT}/examples/_run_lib.sh"
