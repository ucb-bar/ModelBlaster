#!/usr/bin/env bash
# k1-newnets depth rungs (models/k1nn_depth.py) on the shared _run_lib flow. FireSim fs-kernels: FastDepth-128 sim-ft
# (fd128_g2, decoder width 128, 96x160, fp16) by default; MB_QUANT_DIR=fd128_96x160 keeps it apart from other rungs.
set -euo pipefail
MODEL_NAME=k1nn_depth
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
export MB_NN_NET="${MB_NN_NET:-fastdepth128}" MB_NN_H="${MB_NN_H:-96}" MB_NN_W="${MB_NN_W:-160}"
export MB_NN_CKPT="${MB_NN_CKPT:-/scratch2/dima/k1_newnets/ckpt/fd128_g2.pt}"
export MB_QUANT_DIR="${MB_QUANT_DIR:-fd128_96x160}"
export QUANT="${QUANT:-fp16}"
source "${REPO_ROOT}/examples/_run_lib.sh"
