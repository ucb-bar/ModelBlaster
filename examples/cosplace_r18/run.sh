#!/usr/bin/env bash
# CosPlace ResNet-18 trunk (place recognition, hw-suite H14f P7-fs place unit) at 180x320 for the FireSim flow.
# See mlp/run.sh for env-var documentation; the shared body lives in examples/_run_lib.sh.
set -euo pipefail
export MB_DRIFT_ATOL="${MB_DRIFT_ATOL:-2}"
MODEL_NAME=cosplace_r18
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
export NUM_CALIBRATION="${NUM_CALIBRATION:-32}"
export MB_CP_CKPT="${MB_CP_CKPT:-/scratch/dima/hw_suite_fs_nets/dl/cosplace/ResNet18_512_cosplace.pth}"
export MB_CP_HW="${MB_CP_HW:-180x320}"
export MB_CALIB_BANK="${MB_CALIB_BANK:-/scratch/dima/hw_suite_fs_nets/banks/cp_180x320_norm.npz}"
source "${REPO_ROOT}/examples/_run_lib.sh"
