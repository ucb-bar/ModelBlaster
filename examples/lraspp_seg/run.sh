#!/usr/bin/env bash
# LR-ASPP MobileNetV3-Small 7-class segmenter (k1-lightrung seg_small.pt, 180x320) for the FireSim flow (hw-suite H14f
# fs-nets). See mlp/run.sh for env-var documentation; the shared body lives in examples/_run_lib.sh.
set -euo pipefail
export MB_DRIFT_ATOL="${MB_DRIFT_ATOL:-2}"
MODEL_NAME=lraspp_seg
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
export NUM_CALIBRATION="${NUM_CALIBRATION:-32}"
export MB_SEG_ARCH="${MB_SEG_ARCH:-small}"
export MB_SEG_HW="${MB_SEG_HW:-180x320}"
export MB_SEG_CKPT="${MB_SEG_CKPT:-/scratch2/dima/k1_lightrung/seg/ckpt/seg_small.pt}"
export SEGNET_DIR="${SEGNET_DIR:-/scratch2/dima/k1_lightrung/seg}"
export MB_CALIB_BANK="${MB_CALIB_BANK:-/scratch/dima/hw_suite_fs_nets/banks/seg_180x320.npz}"
source "${REPO_ROOT}/examples/_run_lib.sh"
