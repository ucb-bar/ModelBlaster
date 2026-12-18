#!/usr/bin/env bash
# End-to-end runner for YOLOv8-nano. Shared body in _run_lib.sh.
set -euo pipefail
MODEL_NAME=yolov8_nano
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
# vsros_sweep A8/A11 (F1c): 32-sample int8 calibration from the A8 set (sample 0 = the golden anchor)
export NUM_CALIBRATION="${NUM_CALIBRATION:-32}"
export MB_CALIB_BANK="${MB_CALIB_BANK:-/scratch2/dima/vsros_sweep/a8_recal/inputs/coco_160.npz}"
source "${REPO_ROOT}/examples/_run_lib.sh"
