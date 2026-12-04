#!/usr/bin/env bash
# End-to-end runner for FastDepth (MobileNet encoder + NNConv5 decoder,
# monocular dense depth). See mlp/run.sh for env-var documentation; the shared
# body lives in modelblaster/examples/_run_lib.sh.
#
# MB_DRIFT_ATOL=2 matches the convention the other conv models use here:
# without it generate_kernels' verify gate rejects the curated tiled convs and
# silently falls back to the much slower software im2col.
set -euo pipefail
export MB_DRIFT_ATOL="${MB_DRIFT_ATOL:-2}"
MODEL_NAME=fastdepth
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_NAME REPO_ROOT
# vsros_sweep A8/A11 (F1c): 32-sample int8 calibration from the A8 set (sample 0 = the golden anchor)
export NUM_CALIBRATION="${NUM_CALIBRATION:-32}"
# A12: trained FastDepth (RoSE fastdepth_int8 ckpt_epoch12, skip-add decoder; width 1.0 / decoder 512 as trained),
# at 224x224 (A14 / Q299: the trained geometry; A14 nyu_224 bank).
export MODELBLASTER_FASTDEPTH_CKPT="${MODELBLASTER_FASTDEPTH_CKPT:-/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/data/ckpt_epoch12.pt}"
export MODELBLASTER_FASTDEPTH_SKIPS="${MODELBLASTER_FASTDEPTH_SKIPS:-1}"
export MODELBLASTER_FASTDEPTH_WIDTH_MULT="${MODELBLASTER_FASTDEPTH_WIDTH_MULT:-1.0}"
export MODELBLASTER_FASTDEPTH_DECODER_CH="${MODELBLASTER_FASTDEPTH_DECODER_CH:-512}"
export MODELBLASTER_FASTDEPTH_INPUT="${MODELBLASTER_FASTDEPTH_INPUT:-224}"
export MB_CALIB_BANK="${MB_CALIB_BANK:-/scratch2/dima/vsros_sweep/a14_fd224/inputs/nyu_224.npz}"
source "${REPO_ROOT}/examples/_run_lib.sh"
