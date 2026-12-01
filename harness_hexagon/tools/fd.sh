#!/bin/bash
# board (under scripts/vq_lock.sh): FastDepth NHWC binary16 plan variant (htp-qnn252-fd; plan from fd/fd_plan.py in
# ./plans/$PL.*), opt-in fp16 HMX kinds (HTP_F16HMX=1). fd.sh lat|prof|check|acc|lstat [extra args]; env passes through.
cd "$(dirname "$0")"; mkdir -p out
PL=${PL:-fd16}; P="plans/$PL.plan plans/$PL.wblob plans/$PL.cblob"
IN=${FD_IN:-/home/arduino/vq/vsros/a9/models/fastdepth/calib0.bin}; V=${FD_VAL_DIR:-/home/arduino/vq/vsros/a9/fd}
mode=$1; shift
export HTP_F16HMX=${HTP_F16HMX:-1} HTP_WPF=${HTP_WPF:-0}   # no cross-op weight prefetch ring: the fused kernels need the whole VTCM
case $mode in
  lat)   HTP_PWR=${HTP_PWR:-1} timeout 300 ./run.sh run $P --in $IN --iters 50 --warm 5 --power 1 "$@" ;;
  prof)  timeout 300 ./run.sh run $P --in $IN --iters 5 --warm 2 --prof "$@" ;;
  check) timeout 600 ./run.sh run $P --in $IN --iters 1 --warm 0 --check "$@" ;;
  acc)   timeout 600 ./run.sh run $P --in val_all.bin --iters 1 --warm 0 --out out/${TAG:-fd16}_val.bin "$@" ;;
esac 2>&1 | grep -vE "^\s*$" | grep -E "${GREP:-RESULT|htp:|HTP_|PROF|CHECK|check|mismatch|err|LSTAT|FDX}"
