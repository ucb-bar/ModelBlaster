#!/bin/bash
# k1_kernels: host build of one K1 model harness from the k1a27 IR (no extraction: graph.json, weights.npz, io.npz
# copied from /scratch/dima/vsros_k1_bulk/w1_gen_k1c_a27x/c0/<model>/<quant>), with a given ModelBlaster tree.
#   build_model.sh TAG MODEL TARGET [CORES] [SHARD] [PIN]     e.g. build_model.sh new_w1 yolov8_nano rvv_x60
#   MB=<tree> (default /scratch2/dima/k1_kernels/modelblaster)
# Runs run_model_k1.sh steps 1-4 (MB_IR); its step 5 (deploy) is refused by the arbiter ssh shim outside a job,
# which is expected: the deploy+run step is queued separately (arb/run_model.sh). Prints the binary path.
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
TAG=$1; MODEL=$2; TARGET=$3; CORES=${4:-}; SHARD=${5:-}; PIN=${6:-}
MB=${MB:-/scratch2/dima/k1_kernels/modelblaster}
SRC=/scratch/dima/vsros_k1_bulk/w1_gen_k1c_a27x/c0/$MODEL; [ -d $SRC ] || SRC=/scratch/dima/vsros_k1_bulk/w1_gen_k1c_a26/c0/$MODEL   # yolov8_nano_se/sf/sh, fastdepth: k1a26 generation
Q=$(ls $SRC | head -1)
O=/scratch2/dima/k1_kernels/build/$TAG
mkdir -p $O/$MODEL/$Q
cp $SRC/$Q/graph.json $O/$MODEL/$Q/graph.json.src; cp $SRC/$Q/weights.npz $SRC/$Q/io.npz $O/$MODEL/$Q/
export PYTHONPATH=$MB/src:$MB
cd $MB
ENVV=(PATH=/scratch2/dima/vsros_sweep/k1/arb/shim:$PATH OUT_ROOT=$O MB_IR=$O/$MODEL/$Q/graph.json.src)
[ -n "$CORES" ] && ENVV+=(MB_CORES=$CORES MB_SHARD_FACTOR=${SHARD:-1})
[ -n "$PIN" ] && ENVV+=(PIN_ALGORITHMS=$PIN)
env "${ENVV[@]}" bash scripts/run_model_k1.sh $MODEL $Q $TARGET ${CORES%%[-,]*} > $O/${MODEL}_${TARGET}_build.log 2>&1
BIN=$(ls -t $O/${MODEL}_${Q}_${TARGET}_harness* 2>/dev/null | grep -v objs | head -1)
grep -q "=== 5/5" $O/${MODEL}_${TARGET}_build.log && [ -x "$BIN" ] && { echo "$BIN"; exit 0; }
echo "BUILD_FAIL see $O/${MODEL}_${TARGET}_build.log" >&2; tail -20 $O/${MODEL}_${TARGET}_build.log >&2; exit 1
