#!/bin/bash
# pf.sh BIN TAG MODEL BUILD "CFG" "FLAGS" [ITERS]: --prof over ITERS runs (K3_GEMM_SHAPES on) -> out/TAG.prof
cd /root/dima_k3_kernopt8; B=$1; T=$2; m=$3; b=$4; C=$5; X=$6; IT=${7:-6}
export K3_GEMM_SHAPES=1
case $m in
 dlm) cmd="./$B ddpm dlm/$b/pk.plan dlm/$b/pk.wblob dlm/$b/pk.cblob --win dlm/win_5.bin --sched dlm/sched_5.bin --temb dlm/temb.bin $C $X --iters $IT --prof" ;;
 *) cmd="./$B run $m/$b/pk.plan $m/$b/pk.wblob $m/$b/pk.cblob --in $m/in1.bin $C $X --iters $IT --warm 1 --prof" ;;
esac
timeout 250 $cmd > out/$T.prof 2>&1; grep -E "^RESULT" out/$T.prof | sed "s/^/$T /"
