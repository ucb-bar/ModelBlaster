#!/bin/bash
# r.sh MODEL BUILD TAG [KIND] [ITERS] [extra aocl flags]: one aocl measurement on the VENTUNO Q, in /home/arduino/vq/aocl
#   MODEL vipl | clip | da2 (run on MODEL/in1.bin, da2: in13.bin record 0) | dlm (ddpm, 5 steps) | svla (chunk, L6, 5 steps)
#   KIND lat (latency), acc (every record -> out/TAG.bin), prof (per-op events), feed (MODEL/BUILD/step.feed -> out/TAG.dump)
cd /home/arduino/vq/aocl; mkdir -p out
export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd
m=$1; b=$2; T=$3; K=${4:-lat}; IT=${5:-20}; shift $(( $# < 5 ? $# : 5 )); X="$*"
B=./harness_adreno/build/aocl; d=models/$m/$b
in=models/$m/in1.bin; [ $m = da2 ] && in=models/da2/in1.bin
PF=; [ $K = prof ] && PF=--prof
case $m in
 dlm)  cmd="$B ddpm $d/pk.plan $d/pk.wblob $d/pk.cblob --win models/dlm/win_5.bin --sched models/dlm/sched_5.bin --temb models/dlm/temb.bin --iters $IT $PF $X" ;;
 svla) cmd="$B chunk $d/vision.plan $d/vision.wblob $d/vision.cblob $d/prefix.plan $d/prefix.wblob $d/prefix.cblob $d/step.plan $d/step.wblob $d/step.cblob --obs models/svla/obs_L6.bin --temb models/svla/temb.bin --steps 5 --nobs 1 --iters $IT $PF $X" ;;
 *)    cmd="$B run $d/pk.plan $d/pk.wblob $d/pk.cblob --in $in --iters $IT $PF $X" ;;
esac
[ $K = acc ] && case $m in
 vipl) cmd="$B run $d/pk.plan $d/pk.wblob $d/pk.cblob --in models/vipl/acc.bin --iters 3 --out out/$T.bin $X" ;;
 da2)  cmd="$B run $d/pk.plan $d/pk.wblob $d/pk.cblob --in models/da2/in13.bin --iters 3 --out out/$T.bin $X" ;;
 clip) cmd="$B run $d/pk.plan $d/pk.wblob $d/pk.cblob --in $in --iters 3 --out out/$T.bin $X" ;;
 dlm)  cmd="$B ddpm $d/pk.plan $d/pk.wblob $d/pk.cblob --win models/dlm/win_5.bin --sched models/dlm/sched_5.bin --temb models/dlm/temb.bin --iters 1 --out out/$T.bin $X" ;;
 svla) cmd="$B chunk $d/vision.plan $d/vision.wblob $d/vision.cblob $d/prefix.plan $d/prefix.wblob $d/prefix.cblob $d/step.plan $d/step.wblob $d/step.cblob --obs models/svla/obs_L6.bin --temb models/svla/temb.bin --steps 5 --iters 1 --warm 0 --out out/$T.bin $X" ;;
esac
[ $K = feed ] && cmd="$B feed $d/${FEEDP:-pk}.plan $d/${FEEDP:-pk}.wblob $d/${FEEDP:-pk}.cblob --feed $d/${FEED:-step.feed} --dump out/$T.dump $X"
echo "CMD $cmd"
timeout ${TMO:-900} $cmd > out/$T.log 2>&1; rc=$?
grep -E "^RESULT|^AOCL_PREPARE|^AOCL_DEVICE|rror|aocl:|^PROF " out/$T.log | head -30 | sed "s/^/$T /"
echo "$T rc=$rc"
