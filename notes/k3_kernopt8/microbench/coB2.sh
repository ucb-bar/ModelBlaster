#!/bin/bash
# coB2.sh BIN TAG "XL" "XC" [PLACEMENT]: one co-run (student + CLIPSeg + ViPlanner, 3 s), separate flags for the student (XL)
# and CLIPSeg (XC); PLACEMENT B (2+2: student X 0,1,4,5 / CLIPSeg X 2,3,6,7) or A (student 0-3 / CLIPSeg 4-7)
cd /root/dima_k3_kernopt8; B=./$1; T=$2; XL=$3; XC=$4; PL=${5:-B}
if [ $PL = A ]; then LC=0-3; CC=4-7; else LC=0,1,4,5; CC=2,3,6,7; fi
L="$B ddpm dlm/int8/pk.plan dlm/int8/pk.wblob dlm/int8/pk.cblob --win dlm/win_5.bin --sched dlm/sched_5.bin --temb dlm/temb.bin --cpus $LC --backend x100 --pool 1 --fuse-rowq --attn 1 --period-ms 20 --duration-s 3 --warm 2 --name loco --spin-log2 22 $XL"
C="$B run clip/mixed/pk.plan clip/mixed/pk.wblob clip/mixed/pk.cblob --in clip/in1.bin --iters 1 --cpus $CC --backend x100 --pool 1 --attn 6 --period-ms 500 --duration-s 3 --warm 1 --name clip --spin-log2 22 $XC"
V="$B run vipl/mixed_nhwc/pk.plan vipl/mixed_nhwc/pk.wblob vipl/mixed_nhwc/pk.cblob --in vipl/in1.bin --iters 1 --cpus 8-15 --backend a100 --pool 1 --period-ms 200 --duration-s 3 --warm 1 --name vipl --spin-log2 22"
E=$(( $(date +%s%N) + 5000000000 ))
timeout 30 $L --epoch-ns $E | grep RESULT | sed "s/^/$T LCV /" &
timeout 30 $C --epoch-ns $E | grep RESULT | sed "s/^/$T LCV /" &
timeout 30 $V --epoch-ns $E | grep RESULT | sed "s/^/$T LCV /" &
wait
