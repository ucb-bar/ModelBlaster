#!/bin/bash
# coV.sh BIN TAG ARM [DUR] [PL]: stack-A co-run (student X 0-3 / 20 ms, CLIPSeg X 4-7 / 500 ms, ViPlanner A 8-15 / 200 ms)
# with CLIPSeg's attention variant ARM (k3_kernopt10 target 4); PL B = 2+2 (student 0,1,4,5 / CLIPSeg 2,3,6,7)
#   D defaults | O x26 xpb xpa xq off | nx26 nnp nxq nxpb nxpa: that one off (nnp = --attn-np 1) | px26 pxq pxpb pxpa: O + that one on
cd /root/dima_k3_kernopt10; B=./$1; T=$2; A=$3; DUR=${4:-6}; PL=${5:-A}
LC=0-3; CC=4-7; [ $PL = B ] && { LC=0,1,4,5; CC=2,3,6,7; }
OFF="--attn-x26 0 --attn-xpb 0 --attn-xpa 0 --attn-xq 0"
case $A in
 D) XC="" ;; O) XC="$OFF" ;;
 nx26) XC="--attn-x26 0" ;; nnp) XC="--attn-np 1" ;; nxq) XC="--attn-xq 0" ;; nxpb) XC="--attn-xpb 0" ;; nxpa) XC="--attn-xpa 0" ;;
 px26) XC="--attn-x26 1 --attn-xpb 0 --attn-xpa 0 --attn-xq 0" ;; pxq) XC="--attn-x26 0 --attn-xpb 0 --attn-xpa 0 --attn-xq 1" ;;
 pxpb) XC="--attn-x26 0 --attn-xpb 1 --attn-xpa 0 --attn-xq 0" ;; pxpa) XC="--attn-x26 0 --attn-xpb 0 --attn-xpa 1 --attn-xq 0" ;;
 *) echo "bad arm $A"; exit 2 ;;
esac
L="$B ddpm dlm/int8/pk.plan dlm/int8/pk.wblob dlm/int8/pk.cblob --win dlm/win_5.bin --sched dlm/sched_5.bin --temb dlm/temb.bin --cpus $LC --backend x100 --pool 1 --fuse-rowq --attn 1 --period-ms 20 --duration-s $DUR --warm 2 --name loco --spin-log2 22"
C="$B run clip/mixed/pk.plan clip/mixed/pk.wblob clip/mixed/pk.cblob --in clip/in1.bin --iters 1 --cpus $CC --backend x100 --pool 1 --attn 6 --period-ms 500 --duration-s $DUR --warm 1 --name clip --spin-log2 22 $XC"
V="$B run vipl/mixed_nhwc/pk.plan vipl/mixed_nhwc/pk.wblob vipl/mixed_nhwc/pk.cblob --in vipl/in1.bin --iters 1 --cpus 8-15 --backend a100 --pool 1 --period-ms 200 --duration-s $DUR --warm 1 --name vipl --spin-log2 22"
E=$(( $(date +%s%N) + 4000000000 ))
timeout 40 $L --epoch-ns $E | grep RESULT | sed "s/^/$T $A LCV /" &
timeout 40 $C --epoch-ns $E | grep RESULT | sed "s/^/$T $A LCV /" &
timeout 40 $V --epoch-ns $E | grep RESULT | sed "s/^/$T $A LCV /" &
wait
