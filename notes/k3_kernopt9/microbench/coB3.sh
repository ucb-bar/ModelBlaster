#!/bin/bash
# coB3.sh TAG ARM: one 3 s co-run of the 2+2 student (X 0,1,4,5 / 20 ms) for the k3_kernopt9 tail study. ARM:
#   r9 / r8: student + CLIPSeg (X 2,3,6,7 / 500 ms) + ViPlanner (A 8-15 / 200 ms), that binary for all three
#   np1: r9 with CLIPSeg --attn-np 1;  LC: r9 student + CLIPSeg only;  LV: r9 student + ViPlanner only;  L: student alone
#   LCa / La: student + CLIPSeg + / student + agg 64 MiB on A100 CPUs 8-15 (ViPlanner's place)
#   aL2 / aDR: r9 student + agg on CPUs 2,3,6,7 streaming 1 MiB (L2) / 64 MiB (DRAM) per core
cd /root/dima_k3_kernopt9; T=$1; A=$2
B=k3ir_r9; [ $A = r8 ] && B=k3ir_r8
XC=""; [ $A = np1 ] && XC="--attn-np 1"
L="./$B ddpm dlm/int8/pk.plan dlm/int8/pk.wblob dlm/int8/pk.cblob --win dlm/win_5.bin --sched dlm/sched_5.bin --temb dlm/temb.bin --cpus 0,1,4,5 --backend x100 --pool 1 --fuse-rowq --attn 1 --period-ms 20 --duration-s 3 --warm 2 --name loco --spin-log2 22"
C="./$B run clip/mixed/pk.plan clip/mixed/pk.wblob clip/mixed/pk.cblob --in clip/in1.bin --iters 1 --cpus 2,3,6,7 --backend x100 --pool 1 --attn 6 --period-ms 500 --duration-s 3 --warm 1 --name clip --spin-log2 22 $XC"
V="./$B run vipl/mixed_nhwc/pk.plan vipl/mixed_nhwc/pk.wblob vipl/mixed_nhwc/pk.cblob --in vipl/in1.bin --iters 1 --cpus 8-15 --backend a100 --pool 1 --period-ms 200 --duration-s 3 --warm 1 --name vipl --spin-log2 22"
E=$(( $(date +%s%N) + 5000000000 ))
timeout 30 $L --epoch-ns $E | grep RESULT | sed "s/^/$A LCV /" &
case $A in
  r9|r8|np1) timeout 30 $C --epoch-ns $E | grep RESULT | sed "s/^/$A LCV /" & timeout 30 $V --epoch-ns $E | grep RESULT | sed "s/^/$A LCV /" & ;;
  LC) timeout 30 $C --epoch-ns $E | grep RESULT | sed "s/^/$A LCV /" & ;;
  LV) timeout 30 $V --epoch-ns $E | grep RESULT | sed "s/^/$A LCV /" & ;;
  LCa) timeout 30 $C --epoch-ns $E | grep RESULT | sed "s/^/$A LCV /" & sleep 4; for c in 8 9 10 11 12 13 14 15; do taskset -c $c timeout 12 ./agg 64 5 | sed "s/^/$A cpu$c /" & done ;;
  La) sleep 4; for c in 8 9 10 11 12 13 14 15; do taskset -c $c timeout 12 ./agg 64 5 | sed "s/^/$A cpu$c /" & done ;;
  aL2|aDR) MB=1; [ $A = aDR ] && MB=64; sleep 4; for c in 2 3 6 7; do taskset -c $c timeout 12 ./agg $MB 5 | sed "s/^/$A cpu$c /" & done ;;
esac
wait
