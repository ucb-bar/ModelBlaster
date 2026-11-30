#!/bin/bash
# clV.sh BIN TAG ARM...: CLIPSeg X 4-7 alone latency (5 iters) per attention variant ARM (names as coV.sh)
cd /root/dima_k3_kernopt10; B=$1; T=$2; shift 2
OFF="--attn-x26 0 --attn-xpb 0 --attn-xpa 0 --attn-xq 0"
for A in "$@"; do
case $A in
 D) XC="" ;; O) XC="$OFF" ;;
 nx26) XC="--attn-x26 0" ;; nnp) XC="--attn-np 1" ;; nxq) XC="--attn-xq 0" ;; nxpb) XC="--attn-xpb 0" ;; nxpa) XC="--attn-xpa 0" ;;
 px26) XC="--attn-x26 1 --attn-xpb 0 --attn-xpa 0 --attn-xq 0" ;; pxq) XC="--attn-x26 0 --attn-xpb 0 --attn-xpa 0 --attn-xq 1" ;;
 pxpb) XC="--attn-x26 0 --attn-xpb 1 --attn-xpa 0 --attn-xq 0" ;; pxpa) XC="--attn-x26 0 --attn-xpb 0 --attn-xpa 1 --attn-xq 0" ;;
esac
BIN=$B ./r.sh clip ${T}_$A mixed "--cpus 4-7 --backend x100" "--pool 1 --attn 6 $XC" 5 | sed "s/^/CLV $A /"
done
