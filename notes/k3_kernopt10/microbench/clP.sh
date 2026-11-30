#!/bin/bash
# clP.sh BIN TAG ARM...: CLIPSeg X 4-7 --prof (4 iters) per attention variant (names as coV.sh) -> out/TAG_ARM.prof
cd /root/dima_k3_kernopt10; B=$1; T=$2; shift 2
OFF="--attn-x26 0 --attn-xpb 0 --attn-xpa 0 --attn-xq 0"
for A in "$@"; do
case $A in
 D) XC="" ;; O) XC="$OFF" ;;
 nx26) XC="--attn-x26 0" ;; nnp) XC="--attn-np 1" ;; nxq) XC="--attn-xq 0" ;; nxpb) XC="--attn-xpb 0" ;; nxpa) XC="--attn-xpa 0" ;;
esac
./pf.sh $B ${T}_$A clip mixed "--cpus 4-7 --backend x100 --pool 1 --attn 6" "$XC" 4
done
