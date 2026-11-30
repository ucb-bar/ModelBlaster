#!/bin/bash
# gp.sh BIN TAG "CPUS" IDS [flags]: GEMM op alone (--prof) and K loop only (--no-epilogue) on the vendor single-op graphs
cd /root/dima_k3_kernopt9; B=$1; T=$2; C=$3; IDS=$4; shift 4
for i in $IDS; do d=/root/dima_k3_vendor_ime/ours/$i
./$B run $d/pk.plan $d/pk.wblob $d/pk.cblob --in $d/in.bin --cpus $C --backend x100 --pool 1 --iters ${IT:-20} --warm 3 --prof "$@" 2>&1 | grep -E "PROF_OP.*linear" | sed "s/^/GP $T $i $C /"
./$B run $d/pk.plan $d/pk.wblob $d/pk.cblob --in $d/in.bin --cpus $C --backend x100 --pool 1 --iters ${IT:-20} --warm 3 --prof --no-epilogue "$@" 2>&1 | grep -E "PROF_OP.*linear" | sed "s/^/GP $T $i $C noepi /"
done
