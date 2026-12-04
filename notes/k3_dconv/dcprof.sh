#!/bin/bash
# dcprof.sh BIN NET "W ..." "FLAGS": per dc op input-pass / conv+epilogue us (K3_DC_PROF) and the RESULT line
cd /root/dima_k3_dconv; B=$1; n=$2; WS=$3; EX=$4; p=plans/$n/mixed_nhwc
for w in $WS; do case $w in X1) C="--cpus 0 --backend x100";; X8) C="--cpus 0-7 --backend x100";; A1) C="--cpus 8 --backend a100";; A2) C="--cpus 8-9 --backend a100";; A4) C="--cpus 8-11 --backend a100";; A8) C="--cpus 8-15 --backend a100";; esac
K3_DC_PROF=1 timeout 120 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 $EX 2>&1 | grep -E "^RESULT|^DCPROF" | sed "s/^/$n $w [$EX] /"; done
