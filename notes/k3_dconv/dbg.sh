#!/bin/bash
# dbg.sh BIN NET W "FLAGS": the same run with K3_DC_DBG 0 / 1 / 2 / 4 / 7 (timing attribution of the direct conv phases)
cd /root/dima_k3_dconv; B=$1; n=$2; w=$3; EX=$4; p=plans/$n/mixed_nhwc
case $w in X1) C="--cpus 0 --backend x100";; X8) C="--cpus 0-7 --backend x100";; A1) C="--cpus 8 --backend a100";; A8) C="--cpus 8-15 --backend a100";; esac
for d in 0 1 2 4 7; do K3_DC_DBG=$d timeout 120 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 $EX 2>&1 | grep -E "^RESULT" | sed "s/^/DBG $n $w [$EX] dbg=$d /"; done
