#!/bin/bash
# s8op.sh BIN "NET ..." W : per-op times (--prof PROF_OP) of the static int8 plans at width W (for the group cuts)
cd /root/dima_k3_m5; B=$1; NETS=$2; w=$3
k=${w:0:1}; n_=${w:1}; if [ $k = X ]; then C="--cpus 0-$((n_-1)) --backend x100"; else C="--cpus 8-$((7+n_)) --backend a100"; fi
for n in $NETS; do p=plans_s8/$n/s8
  timeout 120 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 --prof 2>&1 | grep -E "^PROF_OP|^RESULT" | sed "s/^/$n $w /"
done
echo S8OP_DONE
