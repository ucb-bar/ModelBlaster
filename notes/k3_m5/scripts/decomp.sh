#!/bin/bash
# decomp.sh BIN "NET ..." "W ..." "FLAGS": per K3_DC_DBG in 0 1 2 4 6 7 (1 no input pass, 2 no MAC loop, 4 no epilogue;
# timing only, outputs wrong): RESULT median + DCPROF sums (in / conv us)
cd /root/dima_k3_m5; B=$1; NETS=$2; WS=$3; EX=$4
cpus() { k=${1:0:1}; w=${1:1}; if [ $k = X ]; then echo "--cpus 0-$((w-1)) --backend x100"; else echo "--cpus 8-$((7+w)) --backend a100"; fi; }
echo "DECOMP bin=$B md5=$(md5sum bin/$B | cut -c1-8) load=$(cut -d' ' -f1 /proc/loadavg)"
for n in $NETS; do p=plans/$n/mixed_nhwc
  for w in $WS; do C=$(cpus $w)
    for d in ${DBGS:-0 1 2 4 6 7}; do
      K3_DC_DBG=$d K3_DC_PROF=1 timeout 180 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 $EX 2>&1 | \
        awk -v t="$n $w dbg=$d" '/^RESULT/ {r=$2} /^DCPROF/ {i+=$(NF-2); c+=$NF} END {print "DEC", t, r, "in_us", i, "conv_us", c}'
    done
  done
done
echo DECOMP_DONE
