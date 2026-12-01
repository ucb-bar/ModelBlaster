#!/bin/bash
# s8ab.sh BIN TAG "NET ..." "W ..." "VARIANT;..." : static int8 plans, per (net, W, variant ("base" = no flags)): LAT (median
# of ${IT:-20} after 5 warm-up) + output vs the IR golden; [PROF=1: K3_S8_PROF phase sums]
cd /root/dima_k3_m5; mkdir -p out; B=$1; T=$2; NETS=$3; WS=$4; VS=$5
cpus() { k=${1:0:1}; w=${1:1}; if [ $k = X ]; then echo "--cpus 0-$((w-1)) --backend x100"; else echo "--cpus 8-$((7+w)) --backend a100"; fi; }
echo "S8AB bin=$B md5=$(md5sum bin/$B | cut -c1-8) tag=$T load=$(cut -d' ' -f1 /proc/loadavg)"
IFS=';' read -ra VA <<< "$VS"
for n in $NETS; do p=plans_s8/$n/s8
  for w in $WS; do C=$(cpus $w)
    for v in "${VA[@]}"; do EX="$v"; [ "$v" = base ] && EX=""; o=out/${T}.bin
      r=$(timeout 180 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters ${IT:-20} --warm 5 $EX --out $o 2>&1 | grep -E "^RESULT" | sed -E 's/.*median=([0-9.]+).*/\1/')
      cmp -s $o $p.golden.bin && gs=SAME || gs=DIFF
      ph=""; [ "${PROF:-0}" = 1 ] && ph=$(K3_S8_PROF=1 timeout 180 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 10 --warm 3 $EX 2>&1 | awk '/^S8PROF/ {i+=$(NF-2); c+=$NF} END {printf "in %.0f conv %.0f", i, c}')
      echo "AB $n $w [$v] ms $r golden $gs $ph"
    done
  done
done
echo S8AB_DONE
