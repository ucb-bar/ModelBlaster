#!/bin/bash
# s8.sh BIN TAG "NET ..." "W ..." : static int8 plans (plans_s8/NET/s8): per (net, W): LAT (median of ${IT:-30} after 5
# warm-up, output vs the IR golden), [CHK=1: --check (every optimised s8 op vs its reference) + golden], [PROF=1: --prof
# kinds + K3_S8_PROF per conv]
cd /root/dima_k3_m5; mkdir -p out; B=$1; T=$2; NETS=$3; WS=$4
cpus() { k=${1:0:1}; w=${1:1}; if [ $k = X ]; then echo "--cpus 0-$((w-1)) --backend x100"; else echo "--cpus 8-$((7+w)) --backend a100"; fi; }
echo "S8SH bin=$B md5=$(md5sum bin/$B | cut -c1-8) tag=$T load=$(cut -d' ' -f1 /proc/loadavg) free=$(df -Pm / | awk 'NR==2{print $4}')"
for n in $NETS; do p=plans_s8/$n/s8
  for w in $WS; do C=$(cpus $w); o=out/${T}_${n}_$w.bin
    if [ "${CHK:-0}" = 1 ]; then
      timeout 300 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 1 --warm 0 --check --out $o.chk 2>&1 | grep -E "^RESULT|MISMATCH" | head -4 | sed "s/^/CHK $n $w /"
      cmp -s $o.chk $p.golden.bin && echo "GOLD $n $w check-run SAME" || echo "GOLD $n $w check-run DIFF"
    fi
    timeout 180 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters ${IT:-30} --warm 5 --out $o 2>&1 | grep -E "^RESULT|rror|signal" | head -3 | sed "s/^/LAT $n $w /"
    cmp -s $o $p.golden.bin && echo "GOLD $n $w SAME" || echo "GOLD $n $w DIFF"
    if [ "${PROF:-0}" = 1 ]; then
      K3_S8_PROF=1 timeout 180 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 --prof 2>&1 | grep -E "^PROF_KIND |^S8PROF|^RESULT" | sed "s/^/P $n $w /"
    fi
  done
done
echo S8SH_DONE
