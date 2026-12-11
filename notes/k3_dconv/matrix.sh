#!/bin/bash
# matrix.sh OLD NEW NET [WS]: per width: OLD default (reference outputs + latency "before"), NEW default (byte-compared
# with OLD), NEW --dc 8, NEW --dc 16 (A widths). Latency: median of 30 iterations after 5 warm-up, pool 1, SCHED_OTHER.
cd /root/dima_k3_dconv; mkdir -p out
O=$1; N=$2; n=$3; WS=${4:-"X1 X2 X4 X8 A1 A2 A4 A8"}; p=plans/$n/mixed_nhwc; T=mx_$(md5sum bin/$N | cut -c1-6)
cpus() { case $1 in X1) echo "--cpus 0 --backend x100";; X2) echo "--cpus 0-1 --backend x100";; X4) echo "--cpus 0-3 --backend x100";;
  X8) echo "--cpus 0-7 --backend x100";; A1) echo "--cpus 8 --backend a100";; A2) echo "--cpus 8-9 --backend a100";;
  A4) echo "--cpus 8-11 --backend a100";; A8) echo "--cpus 8-15 --backend a100";; esac; }
run() { timeout 180 ./bin/$1 run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters ${IT:-30} --warm 5 ${@:3} --out $2 2>&1 | grep -E "^RESULT" | sed -E 's/.*wall_ms_median=([0-9.]+).*/\1/'; }
echo "MX old=$O $(md5sum bin/$O | cut -c1-8) new=$N $(md5sum bin/$N | cut -c1-8) net=$n load=$(cut -d' ' -f1 /proc/loadavg)"
for w in $WS; do C=$(cpus $w)
  a=$(run $O out/${T}_${n}_${w}_old.bin); b=$(run $N out/${T}_${n}_${w}_new.bin)
  cmp -s out/${T}_${n}_${w}_old.bin out/${T}_${n}_${w}_new.bin && same=SAME || same=DIFF
  c=$(run $N out/${T}_${n}_${w}_dc8.bin --dc 8)
  d=-; case $w in A*) d=$(run $N out/${T}_${n}_${w}_dc16.bin --dc 16);; esac
  echo "M $n $w old $a new $b $same dc8 $c dc16 $d"
done
echo MX_DONE
