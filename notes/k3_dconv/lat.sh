#!/bin/bash
# lat.sh BIN TAG "NET ..." "W ..." [EXTRA FLAGS...]
#   W in X1 X2 X4 X8 A1 A2 A4 A8 (pool 1, SCHED_OTHER, one k3ir process per measurement)
#   per (net, W): LAT (iters 30, warm 5, median); with PROF=1 also a --prof run; with CHK=1 a --check run + --out dump
cd /root/dima_k3_dconv; mkdir -p out
B=$1; T=$2; NETS=$3; WS=$4; shift 4; EX="$*"
cpus() { case $1 in X1) echo "--cpus 0 --backend x100";; X2) echo "--cpus 0-1 --backend x100";; X4) echo "--cpus 0-3 --backend x100";;
  X8) echo "--cpus 0-7 --backend x100";; A1) echo "--cpus 8 --backend a100";; A2) echo "--cpus 8-9 --backend a100";;
  A4) echo "--cpus 8-11 --backend a100";; A8) echo "--cpus 8-15 --backend a100";; esac; }
echo "LATSH bin=$B md5=$(md5sum bin/$B | cut -c1-8) tag=$T extra=[$EX] load=$(cut -d' ' -f1 /proc/loadavg)"
for n in $NETS; do p=plans/$n/mixed_nhwc
  for w in $WS; do C=$(cpus $w)
    if [ "${CHK:-0}" = 1 ]; then
      timeout 120 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 1 --warm 0 --check $EX --out out/${T}_${n}_$w.chk.bin 2>&1 | grep -E "^RESULT|MISMATCH|rror|DCONV" | head -4 | sed "s/^/CHK $n $w /"
    fi
    timeout 120 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters ${IT:-30} --warm 5 $EX --out out/${T}_${n}_$w.bin 2>&1 | grep -E "^RESULT|rror|DCONV|DC2" | head -6 | sed "s/^/LAT $n $w /"
    if [ -n "${REF:-}" ]; then
      if cmp -s out/${REF}_${n}_$w.bin out/${T}_${n}_$w.bin; then echo "CMP $n $w SAME vs $REF"; else echo "CMP $n $w DIFF vs $REF"; fi
    fi
    if [ "${PROF:-0}" = 1 ]; then
      timeout 120 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 --prof $EX 2>&1 | grep -E "^PROF|^RESULT" | sed "s/^/P $n $w /"
    fi
  done
done
echo LATSH_DONE
