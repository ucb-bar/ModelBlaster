#!/bin/bash
# dc.sh BIN TAG "NET ..." "W ..." "VARIANT;VARIANT;..."   (variant = extra k3ir flags; "base" = none)
#   per (net, W, variant): [DCCHK=1: --dc-check 1 run (1 iter) + its output dump] LAT (iters ${IT:-30}, warm 5) [PROF=1: --prof]
#   variants with "--dc 16" are skipped on X widths (no fp16 IME on the X100)
cd /root/dima_k3_dconv; mkdir -p out
B=$1; T=$2; NETS=$3; WS=$4; VS=$5
cpus() { case $1 in X1) echo "--cpus 0 --backend x100";; X2) echo "--cpus 0-1 --backend x100";; X4) echo "--cpus 0-3 --backend x100";;
  X8) echo "--cpus 0-7 --backend x100";; A1) echo "--cpus 8 --backend a100";; A2) echo "--cpus 8-9 --backend a100";;
  A4) echo "--cpus 8-11 --backend a100";; A8) echo "--cpus 8-15 --backend a100";; esac; }
echo "DCSH bin=$B md5=$(md5sum bin/$B | cut -c1-8) tag=$T load=$(cut -d' ' -f1 /proc/loadavg)"
IFS=';' read -ra VA <<< "$VS"
for n in $NETS; do p=plans/$n/mixed_nhwc
  for w in $WS; do C=$(cpus $w)
    vi=0
    for v in "${VA[@]}"; do vi=$((vi+1)); EX="$v"; [ "$v" = base ] && EX=""
      case "$w:$v" in X*:*"--dc 16"*) continue;; esac
      if [ "${DCCHK:-0}" = 1 ]; then
        timeout 300 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 1 --warm 0 --dc-check 1 $EX --out out/${T}_${n}_${w}_v$vi.chk.bin 2>&1 | grep -E "^RESULT|DC_CHECK|rror|signal" | head -4 | sed "s/^/CHK $n $w [$v] /"
      fi
      timeout 120 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters ${IT:-30} --warm 5 $EX --out out/${T}_${n}_${w}_v$vi.bin 2>&1 | grep -E "^RESULT|rror|signal|DC2 .* dc" | head -4 | sed "s/^/LAT $n $w [$v] /"
      if [ "${PROF:-0}" = 1 ]; then
        timeout 120 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 --prof $EX 2>&1 | grep -E "^PROF_KIND|^PROF_BEGIN|^RESULT|^PROF_OP.*(linear|im2col)" | grep -v F16 | sed "s/^/P $n $w [$v] /"
      fi
    done
  done
done
echo DCSH_DONE
