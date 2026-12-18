#!/bin/bash
# chkall.sh BIN NET: --check (default kernels) and --dc-check (dc 8 X8 / A8, dc 16 A8), outputs dumped for host comparison
cd /root/dima_k3_dconv; mkdir -p out; B=$1; n=$2; p=plans/$n/mixed_nhwc; T=ck_$(md5sum bin/$B | cut -c1-6)
for v in "X8:--check" "A8:--check" "X8:--dc 8 --dc-check 1" "A8:--dc 8 --dc-check 1" "A8:--dc 16 --dc-check 1"; do w=${v%%:*}; f=${v#*:}
  case $w in X8) C="--cpus 0-7 --backend x100";; A8) C="--cpus 8-15 --backend a100";; esac
  tag=$(echo "$f" | tr -d ' -' | cut -c1-12)
  timeout 600 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 1 --warm 0 $f --out out/${T}_${n}_${w}_$tag.bin 2>&1 | grep -E "^RESULT|DC_CHECK|MISMATCH" | head -3 | sed "s/^/CK $n $w [$f] /"
done
