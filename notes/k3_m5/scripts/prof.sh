#!/bin/bash
# prof.sh BIN TAG "NET ..." "W ..." "VARIANT;VARIANT" : per (net, W, variant): LAT (median of ${IT:-30} after 5 warm-up,
# --out dump out/TAG_net_W_vI.bin), [PROF=1: --prof kinds + ops], [DCP=1: K3_DC_PROF per dc op]. "base" = no flags;
# variants with --dc 16 skipped on X widths. cmp vs REF tag's dump when REF is set.
cd /root/dima_k3_m5; mkdir -p out
B=$1; T=$2; NETS=$3; WS=$4; VS=$5
cpus() { k=${1:0:1}; w=${1:1}; if [ $k = X ]; then echo "--cpus 0-$((w-1)) --backend x100"; else echo "--cpus 8-$((7+w)) --backend a100"; fi; }
echo "PROFSH bin=$B md5=$(md5sum bin/$B | cut -c1-8) tag=$T load=$(cut -d' ' -f1 /proc/loadavg) free=$(df -Pm / | awk 'NR==2{print $4}')"
IFS=';' read -ra VA <<< "$VS"
for n in $NETS; do p=plans/$n/mixed_nhwc
  for w in $WS; do C=$(cpus $w); vi=0
    for v in "${VA[@]}"; do vi=$((vi+1)); EX="$v"; [ "$v" = base ] && EX=""
      case "$w:$v" in X*:*"--dc 16"*) continue;; esac
      o=out/${T}_${n}_${w}_v$vi.bin
      timeout 180 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters ${IT:-30} --warm 5 $EX --out $o 2>&1 | grep -E "^RESULT|rror|signal|DC2 .* dc|MISMATCH" | head -4 | sed "s/^/LAT $n $w [$v] /"
      [ "${CMPV:-0}" = 1 ] && [ $vi -gt 1 ] && { cmp -s out/${T}_${n}_${w}_v1.bin $o && echo "CMPV $n $w [$v] SAME vs v1" || echo "CMPV $n $w [$v] DIFF vs v1"; }
      [ -n "${REF:-}" ] && { cmp -s out/${REF}_${n}_${w}_v$vi.bin $o && echo "CMP $n $w [$v] SAME vs $REF" || echo "CMP $n $w [$v] DIFF vs $REF"; }
      [ "${PROF:-0}" = 1 ] && timeout 180 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 --prof $EX 2>&1 | grep -E "^PROF_KIND |^PROF_OP|^RESULT" | sed "s/^/P $n $w [$v] /"
      [ "${CHK:-0}" = 1 ] && timeout 600 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 1 --warm 0 --dc-check 1 $EX 2>&1 | grep -E "^RESULT|DC_CHECK" | head -3 | sed "s/^/CHK $n $w [$v] /"
      [ "${DCP:-0}" = 1 ] && K3_DC_PROF=1 timeout 180 ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin $C --pool 1 --iters 20 --warm 3 $EX 2>&1 | grep -E "^RESULT|^DCPROF" | sed "s/^/D $n $w [$v] /"
    done
  done
done
echo PROFSH_DONE
