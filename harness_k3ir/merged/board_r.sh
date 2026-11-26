#!/bin/bash
# r.sh KIND TAG BUILD "CFG" "FLAGS" [ITERS] [BIN]: one measurement in /root/dima_k3_merged (K3 board).
#   KIND svla (L6 obs 0 chunk latency) | svlaacc (L5-L8 chunks, actions -> out/TAG.acts) | svlachk (L6 1 chunk --check)
#        | dlmN (N = 3/5/10 steps: DDPM loop on 64 windows, out/TAG.bin) | da2 | clip | yolo | vint (run: latency on
#        record 0, outputs of all records -> out/TAG.bin) | *chk (one record, --check) | feed-less checks use --check
cd /root/dima_k3_merged
K=$1; T=$2; b=$3; C=$4; X=$5; IT=${6:-3}; B=bin/${7:-k3ir_m1}
mkdir -p out
case $K in
 svlag*)   # one SmolVLA graph (BUILD = build/part, L6), its gate input, --check
   bb=${b%/*}; q=${b#*/}; d=svla/$bb/L6
   timeout 280 $B run $d/$q.plan $d/$q.wblob $d/$q.cblob --in svla/$q.in.bin $C $X --iters 1 --warm 0 --check 2>&1 | grep -E "^RESULT|ATTN |ATTN_CHECK|MISMATCH|k3ir:" | grep -v "fused_groups=0" | head -8 | sed "s/^/$T /" ;;
 svla|svlachk|svlaacc)
   g() { d=svla/$b/L$1; echo "$d/vision.plan $d/vision.wblob $d/vision.cblob $d/prefix.plan $d/prefix.wblob $d/prefix.cblob $d/step.plan $d/step.wblob $d/step.cblob"; }
   if [ $K = svla ]; then timeout 280 $B chunk $(g 6) $C $X --obs svla/obs_L6.bin --temb svla/temb.bin --steps 5 --nobs 1 --iters $IT --warm 1 2>&1 | grep -E "RESULT|ATTN |ATTN_CHECK|K3IR" | grep -v "fused_groups=0" | sed "s/^/$T /"
   elif [ $K = svlachk ]; then timeout 280 $B chunk $(g 6) $C $X --obs svla/obs_L6.bin --temb svla/temb.bin --steps 5 --nobs 1 --iters 1 --warm 0 --check 2>&1 | grep -E "RESULT|ATTN_CHECK|MISMATCH|k3ir:" | head -8 | sed "s/^/$T /"
   else mkdir -p out/$T.acts; for L in 5 6 7 8; do
     timeout 280 $B chunk $(g $L) $C $X --obs svla/obs_L$L.bin --temb svla/temb.bin --steps 5 --iters 1 --warm 0 --out out/$T.acts/acts_L$L.bin 2>&1 | grep -E "RESULT|ATTN_CHECK" | sed "s/^/$T L$L /"; cp svla/obs_L$L.json out/$T.acts/; done; fi ;;
 dlm3|dlm5|dlm10|dlmcchk)
   n=${K#dlm}; n=${n%chk}; ck=; [ ${K%chk} != $K ] && ck=--check
   timeout 250 $B ddpm dlm/$b/pk.plan dlm/$b/pk.wblob dlm/$b/pk.cblob --win dlm/win_$n.bin --sched dlm/sched_$n.bin --temb dlm/temb.bin $C $X --iters $IT $ck --out out/$T.bin 2>&1 | grep -E "RESULT|ATTN |ATTN_CHECK|MISMATCH|k3ir:" | grep -v "fused_groups=0" | head -8 | sed "s/^/$T /" ;;
 da2*|clip*|yolo*|vint*)
   # da2 / clip / yolo / vint: latency on one record (in1.name); *chk: one record, --check; *acc: every record of
   # in.name once after the latency iterations, outputs -> out/TAG.bin
   m=${K%chk}; m=${m%acc}; in=$m/$(cat $m/in1.name); ck=
   [ "${K%chk}" != "$K" ] && { ck="--check"; IT=1; }
   [ "${K%acc}" != "$K" ] && { in=$m/$(cat $m/in.name); IT=1; }
   WM=1; [ -n "$ck" ] && WM=0
   timeout 280 $B run $m/$b/pk.plan $m/$b/pk.wblob $m/$b/pk.cblob --in $in $C $X --iters $IT --warm $WM $ck --out out/$T.bin 2>&1 | grep -E "^RESULT|ATTN |ATTN_CHECK|MISMATCH|k3ir:" | grep -v "fused_groups=0" | head -8 | sed "s/^/$T /" ;;
esac
