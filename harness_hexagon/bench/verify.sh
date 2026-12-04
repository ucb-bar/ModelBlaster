#!/bin/bash
# verify.sh [TAG] : output verification of the build in $VQ_STUDY/$BD, one board job per run.
#  1. default path: --check on the exact K3 mixed int8 plans (ViPlanner mixed_nhwc, CLIPSeg, DA-V2): every int8 kind
#     byte-exact against the reference kernels (expect "check_mismatches=0").
#  2. outputs of the timed configurations on the evaluation inputs, fetched to $MBB_WORK/out/TAG and md5-compared with
#     bench/expected_md5.txt (valid for the same plans and inputs; compare sizes too: a full board disk truncates files).
#  3. YOLOv8n / DroNet: board outputs against the bit-exact simulator (cnn/cmp_board.py / cmp_board16.py), when
#     MBB_QM_YOLO / MBB_QM_DN16 (the QModel pickles the plans were built from) and MBB_PY are set.
source "$(dirname "$0")/env.sh"
T=${1:-verify}; O=$MBB_WORK/out/$T; mkdir -p "$O"
job() { "$BENCH/run_b.sh" ${T}_$1 >/dev/null; grep -hE "^RESULT|rror" "$MBB_LOGS/${T}_$1.log" | sed "s/^/$1: /" | cut -c1-200; }
job def_vipl <<'X'
cd $D; source ./models.sh; HTP_TIMEOUT_MS=20000 timeout 900 ./run.sh run $(mdl vipl) --check 2>&1 | grep -E "^RESULT"
X
job def_clip <<'X'
bash $D/clip.sh def | grep -E "^RESULT"
X
job def_da2 <<'X'
bash $D/dav2.sh def | grep -E "^RESULT"
X
job clean <<X
mkdir -p \$D/out; rm -f \$D/out/${T}_*.bin
X
job acc_clip <<X
TAG=${T}_clip bash \$D/clip.sh acc
X
job acc_da2 <<X
TAG=${T}_da2 bash \$D/dav2.sh acc
X
job acc_dlm <<X
cd \$D; bash \$D/student.sh acc; cp out/dlm_f16hmx.bin out/${T}_dlm.bin
X
job acc_fd <<X
cd \$D; TAG=${T}_fd bash \$D/fd.sh acc
X
job acc_vipl <<X
cd \$D; HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 bash \$D/bench_q8.sh acc \$D/plans/p12 ${T}_vipl_acc
X
job acc_viplx <<X
cd \$D; HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 bash \$D/bench_q8.sh accx \$D/plans/p12 ${T}_vipl_accx
X
job acc_yolo <<X
cd \$D; timeout 60 ./run.sh run plans/yolo_v2.plan plans/yolo_v2.wblob plans/yolo_v2.cblob --in plans/yolo_x8.bin --iters 1 --warm 0 --out out/${T}_yolo.bin 2>&1 | grep -E "RESULT w|rror"
X
job acc_dronet <<X
cd \$D; timeout 60 ./run.sh run plans/dn16_v2.plan plans/dn16_v2.wblob plans/dn16_v2.cblob --in plans/dronet_x8.bin --iters 1 --warm 0 --out out/${T}_dronet.bin 2>&1 | grep -E "RESULT w|rror"
X
"$BENCH/get.sh" "$VQ_STUDY/$BD/out/${T}_*.bin" "$O"
echo "== md5 (expected: bench/expected_md5.txt)"
(cd "$O"; for f in ${T}_*.bin; do n=${f#${T}_}; m=$(md5sum < "$f" | cut -c1-32); s=$(stat -c %s "$f")
  e=$(awk -v n="$n" '$2 == n {print $1, $3}' "$BENCH/expected_md5.txt")
  printf "%-16s %s %10s  %s\n" "$n" "$m" "$s" "$( [ "$m $s" = "$e" ] && echo OK || echo "DIFF (expected $e)")"; done)
if [ -n "$MBB_PY" ]; then
  C=$MB_ROOT/harness_hexagon/cnn; X=$MBB_WORK/plans
  [ -n "$MBB_QM_YOLO" ] && (cd $C; $MBB_PY cmp_board.py yolo "$MBB_QM_YOLO" $X/yolo_x8.bin "$O/${T}_yolo.bin" | tail -3)
  [ -n "$MBB_QM_DN16" ] && (cd $C; $MBB_PY cmp_board16.py "$MBB_QM_DN16" $X/dronet_x8.bin "$O/${T}_dronet.bin" | tail -3)
fi
