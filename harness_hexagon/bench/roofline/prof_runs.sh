#!/bin/bash
# prof_runs.sh : roofline profiling pass, one board job per network row, on the build in $VQ_STUDY/$BD with the paired-arm
# flags + --prof + counters; logs $MBB_LOGS/rfl_<row>.log (read by roofline/compare.py). ROWS overrides the set.
source "$(dirname "$0")/../env.sh"
G='RESULT|PROF|LSTAT|Q8STAT|Q8OP|htp:'
V=\$VQ_MODELS/vipl/in1.bin
SP='HTP_SPIN=1 HTP_EXECSPIN=1 HTP_MBOX=1 HTP_FASTTS=1'
run() { VQ_TIMEOUT=900 "$BENCH/run_b.sh" rfl_$1 >/dev/null; echo "$1 done rc=$?"; }
for r in ${ROWS:-clip da2 dlm vipl vipl_spin yolo yolo_spin dronet dronet_spin fastdepth}; do
  case $r in
    clip) run $r <<X
HTP_LSTAT=1 GREP='$G' bash \$D/clip.sh lat --prof
X
;;
    da2) run $r <<X
HTP_LSTAT=1 GREP='$G' bash \$D/dav2.sh lat --prof
X
;;
    dlm) run $r <<X
HTP_LSTAT=1 bash \$D/student.sh lat --prof
X
;;
    vipl|vipl_spin) S=""; [ $r = vipl_spin ] && S="HTP_SPIN=1"; run $r <<X
cd \$D && $S HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 HTP_PWR=1 HTP_Q8STAT=1 timeout 600 ./run.sh run plans/p12.plan plans/p12.wblob plans/p12.cblob --in $V --iters 50 --warm 5 --power 1 --prof 2>&1 | grep -E '$G'
X
;;
    yolo|yolo_spin) S=""; [ $r = yolo_spin ] && S="$SP"; run $r <<X
cd \$D && $S HTP_PWR=1 HTP_Q8STAT=1 timeout 300 ./run.sh run plans/yolo_v2.plan plans/yolo_v2.wblob plans/yolo_v2.cblob --in plans/yolo_x8.bin --iters 50 --warm 5 --power 1 --prof 2>&1 | grep -E '$G'
X
;;
    dronet|dronet_spin) S=""; [ $r = dronet_spin ] && S="$SP"; run $r <<X
cd \$D && $S HTP_PWR=1 HTP_Q8STAT=1 timeout 300 ./run.sh run plans/dn16_v2.plan plans/dn16_v2.wblob plans/dn16_v2.cblob --in plans/dronet_x8.bin --iters 50 --warm 5 --power 1 --prof 2>&1 | grep -E '$G'
X
;;
    fastdepth) run $r <<X
HTP_LSTAT=1 GREP='$G' bash \$D/fd.sh lat --prof
X
;;
  esac
done
echo all done
