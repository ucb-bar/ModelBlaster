#!/bin/bash
# score every candidate once its IR exists (extract log has A21BUILD), 3 at a time
cd /scratch2/dima/k3_m5
one() { n=$1; p=$2
  if [ $p != max ]; then until grep -q A21BUILD calib/log_${n}_$p.txt 2>/dev/null || grep -q "EXTRACT $n $p rc=[1-9]" calib/run_all.txt calib/run_test.txt 2>/dev/null; do sleep 15; done; fi
  A21_WALK_THREADS=8 /scratch2/dima/k3_rt/venv/bin/python scripts/calib_score.py $n $p > calib/scorelog_${n}_$p.txt 2>&1; echo "SCORED $n $p rc=$?"; }
export -f one
for n in yolov8_nano_sc yolov8_nano yolov8_nano_se yolov8_nano_sf yolov8_nano_sh; do for p in max p99.9 p99.99 p99.999; do echo "$n $p"; done; done | xargs -P 3 -n 2 bash -c 'one "$0" "$1"'
