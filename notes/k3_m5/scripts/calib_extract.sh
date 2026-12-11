#!/bin/bash
# calib_extract.sh NET POLICY : A21 extraction (mb_k1 tree, --pc, 32-sample A8 bank) with MB_INT8_CALIB_POLICY=POLICY
# into /scratch2/dima/k3_m5/calib/<net>/<policy>
N=$1; POL=$2; R=/scratch/dima/vsros_sweep_a21
declare -A S=([yolov8_nano_sc]=128 [yolov8_nano]=160 [yolov8_nano_se]=192 [yolov8_nano_sf]=224 [yolov8_nano_sh]=320)
O=/scratch2/dima/k3_m5/calib/$N/$POL; mkdir -p $(dirname $O); rm -rf $O
t0=$(date +%s)
MB_INT8_CALIB_POLICY=$POL /scratch2/dima/k3_rt/venv/bin/python $R/scripts/a21_extract.py $R/mb_k1 $N /scratch2/dima/vsros_sweep/a8_recal/inputs/coco_${S[$N]}.npz $O --pc > /scratch2/dima/k3_m5/calib/log_${N}_$POL.txt 2>&1
echo "EXTRACT $N $POL rc=$? $(( $(date +%s) - t0 )) s"
