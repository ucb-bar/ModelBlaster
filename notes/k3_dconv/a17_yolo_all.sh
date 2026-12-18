#!/bin/bash
# k3_dconv A17: COCO-500 mAP of the dc candidates (CPU model dc_walk) for the five yolov8 rungs; MODES default "0 8 16 161"
S=/scratch2/dima/k3_dconv; P=/scratch2/dima/k3_rt/venv/bin/python; Y=/scratch2/dima/vsros_sweep/a11_yolo
export PYTHONPATH=$S/modelblaster/src:$S/modelblaster:$S/modelblaster/gpu_eval/harness:$S/modelblaster/harness_k3ir HF_HUB_OFFLINE=1
MODES=${MODES:-"0 8 16 161"}
for ms in yolov8_nano:160 yolov8_nano_sc:128 yolov8_nano_se:192 yolov8_nano_sf:224 yolov8_nano_sh:320; do m=${ms%:*}; s=${ms#*:}
  for mode in $MODES; do
    f=$S/acc/raw_${m}_dc$mode.npz
    [ -f $f ] || nice $P $S/scripts/a17_yolo_dc.py $m $s $mode $f > /dev/null
    (cd $Y/scripts && $P -I coco_eval.py $Y/data/coco_val2017_500/annotations/instances_val2017.json $Y/out/x$s.npz $s $f 2>&1 | grep A11MAP | sed "s/^/$m dc$mode /")
  done
done
