#!/bin/bash
# board: cnnlat.sh NET : our latency run for the CNNs (FastDepth fp16 plan fd16, DroNet W8A16 plan dn16_v2, YOLOv8n W8A8
# plan yolo_v2; plans in $D/plans). Burst vote, N = 50 after 5 warm-up; env (HTP_* flags) passes through.
D=$VQ_STUDY/${BD:-mbhtp}; cd $D
case $1 in
  fastdepth) bash $D/fd.sh lat ;;
  dronet) HTP_PWR=1 timeout 300 ./run.sh run plans/dn16_v2.plan plans/dn16_v2.wblob plans/dn16_v2.cblob --in plans/dronet_x8.bin --iters ${N:-50} --warm 5 --power 1 ;;
  yolo) HTP_PWR=1 timeout 300 ./run.sh run plans/yolo_v2.plan plans/yolo_v2.wblob plans/yolo_v2.cblob --in plans/yolo_x8.bin --iters ${N:-50} --warm 5 --power 1 ;;
esac 2>&1 | grep -E "^RESULT"
