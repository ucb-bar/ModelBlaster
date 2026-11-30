#!/bin/bash
# board: model plans and inputs staged by aocl/stage.sh (shared, read-only): mdl MODEL -> "PLAN WBLOB CBLOB INPUT"
M=${VQ_MODELS:-/home/arduino/vq/aocl/models}
mdl() {
  case $1 in
    vipl) echo "$M/vipl/mixed_nhwc/pk.plan $M/vipl/mixed_nhwc/pk.wblob $M/vipl/mixed_nhwc/pk.cblob --in $M/vipl/in1.bin" ;;
    clip) echo "$M/clip/mixed/pk.plan $M/clip/mixed/pk.wblob $M/clip/mixed/pk.cblob --in $M/clip/in1.bin" ;;
    da2)  echo "$M/da2/mixed/pk.plan $M/da2/mixed/pk.wblob $M/da2/mixed/pk.cblob --in $M/da2/in1.bin" ;;
    dlm)  echo "$M/dlm/mixed/pk.plan $M/dlm/mixed/pk.wblob $M/dlm/mixed/pk.cblob" ;;
  esac
}
