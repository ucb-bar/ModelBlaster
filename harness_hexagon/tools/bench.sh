#!/bin/bash
# board (under scripts/vq_lock.sh): bench.sh MODE MODELS... ; MODE lat (latency + power, burst vote), latnv (no vote),
# acc (accuracy outputs to out/), per (one job per 250 ms), prof (per-op DSP profile)
cd "$(dirname "$0")"; source ./models.sh; mkdir -p out
M=${VQ_MODELS:-/home/arduino/vq/aocl/models}; R=./run.sh; mode=$1; shift
for m in "$@"; do
  echo "== $m $mode"
  case $mode in
    lat|latnv) pw=1; [ $mode = latnv ] && pw=0
      case $m in
        dlm) HTP_PWR=1 timeout 600 $R ddpm $M/dlm/mixed/pk.plan $M/dlm/mixed/pk.wblob $M/dlm/mixed/pk.cblob --win $M/dlm/win_5.bin --sched $M/dlm/sched_5.bin --temb $M/dlm/temb.bin --iters 20 --nwin 8 --power $pw ;;
        svla) HTP_PWR=1 timeout 900 $R chunk $M/svla/mixall/vision.plan $M/svla/mixall/vision.wblob $M/svla/mixall/vision.cblob $M/svla/mixall/prefix.plan $M/svla/mixall/prefix.wblob $M/svla/mixall/prefix.cblob $M/svla/mixall/step.plan $M/svla/mixall/step.wblob $M/svla/mixall/step.cblob --obs $M/svla/obs_L6.bin --temb $M/svla/temb.bin --steps 5 --nobs 2 --iters 5 --warm 1 --power $pw ;;
        *) HTP_PWR=1 timeout 900 $R run $(mdl $m) --iters 50 --warm 5 --power $pw ;;
      esac ;;
    per) timeout 900 $R run $(mdl $m) --iters 20 --warm 3 --period-ms 250 ;;
    prof)
      case $m in
        dlm) timeout 600 $R ddpm $M/dlm/mixed/pk.plan $M/dlm/mixed/pk.wblob $M/dlm/mixed/pk.cblob --win $M/dlm/win_5.bin --sched $M/dlm/sched_5.bin --temb $M/dlm/temb.bin --iters 4 --nwin 2 --prof ;;
        svla) timeout 900 $R chunk $M/svla/mixall/vision.plan $M/svla/mixall/vision.wblob $M/svla/mixall/vision.cblob $M/svla/mixall/prefix.plan $M/svla/mixall/prefix.wblob $M/svla/mixall/prefix.cblob $M/svla/mixall/step.plan $M/svla/mixall/step.wblob $M/svla/mixall/step.cblob --obs $M/svla/obs_L6.bin --temb $M/svla/temb.bin --steps 5 --nobs 1 --iters 2 --warm 1 --prof ;;
        *) timeout 900 $R run $(mdl $m) --iters 5 --warm 2 --prof ;;
      esac ;;
    acc)
      case $m in
        vipl) timeout 900 $R run ${M}/vipl/mixed_nhwc/pk.plan ${M}/vipl/mixed_nhwc/pk.wblob ${M}/vipl/mixed_nhwc/pk.cblob --in $M/vipl/acc.bin --iters 1 --warm 0 --out out/vipl.bin ;;
        da2) timeout 900 $R run ${M}/da2/mixed/pk.plan ${M}/da2/mixed/pk.wblob ${M}/da2/mixed/pk.cblob --in $M/da2/in13.bin --iters 1 --warm 0 --out out/da2.bin ;;
        clip) timeout 900 $R run $(mdl clip) --iters 1 --warm 0 --out out/clip.bin ;;
        dlm) timeout 900 $R ddpm $M/dlm/mixed/pk.plan $M/dlm/mixed/pk.wblob $M/dlm/mixed/pk.cblob --win $M/dlm/win_5.bin --sched $M/dlm/sched_5.bin --temb $M/dlm/temb.bin --iters 1 --out out/dlm.bin ;;
        svla) timeout 3000 $R chunk $M/svla/mixall/vision.plan $M/svla/mixall/vision.wblob $M/svla/mixall/vision.cblob $M/svla/mixall/prefix.plan $M/svla/mixall/prefix.wblob $M/svla/mixall/prefix.cblob $M/svla/mixall/step.plan $M/svla/mixall/step.wblob $M/svla/mixall/step.cblob --obs $M/svla/obs_L6.bin --temb $M/svla/temb.bin --steps 5 --iters 1 --warm 0 --out out/svla.bin ;;
      esac ;;
  esac 2>&1 | grep -E "RESULT|htp:|HTP_PREP|PROF|HTP_DEVICE"
done
