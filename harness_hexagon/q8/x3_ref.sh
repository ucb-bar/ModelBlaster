#!/bin/bash
# board (under scripts/vq_lock.sh): EVAL-X3 outputs of the reference paths: QAIRT W8A8+16 context (vipl_mul
# w8a8h1.25mix, out/qairt_x3/Result_k) and the exact htp default path on the K3 mixed int8 plan (out/exact_x3.bin)
D=/home/arduino/vq/htp_vipl
cd /home/arduino/vq; source ./env.sh
case $1 in
  qairt) cd /home/arduino/vq/models/vipl_mul && rm -rf $D/out/qairt_x3 && timeout 600 vqrun --ctx ctx/vipl_mul_w8a8h1.25mix.bin --inputs $D/x3/list.txt --outdir $D/out/qairt_x3 --iters 0 2>&1 | grep -E "RESULT|ERR|wrote" | tail -3 ;;
  exact) M=/home/arduino/vq/aocl/models/vipl/mixed_nhwc; cd $D && timeout 900 ./run.sh run $M/pk.plan $M/pk.wblob $M/pk.cblob --in $D/evalx3.bin --iters 1 --warm 0 --out out/exact_x3.bin 2>&1 | grep -E "RESULT" ;;
esac
