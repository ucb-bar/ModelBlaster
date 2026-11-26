#!/bin/bash
source /scratch2/dima/k3_merged/env.sh
G=/scratch2/dima/k3_merged/scripts/host_gate.sh
{
for b in da2_f16 da2_mixed clip_f16 clip_mixed dlm_f16 dlm_mixed dlm_fused yolo_f16 yolo_mixed yolo_int8 vint_f16 vint_mixed vint_int8 vint_int8t vint_mixedt; do
  echo "$b $F/$b/pk $F/$b/step.feed $F/$b/step.hostdump"; done
for b in f16 mixdef mixall; do for q in vision prefix step; do
  echo "svla_${b}_$q $F/svla/L6/$b/pk/$q $F/svla/L6/$b/gate_eval0/$q.feed $F/svla/L6/$b/gate_eval0/$q.hostdump"; done; done
echo "dlm_int8 $P/dlm/pk_int8 $P/dlm/step.feed $P/dlm/step.hostdump"
echo "da2_int8c $P/da2/pk_int8c $P/da2/stepc.feed $P/da2/stepc.hostdump"
echo "clip_int8 $P/clipseg/pk_int8 $P/clipseg/step.feed $P/clipseg/step.hostdump"
for q in vision prefix step; do echo "svla_i8def_$q $P/smolvla_gate/L6/int8/$q $P/smolvla_gate/L6/ref_eval0/$q.feed $P/smolvla_gate/L6/ref_eval0/$q.hostdump"; done
} | xargs -P 3 -L 1 $G
