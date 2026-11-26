#!/bin/bash
source /scratch2/dima/k3_merged/env.sh; S=/scratch2/dima/k3_merged/scripts/spike_gate.sh
G=$F/svla/L6; Q=$P/smolvla_gate/L6
{
echo "dlm_int8 $P/dlm/pk_int8 $P/dlm/step.feed $P/dlm/step.hostdump $P/dlm/step.ref.npz"
echo "dlm_f16 $F/dlm_f16/pk $F/dlm_f16/step.feed $F/dlm_f16/step.hostdump $F/dlm_f16/step.ref.npz"
echo "dlm_mixed $F/dlm_mixed/pk $F/dlm_mixed/step.feed $F/dlm_mixed/step.hostdump $F/dlm_mixed/step.ref.npz"
echo "svla_i8_step $Q/int8/step $Q/ref_eval0/step.feed $Q/ref_eval0/step.hostdump $Q/ref_eval0/step.ref.npz"
echo "svla_f16_step $G/f16/pk/step $G/f16/gate_eval0/step.feed $G/f16/gate_eval0/step.hostdump $G/f16/gate_eval0/step.ref.npz"
echo "svla_mixall_step $G/mixall/pk/step $G/mixall/gate_eval0/step.feed $G/mixall/gate_eval0/step.hostdump $G/mixall/gate_eval0/step.ref.npz"
} | xargs -P 2 -L 1 $S
