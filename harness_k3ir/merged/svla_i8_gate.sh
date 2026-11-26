#!/bin/bash
# svla_i8_gate.sh MIX: chained reference-walk feeds (obs eval0, L6) for an int8 SmolVLA mix, host gates per part
source /scratch2/dima/k3_merged/env.sh
m=$1; o=$W/gate/svla_i8${m}_chain; mkdir -p $o
$PY $R/ref_walk.py smolvla-chain /scratch2/dima/smolvla_gate/results/i8/w/obs/L6/eval0.pt $P/smolvla_pol/$m/ir_L6/int8 $P/smolvla_gate/$m/L6/int8 $o 2>&1 | grep -v Warn
for q in vision prefix step; do
  /scratch2/dima/k3_merged/scripts/host_gate.sh svla_i8${m}_$q $P/smolvla_gate/$m/L6/int8/$q $o/$q.feed /dev/null $o/$q.ref.npz
done
