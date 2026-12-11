#!/bin/bash
# sweep.sh NAME -- MB-INTERP-ARGS... : print the board commands of the standard k3-rocky timing sweep for one plan run,
# 1 / 2 / 4 / 8 cores on each cluster (X100 0.., A100 8..), one RESULT line per cell, tagged
#   CELL NAME x100 1 ... RESULT ...
# MB-INTERP-ARGS is everything after the binary except --cpus / --backend (e.g. `run P.plan P.wblob P.cblob --in X
# --iters 2000 --warm 100`). Pipe the output to a CMDFILE for k3job.sh. Each cell's stdout/stderr is also kept in
# out/NAME_<backend>_<n>.log.
set -e
NAME=$1; shift; [ "$1" = "--" ] && shift
ARGS=$(printf '%q ' "$@")
for be in x100 a100; do
  base=$([ $be = x100 ] && echo 0 || echo 8)
  for n in 1 2 4 8; do
    cpus=$([ $n = 1 ] && echo $base || echo $base-$((base + n - 1)))
    echo "echo \"CELL $NAME $be $n \$(./mb-interp $ARGS --cpus $cpus --backend $be > out/${NAME}_${be}_${n}.log 2>&1; grep -m1 '^RESULT' out/${NAME}_${be}_${n}.log)\""
  done
done
