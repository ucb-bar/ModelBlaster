#!/bin/bash
# var_jobs.sh PREFIX NJOBS "ARMS" [BIN] [PL]: CLIPSeg attention-variant co-runs (coV.sh, stack A, 6 s), 2 rounds per job,
# arm order rotated per round; one clV.sh pass (CLIPSeg alone latency per arm) per job
cd /scratch2/dima/k3_kernopt10
P=$1; N=$2; ARMS=($3); B=${4:-k3ir_r9}; PL=${5:-A}
k=0
for j in $(seq $N); do
  cmds="./clV.sh $B ${P}l$j ${ARMS[*]}"
  for r in 1 2; do
    n=${#ARMS[@]}; ord=""
    for i in $(seq 0 $((n-1))); do ord="$ord ${ARMS[$(( (i + k) % n ))]}"; done; k=$((k+3))
    cmds="$cmds
for a in $ord; do ./coV.sh $B ${P}c$j \$a 6 $PL; done"
  done
  echo "$cmds" | ./k3job.sh ${P}_$j > /dev/null
  tail -1 logs/${P}_$j.log >/dev/null
  echo "${P}_$j done rc"
done
echo VAR_DONE $P
