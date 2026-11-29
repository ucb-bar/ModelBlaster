#!/bin/bash
# board (under scripts/vq_lock.sh): QAIRT HTP reference runs of the same models, latency + board power (pwr.sh averages
# over the whole vqrun process; ITERS chosen so the timed loop dominates the context load), burst vote and default DCVS
cd /home/arduino/vq; source ./env.sh
run() { echo "== qairt $1 $2 perf=$4"; pwr.sh vqtime.sh $1 $2 $3 --perf $4 2>&1 | grep -E "RESULT|PWR|ERR"; }
for perf in burst default; do
  run vipl_mul w8a8h1.25mix 2000 $perf
  run clip fp16 300 $perf
  run da2 fp16 500 $perf
  run dlm fp16 5000 $perf
done
