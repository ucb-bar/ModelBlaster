#!/bin/bash
# board (under scripts/vq_lock.sh): bench_q8.sh MODE PLAN_PREFIX [OUTTAG] ; MODE lat (latency + power, burst), latnv (no
# vote), per (one job / 250 ms), prof (per-op DSP profile + kernel counters), check (per-op byte check), acc (EVAL-K3
# outputs -> out/OUTTAG.bin), accx (EVAL-X3 outputs, input evalx3.bin), in1 (frame 16 output)
cd "$(dirname "$0")"; P=$2; T=${3:-q8}
M=${VQ_MODELS:-/home/arduino/vq/aocl/models}/vipl
R="timeout 600 ./run.sh run $P.plan $P.wblob $P.cblob"
case $1 in
  lat) HTP_PWR=1 $R --in $M/in1.bin --iters 50 --warm 5 --power 1 2>&1 | grep -E "RESULT|HTP_PREP" ;;
  latspin) HTP_SPIN=1 HTP_PWR=1 $R --in $M/in1.bin --iters 50 --warm 5 --power 1 2>&1 | grep -E "RESULT|HTP_PREP" ;;
  profspin) HTP_SPIN=1 HTP_Q8STAT=1 $R --in $M/in1.bin --iters 5 --warm 2 --prof 2>&1 | grep -E "PROF|Q8STAT|RESULT" ;;
  bw) timeout 120 ./run.sh q8bw 2>&1 | grep Q8BW ;;
  latnv) HTP_PWR=1 $R --in $M/in1.bin --iters 50 --warm 5 --power 0 2>&1 | grep -E "RESULT|HTP_PREP" ;;
  per) $R --in $M/in1.bin --iters 20 --warm 3 --period-ms 250 2>&1 | grep -E "RESULT" ;;
  prof) HTP_Q8STAT=1 $R --in $M/in1.bin --iters 5 --warm 2 --prof 2>&1 | grep -E "PROF|Q8STAT|RESULT" ;;
  check) HTP_TIMEOUT_MS=10000 stdbuf -oL $R --in $M/in1.bin --check 2>&1 | grep -E "CHECK|RESULT" ;;
  acc) $R --in $M/acc.bin --iters 1 --warm 0 --out out/$T.bin 2>&1 | grep -E "RESULT" ;;
  accx) $R --in ${VIPL_EVALX3:-/home/arduino/vq/htp_vipl/evalx3.bin} --iters 1 --warm 0 --out out/$T.bin 2>&1 | grep -E "RESULT" ;;
  in1) $R --in $M/in1.bin --iters 1 --warm 0 --out out/$T.bin 2>&1 | grep -E "RESULT" ;;
esac
