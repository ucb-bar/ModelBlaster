#!/bin/bash
# board (under scripts/vq_lock.sh): final runs of the W8A8 study: accuracy outputs (EVAL-K3, EVAL-X3), EVAL-X3 references
# (QAIRT W8A8+16 context, exact htp path), QAIRT latency rerun, and the default-path byte check (--check, K3 mixed plans)
D=/home/arduino/vq/htp_vipl; cd $D; B=$D/bench_q8.sh; P=plans/vipl_q8_calw_S1
case $1 in
  acc) $B acc $P q8_calw_S1_k3; $B accx $P q8_calw_S1_x3 ;;
  ref) $D/x3_ref.sh qairt; $D/x3_ref.sh exact ;;
  qlat) cd /home/arduino/vq; source ./env.sh; vqtime.sh vipl_mul w8a8h1.25mix 2000 --perf burst 2>&1 | grep -E "RESULT|ERR" ;;
  defcheck) source ./models.sh; for m in vipl clip da2; do echo "== $m"; HTP_TIMEOUT_MS=20000 timeout 900 ./run.sh run $(mdl $m) --check 2>&1 | grep -E "^RESULT"; done ;;
  deflat) source ./models.sh; HTP_PWR=1 timeout 300 ./run.sh run $(mdl vipl) --iters 50 --warm 5 2>&1 | grep -E "^RESULT" ;;
esac
