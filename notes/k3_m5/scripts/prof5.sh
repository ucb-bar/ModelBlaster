#!/bin/bash
# prof5.sh TAG MODELS TABLES : group profiles on k3ir_m5 (the A37 pm4 job: k3ir mm --models --tables --out), run in
# /root/dima_k3_vsros_a9 (read-only use of its plans); traces to /root/dima_k3_m5/out/TAG.<i>.csv
D=/root/dima_k3_m5; T=$1; MF=$2; TABS=$3
cd /root/dima_k3_vsros_a9 || exit 2
md5sum $D/bin/k3ir_m5
timeout -s KILL 840 $D/bin/k3ir_m5 mm --models $D/$MF --tables $TABS --out $D/out/$T > $D/out/$T.log 2>&1; echo rc=$?
grep -c ^RESULT $D/out/$T.log; grep -E "^MMMODEL|rror|refused" $D/out/$T.log | head -40
