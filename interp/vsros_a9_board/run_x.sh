#!/bin/bash
# run_x.sh CELL NAME : XPU-RT arm, k3ir mm walker on tabs/x_CELL.txt (warm epoch + 1 measured epoch), --shed 0,
# BIN (default ./k3ir) and TSUF (table suffix, e.g. _lanes for the A16a S8/S8c table) select the variant.
# SCHED_FIFO 20 only through the guarded launcher /root/dima_k3_watch/k3_rt_run.sh, --dump outputs.
C=$1; N=$2
[ -n "$N" ] || exit 2
cd /root/dima_k3_vsros_a9 || exit 2
mkdir -p out logs
# never delete on the board: existing outputs of this run name are refused (every run gets a new name)
if compgen -G "out/$N.*" > /dev/null || [ -e "logs/$N.out" ]; then
  echo "$N REFUSED: out/$N.* or logs/$N.out exists (choose a new run name; nothing is deleted)"; exit 3; fi
/root/dima_k3_watch/k3_rt_run.sh 120 vsros_a9 -- ${BIN:-./k3ir} mm --models models_$C.txt --tables tabs/x_$C${TSUF}.txt \
  --out out/$N --shed 0 --fifo ${FIFO:-20} --dump out/$N > logs/$N.out 2>&1
rc=$?
echo "$N rc=$rc"
grep -E "^RESULT|WATCHDOG|rror|signal|refused|CPU time|Killed" logs/$N.out | head -8
exit $rc
