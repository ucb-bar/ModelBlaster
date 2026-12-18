#!/bin/bash
# k3_m5 arbiter job: push the listed files of /scratch2/dima/k3_m5/board/up (plus sh/) to /root/dima_k3_m5 (tar over
# $ARBITER_SSH), run board script sh/SCRIPT there with ARGS, save stdout+stderr to arb/out/NAME.log; FETCH="paths" are
# copied back to arb/out/NAME.d. 300 MB free-space precheck; no locks (the runner holds them); no deletions on the
# board (every binary / output has a new name).   bj.sh NAME "FILE ..." SCRIPT [ARGS...]
set -o pipefail
L=/scratch2/dima/k3_m5; D=/root/dima_k3_m5
N=$1; F=$2; S=$3; shift 3
free=$($ARBITER_SSH "df -Pm / | awk 'NR==2{print \$4}'")
[ "${free:-0}" -ge "${MINFREE_MB:-300}" ] || { echo "REFUSE: board / has ${free:-?} MB free"; exit 5; }
( cd $L/board/up && tar cf - $F sh ) | $ARBITER_SSH "mkdir -p $D && tar xf - -C $D && { [ -e $D/plans ] || ln -s /root/dima_k3_vsros_a9/plans $D/plans; }" || { echo "JOBRC $N push failed"; exit 90; }
$ARBITER_SSH "cd $D && $BJ_ENV bash sh/$S $*" > $L/arb/out/$N.log 2>&1; rc=$?
if [ -n "${FETCH:-}" ]; then mkdir -p $L/arb/out/$N.d && $ARBITER_SSH "cd $D && tar cf - $FETCH 2>/dev/null" | tar xf - -C $L/arb/out/$N.d; fi
echo "JOBRC $N rc=$rc free_mb=$free"; tail -5 $L/arb/out/$N.log
exit $rc
