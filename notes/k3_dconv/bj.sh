#!/bin/bash
# k3_dconv arbiter job: push the listed files of /scratch2/dima/k3_dconv/board/up to /root/dima_k3_dconv (tar over
# $ARBITER_SSH), run board script sh/SCRIPT there with ARGS, save its stdout+stderr to arb/out/NAME.log.
#   bj.sh NAME "FILE ..." SCRIPT [ARGS...]
# No locks (the runner holds them), no deletions on the board (every binary / output has a new name).
set -o pipefail
L=/scratch2/dima/k3_dconv; D=/root/dima_k3_dconv
N=$1; F=$2; S=$3; shift 3
mkdir -p $L/arb/out
( cd $L/board/up && tar cf - $F sh ) | $ARBITER_SSH "mkdir -p $D && tar xf - -C $D" || { echo "JOBRC $N push failed"; exit 90; }
$ARBITER_SSH "cd $D && $BJ_ENV bash sh/$S $*" > $L/arb/out/$N.log 2>&1; rc=$?
if [ -n "${FETCH:-}" ]; then mkdir -p $L/arb/out/$N.d && $ARBITER_SSH "cd $D && tar cf - $FETCH 2>/dev/null" | tar xf - -C $L/arb/out/$N.d; fi
echo "JOBRC $N rc=$rc"; tail -5 $L/arb/out/$N.log
exit $rc
