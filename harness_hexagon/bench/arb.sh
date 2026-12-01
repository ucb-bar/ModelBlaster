#!/bin/bash
# arb.sh TAG JOBFILE : run one board job. JOBFILE is a host-side script that reaches the board through $ARBITER_SSH.
# With VQ_ARBITER set: submit it to that job queue (arbiter CLI: submit / wait / show --json), wait, copy its log to
# $MBB_LOGS/TAG.log. Without: run it here with ARBITER_SSH=$VQ_SSH, log to $MBB_LOGS/TAG.log. Exit = job exit.
source "$(dirname "$0")/env.sh"
TAG=$1; JOB=$2; L=$MBB_LOGS/$TAG.log
if [ -z "$VQ_ARBITER" ]; then
  ARBITER_SSH="$VQ_SSH" bash "$JOB" > "$L" 2>&1; EX=$?
  echo "$TAG rc=$EX"; exit $EX
fi
A=$VQ_ARBITER
ID=$($A submit "$VQ_ARBITER_QUEUE" --title "$TAG" -t "$VQ_TIMEOUT" -p "$VQ_PRIO" --json -f "$JOB" | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
[ -z "$ID" ] && { echo "$TAG submit failed"; exit 2; }
while :; do $A wait "$ID" >/dev/null 2>&1; [ $? = 75 ] || break; done
OUT=$($A show "$ID" --json)
LOG=$(echo "$OUT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("log",""))')
EX=$(echo "$OUT" | python3 -c 'import sys,json; d=json.load(sys.stdin); e=d.get("exit"); print(e if e is not None else 1)')
RS=$(echo "$OUT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("reason",""))')
[ -f "$LOG" ] && cp "$LOG" "$L"
echo "$TAG rc=$EX reason=$RS arbiter_job=$ID"; exit "$EX"
