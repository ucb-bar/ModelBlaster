#!/bin/bash
# run_b.sh TAG <<'X' ... X : run a board batch script (stdin) as ONE board job (one measured run per job). The batch runs
# on the board via $ARBITER_SSH 'bash -s', in $VQ_ROOT with $VQ_ROOT/env.sh sourced, the board_env variables exported
# and $D = $VQ_STUDY/$BD (our build). Log: $MBB_LOGS/TAG.log. Refuses to start below 2 GB free on the board root.
source "$(dirname "$0")/env.sh"
TAG=$1; B=$MBB_WORK/batch/$TAG.batch; J=$MBB_WORK/batch/$TAG.sh
{ echo 'A=$(df --output=avail -k / | tail -1); [ "$A" -lt 2097152 ] && { echo "BOARD_DISK_LOW avail_kB=$A (< 2 GB): job refused"; exit 98; }'
  board_env
  echo 'cd $VQ_ROOT && { [ -f ./env.sh ] && source ./env.sh >/dev/null 2>&1; }; echo JOB_START $(date -Is) load=$(cut -d" " -f1-3 /proc/loadavg)'
  echo 'D=$VQ_STUDY/$BD; export PATH=/usr/local/bin:/usr/bin:/bin:$PATH'; cat; } > "$B"
{ echo '#!/bin/bash'; echo "exec \$ARBITER_SSH 'bash -s' < $B"; } > "$J"
"$BENCH/arb.sh" "$TAG" "$J"
