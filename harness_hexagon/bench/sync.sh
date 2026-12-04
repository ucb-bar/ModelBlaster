#!/bin/bash
# sync.sh SRC... DEST(board dir) : copy files / dirs to the board as one board job (tar over $ARBITER_SSH; a trailing /
# on a dir SRC copies its contents, as rsync does). Refuses below 2 GB free on the board root.
source "$(dirname "$0")/env.sh"
args=("$@"); dest=${args[-1]}; unset 'args[-1]'
J=$MBB_WORK/batch/sync_$$.sh
{ echo '#!/bin/bash'; echo 'set -o pipefail'; echo 'A=$($ARBITER_SSH "df --output=avail -k / | tail -1"); [ "$A" -lt 2097152 ] && { echo "BOARD_DISK_LOW avail_kB=$A: sync refused"; exit 98; }'
  for s in "${args[@]}"; do s=$(readlink -f "$s")$( [[ "${s}" == */ ]] && echo /)
    if [[ "$s" == */ ]]; then echo "tar -C $(printf %q "${s%/}") -chf - . | \$ARBITER_SSH 'mkdir -p $dest && tar -C $dest -xf -' || exit 1"
    else echo "tar -C $(printf %q "$(dirname "$s")") -chf - $(printf %q "$(basename "$s")") | \$ARBITER_SSH 'mkdir -p $dest && tar -C $dest -xf -' || exit 1"; fi
  done; } > "$J"
VQ_TIMEOUT=${VQ_SYNC_TIMEOUT:-1200} "$BENCH/arb.sh" sync_$$ "$J" >/dev/null; rc=$?; rm -f "$J"; exit $rc
