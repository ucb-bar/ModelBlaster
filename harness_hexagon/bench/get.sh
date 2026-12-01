#!/bin/bash
# get.sh BOARDPATH(glob ok) LOCALDIR : fetch from the board as one board job (tar over $ARBITER_SSH). An arbiter job may
# run as another user, so the tarball goes through $MBB_WORK/xfer (made world-writable), is extracted here and deleted.
source "$(dirname "$0")/env.sh"
X=$MBB_WORK/xfer; mkdir -p "$X" "$2"; chmod 1777 "$X" 2>/dev/null; T=$X/get_$$.tar
J=$MBB_WORK/batch/get_$$.sh; d=$(dirname "$1"); b=$(basename "$1")
{ echo '#!/bin/bash'; echo 'set -o pipefail'; echo "umask 000; \$ARBITER_SSH 'cd $d && tar -chf - $b' > $T"; } > "$J"
VQ_TIMEOUT=${VQ_SYNC_TIMEOUT:-1200} "$BENCH/arb.sh" get_$$ "$J" >/dev/null; rc=$?
[ $rc = 0 ] && tar -C "$2" -xf "$T"; rc2=$?; rm -f "$T" "$J"; [ $rc = 0 ] && exit $rc2; exit $rc
