#!/bin/bash
# Arbiter job helper (k1_kernels): upload one static binary to /root/dima_k1_kernels and run it with the given
# argument sets, one after another (each "cpu args..." string), output to stdout. Board reached only via $ARBITER_SSH.
#   run_bin.sh BIN "ARGS1" ["ARGS2" ...]
set -u
BIN=$1; shift
B=$(basename $BIN); R=/root/dima_k1_kernels
$ARBITER_SSH "mkdir -p $R/bin" || exit 3
cat $BIN | $ARBITER_SSH "cat > $R/bin/$B && chmod +x $R/bin/$B" || exit 3
rc=0
for a in "$@"; do echo "### $B $a"; $ARBITER_SSH "cd $R && timeout 1200 ./bin/$B $a" || rc=$?; done
$ARBITER_SSH "rm -f $R/bin/$B"
exit $rc
