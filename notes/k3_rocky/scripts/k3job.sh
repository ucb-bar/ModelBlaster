#!/bin/bash
# k3job.sh TAG CMDFILE FILE... : one k3-rocky board job, run INSIDE an arbiter k3 job (it needs $ARBITER_SSH).
#   stages $K3BIN as ./mb-interp plus every FILE (paths relative to $RD) to $K3_REMOTE, MANIFEST-gated (sha256
#   prefixes; unchanged files are not re-sent), runs the shell commands of CMDFILE there (cwd $K3_REMOTE, outputs go
#   to ./out), then copies $K3_REMOTE/out back to $RD/out/TAG along with the job's stdout lines in CMDFILE order.
# Submit with submit.sh, which writes the arbiter job file. No SCHED_FIFO: kernel / port work only (Dima's rule).
set -e
: ${ARBITER_SSH:?run inside an arbiter job} ${RD:?} ${K3_REMOTE:?} ${K3BIN:?}
TAG=$1 CMDF=$2; shift 2
cd $RD
T=$(mktemp -d /tmp/k3rocky.XXXX); : > $T/MANIFEST
ln -s $K3BIN $T/mb-interp; echo "mb-interp $(sha256sum $K3BIN | cut -c1-16)" >> $T/MANIFEST
for f in "$@"; do mkdir -p $T/$(dirname $f); ln -s $RD/$f $T/$f; echo "$f $(sha256sum $f | cut -c1-16)" >> $T/MANIFEST; done
if $ARBITER_SSH "cat $K3_REMOTE/MANIFEST 2>/dev/null" | cmp -s - $T/MANIFEST; then echo "board files up to date"; else
  (cd $T && tar chf - .) | $ARBITER_SSH "mkdir -p $K3_REMOTE && cd $K3_REMOTE && tar xf - && chmod +x mb-interp"; fi
rm -rf $T
$ARBITER_SSH "cd $K3_REMOTE && rm -rf out && mkdir -p out && bash -s" < $CMDF
mkdir -p $RD/out/$TAG
$ARBITER_SSH "cd $K3_REMOTE && tar cf - out" | tar xf - -C $RD/out/$TAG --strip-components=1
echo "fetched to $RD/out/$TAG"
