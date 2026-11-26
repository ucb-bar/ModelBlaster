#!/bin/bash
# drive.sh ROUND...: board rounds one after another (k3lock.sh: queue, idle checks, back-off), summary to logs/drive.out
cd /scratch2/dima/k3_merged
for r in "$@"; do
  ./k3lock.sh $r "timeout 240 bash rounds/$r.sh" >> logs/drive.out 2>&1
done
echo "DRIVE_DONE $*" >> logs/drive.out
