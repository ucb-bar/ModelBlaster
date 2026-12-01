#!/bin/bash
# sync.sh: copy the aocl sources to the VENTUNO Q (/home/arduino/vq/aocl) and build there (under vq_lock.sh)
MB=$(cd "$(dirname "$0")/../.." && pwd)
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"
rsync -a -e "ssh $SSHO" --exclude build $MB/harness_adreno/ arduino@127.0.0.1:/home/arduino/vq/aocl/harness_adreno/
# the plan interpreter files harness_adreno builds with, in the interp/ layout its Makefile expects (../interp)
rsync -aR -e "ssh $SSHO" $MB/./interp/core/mb_interp.h $MB/./interp/compat/k3ir.h $MB/./interp/backends/ref/kern_ref.c arduino@127.0.0.1:/home/arduino/vq/aocl/
/scratch/dima/ventuno/scripts/vq_lock.sh aocl_build 'cd aocl/harness_adreno && make -B 2>&1 | grep -v "^mkdir" | tail -20'
cat /scratch/dima/ventuno/logs/aocl_build.log
