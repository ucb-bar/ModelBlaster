#!/bin/bash
# sync.sh: copy the aocl sources to the VENTUNO Q (/home/arduino/vq/aocl) and build there (under vq_lock.sh)
MB=$(cd "$(dirname "$0")/../.." && pwd)
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"
rsync -a -e "ssh $SSHO" --exclude build $MB/harness_adreno/ arduino@127.0.0.1:/home/arduino/vq/aocl/harness_adreno/
rsync -aL -e "ssh $SSHO" $MB/harness_k3ir/src/k3ir.h $MB/harness_k3ir/src/mb_interp.h $MB/harness_k3ir/src/kern_ref.c $MB/harness_k3ir/src/kern_s8_ref.c arduino@127.0.0.1:/home/arduino/vq/aocl/harness_k3ir/src/
/scratch/dima/ventuno/scripts/vq_lock.sh aocl_build 'cd aocl/harness_adreno && make -B 2>&1 | grep -v "^mkdir" | tail -20'
cat /scratch/dima/ventuno/logs/aocl_build.log
