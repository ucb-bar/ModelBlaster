#!/bin/bash
# garden: build the skel, stage sources to the board dir of this study (MBHTP_BOARD_DIR, default /home/arduino/vq/htp_vipl)
# and build the host binary there under the board lock (scripts/vq_lock.sh); optional plan prefix arguments are copied too.
set -e
cd "$(dirname "$0")/.."
export PATH=/usr/bin:/bin
D=${MBHTP_BOARD_DIR:-/home/arduino/vq/htp_vipl}
./build_dsp.sh > /dev/null
source "${MBHTP_SDK_ENV:-/scratch/dima/ventuno/hexagon/sdk_env.sh}"
S=build/stage; rm -rf $S; mkdir -p $S/sdkinc
cp $HEXAGON_SDK_ROOT/ipc/fastrpc/rpcmem/inc/rpcmem.h $S/sdkinc/
cp $HEXAGON_SDK_ROOT/incs/{remote.h,dspqueue.h,HAP_farf.h,HAP_debug.h} $HEXAGON_SDK_ROOT/incs/stddef/{AEEStdDef.h,AEEStdErr.h} $S/sdkinc/
cp build/gen/mbhtp.h build/gen/mbhtp_stub.c src/*.c src/*.h build/libmbhtp_skel.so tools/board_build.sh tools/run.sh tools/models.sh q8/bench_q8.sh $S/
cp ../harness_k3ir/src/kern_ref.c ../harness_k3ir/src/k3ir.h ../harness_k3ir/src/mb_interp.h $S/
RS="ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"
$RS arduino@127.0.0.1 "mkdir -p $D/plans $D/out"
rsync -a -e "$RS" $S/ arduino@127.0.0.1:$D/
for p in "$@"; do rsync -a -e "$RS" $p.plan $p.wblob $p.cblob $p.names.json arduino@127.0.0.1:$D/plans/; done
PATH=/usr/local/bin:/usr/bin:/bin /scratch/dima/ventuno/scripts/vq_lock.sh w8_build "bash $D/board_build.sh"
grep -v LOCK_HELD /scratch/dima/ventuno/logs/w8_build.log | grep -E "error|htp$" || true
