#!/bin/bash
# garden: build the DSP skel (build_dsp.sh), stage the host sources, the reference kernels, the qaic stub and a private
# copy of the needed SDK headers on the board (/home/arduino/vq/hexagon/mbhtp; nothing installed), build there.
# The staged SDK headers / generated stub / skel are not redistributed (Qualcomm license); never commit them.
set -e
cd "$(dirname "$0")"
./build_dsp.sh
source "${MBHTP_SDK_ENV:-/scratch/dima/ventuno/hexagon/sdk_env.sh}"
S=build/stage; rm -rf $S; mkdir -p $S/sdkinc
cp $HEXAGON_SDK_ROOT/ipc/fastrpc/rpcmem/inc/rpcmem.h $S/sdkinc/
cp $HEXAGON_SDK_ROOT/incs/{remote.h,dspqueue.h,HAP_farf.h,HAP_debug.h} $HEXAGON_SDK_ROOT/incs/stddef/{AEEStdDef.h,AEEStdErr.h} $S/sdkinc/
cp build/gen/mbhtp.h build/gen/mbhtp_stub.c src/*.c src/*.h build/libmbhtp_skel.so tools/board_build.sh tools/run.sh tools/models.sh tools/bench.sh tools/qairt_ref.sh tools/qairt_ops.sh tools/student.sh tools/dav2.sh $S/
cp ../harness_k3ir/src/kern_ref.c ../harness_k3ir/src/kern_s8_ref.c ../harness_k3ir/src/k3ir.h ../harness_k3ir/src/mb_interp.h $S/
SSH="ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q arduino@127.0.0.1"
D=${MBHTP_BOARD_DIR:-/home/arduino/vq/hexagon/mbhtp}   # board dir (one per agent / branch)
$SSH "mkdir -p $D"
rsync -a -e "ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q" $S/ arduino@127.0.0.1:$D/
$SSH "flock /home/arduino/vq/.board.lock bash $D/board_build.sh"
