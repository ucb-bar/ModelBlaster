#!/bin/bash
# garden: stage the ovh probe into /home/arduino/vq/ovh_study/bin (own dir; skel = this tree's build, DSP code of f2b291bd)
set -e
cd "$(dirname "$0")/.."
[ -f build/libmbhtp_skel.so ] || ./build_dsp.sh
source "${MBHTP_SDK_ENV:-/scratch/dima/ventuno/hexagon/sdk_env.sh}"
S=build/ovhstage; rm -rf $S; mkdir -p $S/sdkinc
cp $HEXAGON_SDK_ROOT/ipc/fastrpc/rpcmem/inc/rpcmem.h $S/sdkinc/
cp $HEXAGON_SDK_ROOT/incs/{remote.h,dspqueue.h,HAP_farf.h,HAP_debug.h} $HEXAGON_SDK_ROOT/incs/stddef/{AEEStdDef.h,AEEStdErr.h} $S/sdkinc/
cp build/gen/mbhtp.h build/gen/mbhtp_stub.c src/*.c src/*.h build/libmbhtp_skel.so tools/ovh_build.sh $S/
cp ../harness_k3ir/src/kern_ref.c ../harness_k3ir/src/kern_s8_ref.c ../harness_k3ir/src/k3ir.h ../harness_k3ir/src/mb_interp.h $S/
D=/home/arduino/vq/ovh_study/${OVH_BIN:-bin}
ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q arduino@127.0.0.1 "mkdir -p $D"
rsync -a -e "ssh -o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q" $S/ arduino@127.0.0.1:$D/
