#!/bin/bash
# deploy.sh [qnn] : build the DSP skel of this tree (Hexagon SDK, host side), stage the host sources + runner scripts +
# a private copy of the needed SDK headers, copy them to the board ($VQ_STUDY/$BD) and build the htp host binary there
# (gcc on the board). Also copies bench/board/ to $VQ_STUDY/board. With "qnn": also builds the QNN reference probe
# (ovh = htp runtime + xk_qnn, needs QNN headers on the board at $QNN_INC) into $VQ_STUDY/qref.
# The staged SDK headers, the qaic stub / skel and the built .so are never committed (Qualcomm licence).
set -e
source "$(dirname "$0")/env.sh"
[ -n "$MBHTP_SDK_ENV" ] || { echo "set MBHTP_SDK_ENV (script that sources the Hexagon SDK env, see build_dsp.sh)"; exit 2; }
H=$MB_ROOT/harness_hexagon; cd "$H"
MBHTP_SDK_ENV=$MBHTP_SDK_ENV ./build_dsp.sh >/dev/null
source "$MBHTP_SDK_ENV"
S=build/stage; rm -rf $S; mkdir -p $S/sdkinc
cp "$HEXAGON_SDK_ROOT"/ipc/fastrpc/rpcmem/inc/rpcmem.h $S/sdkinc/
cp "$HEXAGON_SDK_ROOT"/incs/{remote.h,dspqueue.h,HAP_farf.h,HAP_debug.h} "$HEXAGON_SDK_ROOT"/incs/stddef/{AEEStdDef.h,AEEStdErr.h} $S/sdkinc/
cp build/gen/mbhtp.h build/gen/mbhtp_stub.c src/*.c src/*.h build/libmbhtp_skel.so tools/*.sh q8/*.sh $S/
cp ../harness_k3ir/src/kern_ref.c ../harness_k3ir/src/kern_s8_ref.c ../harness_k3ir/src/k3ir.h ../harness_k3ir/src/mb_interp.h $S/
"$BENCH/sync.sh" $S/ "$VQ_STUDY/$BD/"
"$BENCH/sync.sh" "$BENCH/board/" "$VQ_STUDY/board/"
echo 'bash $D/board_build.sh' | "$BENCH/run_b.sh" build_$BD
cat "$MBB_LOGS/build_$BD.log"
if [ "$1" = qnn ]; then
  "$BENCH/sync.sh" $S/ "$VQ_STUDY/qref/"
  echo 'bash $VQ_STUDY/qref/ovh_build.sh' | "$BENCH/run_b.sh" build_qref
  cat "$MBB_LOGS/build_qref.log"
fi
