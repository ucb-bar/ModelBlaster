#!/bin/bash
# bench/env.sh: configuration of the replication scripts (host side). Every bench script sources this file; set the
# variables in your environment (or in bench/env.local.sh, which is sourced last and not tracked) to override them.

BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${MB_ROOT:=$(cd "$BENCH/../.." && pwd)}"            # ModelBlaster checkout (this branch)
: "${MBB_WORK:=$HOME/ventuno_bench}"                   # host work dir: batch files, fetched outputs
: "${MBB_LOGS:=$MBB_WORK/logs}"                        # one log per board job: $MBB_LOGS/<TAG>.log
: "${MBHTP_SDK_ENV:=}"                                 # script that sets HEXAGON_SDK_ROOT, QAIC, HEXCC, HEX_INC, HEX_SOFLAGS
                                                       # (see harness_hexagon/build_dsp.sh; Hexagon SDK 6.4.0.2)

# Board transport. Default: plain ssh. If VQ_ARBITER is set, every board job is submitted through that job queue
# instead (bench/arb.sh; one job per measured run, killed on timeout).
: "${VQ_SSH:=ssh -o BatchMode=yes arduino@ventuno}"    # opens a shell on the board; used as: $VQ_SSH 'cmd'
: "${VQ_ARBITER:=}"                                    # optional: path of the arbiter CLI
: "${VQ_ARBITER_QUEUE:=qcom}"
: "${VQ_TIMEOUT:=1800}"                                # s per board job (arbiter only)
: "${VQ_PRIO:=1}"

# Board-side layout (exported into every board job)
: "${VQ_ROOT:=/home/arduino/vq}"                       # board root; $VQ_ROOT/env.sh is sourced by each job if present
: "${VQ_STUDY:=$VQ_ROOT/qnn252_study}"                 # study dir: board scripts in board/, QNN probe in qref/
: "${BD:=mbhtp}"                                       # our build: $VQ_STUDY/$BD (htp binary, skel, runner scripts, plans/)
: "${VQ_MODELS:=$VQ_ROOT/aocl/models}"                 # K3 plans + inputs: clip/ da2/ dlm/ vipl/ (f16, mixed, mixed_nhwc)
: "${FD_IN:=$VQ_ROOT/vsros/a9/models/fastdepth/calib0.bin}"   # FastDepth timing input (one 224x224 frame, fp32 NCHW)
: "${VQ_CDSPRPC_DIR:=$VQ_ROOT/syslink}"                # dir with libcdsprpc.so on the board (stock qcom-fastrpc)
: "${QNN252_LIB:=$VQ_ROOT/ovh_study/pylib/onnxruntime_qnn}"  # QNN 2.52 HTP libs (onnxruntime-qnn 2.8.0 wheel), your install
: "${QNN245_LIB:=$VQ_ROOT/qairt-2.45/lib}"             # QAIRT 2.45 aarch64 host libs (libQnnHtp.so ...), your install
: "${QNN245_DSP:=$VQ_ROOT/qairt-2.45/dsp}"             # QAIRT 2.45 v75 DSP skels (libQnnHtpV75Skel.so ...)
: "${QNN_INC:=$VQ_ROOT/qairt-2.45/include/QNN}"        # QNN headers on the board (for the QNN reference probe)
: "${QNN_CTX:=$VQ_STUDY/qnn_ctx}"                      # QNN context binaries <net>_252o.bin / <net>_245.bin (REPRODUCE.md 6)

[ -f "$BENCH/env.local.sh" ] && source "$BENCH/env.local.sh"
export MB_ROOT MBB_WORK MBB_LOGS MBHTP_SDK_ENV VQ_SSH VQ_ARBITER VQ_ARBITER_QUEUE VQ_TIMEOUT VQ_PRIO VQ_ROOT VQ_STUDY BD \
  VQ_MODELS FD_IN VQ_CDSPRPC_DIR QNN252_LIB QNN245_LIB QNN245_DSP QNN_INC QNN_CTX
mkdir -p "$MBB_WORK/batch" "$MBB_LOGS"

# board_env: the variables a board job needs, as shell assignments (prepended to every batch)
board_env() {
  local v; for v in VQ_ROOT VQ_STUDY BD VQ_MODELS FD_IN VQ_CDSPRPC_DIR QNN252_LIB QNN245_LIB QNN245_DSP QNN_INC QNN_CTX; do
    printf 'export %s=%q\n' "$v" "${!v}"; done
}
