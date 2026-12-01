#!/bin/bash
# k1_kernels arbiter job helper: deploy + run one built harness with ModelBlaster's k1_runner (board reached through
# the arbiter ssh/scp shims -> $ARBITER_SSH), golden check (max_abs_err) + per-op profile.
#   run_model.sh TAG MODEL BINNAME CPUS HWNAME [ITERS]     (BIN = build/TAG/BINNAME, gen dir build/TAG/MODEL/int8)
set -u
TAG=$1; MODEL=$2; BINNAME=$3; CPUS=$4; HW=$5; IT=${6:-5}
K=/scratch2/dima/k1_kernels; MB=$K/modelblaster
B=$K/build/$TAG; G=$B/$MODEL/int8
export PATH=/scratch2/dima/vsros_sweep/k1/arb/shim:/scratch2/dima/k3_rt/venv/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=$MB/src:$MB MODELBLASTER_BOARD=k1
TOPO_ARGS=()
case "$CPUS" in *[-,]*) TOPO_ARGS=(--profile-cores $(python3 -c "import sys; s=sys.argv[1]; a,b=s.split('-') if '-' in s else (None,None); print('_'.join(map(str,range(int(a),int(b)+1))) if a else s.replace(',','_'))" $CPUS));; esac
cd $MB && python3 -m modelblaster.validation.k1_runner --elf $B/$BINNAME --host k1 --remote-root /root/dima_k1_kernels --cpu $CPUS \
  "${TOPO_ARGS[@]}" --profile-hw-name $HW --io $G/io.npz --quant int8 --profile-csv $G/profile_k1_$HW.csv --model-name $MODEL --gen-dir $G/generated \
  --repo-root $MB --iters $IT --profile-out-root $K/profiles/$TAG --profile-backend rvv_x60
rc=$?; $ARBITER_SSH "rm -f /root/dima_k1_kernels/bin/$BINNAME"; exit $rc
