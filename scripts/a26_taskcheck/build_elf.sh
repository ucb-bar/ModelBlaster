#!/bin/bash
# A26 verify ELF: build_elf.sh <model> <chunk>  (chunk = c0, c1, ...; inputs from make_inputs.py)
# The FireSim profiling build of <model> on gemmini_q31 (scripts/prof_build.sh <model> P: serial schedule on CPU_P#0 =
# hart 0, quad hetero SatGem Q31 registry, XPURT_IRQ_GUARD=1, --worker-granularity hart, XPURT_TRACE=1), plus
# --verify-inputs <model>=<vfy dir>, built from this worktree (branch a26-taskcheck).
set -o pipefail
B=$1; C=${2:-c0}      # B = build id: <net> or <net>.<variant> (e.g. fastdepth.mixed)
M=${B%%.*}
A26=/scratch/dima/vsros_sweep_a26
source /scratch2/dima/vsros_sweep/firesim/env.sh
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/ecad' | awk '!s[$0]++' | paste -sd:)
ZCS_A26=$A26/zcs
MBW=$ZCS_A26/modelblaster
export PYTHONPATH=$ZCS_A26
case $B in *.*) Q=${B#*.};; mlp_control|mlp_control_sd) Q=fp32;; *) Q=int8;; esac
# mixed int8/fp16 builds: the walker links the network for both backends and the rvv side needs Zvfh (9b9b192a)
case $B in *.mixed) export MB_RVV_KERNEL_MARCH=rv64gcv_zfh_zvfh;; esac
TAG=a26_${B//./_}_${C}
VD=$A26/vfy/$B/$C
mkdir -p $A26/logs/build $A26/sched $A26/elf
LOG=$A26/logs/build/$TAG.log
exec > $LOG 2>&1
[ -f $VD/vfy_meta.json ] || { echo "### ABORT no $VD"; exit 1; }
cd $MBW
G=$MBW/examples/$M/$Q/generated/graph.json
SJ=$A26/sched/$TAG.json
python3 /scratch2/dima/vsros_sweep/firesim/scripts/mk_serial_sched.py $SJ --graph $G --model $M --slot "CPU_P#0" || exit 1
BUILT=$MBW/examples/a26_verify/int8/build/gemmini_q31_rvv_firesim/zephyr/zephyr.elf
rm -f $BUILT; STAMP=$(mktemp); sleep 1
XPURT_IRQ_GUARD=1 XPURT_WALKER_ARGS="--worker-granularity hart --verify-inputs $M=$VD" SCHEDULE_JSON=$SJ MODELS=$M MODEL_EXDIRS=$M QUANTS=$Q QUANT=int8 \
BACKENDS=gemmini_q31,rvv REGISTRY=$MBW/cores/chipyard_quad_hetero_gemmini_q31.json \
CPU_P_KIND=gemmini_q31 CPU_E_KIND=rvv SCHED_NAME=$TAG \
STOP_AFTER=build RUNNER=firesim FIRESIM_CONF=firesim_chipyard_quad_hetero_q31.conf \
FORCE_REGEN=0 XPURT_TRACE=1 bash examples/a26_verify/run.sh
RC=$?; echo "#### build rc=$RC"
[ $RC -eq 0 ] && [ -f $BUILT ] && [ $BUILT -nt $STAMP ] || { rm -f $STAMP; echo "### ABORT build"; exit 1; }
rm -f $STAMP
cp $BUILT $A26/elf/$TAG.elf
cp "$MBW/examples/a26_verify/int8/generated/${TAG}_main.c" $A26/elf/${TAG}_main.c
echo "############ BUILDDONE $TAG $(md5sum < $A26/elf/$TAG.elf | cut -c1-32)"
