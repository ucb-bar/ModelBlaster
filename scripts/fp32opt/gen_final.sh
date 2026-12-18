#!/bin/bash
# gen_final.sh: write the committed fp32-opt kernel set into kernels/rvv. Each file comes from gen_fp32.py with the knob
# set chosen for its op on FireSim U250 fixed3 (per-problem runs, kb_fp32_opt 2026-12-17/18):
#   conv2d / conv_transpose2d / conv2d_dw / softmax / selu : CONV_KNOBS below
#   matmul / matmul_tb / matmul_tatb / bmm                   : packb=2 arow=1 btpanel=1 btvec=1 (pack-all B panels,
#                                                              A rows in place; B^T panels by vector loads + strided stores)
#   matmul_ta                                                : packb=1 (panel-outer, A^T rows contiguous)
#   (matmul family: + first_mul=1, the first k product as vfmul instead of a zero splat, bit-identical)
set -e
D=$(cd "$(dirname "$0")/../.." && pwd); G=$D/scripts/fp32opt/gen_fp32.py; T=$(mktemp -d)
CONV_KNOBS=${CONV_KNOBS:-"--knob act=1 --knob sm_chunk=8192 --knob conv_flat_max_ow=16 --knob conv_pix_min_ow=24 --knob conv_pix_max_t=256 --knob conv_nophase=1 --knob conv_pix2_min_ow=64 --knob conv_pix2_max_ow=128 --knob convt_wcache=1"}
python3 $G --out $T/conv $CONV_KNOBS >/dev/null
python3 $G --out $T/mm --knob packb=2 --knob arow=1 --knob btpanel=1 --knob btvec=1 --knob first_mul=1 >/dev/null
python3 $G --out $T/ta --knob packb=1 --knob first_mul=1 >/dev/null
K=$D/kernels/rvv
for f in rvv_conv2d_rvv_oc_blocked.c rvv_conv_transpose2d_rvv_oc_blocked.c rvv_conv2d_dw_rvv_oc_blocked.c rvv_softmax_direct.c rvv_selu_direct.c; do cp $T/conv/$f $K/$f; done
for f in rvv_matmul_direct.c rvv_matmul_tb_direct.c rvv_matmul_tatb_direct.c rvv_bmm_direct.c; do cp $T/mm/$f $K/$f; done
cp $T/ta/rvv_matmul_ta_direct.c $K/
# kernels left at 4ca8fef (no measured gain): sigmoid, swish, softplus, leaky_relu
for f in rvv_sigmoid_direct.c rvv_swish_direct.c rvv_softplus_direct.c rvv_leaky_relu_direct.c; do git -C $D show 4ca8fef:kernels/rvv/$f > $K/$f; done
rm -rf $T; echo "final kernel set written (CONV_KNOBS=$CONV_KNOBS)"
