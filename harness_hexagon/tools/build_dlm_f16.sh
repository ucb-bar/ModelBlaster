#!/bin/bash
# garden: build_dlm.sh TAG CKPT : DiffuseLoco student denoiser (ModelBlaster vq-newcomp models/dlm_student.py with the
# given checkpoint) -> fp32 IR -> fused -> f16 -> packed plan (the recipe of the deployed dlm f16 plan dedbfad7)
set -e
TAG=$1; CK=$2; W=/scratch2/dima/vq_newcomp; MB=$W/mb; R=$MB/harness_k3ir; PY=/scratch2/dima/k3_rt/venv/bin/python
export MB_DLM_CKPT=$CK MB_DLM_REPO=/scratch2/dima/diffuseloco_forest/third_party/DiffuseLoco MB_DLM_POLICIES=/scratch2/dima/diffloco_steer/code
export MB_DLM_DATA=/scratch2/dima/diffloco_steer/data/smoke/smoke.npz OMP_NUM_THREADS=8 PATH=/usr/bin:/bin
export PYTHONPATH=$MB/src:$MB/gpu_eval/harness:$MB/harness_k3ir
I=$W/dlm_ft3/ir/$TAG; P=$W/dlm_ft3/plans/$TAG; mkdir -p $I $P $W/dlm_ft3/logs; cd $MB; L=$W/dlm_ft3/logs/build_$TAG.log
( ulimit -v 40000000; nice $PY pipeline/extract_graph.py --model dlm_student --quant fp32 --out-dir $I/fp32 ) > $L 2>&1
nice $PY $R/f16_ir.py fused $I/fp32 $I/fused >> $L 2>&1
nice $PY $R/f16_ir.py f16 $I/fused $I/f16 >> $L 2>&1
nice $PY $R/pack_ir.py $I/f16 $P/pk >> $L 2>&1
md5sum $P/pk.*; tail -3 $L | cut -c1-300
