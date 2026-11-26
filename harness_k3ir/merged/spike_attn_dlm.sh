#!/bin/bash
# fused-attention check of the student builds on Spike (VLEN 1024 / 256), --attn 1 --attn-check
source /scratch2/dima/k3_merged/env.sh
for n in "dlm_int8 $P/dlm/pk_int8 $P/dlm/step.feed" "dlm_f16 $F/dlm_f16/pk $F/dlm_f16/step.feed" "dlm_mixed $F/dlm_mixed/pk $F/dlm_mixed/step.feed"; do set -- $n
  for v in 1024 256; do be=$([ $v = 1024 ] && echo a100 || echo x100); o=$W/spike/$1; mkdir -p $o
    timeout 3000 $SPIKE --isa=${SPIKE_ISA}_zvl${v}b $PK $R/build/k3ir_spike feed $2.plan $2.wblob $2.cblob --feed $3 --dump $o/dumpattn$v --backend $be --check --attn 1 --attn-check > $o/spike_attn$v.log 2>&1
    echo "$1 $v attn1: $(grep RESULT $o/spike_attn$v.log) $(grep ATTN_CHECK $o/spike_attn$v.log)"; done; done
