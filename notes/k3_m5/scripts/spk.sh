#!/bin/bash
# spk.sh TAG NET "FLAGS" : Spike A100 (VLEN 1024) run of build/k3ir_spike_ime, one iteration, output dump logs/spike/TAG.bin
source /scratch2/dima/k3_m5/env.sh
P=/scratch2/dima/vsros_sweep/a9_k3/board/up/plans/$2/mixed_nhwc
timeout 7200 $SPIKE --misaligned --extlib=/scratch2/dima/k3_dconv/spike_ime/build/libsmtime.so --isa=rv64gcv_zicntr_zicbop_zicboz_zfh_zvfh_zba_zbb_zbs_zicond_zvl1024b_xsmtime \
  $PK $R/build/k3ir_spike_ime run $P.plan $P.wblob $P.cblob --in $P.in.bin --backend a100 --iters 1 --warm 0 $3 --out $S/logs/spike/$1.bin > $S/logs/spike/$1.log 2>&1
echo "$1 rc=$? $(grep -E 'RESULT|DC_CHECK|DC2 ' $S/logs/spike/$1.log | tr '\n' ' ')"
