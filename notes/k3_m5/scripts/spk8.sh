#!/bin/bash
# spk8.sh TAG NET VLEN "FLAGS" : Spike run of the static int8 plan (plans_s8/NET/s8), output vs golden
source /scratch2/dima/k3_m5/env.sh
P=$S/plans_s8/$2/s8; be=$([ $3 = 1024 ] && echo a100 || echo x100)
timeout 7200 $SPIKE --misaligned --extlib=/scratch2/dima/k3_dconv/spike_ime/build/libsmtime.so --isa=rv64gcv_zicntr_zicbop_zicboz_zfh_zvfh_zba_zbb_zbs_zicond_zvl${3}b_xsmtime \
  $PK $R/build/k3ir_spike_ime run $P.plan $P.wblob $P.cblob --in $P.in.bin --backend $be --iters 1 --warm 0 $4 --out $S/logs/spike/$1.bin > $S/logs/spike/$1.log 2>&1
rc=$?; cmp -s $S/logs/spike/$1.bin $P.golden.bin && g=GOLDEN_SAME || g=GOLDEN_DIFF
echo "$1 rc=$rc $g $(grep -E 'RESULT|MISMATCH' $S/logs/spike/$1.log | head -3 | tr '\n' ' ')"
