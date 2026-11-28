#!/bin/bash
# spk_lut.sh DIR: Spike + pk runs of a mini binary16 unary graph at VLEN 256 (x100) and 1024 (a100), --hlut 0 / 1 / 2;
# byte compare of the outputs against --hlut 0 (the vector math)
source /scratch2/dima/k3_kernopt7/env.sh
o=$1; SB=${SPIKEBIN:-$R/build/k3ir_spike}
for v in 256 1024; do be=$([ $v = 1024 ] && echo a100 || echo x100)
  for h in 0 1 2; do
    ( timeout 20000 $SPIKE --misaligned --isa=${SPIKE_ISA}_zvl${v}b $PK $SB run $o/pk.plan $o/pk.wblob $o/pk.cblob --in $o/in.bin --iters 1 --warm 0 --backend $be --hlut $h --out $o/lut_${h}_$v.bin > $o/lut_${h}_$v.log 2>&1 ) &
  done
  wait
  for h in 1 2; do cmp -s $o/lut_0_$v.bin $o/lut_${h}_$v.bin && echo "$(basename $o) VLEN $v: --hlut $h == --hlut 0 ($(stat -c %s $o/lut_0_$v.bin) B)" || echo "$(basename $o) VLEN $v: --hlut $h DIFF"; done
done
