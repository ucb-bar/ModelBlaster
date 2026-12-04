#!/bin/bash
# build_nhwc.sh IRDIR TAG : saved int8_mixed IR (track D variant) -> f16 (mixed) -> nhwc -> pack into plans/TAG + up/TAG/{in,ref}.bin
source /scratch2/dima/k1_envelope/opt/i8num/code/env.sh
I=$1; T=$2; O=/scratch2/dima/k1_envelope/opt/i8num; P=$O/plans/$T; U=$O/up/$T; mkdir -p $P $U; cd $MB
L=$O/logs/build_$T.log
$PY $R/f16_ir.py f16 $I $I.mixed > $L 2>&1 && $PY $R/nhwc_ir.py $I.mixed $I.mixed_nhwc >> $L 2>&1 && $PY $R/pack_ir.py $I.mixed_nhwc $P/pk >> $L 2>&1 || { tail -3 $L; exit 1; }
$PY -c "import numpy as np; z=np.load('$I/io.npz'); z['input'].astype(np.float32).tofile('$U/in.bin'); z['output'].astype(np.float32).tofile('$U/ref.bin')"
echo "$T $(md5sum $P/pk.plan | cut -c1-8) $(tail -1 $L | cut -c1-120)"
