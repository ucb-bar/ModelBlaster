#!/bin/bash
S=/scratch2/dima/k3_dconv; P=/scratch2/dima/k3_rt/venv/bin/python
export PYTHONPATH=$S/modelblaster/src:$S/modelblaster HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
for ms in dronet:112 dronet_sb:48 dronet_sc:64 dronet_sd:80 dronet_sf:128 dronet_sg:144; do m=${ms%:*}; s=${ms#*:}
  for mode in ${MODES:-0 8 16}; do nice $P $S/scripts/a17_dronet_dc.py $m $s $mode 2>&1 | tail -1; done
done
