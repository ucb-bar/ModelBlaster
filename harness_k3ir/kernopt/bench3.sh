#!/bin/bash
B=bin/$1
for cfg in "8 a100" "8-15 a100"; do set -- $cfg
  for shp in "50 720 960" "50 720 4096" "50 2048 720" "485 768 2304" "485 3072 768"; do
    for f in "--vstore 0" "--vstore 1" "--vstore 1 --epi-mode 1" "--vstore 1 --pool 1"; do $B bench $shp --cpus $1 --backend $2 --iters 20 --check $f | grep RESULT | sed "s/^/$1 [$f] /; s/RESULT bench linear_dq_s8//"; done; done; done
