#!/bin/bash
B=bin/$1
for cfg in "8-15 a100" "0-7 x100"; do set -- $cfg
  for shp in "50 720 960" "50 720 4096" "50 2048 720" "50 960 720" "485 768 2304"; do
    for f in "" "--mtail" "--bpf 4" "--bpf 8" "--bpf 16" "--mtail --bpf 8 --pool 1"; do $B bench $shp --cpus $1 --backend $2 --iters 20 --check $f | grep RESULT | sed "s/^/$1 [$f] /; s/RESULT bench linear_dq_s8//"; done; done; done
