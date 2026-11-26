#!/bin/bash
# benchk.sh BIN: dispatch null-job cost per pool and GEMM epilogue variants on SmolVLA / CLIPSeg shapes
B=bin/$1
for cfg in "8-15 a100" "0-7 x100" "0-3 x100" "8 a100"; do set -- $cfg
  for p in 0 1; do $B bench 64 1 1 --kind null --cpus $1 --backend $2 --pool $p --iters 2000 | grep RESULT | sed "s/^/$1 /"; done; done
for cfg in "8 a100" "8-15 a100" "0 x100" "0-7 x100"; do set -- $cfg
  for shp in "50 720 960" "50 720 4096" "50 2048 720" "485 768 2304" "485 3072 768"; do
    for e in 0 1 2 3 4; do $B bench $shp --cpus $1 --backend $2 --epi-mode $e --iters 20 $([ $e = 3 ] && echo --check) | grep RESULT | sed "s/^/$1 $2 epi=$e /"; done; done; done
