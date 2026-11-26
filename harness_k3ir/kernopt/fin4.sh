#!/bin/bash
# final profiles, prof only, per model: baseline (P0) and final (P1)
B=$1
./mrun.sh clipseg P0 $B ""; ./mrun.sh clipseg P1 $B "--attn 6"
./mrun.sh da2 P0 $B "" prof; ./mrun.sh da2 P1 $B "--pool 1 --fuse-rowq --attn 6" prof
./mrun.sh dlm P0 $B ""; ./mrun.sh dlm P1 $B "--pool 1 --fuse-rowq --attn 1"
./mrun.sh smolvla P0 $B "" prof
CFG="--cpus 0-7 --backend x100 --cpus2 8-15 --place-graphs vision=1" ./mrun.sh smolvla P1 $B "--pool 1 --fuse-rowq --attn 7" prof
