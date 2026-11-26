#!/bin/bash
B=$1
./mrun.sh dlm F0 $B "--pool 1 --fuse-rowq"
./mrun.sh dlm F1 $B "--pool 1 --fuse-rowq --attn 1"
./mrun.sh da2 F1 $B "--pool 1 --fuse-rowq --attn 6"
./mrun.sh da2 F0 $B "--pool 1 --fuse-rowq" prof
./mrun.sh clipseg F1 $B "--attn 6"
./mrun.sh clipseg F0 $B "--fuse-rowq"
