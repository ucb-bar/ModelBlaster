#!/bin/bash
B=$1
CFG="--cpus 0-7 --backend x100 --cpus2 8-15 --place-graphs vision=1" ./mrun.sh smolvla F1 $B "--pool 1 --fuse-rowq --attn 5"
CFG="--cpus 8-15 --backend a100" ./mrun.sh smolvla F1a $B "--fuse-rowq --attn 5" prof
