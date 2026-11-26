#!/bin/bash
B=$1; H="--cpus 0-7 --backend x100 --cpus2 8-15 --place-graphs vision=1"
CFG="$H" ./mrun.sh smolvla F2 $B "--pool 1 --fuse-rowq --attn 1" acc
CFG="$H" ./mrun.sh smolvla F3 $B "--pool 1 --fuse-rowq --attn 7" acc
CFG="$H" ./mrun.sh smolvla F4 $B "--pool 1 --fuse-rowq" acc
