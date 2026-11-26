#!/bin/bash
B=bin/$1; d=smolvla/all/L6/int8
G="$d/vision.plan $d/vision.wblob $d/vision.cblob $d/prefix.plan $d/prefix.wblob $d/prefix.cblob $d/step.plan $d/step.wblob $d/step.cblob"
for sp in 22 26 30; do timeout 120 $B chunk $G --cpus 0-7 --backend x100 --cpus2 8-15 --place-graphs vision=1 --pool 1 --fuse-rowq --attn 7 --spin-log2 $sp --obs smolvla/obs_L6.bin --temb smolvla/temb.bin --steps 5 --nobs 35 --iters 1 --warm 0 | grep RESULT | sed "s/^/spin=$sp /"; done
timeout 120 $B chunk $G --cpus 8-15 --backend a100 --fuse-rowq --attn 7 --obs smolvla/obs_L6.bin --temb smolvla/temb.bin --steps 5 --nobs 35 --iters 1 --warm 0 | grep RESULT | sed "s/^/a100only /"
