#!/bin/bash
# SmolVLA timing per configuration (L6 obs 0), new binary
B=bin/$1; d=smolvla/all/L6/int8
G="$d/vision.plan $d/vision.wblob $d/vision.cblob $d/prefix.plan $d/prefix.wblob $d/prefix.cblob $d/step.plan $d/step.wblob $d/step.cblob"
run() { timeout 120 $B chunk $G "$@" --obs smolvla/obs_L6.bin --temb smolvla/temb.bin --steps 5 --nobs 1 --iters 3 --warm 1 | grep -E "RESULT|ATTN_CHECK" | sed "s/^/[$*] /"; }
run --cpus 8-15 --backend a100
run --cpus 8-15 --backend a100 --pool 1
run --cpus 8-15 --backend a100 --pool 1 --fuse-rowq
run --cpus 8-15 --backend a100 --pool 1 --fuse-rowq --attn 5
run --cpus 0-7 --backend x100 --pool 1 --fuse-rowq --attn 5
run --cpus 0-7 --backend x100 --cpus2 8-15 --place-graphs vision=1 --pool 1 --fuse-rowq --attn 5
run --cpus 0-7 --backend x100 --cpus2 8-15 --place-ops gemm --pool 1 --fuse-rowq --attn 5
G2="clipseg/pk_int8.plan clipseg/pk_int8.wblob clipseg/pk_int8.cblob"; timeout 150 $B run $G2 --cpus 0-7 --backend x100 --cpus2 8-15 --place-ops gemm --pool 1 --check --iters 1 --warm 0 --in clipseg/in15.bin | grep RESULT | sed "s/^/[clipseg hetero check] /"
