#!/bin/bash
# chk7.sh BIN TAG [extra flags]: --check (one record) on every model at its placement, plus the other kind where both run
B=$1; T=$2; shift 2; X="$*"
BIN=$B ./r.sh dlm ${T}k_dl int8 "--cpus 0-3 --backend x100" "--pool 1 --fuse-rowq --attn 1 $X" 1 chk
BIN=$B ./r.sh dlm ${T}k_dlA int8 "--cpus 8-11 --backend a100" "--pool 1 --fuse-rowq --attn 1 $X" 1 chk
BIN=$B ./r.sh vipl ${T}k_vi mixed_nhwc "--cpus 8-15 --backend a100" "--pool 1 $X" 1 chk
BIN=$B ./r.sh clip ${T}k_cl mixed "--cpus 8-15 --backend a100" "--pool 1 --attn 6 $X" 1 chk
BIN=$B ./r.sh clip ${T}k_clX mixed "--cpus 4-7 --backend x100" "--pool 1 --attn 6 $X" 1 chk
BIN=$B ./r.sh da2 ${T}k_da mixnhwc2 "--cpus 0-7 --backend x100" "--pool 1 --attn 6 $X" 1 chk
BIN=$B ./r.sh svla ${T}k_sv mixall "--cpus 8-15 --backend a100" "--pool 1 --attn 7 $X" 1 chk
