#!/bin/bash
# mrun.sh MODEL TAG BIN "FLAGS" [prof|acc|both]   (runs on the K3 in /root/dima_k3_kernopt)
# timing (+ --prof) on the config of record, and the accuracy outputs into out/TAG.*
M=$1; T=$2; B=bin/$3; F=$4; W=${5:-both}
case $M in
 smolvla) C=${CFG:-"--cpus 8-15 --backend a100"}; d=smolvla/all/L6/int8
   G="$d/vision.plan $d/vision.wblob $d/vision.cblob $d/prefix.plan $d/prefix.wblob $d/prefix.cblob $d/step.plan $d/step.wblob $d/step.cblob"
   if [ $W != acc ]; then timeout 250 $B chunk $G $C $F --obs smolvla/obs_L6.bin --temb smolvla/temb.bin --steps 5 --nobs 1 --iters 4 --warm 1 --prof > out/$M.$T.prof.txt; grep -E "RESULT|ATTN" out/$M.$T.prof.txt; fi
   if [ $W != prof ]; then mkdir -p out/$T.acts; for L in 5 6 7 8; do d=smolvla/all/L$L/int8
     G="$d/vision.plan $d/vision.wblob $d/vision.cblob $d/prefix.plan $d/prefix.wblob $d/prefix.cblob $d/step.plan $d/step.wblob $d/step.cblob"
     timeout 200 $B chunk $G $C $F --obs smolvla/obs_L$L.bin --temb smolvla/temb.bin --steps 5 --iters 1 --warm 0 --out out/$T.acts/acts_L$L.bin | grep -E "RESULT|ATTN_CHECK" | sed "s/^/L$L /"; cp smolvla/obs_L$L.json out/$T.acts/; done; fi ;;
 dlm) C=${CFG:-"--cpus 0-3 --backend x100"}
   timeout 250 $B ddpm dlm/pk_int8.plan dlm/pk_int8.wblob dlm/pk_int8.cblob --win dlm/win_10.bin --sched dlm/sched_10.bin --temb dlm/temb.bin $C $F --iters 3 $([ $W != acc ] && echo --prof) --out out/$T.dlm10.bin > out/$M.$T.prof.txt; grep -E "RESULT|ATTN" out/$M.$T.prof.txt ;;
 da2) C=${CFG:-"--cpus 0-7 --backend x100"}; G="da2/pk_int8c.plan da2/pk_int8c.wblob da2/pk_int8c.cblob"
   if [ $W != acc ]; then timeout 250 $B run $G $C $F --in da2/in15.bin --iters 3 --prof > out/$M.$T.prof.txt; grep -E "RESULT|ATTN" out/$M.$T.prof.txt; fi
   if [ $W != prof ]; then timeout 250 $B run $G $C $F --in da2/frames_8_19.bin --out out/$T.da2frames.bin | grep -E "RESULT|ATTN_CHECK"; fi ;;
 clipseg) C=${CFG:-"--cpus 8-15 --backend a100"}; G="clipseg/pk_int8.plan clipseg/pk_int8.wblob clipseg/pk_int8.cblob"
   timeout 250 $B run $G $C $F --in clipseg/in15.bin --iters 3 --prof --out out/$T.clip.bin > out/$M.$T.prof.txt; grep -E "RESULT|ATTN" out/$M.$T.prof.txt ;;
esac
