#!/bin/bash
# board (under scripts/vq_lock.sh): DA-V2 fp16 plan with the opt-in fp16 HMX variant (HTP_F16HMX=1).
# dav2.sh lat|prof|acc|check|def [extra args]; env passes through (HTP_* flags).
cd "$(dirname "$0")"; mkdir -p out
M=${VQ_MODELS:-/home/arduino/vq/aocl/models}/da2; P="$M/f16/pk.plan $M/f16/pk.wblob $M/f16/pk.cblob"
mode=$1; shift
export HTP_F16HMX=${HTP_F16HMX:-1} HTP_SDPA_HMX=${HTP_SDPA_HMX:-1} HTP_BMM_HMX=${HTP_BMM_HMX:-1}
case $mode in
  lat)   HTP_PWR=1 timeout 300 ./run.sh run $P --in $M/in1.bin --iters 50 --warm 5 --power 1 "$@" ;;
  prof)  timeout 300 ./run.sh run $P --in $M/in1.bin --iters 5 --warm 2 --prof "$@" ;;
  acc)   timeout 300 ./run.sh run $P --in $M/in13.bin --iters 1 --warm 0 --out out/${TAG:-da2_f16hmx}.bin "$@" ;;
  check) timeout 600 ./run.sh run $P --in $M/in1.bin --iters 1 --warm 0 --check "$@" ;;
  def)   export HTP_F16HMX=0 HTP_SDPA_HMX=0 HTP_BMM_HMX=0; P="$M/mixed/pk.plan $M/mixed/pk.wblob $M/mixed/pk.cblob"
         timeout 900 ./run.sh run $P --in $M/in1.bin --iters 1 --warm 0 --check "$@" ;;
esac 2>&1 | grep -vE "^\s*$" | grep -E "${GREP:-RESULT|htp:|HTP_|PROF|CHECK|check|mismatch|err}"
