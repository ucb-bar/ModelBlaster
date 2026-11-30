#!/bin/bash
# board: wk.sh NET ARM GAP : one latency + INA232 power run of the wake-scheme study, on the build in $VQ_STUDY/$BD.
# NET dn|yolo|vipl|clip; ARM def|spinf|spinr|wake|nosp; GAP 0 (back to back, ~5 s loop) or period ms (500 calls; clip 100).
# GAP "out" instead: write the outputs of the input records to $D/out/NET_ARM.bin and print the md5 (correctness).
D=$VQ_STUDY/${BD:-mbhtp}; S=$D/plans; cd $D; mkdir -p out
net=$1; arm=$2; gap=$3
case $net in
  dn)   P="$S/dn16_v2.plan $S/dn16_v2.wblob $S/dn16_v2.cblob"; IN=$S/dronet_x8.bin; NB=40000 ;;
  yolo) P="$S/yolo_v2.plan $S/yolo_v2.wblob $S/yolo_v2.cblob"; IN=$S/yolo_x8.bin; NB=10000 ;;
  vipl) P="$S/p12.plan $S/p12.wblob $S/p12.cblob"; IN=$VQ_MODELS/vipl/in1.bin; NB=1500
        export HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 ;;
  clip) M=$VQ_MODELS/clip; P="$M/f16/pk.plan $M/f16/pk.wblob $M/f16/pk.cblob"; IN=$M/in1.bin; NB=200; N=${N:-100}
        export HTP_F16HMX=1 ;;
esac
case $arm in
  def) ;;
  spinf) export HTP_SPIN=1 HTP_EXECSPIN=1 HTP_MBOX=1 HTP_FASTTS=1 ;;
  spinr) export HTP_SPIN=1 ;;
  nosp)  export HTP_SPIN=0 HTP_EXECSPIN=0 HTP_MBOX=0 ;;
  wake)  export HTP_SPIN=0 HTP_EXECSPIN=0 HTP_MBOX=1 HTP_FASTTS=1 HTP_WAKE=1 ;;
  wake*) export HTP_SPIN=0 HTP_EXECSPIN=0 HTP_MBOX=1 HTP_FASTTS=1 HTP_WAKE=1 HTP_WAKE_US=${arm#wake} ;;
esac
echo "WK net=$net arm=$arm gap=$gap env: $(env | grep -E '^HTP_' | sort | tr '\n' ' ')"
if [ "$gap" = out ]; then
  timeout 300 ./run.sh run $P --in $IN --iters 1 --warm 0 --out out/${net}_${arm}.bin 2>&1 | grep -E "RESULT|rror"
  md5sum out/${net}_${arm}.bin; exit
fi
if [ "$gap" = 0 ]; then A="--iters $NB --warm 20"; else A="--iters ${N:-500} --warm 5 --period-ms $gap"; fi
HTP_PWR=1 timeout 300 ./run.sh run $P --in $IN --power 1 $A 2>&1 | grep -E "^RESULT|rror|HTP_DEVICE"
