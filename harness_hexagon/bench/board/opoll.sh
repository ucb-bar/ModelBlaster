#!/bin/bash
# board (one board job): opoll.sh NET ARM GAP : side experiment (DSP-side queue polling + host early wakeup; not a default).
# ARM base = the network's headline config, default dispatch; poll = + DSP-side queue polling (OVH_XSPIN) and, with a
# gap, the host early-wakeup packet 1 ms before each release. Runs the ovh probe in $VQ_STUDY/qref.
D=$VQ_STUDY/${BD:-mbhtp}; AM=$VQ_MODELS; cd $D
export ADSP_LIBRARY_PATH="$D;$ADSP_LIBRARY_PATH" HTP_TIMEOUT_MS=15000
net=$1; arm=$2; gap=$3; N=200
case $net in
  clip) export HTP_F16HMX=1; P="$AM/clip/f16/pk.plan $AM/clip/f16/pk.wblob $AM/clip/f16/pk.cblob"; IN=$AM/clip/in1.bin; N=50 ;;
  da2) export HTP_F16HMX=1 HTP_SDPA_HMX=1 HTP_BMM_HMX=1; P="$AM/da2/f16/pk.plan $AM/da2/f16/pk.wblob $AM/da2/f16/pk.cblob"; IN=$AM/da2/in1.bin; N=100 ;;
  dlm) export HTP_F16HMX=1; P="$AM/dlm/f16/pk.plan $AM/dlm/f16/pk.wblob $AM/dlm/f16/pk.cblob"; IN= ;;
  vipl) export HTP_Q8X=0x40805f3 HTP_Q8V=4024574959; P="plans/p12.plan plans/p12.wblob plans/p12.cblob"; IN=$AM/vipl/in1.bin ;;
  yolo) P="plans/yolo_v2.plan plans/yolo_v2.wblob plans/yolo_v2.cblob"; IN=plans/yolo_x8.bin ;;
  dronet) P="plans/dn16_v2.plan plans/dn16_v2.wblob plans/dn16_v2.cblob"; IN=plans/dronet_x8.bin ;;
  fastdepth) export HTP_F16HMX=1 HTP_WPF=0; P="plans/fd16.plan plans/fd16.wblob plans/fd16.cblob"; IN=$FD_IN ;;
esac
[ $arm = poll ] && { export OVH_XSPIN=1; [ "$gap" != 0 ] && export OVH_EWAKE_US=1000; }
echo "CFG opoll $net $arm gap=$gap"
timeout -k 5 600 $VQ_STUDY/qref/ovh htp $P ${IN:+--in $IN} --n $N --warm 20 --gap-ms $gap --power 1 2>&1 | grep -E "^RESULT|rror" | head -6
