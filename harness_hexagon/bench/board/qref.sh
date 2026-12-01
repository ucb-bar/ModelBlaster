#!/bin/bash
# board: qref.sh NET FLOW [N] : one raw QNN timing run through the QNN reference probe ($VQ_STUDY/qref/ovh qnn: xk_qnn,
# RAW fp32 client buffers bound once, burst perf profile, FastRPC polling 9999 us, host thread on CPU 3).
# FLOW q252o = QNN 2.52 context compiled on the board (ORT QNN EP, finalization mode 3) on the 2.52 libraries
#      q252  = QAIRT 2.45 offline context on the 2.52 libraries
#      q245  = QAIRT 2.45 offline context on the 2.45 libraries
# Contexts (your own, built with your QAIRT / onnxruntime-qnn install; REPRODUCE.md 6): $QNN_CTX/<net>_252o.bin and
# $QNN_CTX/<net>_245.bin. NET without a 252o context (vipl) skips q252o.
S=$VQ_STUDY; net=$1; flow=$2; N=${3:-50}; W=5; [ $net = dlm ] && { N=${3:-200}; W=20; }
c252o=$QNN_CTX/${net}_252o.bin; c245=$QNN_CTX/${net}_245.bin
case $flow in
  q252o) [ -f "$c252o" ] || exit 0; C=$c252o; L=252 ;;
  q252) C=$c245; L=252 ;;
  q245) C=$c245; L=245 ;;
esac
if [ $L = 252 ]; then export LD_LIBRARY_PATH="$QNN252_LIB:$LD_LIBRARY_PATH" ADSP_LIBRARY_PATH="$QNN252_LIB;$S/qref;$ADSP_LIBRARY_PATH"; B=$QNN252_LIB/libQnnHtp.so
else export LD_LIBRARY_PATH="$QNN245_LIB:$LD_LIBRARY_PATH" ADSP_LIBRARY_PATH="$S/qref;$QNN245_DSP;$ADSP_LIBRARY_PATH"; B=$QNN245_LIB/libQnnHtp.so; fi
echo "CFG qnn $net $flow $(basename $C)"
timeout -k 5 600 $S/qref/ovh qnn $C --n $N --warm $W --backend $B 2>&1 | grep -E "^RESULT|rror" | head -4
