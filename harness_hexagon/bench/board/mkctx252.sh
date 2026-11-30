#!/bin/bash
# board: mkctx252.sh NET MODEL.onnx [prof252.py args] : compile a QNN 2.52 context on the board through the ORT QNN EP
# (onnxruntime-qnn 2.8.0, burst, htp_graph_finalization_optimization_mode 3, fp16 precision unless --fp16 0) and dump it
# with embed_mode 0; the raw context binary is copied to $QNN_CTX/NET_252o.bin for board/qref.sh. Needs your own
# onnxruntime + onnxruntime-qnn in the Python at $VQ_PY (default python3) and $QNN252_LIB = the wheel's QNN libs.
net=$1; m=$2; shift 2; W=$VQ_STUDY/ctxwork/$net; mkdir -p $W $QNN_CTX; cd $W
export ADSP_LIBRARY_PATH="$QNN252_LIB;$ADSP_LIBRARY_PATH"
${VQ_PY:-python3} $VQ_STUDY/board/prof252.py $m ${net}_ctx --ctx $W/${net}_ctx.onnx --n 5 --warm 1 "$@" 2>&1 | grep -E "^RESULT|rror"
b=$(ls -t $W/*.bin 2>/dev/null | head -1); [ -n "$b" ] && cp $b $QNN_CTX/${net}_252o.bin && echo "context $QNN_CTX/${net}_252o.bin"
