#!/bin/bash
# board (under scripts/vq_lock.sh): student (DiffuseLoco, K3 fp16 plan) on the opt-in fp16 HMX variant.
# student.sh MODE [extra htp args]; MODE lat (5-step actions, 8 windows, burst), prof (per-op DSP profile + LSTAT),
# acc (64 windows -> out/dlm_f16hmx.bin), chk (--check per op vs kern_ref on the fp16 plan), def (default exact plan:
# --check + lat). Environment passes through (HTP_* flags).
cd "$(dirname "$0")"; mkdir -p out
export ADSP_LIBRARY_PATH="$PWD;$ADSP_LIBRARY_PATH"
M=${VQ_MODELS:-/home/arduino/vq/aocl/models}; P=$M/dlm/f16; mode=$1; shift
A="--win $M/dlm/win_5.bin --sched $M/dlm/sched_5.bin --temb $M/dlm/temb.bin"
f16() { export HTP_F16HMX=1 HTP_SDPA_HMX=1 HTP_BMM_HMX=1; }
case $mode in
  lat)  f16; HTP_PWR=${PWR:-0} timeout 300 ./htp ddpm $P/pk.plan $P/pk.wblob $P/pk.cblob $A --iters 20 --nwin 8 "$@" ;;
  prof) f16; HTP_LSTAT=1 HTP_SHAPES=1 timeout 300 ./htp ddpm $P/pk.plan $P/pk.wblob $P/pk.cblob $A --iters 4 --nwin 2 --prof "$@" ;;
  acc)  f16; timeout 600 ./htp ddpm $P/pk.plan $P/pk.wblob $P/pk.cblob $A --iters 1 --out out/dlm_f16hmx.bin "$@" ;;
  chk)  f16; timeout 300 ./htp ddpm $P/pk.plan $P/pk.wblob $P/pk.cblob $A --check "$@" ;;
  def)  P=$M/dlm/mixed; timeout 300 ./htp ddpm $P/pk.plan $P/pk.wblob $P/pk.cblob $A --iters 20 --nwin 8 "$@" ;;
esac 2>&1 | grep -E "RESULT|PROF|LSTAT|RSTAT|HTP_|CHECK|TRACE|rror|htp:"
