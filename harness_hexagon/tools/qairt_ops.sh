#!/bin/bash
# board (under scripts/vq_lock.sh): QAIRT HTP per-op profile (qnn-net-run --profiling_level detailed, burst) of the
# QAIRT reference builds, for the per-op comparison with the htp kind (gap C446). Output: out/qprof_MODEL/*.csv
cd /home/arduino/vq; source ./env.sh
O=${QOPS_OUT:-/home/arduino/vq/hexagon/mbhtp/out}
IFS=, read -ra MVS <<< "${QOPS_MODELS:-da2 fp16,clip fp16,vipl_mul w8a8h1.25mix}"   # e.g. QOPS_MODELS="dlm fp16"
for mv in "${MVS[@]}"; do
  set -- $mv; m=$1; v=$2; cd /home/arduino/vq/models/$m
  L=lat_list.board.txt; [ -f $L ] || L=eval_list.board.txt
  rm -rf $O/qprof_$m; mkdir -p $O/qprof_$m
  timeout 300 qnn-net-run --backend $QR/lib/libQnnHtp.so --retrieve_context ctx/${m}_$v.bin --input_list $L \
    --profiling_level detailed --perf_profile burst --output_dir $O/qprof_$m > $O/qprof_$m/run.log 2>&1
  echo "== $m rc=$? $(ls $O/qprof_$m | tr '\n' ' ')"
  f=$(ls $O/qprof_$m/qnn-profiling-data*.log 2>/dev/null | head -1)
  [ -n "$f" ] && timeout 120 qnn-profile-viewer --input_log $f --output $O/qprof_$m/prof.csv > $O/qprof_$m/viewer.txt 2>&1
  head -c 1500 $O/qprof_$m/viewer.txt; echo
done
