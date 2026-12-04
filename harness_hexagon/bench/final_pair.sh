#!/bin/bash
# final_pair.sh [PREFIX] : the paired session of the round-5 table. Per network, 3 rounds, arm order rotated per round,
# ONE board job per arm run (bench/run_b.sh -> board/paired.sh NET ROUND ARM). Logs $MBB_LOGS/PREFIX_<net>_r<R>_<arm>.log;
# then the table (bench/tab.py PREFIX). NETS / ROUNDS override the set.
source "$(dirname "$0")/env.sh"
P=${1:-fin}
ARMS=("clip|ours q252o q245 ours_oldd" "da2|ours q252o q245 ours_oldd" "dlm|ours ours_stu0 q252o q245 ours_oldd"
      "vipl|ours ours_spin ours_oldd q252 q245" "yolo|ours ours_spin ours_oldd q252 q245"
      "dronet|ours ours_spin ours_oldd q252o q252 q245" "fastdepth|ours ours_oldd q252o q252 q245")
for a in "${ARMS[@]}"; do
  net=${a%%|*}; [ -n "$NETS" ] && [[ " $NETS " != *" $net "* ]] && continue
  arr=(${a#*|}); n=${#arr[@]}
  for r in $(seq 0 $((${ROUNDS:-3} - 1))); do for i in $(seq 0 $((n-1))); do x=${arr[$(( (i + r) % n ))]}
    "$BENCH/run_b.sh" ${P}_${net}_r${r}_$x <<X >/dev/null
bash \$VQ_STUDY/board/paired.sh $net $r $x
X
  done; done
done
python3 "$BENCH/tab.py" "$P"
