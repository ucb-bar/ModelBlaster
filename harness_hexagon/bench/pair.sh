#!/bin/bash
# pair.sh NET "ARM1 ARM2 ..." [ROUNDS] [PREFIX] : paired session of chosen arms of one network (one board job per arm run,
# arm order rotated per round); arms as in board/paired.sh.
source "$(dirname "$0")/env.sh"
net=$1; arms=($2); R=${3:-3}; P=${4:-pair}; n=${#arms[@]}
for r in $(seq 0 $((R-1))); do for i in $(seq 0 $((n-1))); do a=${arms[$(( (i + r) % n ))]}
  "$BENCH/run_b.sh" ${P}_${net}_r${r}_$a <<X >/dev/null
bash \$VQ_STUDY/board/paired.sh $net $r $a
X
done; done
python3 "$BENCH/tab.py" "$P"
