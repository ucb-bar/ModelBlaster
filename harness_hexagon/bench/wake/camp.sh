#!/bin/bash
# camp.sh TAG : wake-scheme latency / power campaign (back to back and periodic), one board job per run, 3 rounds, arm
# order rotated; table: python3 wake/tab.py TAG
source "$(dirname "$0")/../env.sh"; T=$1
"$BENCH/sync.sh" "$BENCH/wake/wk.sh" "$VQ_STUDY/$BD/"
for r in 0 1 2; do
  for c in "dn:0 20:def spinf spinr wake" "yolo:0 20:def spinf spinr wake" "vipl:0 20:def spinf spinr wake" "clip:0 100:def nosp wake"; do
    net=${c%%:*}; rest=${c#*:}; gaps=${rest%%:*}; arr=(${rest#*:}); n=${#arr[@]}
    for g in $gaps; do for i in $(seq 0 $((n-1))); do a=${arr[$(( (i + r) % n ))]}
      "$BENCH/run_b.sh" wake_${T}_${net}_g${g}_${a}_r$r <<X >/dev/null
bash \$D/wk.sh $net $a $g
X
    done; done
  done
done
python3 "$BENCH/wake/tab.py" "$T"
