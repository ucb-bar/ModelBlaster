#!/bin/bash
# tail_jobs2.sh (k3_kernopt9): second tail batch: A100 streaming aggressor arms + repeats of r9 / LC / LV, 6 rounds
cd /scratch2/dima/k3_kernopt9
for j in 1 2; do
  ./k3job.sh tn_$j <<'EOT'
for r in 1 2 3; do for a in LCa La r9 LC LV aDR; do ./coB3.sh tl $a; done; done
EOT
done
echo TAIL2_DONE
