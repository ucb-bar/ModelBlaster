#!/bin/bash
# tail_jobs.sh (k3_kernopt9): 2+2 student-tail study, 8 arms x 6 rounds, arms interleaved within each round (coB3.sh)
cd /scratch2/dima/k3_kernopt9
for j in 1 2; do
  ./k3job.sh tm_$j <<'EOT'
for r in 1 2 3; do for a in r9 r8 np1 LC LV L aL2 aDR; do ./coB3.sh tl $a; done; done
EOT
done
echo TAIL_DONE
