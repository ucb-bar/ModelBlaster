#!/bin/bash
# sa_jobs.sh (k3_kernopt9): stack A attribution: r9 default / r9 with CLIPSeg's attention levers off / r8, 6 rounds
cd /scratch2/dima/k3_kernopt9
for j in 1 2; do ./k3job.sh sa_$j <<'EOT'
for r in 1 2 3; do
./coB2.sh k3ir_r9 sa_r9 "" "" A
./coB2.sh k3ir_r9 sa_r9off "" "--attn-x26 0 --attn-xpb 0 --attn-xpa 0 --attn-xq 0" A
./coB2.sh k3ir_r8 sa_r8 "" "" A
done
EOT
done
echo SA_DONE
