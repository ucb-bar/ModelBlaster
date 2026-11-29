#!/bin/bash
cd /scratch2/dima/k3_kernopt9
for r in 6 7 8; do ./k3job.sh cf_A_$r <<'EOT'
./coA.sh k3ir_r9 cAr9 ""
./coA.sh k3ir_r8 cAr8 ""
EOT
done
./k3job.sh st1 <<'EOT'
for r in 1 2 3 4; do for b in r8 r9; do BIN=k3ir_$b ./r.sh dlm st${b}_$r int8 "--cpus 0-3 --backend x100" "--pool 1 --fuse-rowq --attn 1" 20; done; done
EOT
python3 scripts/cosum.py logs/cf_*.log > results/corun_final.md; echo EX_DONE
