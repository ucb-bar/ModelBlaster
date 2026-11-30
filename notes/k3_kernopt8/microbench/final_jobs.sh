#!/bin/bash
# final_jobs.sh (k3_kernopt8): GEMM MAC/ns table (C1 / C2, r7 vs r8, 1 / 4 X100, --prof GEMM op and --no-epilogue) and
# stack-A / 2+2 co-runs (r7 vs r8, 5 repetitions interleaved)
cd /scratch2/dima/k3_kernopt8
./k3job.sh F_gemm <<'EOT'
for b in r7 r8; do for c in 0 0-3 4-7; do ./gp.sh k3ir_$b $b $c "C1 C2"; done; done
EOT
for r in 1 2 3 4 5; do for s in A B; do
  ./k3job.sh cf_${s}_$r <<EOT
./co$s.sh k3ir_r7 c${s}r7 ""
./co$s.sh k3ir_r8 c${s}r8 ""
EOT
done; done
python3 scripts/cosum.py logs/cf_*.log > results/corun_final.md; echo CF_DONE
