#!/bin/bash
# final_jobs.sh (k3_kernopt9): alone latency r8 / r9 (two interleaved rounds), --check on all models, GEMM MAC/ns table,
# attention phases, stack-A and 2+2 co-runs (5 rounds, r8 / r9 interleaved within each job)
cd /scratch2/dima/k3_kernopt9
./k3job.sh F_lat <<'EOT'
./lat4.sh k3ir_r8 Fr8 mixnhwc2
./lat4.sh k3ir_r9 Fr9 mixnhwc2
./lat4.sh k3ir_r8 Gr8 mixnhwc2
./lat4.sh k3ir_r9 Gr9 mixnhwc2
./cmp4.sh Fr8 Fr9 | tr '\n' ' '
EOT
./k3job.sh F_chk <<'EOT'
./chk7.sh k3ir_r9 F9 2>&1 | grep -E "RESULT|MISMATCH" | sed 's/wall_ms.*check/check/'
EOT
./k3job.sh F_gemm <<'EOT'
for b in r8 r9; do for c in 0 0-3 4-7; do ./gp.sh k3ir_$b $b $c "C1 C2"; done; done
EOT
./k3job.sh F_attn <<'EOT'
for b in r8 r9; do
./pf.sh k3ir_$b Fa${b}cl clip mixed "--cpus 4-7 --backend x100" "--pool 1 --attn 6" 4 >/dev/null
echo "$b CL $(grep -E 'ATTN_TIME' out/Fa${b}cl.prof | head -1 | grep -oE 'prep_ms=[0-9.]* \(A [0-9.]*\)|units_ms=[0-9.]*' | tr '\n' ' ') $(grep -E 'ATTN_PHASES' out/Fa${b}cl.prof | head -1 | cut -d')' -f2)"
./pf.sh k3ir_$b Fa${b}da da2 mixnhwc2 "--cpus 0-7 --backend x100" "--pool 1 --attn 6" 6 >/dev/null
echo "$b DA $(grep -E 'ATTN_TIME' out/Fa${b}da.prof | head -1 | grep -oE 'prep_ms=[0-9.]* \(A [0-9.]*\)|units_ms=[0-9.]*' | tr '\n' ' ') $(grep -E 'ATTN_PHASES' out/Fa${b}da.prof | head -1 | cut -d')' -f2)"
done
EOT
for r in 1 2 3 4 5; do for s in A B; do
  ./k3job.sh cf_${s}_$r <<EOT
./co$s.sh k3ir_r8 c${s}r8 ""
./co$s.sh k3ir_r9 c${s}r9 ""
EOT
done; done
python3 scripts/cosum.py logs/cf_*.log > results/corun_final.md; echo CF_DONE
