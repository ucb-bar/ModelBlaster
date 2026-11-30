#!/bin/bash
# final_jobs.sh: GEMM MAC/ns table (C1 / C2, r6 vs r7, 1 / 4 X100, GEMM op alone via --prof) and stack-A / 2+2 co-runs
# (r6 vs r7, 3 repetitions interleaved)
cd /scratch2/dima/k3_kernopt7
./k3job.sh F_gemm <<'EOT'
for b in r6 r7; do for i in C1 C2; do for c in "--cpus 0" "--cpus 0-3" "--cpus 4-7"; do d=/root/dima_k3_vendor_ime/ours/$i
./k3ir_$b run $d/pk.plan $d/pk.wblob $d/pk.cblob --in $d/in.bin $c --backend x100 --pool 1 --iters 10 --warm 3 --prof 2>&1 | grep -E "PROF_OP|RESULT" | sed "s/^/$b $i $c /"
./k3ir_$b run $d/pk.plan $d/pk.wblob $d/pk.cblob --in $d/in.bin $c --backend x100 --pool 1 --iters 10 --warm 3 --prof --no-epilogue 2>&1 | grep -E "PROF_OP.*linear" | sed "s/^/$b $i $c noepi /"
done; done; done
EOT
for r in 1 2 3; do for s in A B; do
  ./k3job.sh cf_${s}_$r <<EOT
./co$s.sh k3ir_r6 c${s}r6 ""
./co$s.sh k3ir_r7 c${s}r7 ""
EOT
done; done
python3 scripts/cosum.py logs/cf_*.log > results/corun_final.md; echo CF_DONE
