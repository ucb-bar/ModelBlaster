# k3_kernopt8: eighth K3 kernel pass (2026-11-28)

Start: ModelBlaster k3-kernopt7 a29dd1b7 (defaults k3ir_r7 = 0bf436e2) -> branch k3-kernopt8 (worktree ./modelblaster,
local commits only), final binary k3ir_r8 = df000118. Board dir /root/dima_k3_kernopt8 (model dirs -> /root/dima_k3_kernopt3).
Locks k3lock.sh / k3job.sh (holds < 285 s). Acceptance: outputs byte-identical to k3ir_r7 (lat4.sh + cmp4.sh), board --check 0
(chk7.sh), Spike + pk for new pure-vector kernels (bench --kind matmul_bil, --kind i2cq at VLEN 256 / 1024: bulk/hsmm,
bulk/i2cq). Per-op profiles board/pf.sh + scripts/profcmp.py; GEMM op / K loop board/gp.sh; co-runs coA.sh / coB.sh /
coB2.sh (co-run only, separate CLIPSeg flags), scripts/final_jobs.sh. Microbenchmarks scripts/xbench.c (kern 27, VAR 8 / 9),
scripts/t/{pb,pb2,ill}.c. Results: results/round_final.md, results/exhaustion_log.md, results/corun_final.md.
