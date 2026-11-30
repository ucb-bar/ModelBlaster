# k3_kernopt9: ninth K3 kernel pass (2026-11-28)

Start: ModelBlaster k3-kernopt8 notes commit cfb1867e (defaults = k3ir_r8 = df000118) -> branch k3-kernopt9 (worktree
./modelblaster, local commits only). Board dir /root/dima_k3_kernopt9 (model dirs -> /root/dima_k3_kernopt3). Locks
k3lock.sh / k3job.sh (flock /scratch2/dima/mb_k3_ports/.board_queue + /root/dima_k3.lock, holds < 285 s). Bulk files
(Spike outputs, DA-V2 plan copy, source backups) in /scratch/dima/k3_kernopt9_bulk (= ./bulk; /scratch2 is full).

Acceptance: outputs byte-identical to k3ir_r8 on all six models (lat4.sh + cmp4.sh), board --check 0 on every model and
both kinds (chk7.sh), new pure-vector kernels on Spike + pk at VLEN 256 / 1024 (bench --kind xq / xpb / bil), IME code
by board byte identity.

Tools: board/pf.sh (--prof, K3_GEMM_SHAPES, K3_OPINFO = operand shapes per op), scripts/profcmp.py, board/gp.sh (GEMM op
alone), scripts/abench.c (X100 IME K-loop variants for the attention shapes, one core, L1 operands), scripts/agg.c
(memory aggressor), board/coA.sh / coB.sh (stack A / 2+2 co-runs, alone + co-run), board/coB3.sh (2+2 tail-study arms),
scripts/tail_jobs.sh, scripts/final_jobs.sh. Knobs (timing only): K3_ATTN_PH 8 (K of head 0), K3_ATTN_PB (prepB parts).

Order of work: (1) X100 attention K / V reuse, (2) DA-V2 head, (3) ViPlanner im2col, (4) C1 / C2 rules, (5) 2+2 student
tail, (6) rest. Results: results/round_final.md, results/exhaustion_log.md, results/corun_final.md, results/tail_study.md.
