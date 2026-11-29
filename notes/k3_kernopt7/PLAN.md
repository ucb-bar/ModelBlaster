# k3_kernopt7: seventh K3 kernel pass (2026-11-28)

Start: ModelBlaster k3-kernopt6 20712670 (defaults k3ir_r6) -> branch k3-kernopt7 (worktree ./modelblaster), final binary
k3ir_r7 = 0bf436e2. Board dir /root/dima_k3_kernopt7 (model dirs -> /root/dima_k3_kernopt3). Locks k3lock.sh / k3job.sh
(holds < 285 s). Acceptance as passes 4-6: outputs byte-identical to k3ir_r6 (cmp4.sh), board --check 0 (chk7.sh, every
model incl. X100 CLIPSeg and SmolVLA), Spike + pk (bulk/spk/run.sh SmolVLA step feed; scripts/spk_lut.sh for the f16
tables), latency alone (lat4.sh), co-runs stack A / 2+2 (coA.sh / coB.sh, scripts/final_jobs.sh).
Microbenchmark scripts/xbench.c (issue / gemm / pack). Results: results/round_final.md, results/exhaustion_log.md,
results/corun_final.md; notes copy modelblaster/notes/k3_kernopt7/.
