# k3_kernopt6: sixth K3 kernel pass (2026-11-28)

Start: ModelBlaster k3-kernopt5 d2dcd127 (binary k3ir_r2) -> branch k3-kernopt6 (worktree ./modelblaster).
Board dir /root/dima_k3_kernopt6 (model dirs symlinked to /root/dima_k3_kernopt3). Bulk (Spike dumps) ./bulk
(/scratch is full). Acceptance per change as passes 4-5: outputs byte-identical to k3ir_r2 (= base outputs; cmp4.sh),
board --check 0 (chk4.sh + SmolVLA chk), Spike + pk VLEN 1024 / 256 (bulk/spk/run.sh, SmolVLA step feed), latency
median alone at stack placement (lat4.sh), co-runs stack A / 2+2 (coA.sh / coB.sh, 3 runs per arm). Locks: k3lock.sh /
k3job.sh (holds < 285 s). Microbenchmarks: scripts/smb (softmax tile, asm op costs p2b, segment ops segb), dmab (AI DMA
multi / copy), aidalloc. Results: results/*.md; exhaustion log results/exhaustion_log.md. Sub-agents: closed loop
(closed_loop/, results/closed_loop.md), memctn re-solve (memctn/, results/memctn_resolve.md).
