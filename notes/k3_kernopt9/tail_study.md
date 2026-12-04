# 2+2 student tail study (k3_kernopt9, target 5)

Placement 2+2: student (DLM, 5 steps, 20 ms period) on X100 CPUs 0,1,4,5 (two cores in each X100 cluster), CLIPSeg on
X100 2,3,6,7 (500 ms period), ViPlanner on A100 8-15 (200 ms period); 3 s per run, 150 student jobs, miss = response
> 20 ms. Script board/coB3.sh (arms), scripts/tail_jobs.sh / tail_jobs2.sh (arms interleaved within each round),
scripts/tailsum.py. Binary k3ir_r9 unless the arm says r8. Logs logs/tl_1.log (alone x 24), logs/tm_{1,2}.log (batch 1),
logs/tn_{1,2}.log (batch 2). Aggressor scripts/agg.c: vector loads over a private buffer, 1 MiB per core (L2-resident
in a 4 MiB X100 L2) or 64 MiB (DRAM), on CLIPSeg's CPUs 2,3,6,7.

## Batch 1 (6 rounds, 900 student jobs per arm)
| arm | student misses per run | pooled | student p50 ms | p99 ms per run (median) | CLIPSeg p50 | ViPlanner p50 | aggressor GB/s per core |
|---|---|---|---|---|---|---|---|
| L: student alone (2+2 CPUs) | 0, 0, 0, 0, 0, 0 (+24 more runs: 0) | 0 / 900 (0 / 4500) | 7.24 | 8.1 | - | - | - |
| LV: + ViPlanner only | 0, 0, 0, 0, 0, 0 | 0 / 900 | 7.34 | 12.0 | - | 52.8 | - |
| LC: + CLIPSeg only | 0, 3, 0, 1, 0, 1 | 5 / 900 | 7.48 | 13.3 | 162.2 | - | - |
| r9: + both (the 2+2 stack) | 13, 8, 0, 0, 0, 7 | 28 / 900 | 8.93 | 21.5 | 180.4 | 53.7 | - |
| r8: + both, all r8 | 9, 18, 8, 2, 1, 1 | 39 / 900 | 9.15 | 29.3 | 187.8 | 53.5 | - |
| np1: + both, CLIPSeg --attn-np 1 (4x its attention L2 traffic) | 4, 6, 4, 5, 5, 4 | 28 / 900 | 8.97 | 26.3 | 184.2 | 53.6 | - |
| aL2: + L2 stream (1 MiB / core) on 2,3,6,7 | 2, 1, 1, 0, 3, 3 | 10 / 900 | 8.60 | 18.7 | - | - | 12.6 |
| aDR: + DRAM stream (64 MiB / core) on 2,3,6,7 | 3, 7, 4, 4, 2, 4 | 24 / 900 | 9.77 | 21.5 | - | - | 3.2 |

## Batch 2 (6 rounds)
| arm | student misses per run | pooled | p50 | p99 median |
|---|---|---|---|---|
| LV | 0 x 6 | 0 / 900 | 7.32 | 12.2 |
| LC | 0 x 6 | 0 / 900 | 7.44 | 10.8 |
| r9 (both) | 3, 0, 0, 1, 0, 0 | 4 / 900 | 8.98 | 16.3 |
| aDR | 9, 8, 2, 2, 5, 5 | 31 / 900 | 9.78 | 22.4 |
(LCa / La, a 64 MiB stream on the A100 CPUs in ViPlanner's place, are void: taskset onto CPUs 8-15 fails with EINVAL,
those cores take only k3ir's own placement path, so the arms ran without the aggressor; not worked around.)

## Findings
- The student is not the cause, and neither is splitting it over two clusters: alone in the 2+2 CPUs it misses 0 of 4500
  jobs (p99 8.1 ms).
- No single neighbour causes misses on its own: ViPlanner (A100) alone 0 / 1800 (p99 7.3 -> 12 ms), CLIPSeg alone
  5 / 1800. The misses need both, or a DRAM-streaming neighbour inside the student's two clusters.
- A synthetic DRAM stream on CLIPSeg's CPUs (4 x 3.2 GB/s) reproduces the tail on its own in both batches (24, 31 /
  900, every run 2-9 misses); an L2-resident stream of 4 x 12.6 GB/s gives fewer (10 / 900). So DRAM traffic
  from cores sharing the student's L2 (L2 misses, refills and DRAM latency, which k3_hwchar measured at 160 -> 206 ns
  with 3 same-cluster streamers and 547 ns with 8 A100 streamers) is the mechanism, not L2 bandwidth.
- CLIPSeg's own L2 traffic is not the lever: --attn-np 1 (4x the attention K / V L2 traffic) gives the same 28 / 900
  as np 4.
- r8 vs r9 (39 vs 28 in batch 1) and batch 1 vs batch 2 (28 vs 4 for the same r9 arm) differ by more between batches
  than between binaries, as in pass 8 (r8 54 vs r7 24 over 11 runs): the count of a 5-6 run batch is not a binary
  property. The pass-8 r7 -> r8 rise is explained by the variability plus the faster neighbours' higher DRAM duty, not
  by a student regression.

## Placement guidance
Stack A (student alone on one X100 cluster, CLIPSeg on the other) keeps the student's L2 and its DRAM-latency exposure
away from the X100 neighbour: 3 misses / 750 jobs with r8 (pass 8) and see corun_final.md for r9. Use stack A for the
student. Use 2+2 only when the co-located X100 job is compute-bound with an L2-resident working set; DRAM-streaming
neighbours (large-M convs, im2col handoffs, weight streams) inside the student's clusters produce the tail.
Not tested: a synthetic A100 DRAM stream (needs k3ir's placement path for CPUs 8-15).

## Stack A (student X 0-3 alone in a cluster, CLIPSeg X 4-7, ViPlanner A 8-15)
Final co-runs (corun_final.md, 8 interleaved runs per arm): r8 0 0 7 0 0 3 1 0 (11 / 1200), r9 0 3 2 5 6 14 9 4 (43 / 1200)
student misses; student alone 8.38 / 8.35 ms in the same jobs. Attribution (logs/sa_{1,2}.log, board/coB2.sh placement A,
6 interleaved rounds, 900 jobs per arm):
| arm | student misses per run | pooled | student p99 per run | CLIPSeg co-run p50 per run |
|---|---|---|---|---|
| r9 | 0 1 0 3 10 6 | 20 | 16.4 17.8 16.3 20.1 28.0 26.6 | 180 180 180 190 189 189 |
| r9, CLIPSeg --attn-x26 0 --attn-xpb 0 --attn-xpa 0 --attn-xq 0 | 1 3 3 0 2 0 | 9 | 17.2 20.3 24.8 16.1 19.3 16.2 | 188 189 191 202 197 203 |
| r8 | 3 0 4 2 3 0 | 12 | 17.1 20.3 17.5 20.5 15.9 23.4 | 189 199 205 192 189 189 |
Pooled with the final co-runs: r9 63 / 2100 vs r8 23 / 2100 student misses in stack A. With CLIPSeg's attention levers off
r9 is at r8's level: the student itself is unchanged (alone 8.23 vs 8.25 ms); the faster CLIPSeg attention on the other X100
cluster (co-run response 189 -> 180 ms) raises it. X100 streams of the other cluster do not evict the student's L2 (k3_hwchar)
but raise its DRAM latency (160 -> 169 ns for one cluster, more with the A100 streaming); a CLIPSeg whose attention takes
less time spends a larger share of its 500 ms period in its DRAM-heavy GEMM / prep phases. Mechanism: shared DRAM
latency (inferred from the aggressor arms and k3_hwchar, not measured per job).

Guidance: when the student's deadline matters more than CLIPSeg's response, run CLIPSeg with those four flags off (CLIPSeg
co-run ~189 instead of ~181 ms; student misses as with r8, ~1 %); with defaults the student misses ~3 % of jobs in stack A
with p99 ~24 ms (period 20 ms). The 2+2 placement is no better (13-28 / 750-900 with both neighbours, highly variable).
