# Final state of pass 10 (k3ir_r10 = ModelBlaster k3-kernopt10 1a9e3ece, binary md5 903f753c = board k3ir_t9; local branch, not pushed)

Start: k3-kernopt9 notes a8eedba9 (defaults = k3ir_r9 = 011e06b7). Board dir /root/dima_k3_kernopt10. Logs
/scratch2/dima/k3_kernopt10/logs. Rebuilding 1a9e3ece gives the same md5 (reproducible).

## Alone latency (logs/F_lat.log: two interleaved rounds F / G per binary)
| model / placement | r9 ms | r10 ms | delta | what changed |
|---|---|---|---|---|
| student 5 steps, X 0-3 (20 it) | 8.24 (8.239, 8.257) | 8.21 (8.206, 8.204) | -0.4 % | no fsrm before calls in qrows / i8 paths (exhaustion #1) |
| ViPlanner, A 8-15 | 48.03 (48.032, 48.018) | 45.05 (44.987, 45.110) | **-6.2 %** | #1 + A100 i2px: --i2px-b, --i2px-g, --i2px-nc, --i2px-il (im2col 19.09 -> 15.86 prof ms) |
| CLIPSeg, A 8-15 | 74.49 (74.461, 74.522) | 74.08 (74.109, 74.058) | -0.5 % | #1 (i8_unit x7, i8_prepB) |
| CLIPSeg, X 4-7 | 154.7 (154.42, 155.02) | 153.7 (153.22, 154.23) | -0.6 % | #1 (xq_rows, hlut_run) |
| DA-V2, X 0-7 (NHWC plan) | 79.02 (79.065, 78.964) | 78.38 (78.075, 78.694) | -0.8 % | #1 (i2cq_range1) |
| SmolVLA chunk, A 8-15 | 123.15 (123.175, 123.134) | 122.63 (122.559, 122.694) | -0.4 % | #1 |

Outputs byte-identical to k3ir_r9 on all six (cmp4.sh R9 vs F10 and G10: SAME x 6 both rounds; also il1, v1-v6, d3).
Board --check 0 on every model and both kinds (F_chk = chk7.sh k3ir_t9: dl X, dl A, vi, cl A, cl X, da, sv all
check_mismatches=0). New pure-vector code Spike-verified (bench --kind i2cq --per 1, VLEN 256 with IC 16 and VLEN 1024
with IC 64, 3 x 3 and 1 x 1, odd image sizes; default / --i2px-b 1 / --i2px-tcm 2 / --i2px-g 0 / --i2px-il 0: 0
mismatches; negative control with phase 1 skipped: 2 mismatches; microbench/spike_i2cq.out).

New defaults: dynamic-RNE intrinsics with frm set to RNE at start-up, and the RMM uses in noinline helpers (no GCC
mode-switch fsrm before calls); --i2px-b -1 (on in the A100 TCM ring path), --i2px-g 1, --i2px-nc 1, --i2px-il 1. Timing
knobs: K3_I2PX_PH bits 1 / 2 / 8 / 64 / 128 / 256 / 512 / 1024 / 2048, K3_LAY_SKIPK, row counters. Bench: i2cq --per,
--env NAME=VAL (pk passes no environment).

## Stack-A co-run, r9 vs r10 (F_co1 + F_co2: 10 interleaved 6 s runs per binary, CLIPSeg defaults)
| binary | runs | student misses / jobs | miss % (90 % CI) | student p50 | student p99 (median of runs) | CLIPSeg co-run p50 | ViPlanner co-run p50 |
|---|---|---|---|---|---|---|---|
| r9 | 10 | 37 / 3000 | 1.23 (0.90-1.57) | 9.14 | 19.7 | 178.4 | 52.0 |
| r10 | 10 | 37 / 3000 | 1.23 (0.73-1.80) | 9.13 | 18.8 | 178.2 | 49.7 |

r10 leaves the stack's tails as they were (the speed-ups are on the A100 and small on the X100) and ViPlanner's co-run
latency drops 2.3 ms.

## CLIPSeg attention variants in stack A (C456; VA campaign, 20 co-runs per arm, arms interleaved and rotated)
| arm | CLIPSeg alone ms (median, n) | CLIPSeg co-run p50 ms | runs | student misses / jobs | miss % (90 % CI) | student p50 ms | student p99 ms (median of runs) | student max ms (median) | ViPlanner p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| D | 155.9 (10) | 178.7 | 20 | 170 / 6000 | 2.83 (1.28-5.12) | 9.25 | 20.5 | 31.8 | 52.0 |
| O | 165.6 (10) | 187.9 | 20 | 75 / 6000 | 1.25 (0.93-1.57) | 9.10 | 19.4 | 26.1 | 51.9 |
| nx26 | 162.1 (10) | 184.2 | 20 | 81 / 6000 | 1.35 (1.05-1.63) | 9.08 | 20.1 | 28.0 | 52.0 |
| nnp | 161.2 (10) | 183.5 | 20 | 93 / 6000 | 1.55 (0.88-2.48) | 9.10 | 19.5 | 27.3 | 51.9 |
| nxq | 155.3 (10) | 178.5 | 20 | 97 / 6000 | 1.62 (1.28-1.97) | 9.22 | 20.7 | 27.9 | 52.0 |
| nxpb | 157.0 (10) | 180.1 | 20 | 66 / 6000 | 1.10 (0.82-1.40) | 9.19 | 19.4 | 25.7 | 51.9 |
| nxpa | 155.2 (10) | 179.2 | 20 | 89 / 6000 | 1.48 (1.20-1.78) | 9.20 | 20.7 | 27.2 | 52.1 |

Arms: D = r9 defaults; O = --attn-x26 / -xpb / -xpa / -xq all off; nX = defaults with that one off (nnp = --attn-np 1).
Logs VA_1..VA_10 (VA_10 rerun after the garden OOM; partial first attempt kept as logs/VA10_partial_oom.txt, unused).
- The defaults miss most (2.83 %, wide CI: a few heavy runs) and are the fastest CLIPSeg; turning everything off (O)
  halves the misses (1.25 %) at +9.7 ms CLIPSeg.
- Each single flag off already lands at 1.1-1.6 %. No single flag carries D's excess, so the excess comes from the combination.
  nxpb (vector K / V prep off) has the fewest misses (1.10 %) for +1.1 ms of CLIPSeg: the best co-run trade of the seven.
  The CIs of the one-off arms overlap, though.
- The student's p50 follows CLIPSeg speed (fast arms 9.19-9.25 ms, slow 9.08-9.10); the misses and the p99 do not
  (Spearman of CLIPSeg alone time vs miss % -0.50, p 0.25).

## memctn check of the variants (scripts memctn_var.py; XPU-RT mcm_params_v2)
Per arm: CLIPSeg's 8 memctn groups timed from the variant's --prof runs (cp1 + cp2, 4 iterations each), scaled to
the arm's alone median; the student's expected slowdown over the stack's states (CLIPSeg group g active or idle x
ViPlanner active or idle, duties from the co-run medians). Full output: results/memctn_variants.md.
- With the fitted pi_clip (1.275), memctn's predicted student deltas between arms are 0.000-0.0065 ms. The measured
  deltas are -0.02 to +0.15 ms (relative to O), about 25x larger. Refitting pi_clip to the deltas (7.3) still gives R^2 ~0.
- Ranking: Spearman(memctn prediction, student p50) +0.68 (p 0.09), (miss %) +0.29 (p 0.53), (p99) +0.67 (p 0.10).
  memctn orders the p50 roughly; it does not order the misses.
- Why: memctn's pressure is pi x compulsory bytes / group time, and the bytes per group are the same for every variant.
  A faster variant presses harder for a shorter time, so the integrated harm cancels to first order. The variants
  change more than speed: the tail excess of D appears only with all four flags on.
- Without per-variant traffic (measured bytes or a co-run probe per variant), memctn cannot pick attention variants for
  co-runs. Measuring the tails per arm, as here, is what ranks them.
- The absolute level is also off: predicted student 10.86 ms vs measured p50 9.1-9.25. A mean model is being compared
  with a median, and the ViPlanner term alone predicts +24 %.

## A100 aggressor arms (2+2 student, coB3.sh; exhaustion #10)
| arm | runs | student misses / jobs | student p50 ms | p99 (median of runs) | CLIPSeg p50 |
|---|---|---|---|---|---|
| L (student alone) | 6 | 0 / 900 | 7.22 | 7.9 | - |
| LV (+ ViPlanner A 8-15) | 6 | 1 / 900 | 7.35 | 12.1 | - |
| LC (+ CLIPSeg X 2,3,6,7) | 6 | 3 / 900 | 7.37 | 10.9 | 156.5 |
| r9 (full stack) | 6 | 12 / 900 | 8.77 | 17.8 | 176.5 |
| La (+ 8 A100 DRAM streams, 19 GB/s) | 6 (+2 ag4) | 6 / 900 (13 / 300) | 14.81 (15.12) | 17.5 (21.1) | - |
| LCa (+ CLIPSeg + streams) | 6 (+2 ag4) | 822 / 900 (289 / 300) | 39.7 (76.1) | 85.6 | 378.5 (420.8) |

8 A100 cores streaming DRAM at 19 GB/s (2.37 GB/s each; one A100 core alone 6.8 GB/s; 4 X100 cores 2.6 GB/s each, ag4 /
ag5) double the X100 student's time; ViPlanner on the same cores costs it 2 %. With CLIPSeg added, the shared memory path
passes its knee. A100 DRAM-streaming work is the strongest cross-kind aggressor measured on the K3, and ViPlanner is
not that kind of work.

## Is the K3 exhausted?
Yes, for the kernels this pass touched. Every remaining gap to the measured bound is explained by evidence:
- A100 i2px quantize: runs at the measured rate of its own instruction sequence (0.54 vs 0.58 cycles per value on L1
  data, vb4). The floor is set by the load/store unit serialising the fp32 product loads and the int8 stores.
  One untried idea remains: recomputing the products from fp16 in phase 2, estimated <= 0.3 ms.
- A100 byte stores: no lever. vse8, vse32 and vse64 of the same bytes all cost 39.8 cycles. C460's 157 cycles was a
  same-address microbenchmark artifact.
- DA-V2 K=288 layout: no lever (skip-288 +0.17 ms, noise).
- The pass-9 explanations (QK at its short-loop ceiling, PV L2-limited, softmax instruction-bound, prep L2-latency
  bound, GEMMs at their pass-8/9 ceilings) are unchanged: those paths gained only the fsrm removal (#1).

What remains open is scheduling, not kernels:
- Attention-variant choice changes co-run tails 2.6x (1.10 to 2.83 %), and memctn's byte-based pressure cannot rank it.
- A100 DRAM-streaming work is a 2x cross-kind aggressor on X100 work.
Both belong to XPU-RT (C456 follow-ups), not to another kernel pass.
