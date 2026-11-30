# Final state of pass 8 (k3ir_r8 = ModelBlaster k3-kernopt8 df000118; local branch, not pushed)

Start: k3-kernopt7 a29dd1b7 (defaults = k3ir_r7 = 0bf436e2). Board dir /root/dima_k3_kernopt8. Logs /scratch2/dima/k3_kernopt8/logs.

## Alone latency, one board session (logs/F_lat.log: Fr7 / Fr8)
| model / placement | r7 ms | r8 ms | delta | what changed |
|---|---|---|---|---|
| student 5 steps, X 0-3 (20 it) | 8.28 | 8.07 | -3 % | row-scale patterns (fp64 pattern no longer built) |
| ViPlanner, A 8-15 | 53.9 | 48.5 | -10 % | row-scale patterns (large-M conv GEMMs: stems 2.98 / 2.75 -> 1.95 / 1.48 ms, 14400 x 576 8.65 -> 6.44) |
| CLIPSeg, A 8-15 | 76.1 | 74.7 | -2 % | row-scale patterns |
| CLIPSeg, X 4-7 | 177.4 | 165.9 | -6.5 % | --x26 2 x 6 GEMMs (3072 -> 768 32.3 -> 29.6 ms), --attn-xpd (P pack 4.6 -> ~0 ms), patterns |
| DA-V2, X 0-7 (NHWC plan) | 114.9 | 93.8 | -18 % | --hsmm 2-tap interpolation matmuls (12.0 -> 2.6 ms), patterns (N 1 GEMM 3.5 -> 1.6), --i2cq-batch (2.2 ms), x26 on K 1536, xpd |
| SmolVLA chunk, A 8-15 | 123.6 | 121.6 | -1.6 % | patterns |

Outputs byte-identical to k3ir_r7 on all six (cmp4.sh Fr7 vs Fr8; also V1, V2, m1-m3, hs1, ib1); board --check 0 on every
model and kind incl. X100 CLIPSeg and SmolVLA (F_chk, chk7.sh). New pure-vector kernels Spike-verified at VLEN 256 / 1024:
--hsmm (bench --kind matmul_bil --check, 4 shapes x modes 0 / 1 / 2: bulk/hsmm/spike.out) and --i2cq-batch (bench --kind i2cq vs
the reference ops, 4 shapes x batch 0 / 1: bulk/i2cq/spike.out). --x26 and --attn-xpd are inside IME-only functions (not
executable on Spike): verified by board byte identity (C1 / C2 at 1 and 4 cores, six models).

New defaults: --x26 -1 (X100 2 x 6 when a worker's packed A chunk exceeds 64 KB, order 1, K split 32 KB chunks above 40 KB of
pair weights), --attn-xpd -1 (X100), --hsmm -1 (window mode where it fits), --i2cq-batch -1 (X100), fp64 pattern only for
--epi-mode 0 / 2 (all kinds). Opt-in / probes, off: --x26-ord 0, --x26-kc, --x26-split, --x26-l1, --i2gemm-row, K3_ATTN_PH,
K3_ATTN_PF, K3_HSMM_DBG, K3_I2CQ_DBG.

## X100 GEMM, GEMM op alone (--prof), 1144 MMAC (logs/F_gemm.log)
| graph | X100 | r7 ms | r7 MAC/ns/core | r8 ms | r8 MAC/ns/core | K loop only r7 -> r8 MAC/ns/core |
|---|---|---|---|---|---|---|
| C1 485 x 768 -> 3072 | 1 (CPU 0) | 9.81 | 116.7 | 9.46 | 120.9 | 169 -> 177 |
| C1 | 4 (0-3) | 3.02 | 94.8 | 3.14 | 91.1 | 122 -> 135 |
| C1 | 4 (4-7) | 3.09 | 92.6 | 3.00 | 95.4 | 123 -> 139 |
| C2 485 x 3072 -> 768 | 1 | 8.22 | 139.1 | 8.53 | 134.2 | 153 -> 147 |
| C2 | 4 (0-3) | 2.97 | 96.4 | 2.50 | 114.3 | 106 -> 128 |
| C2 | 4 (4-7) | 2.94 | 97.3 | 2.49 | 114.9 | 106 -> 126 |
K-loop ceilings (xbench): 2 x 6 (3 loads per 12 vmadots) 200 MAC/ns from L1 (3 x 4 188; vmadot peak 281); unit order on 4
cores C1 155-162, C2 kc 32 138-148 per core. C1 at 4 cores: the 2 x 6 K loop gains 11-13 % but the epilogue's L1
interference takes it back (GEMM op flat); C2 at 4 cores +19 %.

## Co-runs (results/corun_final.md; 5 runs per arm, interleaved, logs cf_*)
| arm | stack A: student p50 / p99 / misses per run | ViPlanner p50 | CLIPSeg p50 | 2+2: student p50 / p99 / misses per run | ViPlanner | CLIPSeg |
|---|---|---|---|---|---|---|
| r7 | 9.39 / 22.2 / 1, 5, 10, 3, 5 of 150 | 61.3 | 214.7 | 9.18 / 17.4 / 0, 2, 3, 0, 0 | 60.3 | 196.8 |
| r8 | 9.34 / 16.7 / 0, 0, 0, 0, 3 | 53.4 | 188.8 | 8.96 / 25.1 / 9, 4, 4, 8, 5 | 53.4 | 197.3 |
Stack A: student misses 24 -> 3 per 750 jobs, p99 22.2 -> 16.7 ms, CLIPSeg co-run response 215 -> 189 ms, ViPlanner 61 -> 53 ms.
2+2 placement: CLIPSeg unchanged, ViPlanner 60 -> 53 ms, student p99 17.4 -> 25.1 ms, misses 5 -> 30 per 750 jobs. The
target-5 study (tb_1..6, 6 runs per arm: r6 27, r7 19, r7 with CLIPSeg --hlut 0 31, --x34 0 34, t9 24 misses per 900
jobs) showed every arm has runs with 7-14 misses and that the pass-7 r6 -> r7 shift was spread; pooled over both batches (11
runs each) r8 54 vs r7 24 misses, median 4 vs 1 per run: in the 2+2 placement the faster X100 / A100 neighbours raise the
student's tail somewhat, and the size of the effect varies more between runs than between binaries in any 5-6 run batch.
Stack A (student alone on one X100 cluster) has no such tail and is the placement to use.

Not changed this pass: opt-in numerics variants (--epi-mode 5, --attn 5, --dconv 1): no closed-loop checks (no AWS this pass).
