# Final state of pass 9 (k3ir_r9 = ModelBlaster k3-kernopt9 635c83aa, binary md5 011e06b7; local branch, not pushed)

Start: k3-kernopt8 notes cfb1867e (defaults = k3ir_r8 = df000118). Board dir /root/dima_k3_kernopt9. Logs
/scratch2/dima/k3_kernopt9/logs.

## Alone latency (logs/F_lat.log: two interleaved rounds F / G per binary; student also logs/st1.log, 4 rounds)
| model / placement | r8 ms | r9 ms | delta | what changed |
|---|---|---|---|---|
| student 5 steps, X 0-3 (20 it) | 8.23 (st1, 4 rounds: 8.24 8.20 8.24 8.22) | 8.25 (8.26 8.22 8.24 8.30) | 0 % | untouched path (mode-1 attention); F_lat's 8.2-9.3 ms swings are board drift (both binaries, co-run "alone" 8.38 vs 8.35) |
| ViPlanner, A 8-15 | 49.2 (48.9, 49.4) | 49.3 (49.0, 49.7) | 0 % (noise) | A100 im2col / GEMM paths unchanged |
| CLIPSeg, A 8-15 | 74.8 (74.8, 74.8) | 74.7 (74.5, 74.9) | 0 % | A100 attention kept in r8's i8_unit (exhaustion #12) |
| CLIPSeg, X 4-7 | 165.6 (164.8, 166.4) | 155.8 (156.3, 155.4) | -5.9 % | --attn-x26 + --attn-np 4 (Q K 187 -> 159, P V 230 -> 184 cpu-ms per 5 runs), --attn-xq, softmax fills (408 -> 360), --attn-xpb / --attn-xpa (prep 38.7 -> 24.5 ms per 5 runs) |
| DA-V2, X 0-7 (NHWC plan) | 94.9 (94.0, 95.7) | 81.7 (82.1, 81.4) | -13.9 % | --bil (5 upsampling chains: transposes, NCHW 1 x 1 im2col, hsmm matmuls -> one NHWC bilinear: ~-7.7 ms), attention as CLIPSeg (units 122 -> 104 ms per 5 runs, prep 18.0 -> 11.7), --layout 2 (~-1.7 ms) |
| SmolVLA chunk, A 8-15 | 121.7 (121.3, 122.1) | 122.3 (122.3, 122.3) | +0.5 % (noise) | unchanged paths (A100 +-3 % code-layout noise, pass 4 #20) |

Outputs byte-identical to k3ir_r8 on all six (cmp4.sh Fr8 vs Fr9 SAME x 6; also V9, V10, a1-a14, d3-d11); board --check 0 on
every model and both kinds (F_chk, chk7.sh). New pure-vector kernels Spike-verified at VLEN 256 / 1024 (bench --kind xq,
xpb, bil: 0 mismatches, bulk/{xq,xpb,bil}/spike.out). --attn-x26 / --attn-np (IME asm) and --layout 2's packed producer
(RMM asm window + IME consumer): board byte identity.

New defaults: --attn-x26 -1 (X100 modes 3 / 6), --attn-np 4, --attn-xq -1, --attn-xpb -1, --attn-xpa -1 (X100), X100
constant-geometry softmax fills, --bil -1 (all kinds, off under --check), --layout -1 (2 on the X100: im2col-fused
quantizes only; 0 on the A100), --x26 auto not for one worker with K-split pairs. Probes, off / removed: --attn-x43,
--attn-shb, --attn-stg, K3_ATTN_TOUCH (removed); K3_ATTN_PH 8, K3_ATTN_PB, K3_BIL_DBG, K3_OPINFO (diagnostics).

## Attention (ATTN_PHASES, cpu-ms summed over workers per 5 runs; logs/F_attn.log)
| model | binary | units ms | prep ms (A) | q | Q K | softmax | P V |
|---|---|---|---|---|---|---|---|
| CLIPSeg 4 X100 | r8 | 227.7 | 38.7 (10.3) | 76.6 | 187.5 | 407.9 | 230.5 |
| CLIPSeg 4 X100 | r9 | 190.8 | 24.5 (8.0) | 55.5 | 158.7 | 359.7 | 184.3 |
| DA-V2 8 X100 | r8 | 122.1 | 18.0 (5.7) | 56.0 | 216.4 | 388.9 | 259.6 |
| DA-V2 8 X100 | r9 | 104.0 | 11.7 (4.6) | 40.3 | 172.3 | 352.7 | 186.1 |
X100 attention IME rate (CLIPSeg, Q K + P V both byte planes, 9.7 G int8 MACs per run incl. padding): r8 116, r9 141 MAC/ns
per core (in situ at 4 cores; the abench 12-accumulator ceiling is 0.70 vmadot / cycle = 197 MAC/ns, at 8 slabs 0.50 =
141; Q K runs 8-slab K loops).

## X100 GEMM, GEMM op alone (--prof), 1144 MMAC (logs/F_gemm.log)
| graph | X100 | r8 ms | r8 MAC/ns/core | r9 ms | r9 MAC/ns/core | K loop only r8 -> r9 MAC/ns/core |
|---|---|---|---|---|---|---|
| C1 485 x 768 -> 3072 | 1 (CPU 0) | 9.48 | 120.7 | 9.44 | 121.2 | 177 -> 177 |
| C1 | 4 (0-3) | 2.88 | 99.4 | 3.00 | 95.4 | 136 -> 138 |
| C1 | 4 (4-7) | 3.10 | 92.2 | 3.00 | 95.3 | 141 -> 138 |
| C2 485 x 3072 -> 768 | 1 | 8.69 | 131.7 | 8.27 | 138.3 | 148 -> 152 |
| C2 | 4 (0-3) | 2.55 | 112.1 | 2.54 | 112.4 | 128 -> 121 |
| C2 | 4 (4-7) | 2.64 | 108.2 | 2.50 | 114.4 | 127 -> 128 |
C1 at 4 cores spreads 2.76-3.14 ms run to run for both binaries (g2): no change. C2 on one core: 3 x 4 by the new rule.

## Co-runs (results/corun_final.md; stack A 8 runs per arm, 2+2 5 runs per arm, r8 / r9 interleaved in each job)
| arm | stack A: student p50 / p99 / misses per run | ViPlanner p50 | CLIPSeg p50 | 2+2: student p50 / p99 / misses per run | ViPlanner | CLIPSeg |
|---|---|---|---|---|---|---|
| r8 | 9.39 / 17.2 / 0 0 7 0 0 3 1 0 (11 / 1200) | 53.3 | 188.9 | 8.87 / 23.2 / 3 0 7 7 0 (17 / 750) | 53.8 | 188.3 |
| r9 | 9.45 / 24.2 / 0 3 2 5 6 14 9 4 (43 / 1200) | 52.6 | 180.7 | 8.95 / 22.9 / 4 1 3 0 5 (13 / 750) | 53.7 | 187.9 |
Alone in the same jobs: student 8.38 / 8.35 ms (stack A CPUs), 7.26 / 7.27 (2+2 CPUs); CLIPSeg X 4-7 164.8 -> 155.0, X 2,3,6,7
156.9 -> 148.2; ViPlanner 49.1 / 49.5. Stack A: CLIPSeg's co-run response 189 -> 181 ms; the student tail rose (11 -> 43
misses per 1200 jobs): attributed to CLIPSeg's faster attention on the other cluster (with its four attention flags off r9 gives 9 / 900 vs r8 12 / 900, r9 default 20 / 900; tail_study.md), guidance there.

Not changed this pass: opt-in numerics variants (--epi-mode 5, --attn 5, --dconv 1); no closed-loop checks (no AWS).
