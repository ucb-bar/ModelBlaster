# Final state of pass 7 (k3ir_r7 = ModelBlaster k3-kernopt7 0bf436e2; HEAD 9254e17a adds only the off --ntl probe)

Start: k3-kernopt6 20712670 (defaults = k3ir_r6). Board dir /root/dima_k3_kernopt7. Logs /scratch2/dima/k3_kernopt7/logs.

## Alone latency, one board session (logs/F_lat2.log: Gr6 / Gr7)
| model / placement | base r6 ms | r7 ms | delta | what changed |
|---|---|---|---|---|
| student 5 steps, X 0-3 (20 it) | 8.35 | 8.27 | -1 % (noise: st1 runs 8.5-8.7 either way) | none in effect (M = 16 GEMMs) |
| ViPlanner, A 8-15 | 54.2 | 54.3 | 0 | A100: unchanged |
| CLIPSeg, A 8-15 | 76.0 | 75.8 | 0 | A100: unchanged |
| CLIPSeg, X 4-7 | 210.0 | 177.8 | -15 % | x34 GEMMs (incl. fc2 off the BLIS path), QuickGELU table |
| DA-V2, X 0-7 (NHWC plan) | 123.3 | 115.5 | -6 % | x34 ViT GEMMs, gelu table |
| SmolVLA chunk, A 8-15 | 124.0 | 122.8 | -1 % (layout noise) | A100: unchanged |

Outputs byte-identical to k3ir_r6 on all six (cmp4.sh Fr6 vs Gr7; also V1, F_lat); board --check 0 on every model
and kind incl. the X100 CLIPSeg and SmolVLA (K2, chk7.sh); Spike + pk SmolVLA step feed at VLEN 1024 / 256 identical to
the pass-5 reference dumps (bulk/spk/run_r7b.out); new f16 table path Spike-verified at VLEN 256 / 1024 on a QuickGELU
chain and a DA-V2 gelu op (scripts/spk_lut.sh, bulk/mq, bulk/mg: --hlut 1 / 2 == vector math). The x34 K loop is IME-only
(not executable on Spike); it is verified by board byte identity on the six models and the C1 / C2 graphs.

New defaults (X100 only; A100 paths unchanged): --x34 -1 (3 x 4 blocking for X100 GEMMs of >= 8 n-blocks, incl. the
K > 1024 ones the BLIS rule took), --hlut -1 (binary16 unary op tables on the X100). Opt-in / off: --x34-g, --x34-kc,
--x34-nmin, --xg, --xg-kb, --hlut 2, --ntl.

## X100 GEMM, GEMM op alone (--prof, quantize op excluded), 1144 MMAC (logs/final_jobs.out)
| graph | X100 | r6 ms | r6 MAC/ns/core | r7 ms | r7 MAC/ns/core | K loop only (no epilogue) r6 -> r7 MAC/ns/core |
|---|---|---|---|---|---|---|
| C1 485 x 768 -> 3072 | 1 (CPU 0) | 11.73 | 97.5 | 9.81 | 116.6 | 132 -> 169 |
| C1 | 4 (0-3) | 3.35 | 85.4 | 3.22 | 88.8 | 112 -> 119 |
| C1 | 4 (4-7) | 3.35 | 85.3 | 3.06 | 93.4 | 113 -> 122 |
| C2 485 x 3072 -> 768 | 1 | 10.01 | 114.3 | 8.26 | 138.4 | 125 -> 148 |
| C2 | 4 (0-3) | 4.44 | 64.4 | 3.23 | 88.5 | 69 -> 100 |
| C2 | 4 (4-7) | 4.51 | 63.4 | 3.11 | 92.0 | 70 -> 94 |
In CLIPSeg 4X per layer (pf3 / pf5): QKV 2.40 -> 2.24 ms, fc1 3.18 -> 2.93, fc2 4.64 -> 3.14, QuickGELU 1.72 -> 0.49.
Microbenchmark ceilings (xbench): vmadot peak 281 MAC/ns per core; 3 x 4 K loop 189 from L1, 181 in the in-situ order on one
core, 141 per core on 4 cores of one L2 (165 with 3-n-block groups).

## Co-runs (results/corun_final.md; 3 runs per arm, interleaved, logs cf_*)
| arm | stack A: student p50 / p99 / misses per run | ViPlanner p50 | CLIPSeg p50 | 2+2: student p50 / p99 / misses | ViPlanner | CLIPSeg |
|---|---|---|---|---|---|---|
| r6 | 9.48 / 29.0 / 4, 7, 4 of 150 | 65.8 | 274.9 | 9.70 / 19.5 / 4, 2, 0 | 66.8 | 264.1 |
| r7 | 9.48 / 18.0 / 2, 0, 2 | 60.1 | 206.3 | 9.15 / 27.9 / 6, 5, 3 | 60.2 | 204.0 |
Stack A: CLIPSeg's co-run response 275 -> 206 ms, ViPlanner 66 -> 60 ms (less X100 time overlapping its run), student
tail p99 29 -> 18 ms. 2+2 placement (student and CLIPSeg each on two cores of both X100 clusters): CLIPSeg 264 -> 204 ms,
student misses 0-4 -> 3-6 of 150 per run (p99 19.5 -> 27.9): the denser CLIPSeg GEMMs press harder on the shared L2 the
student uses in this placement; the run-to-run spread (r6 0-4, r7 3-6) is of the same order as the shift.

Not changed this pass: A100 kernels (passes 5-6 explained them), opt-in numerics variants (--epi-mode 5, --attn 5,
--dconv 1): no closed-loop checks run (no AWS in this pass), still listed in C422 / C423.
