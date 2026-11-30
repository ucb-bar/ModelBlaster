# Final state of pass 6 (k3ir_r6 = ModelBlaster k3-kernopt6 990dc87c), one board session (logs/lat_final.out, F_*)

| model / placement | base ef0e8196 ms | pass 4 v32 ms | pass 5 r2 ms | pass 6 r6 ms | r6 vs base | r6 vs r2 |
|---|---|---|---|---|---|---|
| student 5 steps, X 0-3 (20 it) | 8.75 | 8.34 | 8.36 | 8.42 | -4 % | +1 % (X100 code unchanged) |
| ViPlanner, A 8-15 | 93.0 | 55.8 | 54.8 | 54.8 | -41 % | 0 |
| CLIPSeg, A 8-15 | 129.2 | 106.6 | 78.0 | 76.5 | -41 % | -2 % (flag comparison: -2.5 %) |
| CLIPSeg, X 4-7 | 274.4 | 235.2 | 209.2 | 213.6 | -22 % | +2 % (X100 code unchanged; 209.3-211.9 in the round runs) |
| DA-V2, X 0-7 (NHWC plan) | 149.1 | 127.8 | 121.1 | 120.3 | -19 % | -1 % |
| SmolVLA chunk, A 8-15 | 175.8 | 155.1 | 137.3 | 126.5 | -28 % | -8 % |

Outputs byte-identical to base, v32 and r2 on all six (cmp4.sh, F_cmp); board --check 0 on every model and kind (R1k,
R2k); Spike + pk SmolVLA step feed at VLEN 1024 / 256: 435 / 435 dumped tensors identical to the pass-5 binary
(bulk/spk/run_r6.out).

Opt-in numerics variants on r6 (same session; outputs differ from the default by design):
| variant | student | ViPlanner | CLIPSeg 8A | CLIPSeg 4X | DA-V2 | SmolVLA |
|---|---|---|---|---|---|---|
| default | 8.42 | 54.8 | 76.5 | 213.6 | 120.3 | 126.5 |
| --dconv 1 (new) | = | 49.0 | = | = | = | = |
| --epi-mode 5 | 8.35 | 53.5 | 74.1 | 211.4 | 121.8 | 123.3 |
| --attn 5 | = | = | 74.7 | 205.3 | 120.0 | 124.6 |
| --epi-mode 5 --attn 5 --dconv 1 | 8.35 | 48.4 | 72.6 | 202.4 | 119.1 | 124.4 |

Co-runs (results/corun_final.md; stack A and 2+2, 3 runs per arm, base / v32 / r2 / r6 / r6 + --dconv 1 in one session):
| arm | stack A: student p50 / p99 / misses per run | ViPlanner p50 | CLIPSeg p50 | 2+2: student p50 / p99 / misses | ViPlanner | CLIPSeg |
|---|---|---|---|---|---|---|
| base | 15.3 / 31.0 / 18, 30, 34 of 150 | 116.2 | 369.7 | 13.5 / 35.6 / 8, 23, 17 | 115.6 | 362.8 |
| v32 | 9.5 / 20.1 / 3, 0, 8 | 70.3 | 293.8 | 9.4 / 26.8 / 9, 3, 4 | 70.3 | 291.0 |
| r2 | 9.4 / 31.8 / 6, 1, 7 | 66.4 | 270.2 | 9.7 / 30.2 / 11, 7, 6 | 66.0 | 268.0 |
| r6 | 9.6 / 18.8 / 7, 0, 1 | 67.4 | 270.4 | 9.4 / 28.6 / 5, 9, 1 | 67.8 | 267.5 |
| r6 + dconv | 9.5 / 18.6 / 1, 2, 11 | 58.9 | 258.2 | 8.9 / 17.2 / 0, 0, 8 | 57.8 | 238.0 |
The pass-6 kernels do not move stack A (its A100 model, ViPlanner, is unchanged by default; CLIPSeg runs on the X100
there); the student's tail stays at 0-11 misses of 150 in every arm after base, run-to-run spread larger than the arm
differences. The opt-in direct conv shortens ViPlanner in the co-run (67 -> 58 ms) and CLIPSeg's co-run response
(270 -> 238-258 ms, less A100 DRAM traffic during it).
