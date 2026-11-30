# Pass 6 round 1 (attention; ModelBlaster k3-kernopt6 5d6d3e22, board binary k3ir_s8)

Byte-identical to k3ir_r2 on all six models (cmp4.sh R1r2 vs R1s8), board --check 0 on every model and kind (R1k), Spike +
pk SmolVLA step feed at VLEN 1024 / 256: 435 of 435 dumped tensors identical to the pass-5 binary (bulk/spk).

| model / placement | r2 ms (R1r2) | s8 ms (R1s8) | flag comparison (same binary) |
|---|---|---|---|
| student 5 steps, X 0-3 | 8.25 | 8.36 | - (no change on the X100) |
| ViPlanner, A 8-15 | 54.4 | 54.8 | - |
| CLIPSeg, A 8-15 | 78.1 | 76.1 | --attn-smf 1 vs 2: 78.4 vs 76.4; softmax 502 vs 398 cpu-ms |
| CLIPSeg, X 4-7 | 210.6 | 211.9 | - |
| DA-V2, X 0-7 | 120.3 | 121.3 | - |
| SmolVLA chunk, A 8-15 | 137.9 | 125.6 | --attn-m1f 0 vs auto: 137.1 vs 125.7; fp32-mode attention 26.9 vs ~16 ms per chunk |

A100 softmax (item 1): explained by microbenchmarks (scripts/smb): instruction costs are flat (8 cycles per m4 op, no
dependency stalls), the static-RNE converts drained the pipeline with 8 frm writes per 256 elements (0.6 of 3.4 c/e),
and a fixed per-tile tail cost 2410 cycles; fixed with m2 tails + dynamic RNE + constant-geometry fill. fp32-mode
attention (item 2): scalar reads of just-vector-written Q rows (pipelined away), 8-row GEMMs at the matching LMUL,
register-resident softmax rows with in-register mask widening. Details: exhaustion_log.md rows 1-10.
