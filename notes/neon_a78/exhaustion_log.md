# neon-a78 exhaustion log (VENTUNO Q, QCS8275: 4 Cortex-A78C + 4 Cortex-A55)

Board dir /home/arduino/vq/neon (garden mirror /scratch/dima/ventuno/neon: board scripts, tools, models, out/). Logs
/scratch/dima/ventuno/logs/nn_*.log (every run under scripts/vq_lock.sh). "Exact" = `--check` 0 mismatches (every exact
kind recomputed with kern_ref.c and compared byte for byte). Latencies: 4 A78 = cpus 0-3 (cpu0-1 2.11 GHz, cpu2-3
2.36 GHz), 4 A55 = cpus 4-7 (1.96 GHz), governors schedutil / ondemand (user space, not changeable).

## Ceilings (neon/ubench/mk_bench.c, isa_probe.c)
| core | SDOT reg-only | fp32 FMLA reg-only | kern_8x12 (int8, L1) | sk_8x12 (fp32, L1) |
|---|---|---|---|---|
| A78 cpu0 (2.11 GHz) | 67.1 MAC/ns (31.8 MAC/cycle) | 16.8 (8.0) | 66.5 (31.5) | 16.7 (7.9) |
| A78 cpu2 (2.36 GHz) | 75.0 (31.8) | 18.8 (7.9) | 74.5 (31.6) | 18.7 (7.9) |
| A55 cpu4 (1.96 GHz) | 30.8 (15.7) | 7.7 (3.9) | generic 19.1 (9.8), asm 29.5 (15.1) | generic 4.7 (2.4), asm 7.2 (3.7) |
4 A78: 284 GMAC/s int8 (568 GOPS; REPORT 5 had 535 GOPS without warm-up), 71 GMAC/s fp32; 4 A55: 123 / 31.
ISA (SIGILL probe on cpu0 / 2 / 4): SDOT and fp16 FMLA execute; SMMLA, USDOT (i8mm), BFMMLA (bf16) and FMLAL (fhm) trap.
HWCAP 0x119fff, HWCAP2 0. No i8mm / bf16 / SVE on either core kind.

## Levers
| # | lever | what was tried | measured effect | kept | evidence / why stopped |
|---|---|---|---|---|---|
| 1 | port | k3ir + kern_ref.c for aarch64 (static, gcc 10 cross) | student 5-step idx8 median 0.0454 vs K3 0.0457 (same plan, same metric) | base | nref_dlm; numerics model reproduces on Arm |
| 2 | int8 GEMM micro-kernel | sdot by element, 8 x 12 tile (24 int32x4 accumulators, A 2 q + B 3 q per k4), intrinsics, clang 18 | 99 % of SDOT peak from L1 (31.5 / 31.8 MAC/cycle), no spills | yes | mkb2; asm checked: 2 ldp + 1 ldr per 24 sdot |
| 3 | exact epilogue | reference fp64 dequant (sxtl, scvtf .2d, 2 fmul .2d, fcvtn), fp32 bias, one RNE fp16 store | op bench: 10-14 % of a GEMM (skip probe, includes stores) | yes (byte identity) | nn_gb1 |
| 4 | fp32 epilogue (opt-in `--epi-f32 1`) | acc -> fp32 x (rs ws) in fp32 | -1 to -1.5 % in model (ViPlanner 134.0 -> 132.1 ms, CLIPSeg 261.6 -> 258.5); accuracy within noise (ViPlanner 2.07 -> 2.13 cm, DA-V2 0.0213 -> 0.0197) | no (off) | nn_n12: most of the probe's 10-14 % is the output stores, not the fp64 arithmetic |
| 5 | pool dispatch | static split (`--pool 1`) vs dynamic (`--pool 0`) | GEMM op +1 to +15 % with dynamic (920 x 2304 x 256: 194 -> 229 MAC/ns) | dynamic default | nn_gb1: cpu0-1 at 2.11 GHz vs cpu2-3 at 2.36 GHz make an even split wait for the slow pair |
| 6 | im2col -> quantize -> GEMM fusion | the GEMM's pack phase gathers (im2col addressing), quantises and packs rows; producers skipped (`k3_neon_fuse`) | ViPlanner 195 -> 151 ms, DA-V2 334 -> 233 ms (with #7, #8); exact | yes | n2, n4; rowinv fixed for later-head fusions (student skipped every GEMM before the fix: n2_dl) |
| 7 | quantize kernel | one fp32 pass storing x * ci, amax in fp16 when the column scales are a const tensor of ones (ViPlanner: all 47; transformers: SmoothQuant scales), saturating narrows instead of clamps (|v inv| <= 127), NEON zip transpose into the packed layout | ViPlanner 151 -> 146 ms; unfused 195 -> 168 | yes | n4 |
| 8 | conv_transpose2d | GEMM (W^T x X) + col2im in fp32 | CLIPSeg 31.5 -> 0.9 ms, DA-V2 70.7 -> 1.1 ms | yes | n1p vs n2p (was the scalar reference) |
| 9 | fp32 GEMM packing | vectorised pack (4 x 4 transposes for k-contiguous lines, f16 widening in-register) and vector stores | CLIPSeg bmm 96 -> 75 ms, DA-V2 matmul 29.5 -> 24 ms | yes | n2 |
| 10 | softmax | two passes (max; exp + sum into a buffer), reciprocal multiply | CLIPSeg 26.3 -> 22.4 ms | yes | not exact (vector exp ~1-2 ulp) |
| 11 | fused fp32 attention (`--attn 1`) | kern_attn.c's chain matcher, per (head, 32-row block): Q K^T tile GEMM, mask, softmax, P V; scores fp32 in cache | CLIPSeg 270 -> 259 ms, DA-V2 233 -> 225; accuracy unchanged (CLIPSeg IoU 0.980, DA-V2 0.0213) | yes (used for every transformer result) | n6; attention at 59-61 % of the fp32 FMLA roofline |
| 12 | int8 attention (`--attn 3`) | sdot Q K^T (K channel mean removed, per-row scales), P as round(127 p), sdot P V | CLIPSeg 259 -> 246, DA-V2 225 -> 216 ms; accuracy: DA-V2 abs-rel 0.0213 -> 0.067, CLIPSeg IoU 0.980 -> 0.931 | no (opt-in) | n6: 8-bit probabilities lose the long tail of 485-541-key rows; the K3's 16-bit P (two passes) was not built |
| 13 | A55 micro-kernel | asm: every q operand from ldr d + ldr x + ins (dual-issued with SDOT), B in column groups, A and B2 double-buffered, unrolled x2; same for FMLA | int8 62 -> 96 % of A55 peak (9.8 -> 15.1 MAC/cycle), fp32 61 -> 95 %; bit-identical; 4 A55: ViPlanner 624 -> 560, CLIPSeg 1197 -> 956, DA-V2 1128 -> 910, SmolVLA 1402 -> 1152 ms | yes (auto per thread by MIDR) | mkb3, n7 |
| 14 | A55 software prefetch | PRFM PLDL1KEEP 448 B ahead on B, 256 B on A | 13.6 -> 13.3 MAC/ns (one A55, 3600 x 1152 x 128) | no | nn_pf |
| 15 | n-chunk (B kept in L2) | 1, 2, 4, 8, 11 panels vs auto (160 KB) on one / four A78 and A55 | auto within 3 % of the best on every shape and core | auto | nn_nc |
| 16 | K blocking | K chunks of 2048 (A chunk stays in L1 across the unit's n panels, exact int32 accumulation) when Kp > 4096 | ViPlanner op 182 (180 x 26000 x 512) 15.7 -> 11.4 ms (54 -> 74 % of roofline) | yes | n10 |
| 17 | im2col gather | one span copy per kernel row (NHWC) / per (channel, kernel row) (NCHW) instead of per tap | ViPlanner 141 -> 133.6 ms (first convs: op 3 6.5 -> 4.6 ms, op 90 14.7 -> 9.0) | yes | n11 |
| 18 | binary16 unary ops | 65536-entry tables built with the reference's libm call (sigmoid, gelu, gelu_exact, silu, tanh, softplus, ewise1) | exact by construction; CLIPSeg sigmoid 3.0 ms (86 % of the bandwidth bound) | yes | |

## In-model attribution (4 A78, timing probes `--neon-gemm 1|2|3`)
- ViPlanner GEMMs 125 ms = K loop 79 ms (roofline 69: 88 %) + fused gather / quantize / pack ~36 ms + epilogue and
  stores ~11.5 ms. The pack runs ~1.4 cycles per element = its instruction count (fp16 amax, widen, scale, FCVTAS,
  two saturating narrows, the 4-byte transpose) for the exact arithmetic.
- CLIPSeg GEMMs 157 ms = K loop 139 ms (roofline 124: 89 %) + epilogue / stores 20 ms (quantize is a separate op: 2 %).

## Remaining gaps
- ViPlanner first convs (IC 1 / 3, K 49 / 147, M 57600): 14 % / 21 % of roofline: per-row gather + quantize setup for
  short rows. OPEN.
- N = 64 GEMMs (16 ViPlanner layers): 12-column panels pad 64 -> 72 (11 %); a 12 x 8 tile was not built. OPEN.
- Fused attention at 59-61 % of the fp32 FMLA peak (K = 64 Q K^T tiles, DV 64 padded to 72). Levers not built: fp16
  FMLA with blocked fp32 accumulation (2x peak, numerics change; no FMLAL on this core), int8 attention with 16-bit P.
- A55 in situ: one A55 runs the 3600 x 1152 x 128 GEMM at 13.8 MAC/ns (15.8 without the epilogue) while the kernel does
  27-29.5 from L1 / L2 in isolation (mk_bench K up to 8192). Prefetch (#14) and n-chunk (#15) ruled out; the cache
  sizes are not exposed in sysfs (no cache/index*/size). OPEN (largest little-cluster lever).
- DA-V2: strided_copy 15.9 ms at 25 % of its bandwidth bound (element-strided binary16 permutes), head convs (fused im2col)
  46 %. Student: M = 16 GEMMs at 35-49 % (per-call overhead), fp32 gelu through scalar libm (0.31 ms per step).
Not exhausted.
