## 13. ModelBlaster NEON kernels on the A78C / A55 (k3ir --backend neon, 2026-11-28)

ModelBlaster branch `neon-a78` (worktree /scratch/dima/ventuno/mb_neon, from k3-kernopt7 a29dd1b7; commits local, not
pushed): `harness_k3ir/src/kern_neon.c` is a third kernel family of the k3ir runtime next to the K3's RVV / IME ones.
It runs the K3's own plans unchanged (vipl mixed_nhwc, clip mixed, da2 mixnhwc2, dlm int8, svla mixall, copied from
the K3 board), so the numerics are the K3's. Build `make -C harness_k3ir arm` on garden (aarch64-linux-gnu-gcc-10 static,
clang 18 for kern_neon.c). Board dir /home/arduino/vq/neon (`r.sh`, `all.sh`, `acc.sh`, `fin.sh`); garden tools in
/scratch/dima/ventuno/neon (acc_all.py, roofline.py, plansum.py, opshapes.py, ubench/mk_bench.c, isa_probe.c). Notes:
mb_neon/notes/neon_a78/{INTERFACE.md, exhaustion_log.md}.

**ISA.** SIGILL probe on both core kinds: SDOT and fp16 FMLA execute; SMMLA / USDOT (i8mm), BFMMLA (bf16), FMLAL (fhm)
trap (HWCAP2 0). The A78C here has no i8mm, so the int8 path is SDOT (16 MAC per instruction, 2 per cycle).

**Kernels.** int8 GEMM: 8 x 12 SDOT micro-kernel (A78: intrinsics; A55: asm with 64-bit load pairs, chosen per thread
by MIDR), packed weights, the reference fp64 epilogue (byte-identical), K blocking for K > 4096, im2col -> quantize ->
GEMM-pack fusion. fp32 FMA GEMM (bmm, matmul, conv, conv_transpose) and fused attention (kern_attn.c's chain matcher;
fp32 scores in cache). Binary16 unary ops through 65536-entry tables (exact). Every model passes `--check` with 0
mismatches on both clusters; A55 outputs are byte-identical to the A78 outputs (ViPlanner, CLIPSeg, student checked).

**Ceilings** (neon/ubench/mk_bench.c, warm): A78 SDOT 67.1 (cpu0, 2.11 GHz) / 75.0 MAC/ns (cpu2, 2.36 GHz) = 31.8
MAC/cycle; 4 A78 284 GMAC/s int8, 71 GMAC/s fp32 FMLA. A55 30.8 MAC/ns SDOT, 7.7 FMLA; 4 A55 123 / 31. Micro-kernels
from L1: A78 int8 31.5 MAC/cycle (99 %), fp32 7.9 (99 %); A55 int8 15.1 (96 %; the generic kernel 9.8 = 62 %), fp32 3.7.

### Latency alone (median; `--attn 1` for the transformers; student = 5 DDPM steps per action, per window)
| model | 4 x A78 (cpus 0-3) | 4 x A55 (cpus 4-7) | ORT int8 / fp32, 4 A78 | ORT, 4 A55 | K3 (r7) | HTP (QNN) |
|---|---|---|---|---|---|---|
| Student | **8.36 ms** (1.61 / step) | 37.4 | 15.6 / 45.0 (5 x 3.12 / 8.99) | fp32 106 (5 x 21.2) | 8.27 (4 X100) | 2.7 (FP16) |
| ViPlanner | **134.0** | 485.9 | 176 / 391 | 850 / 2120 | 54.3 (8 A100) | 3.59 (W8A8) |
| CLIPSeg | **261.6** | 963.0 | 317 / 1396 | - / 4018 | 75.8 (8 A100), 177.8 (4 X100) | 38.8 (FP16) |
| DA-V2 | **228.0** | 918.7 | 233 / 400 | - | 115.5 (8 X100) | 21.4 (FP16) |
| SmolVLA chunk (1 + 1 + 5) | **323.5** (vision 134.8, prefix 21.1, step 33.4) | 1161 (488, 79, 119) | - | - | 122.8 (8 A100) | ~78 (INT8, unvalidated) |

vs ORT int8 on the same A78s: 1.31x (ViPlanner), 1.21x (CLIPSeg), 1.02x (DA-V2), 1.87x (student, 5 steps), with K3
numerics instead of ORT's dynamic int8. vs the K3: student equal, DA-V2 2.0x, ViPlanner 2.5x, SmolVLA 2.6x, CLIPSeg
3.5x slower than the 8 A100 (1.5x vs 4 X100). 4 A78 peak (284 GMAC/s int8) vs the 8 A100s' IME: the gap is the
peak gap, not efficiency (below).

### Accuracy vs fp32 (K3 metrics; identical outputs on both clusters)
| model | NEON (this build) | K3 | metric |
|---|---|---|---|
| Student | idx8 max err median 0.046 / p95 0.098 / max 0.128 | 0.0457 / 0.094 / 0.142 (Gr7 out, same script) | 64 windows, err.py |
| ViPlanner | 2.07 / 3.18 / 5.25 cm | 2.07 / 3.2 / 5.3 cm | wp err mean / p95 / max, frames 8-31 |
| CLIPSeg | IoU 0.980, max logit err 0.43 | 0.976 (int8 attention) | in15, mask IoU |
| DA-V2 | abs-rel 0.0213, worst frame 0.054 | 0.0212 | frames 8-19 |
| SmolVLA | first-10 max err median [0.008, 0.012, 0.019, 0.0045], cos_min 0.875 (35 obs, L6) | [0.011, 0.013, 0.022, 0.0046], cos_min 0.904 (120 obs, all L) | chunk_summary.py |

### Roofline (4 A78; bound per op = max(MAC / peak, bytes / 23.2 GB/s); neon/tools/roofline.py on out/pf_b_*.prof)
| model | measured | roofline | % | largest kinds (ms measured / roofline) |
|---|---|---|---|---|
| ViPlanner | 134.1 | 75.6 | 56 | int8 GEMM 125.5 / 69.0 (K loop 79 + fused im2col-quantize-pack 36 + epilogue/stores 11.5) |
| CLIPSeg | 261.6 | 187.5 | 72 | attention 88.2 / 52.2; int8 GEMMs 156.9 / 123.6 |
| DA-V2 | 228.5 | 125.3 | 55 | int8 GEMM 101.0 / 46.0 (head convs); attention 62.7 / 38.0; matmul 22.9 / 19.9; strided_copy 15.9 / 4.0 |
| SmolVLA vision / prefix / step | 134.6 / 21.2 / 33.4 | 99.1 / 13.0 / 19.7 | 74 / 62 / 59 | GEMMs 78-80 % (vision), 62-67 % (M ~70-150) |
| Student (one step) | 1.8 | 0.5 | 29 | M = 16 GEMMs at 35-49 %, per-call overhead |
On 4 A55 the models reach 32-47 % of the A55 roofline: the int8 GEMM in situ runs at ~14 MAC/ns per core against
27-29.5 for the kernel alone (open, exhaustion log).

**Co-run (periodic driver, 20 s):** student on the A55s every 50 ms: p50 / p99 37.2 / 43.0 ms, 0 misses (alone 38.5 /
39.3); ViPlanner on the A78s every 200 ms: 137.8 / 141.3 ms, 0 misses (alone 134.0).

**Runtime interface.** The NEON kernels are the `neon` kernel kind of the k3ir / k3mm runtime with the K3 backends'
entry points (k3_opt_prepare/run, k3_f16_prepare/run, k3_attn_fuse/run, plus the graph pass k3_neon_fuse); work is
split only through k3_parallel, i.e. over the pool or k3mm team of the calling thread, and the micro-kernel follows the
CPU each thread is pinned to, so one prepared graph runs on either cluster (mb_neon/notes/neon_a78/INTERFACE.md).

**Not done / open.** int8 attention with 16-bit probabilities (8-bit: DA-V2 0.067, CLIPSeg IoU 0.93, off); fp16 FMLA
attention; a 12 x 8 tile for N = 64; the A55 in-situ GEMM gap; DA-V2 strided copies. QAIRT not needed for any of
this: the measured roadblock vs the HTP (10-40x) is the NPU's peak (24.6 TOPS vs 0.57 TOPS on 4 A78), not a missing kernel.
