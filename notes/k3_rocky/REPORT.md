# k3-rocky: K3 port report

Ports of the scenario-1 (rocky) workloads to the SpacemiT K3 on the forest K3 runtime (`interp/`, `mb-interp_k3`
built from this branch). Plan: `PLAN.md`; handoff: `K3_PORTS.md`.

Conventions, the same for every port:
- **A1** is the golden check against the fp32 host reference. Bars: fp32 max-abs <= 1e-5; fp16 / int8_mixed rel-L2
  <= 1e-3 or cosine >= 0.9999. `check_mismatches` counts K3 exact kinds that differ from the reference C byte for byte.
- **A2** is the standard sweep: 1 / 2 / 4 / 8 cores on X100 (`--cpus 0..`, `--backend x100`) and A100
  (`--cpus 8..`, `--backend a100`).
  - **back to back:** `run --iters 2000 --warm 100`, median (max).
  - **at rate:** `run --period-ms P --duration-s 5`; response time (release to end) median / p99 (max), and misses.
- No SCHED_FIFO (port work); board jobs go through the arbiter (`scripts/submit.sh`, `scripts/k3job.sh`).
- Data, plans and board outputs: `/scratch2/sam/rockydata/k3` (`rocky_env.sh` one level up).

## 1a. PPO teacher (stairs / rubble)

- **Model:** `models/go1_ppo_teacher.py`, built from `tea_free_1250.pt` (rsl_rl actor, iteration 1250).
  - Raw observation [1, 232] -> action [1, 12]; Linear 232-512-256-128-12, ELU between layers.
  - The observation normaliser is folded into the first linear in float64. The folded PyTorch model matches the
    unfolded actor to 9.5e-7, and `stairs_teacher_it1250.onnx` to 1.9e-6, on all 1377 recorded observations.
- **Recipe:**
  - fp32: `extract_graph --quant fp32`, then `interp/ir_fixups.py` (3 ELU -> `ewise1` opcode 20), then `pack_ir`.
  - fp16: from the fixed IR, `f16_ir fused` -> `f16_ir f16` -> `pack_ir`.
  - int8_mixed: `f16_ir int8` on the fixed IR with policy `{base: linear, alpha: 0.5}`, calibrated on 64 recorded
    observations, then `pack_ir`. `ir_fixups.py` is fp32-only: run on an int8 IR it drops the weight scales, so the
    fix-ups go before quantisation.
- **A1 inputs:** 1377 recorded teacher observations (`/scratch2/dima/vq_stairs_port/data/tea_obs.npz`).
  Check script: `scripts/check_ppo.py`. Board job `389dfb`.

| build | plan md5 | check_mismatches | max-abs | rel-L2 | min cos | A1 |
|---|---|---|---|---|---|---|
| fp32 | `ef26ed05` | 0 | 1.9e-6 | 2.4e-7 | 0.9999998 | **pass** |
| fp16 | `2ad82f48` | 0 | 2.5e-3 | 3.8e-4 | 0.9999995 | **pass** |
| int8_mixed | `f265aeba` | 0 | 6.9e-2 | 1.4e-2 | 0.99908 | int8 kinds exact; accuracy misses the low-precision bar, so it needs the closed-loop check (A3) before use |

- **Determinism:** the board output is byte-identical on X100 and A100 for every build. fp16 and int8 are also
  byte-identical to the host. fp32 differs from the host only in summation order (same max-abs).
- **Fallbacks:** no ops fell back to the reference (`ewise1` opcode 20 runs on the K3 path).

**A2, back to back** (ms per action, median (max), 2000 iterations):

| build | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| fp32 | 0.068 (0.23) | 0.056 (0.14) | 0.049 (0.17) | 0.054 (0.15) | 0.275 (0.38) | 0.077 (0.13) | 0.062 (0.12) | 0.057 (0.13) |
| fp16 | 0.062 (0.27) | 0.049 (0.14) | **0.040** (0.14) | 0.041 (0.15) | 0.101 (0.18) | 0.072 (0.13) | 0.068 (0.13) | 0.068 (0.12) |
| int8_mixed | 0.050 (0.09) | 0.044 (0.14) | 0.039 (0.15) | **0.037** (0.16) | 0.070 (0.16) | 0.060 (0.11) | 0.054 (0.12) | 0.052 (0.15) |

**A2, at 50 Hz** (response ms, median / p99 (max), 250 jobs; 0 misses in every cell):

| build | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| fp32 | 0.13 / 0.23 (0.29) | 0.12 / 0.15 (0.24) | 0.11 / 0.14 (0.20) | 0.12 / 0.56 (1.48) | 0.19 / 0.20 (0.21) | 0.16 / 0.17 (0.21) | 0.16 / 0.17 (0.23) | 0.14 / 0.15 (0.21) |
| fp16 | 0.13 / 0.18 (1.82) | 0.11 / 0.12 (0.22) | 0.11 / 0.13 (0.19) | 0.11 / 3.72 (6.23) | 0.16 / 0.17 (0.23) | 0.15 / 0.15 (0.25) | 0.14 / 0.15 (0.21) | 0.14 / 0.15 (0.18) |
| int8_mixed | 0.12 / 0.18 (0.18) | 0.11 / 0.12 (0.18) | 0.11 / 0.13 (0.17) | 0.10 / 2.79 (2.90) | 0.14 / 0.15 (0.17) | 0.13 / 0.15 (0.20) | 0.13 / 0.14 (0.20) | 0.13 / 0.14 (0.22) |

At rate, about 0.06 ms of each response is the release lag of the periodic driver (`start_lag_ms_med`); execution
alone is the back-to-back figure.

**Notes:**
- The teacher is tiny (0.6 M MACs): every cell is well under 0.3 ms median, and 2-4 X100 cores are the sweet spot.
- 8 X100 cores give long p99 tails at rate (up to 6 ms). This is most likely interference from other activity on the
  shared X100 cluster, not the kernels: the back-to-back max stays at 0.15 ms. So use <= 4 X100 cores, or the A100
  cluster, whose p99 stays within 0.01 ms of the median.
- One A100 core in fp32 is slow (0.275 ms median, min 0.098): the A100 kernels are tuned for wide teams. The fp16 and
  int8 builds don't show it.
- For comparison, VENTUNO measured 0.03 ms on the NPU, 0.02 ms fp16 on one A78C and 0.37 ms fp32 NEON.

**Choice (left open, as decided):** fp16 matches the reference within the bar and is the fastest passing build
(0.040 ms on 4 X100 cores). int8_mixed is only about 8% faster and needs A3.

## 1b. Perceptive stairs student (dg5 ft3, 2-step DDPM)

- **Model:** `models/dlm_student.py` on `dlm_stairs_dg5_ft3.pt`: the DiffuseLoco transformer denoiser (6 decoder layers,
  width 256) with the height-scan conditioning.
  - Two edits, both inert for the forest student:
    - `Do` comes from the checkpoint (`cond_obs_emb.in_features + 3`); here it is 232.
    - The sampler's timesteps come from `MB_DLM_TS` (`1,0` here; default: the checkpoint's own). A `hist` [N, 8, Do]
      npz (`stu_windows.npz`) is accepted as the window source.
  - **Forest guard:** the forest int8 re-extract (graph, weights, io) is byte-identical to the one before the edit.
- **Recipe:**
  - int8_mixed: `extract_graph --quant int8` (policy `{base: linear, alpha: 0.5, keep_fp32: [head]}`) -> `pack_ir`.
    65 int8 linears, calibrated on 80 denoiser inputs (40 windows x 2 steps). Denoiser cosine vs fp32: 0.999981.
  - fp16: `extract_graph --quant fp32` -> `f16_ir fused` -> `f16` -> `pack_ir`. 183 fp16 ops, no fp32 islands. Denoiser
    cosine vs fp32: 0.9999998.
  - No ELU in this graph, so no `ir_fixups`.
- **DDPM inputs:** `scripts/make_ddpm.py`, 64 held-out windows of `stu_windows.npz`, timesteps [1, 0].
  - The glue rows (`sched_2.bin`) equal the VENTUNO export's `_sched.bin`.
  - The reference is the fp32 release module on the same x_T and noise. `scripts/err.py` gives the action error at chunk
    index 8.
- Board job `04f322`.

**A1:** action error at chunk index 8 vs the fp32 student, in action units (|action| <= 4.4); 64 windows.

| build | plan md5 | check_mismatches | idx8 max-err median | p95 | max |
|---|---|---|---|---|---|
| int8_mixed | `d61e12df` | 0 | 0.071 | 0.117 | 0.160 |
| fp16 | `7a130e09` | 0 | **0.0065** | 0.012 | 0.015 |

- For scale, the forest int8 student (5 steps) on its own windows: median 0.047, max 0.147.
- **fp16** is about 10x closer to fp32 than int8.
- **Determinism:**
  - X100 and A100 differ in the last bits (different kernels); host and board differ the same way (A1 is against fp32
    PyTorch).
  - `--ddpm-hoist 1` and `0` are byte-identical on each cluster, for both builds.
- **Fallbacks:**
  - int8: 2 `catn` ops on the reference path (as in the forest student).
  - fp16: none. Every op is impl 5, or impl 3 for the attention.
- **Bug found and fixed (`interp/backends/ref/kern_ref.c`):**
  - On the reference path, the fp16 wrapper gave each fp16 output a fresh fp32 buffer it never filled from the tensor.
    When `--ddpm-hoist` shortened an op to its variant rows, the other rows came back as junk.
  - Host fp16 at hoist 1 had an idx8 error of 7.7; after the fix, hoist 1 is byte-identical to hoist 0.
  - The board's fp16 plan does not use this path; the forest loco host run is unchanged byte for byte.

**A2, back to back** (ms per action = 2 denoiser steps, 64 windows x 3):

| build | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| int8_mixed | 8.19 | 4.79 | 3.34 | **2.19** | 9.04 | 5.42 | 3.59 | 2.70 |
| fp16 | 18.86 | 10.21 | 5.93 | **3.67** | 23.46 | 12.50 | 7.01 | 4.52 |

**A2, at 50 Hz** (response ms, median / p99 (max), 250 actions; misses):

| build | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| int8_mixed | 8.2 / 8.5 (8.5) | 4.8 / 5.2 (5.3) | 3.4 / 3.7 (3.9) | 2.3 / 6.5 (14.6) | 9.2 / 9.3 (9.3) | 5.6 / 5.7 (5.8) | 3.6 / 3.8 (3.9) | 2.8 / 2.9 (2.9) |
| fp16 | 18.9 / 19.1 (19.2) | 10.3 / 10.7 (11.0) | 6.0 / 6.6 (18.6) | 3.8 / 10.1 (24.2), **1 miss** | 457 / 878, **250 misses** | 12.6 / 12.8 (12.8) | 7.1 / 7.2 (7.4) | 4.6 / 4.7 (4.8) |

**Notes:**
- Every int8 cell meets 50 Hz.
- fp16 on one A100 core cannot keep up: 23.5 ms of work every 20 ms.
- As with the teacher, 8 X100 cores have long tails at rate (cluster interference), while the A100 cluster stays
  tight.
- For comparison, VENTUNO measured 0.68 ms/action on the NPU and 3.3 ms on 4 A78C (NEON). Here: 3.3 ms int8 on 4 X100
  cores, 2.2 ms on 8.

**Choice (left open, as decided):**
- int8_mixed is 1.7x faster.
- fp16 is about 10x more accurate and runs fully on the K3 fp16 kernels. At 50 Hz it is comfortable on 4-8 A100 cores
  (4.6-7.1 ms, p99 within 0.2 ms).
- Both need the closed-loop check (A3): 2 steps instead of the forest's 5, plus a new conditioning.


## 1c. Blind ft_T3 student (the Isaac runner's `$FT3`, 2-step DDPM on T=3)

- **Model:** `models/dlm_student.py` on `/scratch2/dima/dlm_fewstep/weights/ft_T3.pt`, policies from
  `diffloco_steer/code` (env `/scratch2/sam/rockydata/ft3_env.sh`, `MB_DLM_TS=1,0`). Do = 45 (blind).
  - The checkpoint carries its own T=3 cosine scheduler, so `make_ddpm.py`'s rows (prev = t - Tn//S) equal
    `fs.glue_rows("T=3,m=ddpm,ts=1.0")` (deviation 0) and `sched.step` equals the fs sampler's update (0).
  - Re-stated denoiser vs the release module: max |eps diff| 7.2e-7.
- **Data:** 8187 observation windows from the runner itself (`isaac_hybrid.py --dump_student`, hfgrid
  stairs / rough / rubble x 3 seeds, the blind student alone; `hil/walker/stu/ft3_hist.npz`). That run stalls on stairs and
  rubble at x = 0.33 m (as the earlier student-only cells) and falls on rough, so the windows are standing / pushing plus
  some walking.
- **Recipe:** as 1b. int8_mixed: 65 int8 linears, 80 calibration inputs, denoiser cosine 0.999980. fp16: 183 fp16 ops,
  no fp32 islands, cosine 0.9999999.
- Board job `dfaf92`.

**A1** (idx8 action error vs the fp32 student, 64 held-out windows; host = `mb-interp_host`):

| build | host median / max | X100 median / max | A100 median / max | check_mismatches |
|---|---|---|---|---|
| int8_mixed | 0.071 / 0.219 | 0.069 / 0.215 | 0.067 / 0.215 | 0 |
| fp16 | 0.0056 / 0.013 | **0.0051 / 0.013** | **0.0047 / 0.021** | 0 |

`--ddpm-hoist 1` and `0` are byte-identical everywhere.

**A2, back to back** (ms per action):

| build | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| int8_mixed | 8.17 | 4.78 | 3.35 | 2.17 | 9.01 | 5.46 | 3.56 | 2.67 |
| fp16 | 18.86 | 10.20 | 5.93 | 3.69 | 23.44 | 12.45 | 7.03 | **4.54** |

**A2, at 50 Hz** (response median / p99 (max), 250 actions):

| build | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| int8_mixed | 8.2 / 8.5 (8.6) | 4.8 / 5.2 (5.4) | 3.4 / 3.7 (3.9) | 2.2 / 5.7 (12.6) | 9.2 / 9.3 (9.4) | 5.6 / 5.7 (5.8) | 3.7 / 3.8 (3.9) | 2.8 / 2.9 (2.9) |
| fp16 | 18.9 / 32.3, **14 misses** | 10.3 / 10.6 (10.7) | 6.0 / 6.3 (6.4) | 3.8 / 15.6 (23.3), **1 miss** | 455 / 872, **250 misses** | 12.5 / 12.8 (12.9) | 7.1 / 7.3 (7.3) | **4.6 / 4.7 (4.8)** |

- Same cost as 1b (same graph); the walker tables' 4.6 ms student entry on 8 A100 is the measured fp16 time.
- **Used in the walker:** fp16 on 8 A100 cores, one table entry per tick, as the live wire model `stu`
  (XPU-RT `mk_k3loco.py --stu ft3`; the host sends cond | x_T | noise, the board returns the chunk).

## 3a. DINOv2-S/14 traversability (fp16)

- **Model:** `models/dinov2_trav.py`, an unchanged copy of `acb68f87`. It is DINOv2 ViT-S/14 patch features plus a
  per-patch MLP head (three 1x1 convs) giving `trav` [1, 1, H/14, W/14] and `feat` [1, 384, H/14, W/14].
  - The backbone is the local `facebook/dinov2-small` snapshot.
  - **The head is the fixed-seed initialisation (untrained), as decided.** Timing and op coverage don't depend on its
    weights; trained weights can be repacked later.
- **Recipe:** `extract_graph --quant fp32` -> `f16_ir fused` -> `f16_ir f16` -> `pack_ir`, at three resolutions.
  - Op counts match Dima's `loco_vision/ir/dt_*/f16` exactly: linear 72, sdpa 12, layer_norm 25, ...
  - Plan md5s: 168x224 `8aef6ecd`, 224x308 `d53a135e`, 252x448 `7896cfa5`.
- **A1 inputs:** the 65 frames of `forest_val64`, against fp32 PyTorch. Check script: `scripts/check_dtrav.py`. Board
  jobs `5a5312` (sweep) and `e330fb` (attention modes).

**A1** (min cosine over frames / rel-L2; check_mismatches 0 everywhere):

| run | trav | feat |
|---|---|---|
| host, reference kernels (8 frames, all 3 sizes) | 0.9999998 / 5e-4 | 0.999993 / 3.5e-3 |
| board, `--attn 1` or no fused attention (168x224, X100 8) | 0.9999997 / 5.8e-4 | **0.999989 / 3.6e-3** |
| board, `--attn 6` (all 3 sizes, both clusters) | 0.999997 / 1.8e-3 | 0.99989-0.99991 / 1.1-1.2e-2 |

- **Finding:** the `--attn 6` fused-attention kernel costs about 3.4x the feat error of the other attention paths.
  The error is spread evenly over frames and channels. It misses the 0.9999 cosine bar in 3 of 6 cells.
  - With `--attn 1` the board matches the host reference.
  - The deployment flags borrowed from CLIPSeg/DA2 (`--pool 1 --attn 6`) should be `--pool 1 --attn 1` for this
    model, unless the downstream head tolerates 1% feature error.

**A2, back to back** with `--pool 1 --attn 6` (ms per frame, median; the max is within 1-20 ms of it):

| size | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| 168x224 | 283 | 151 | 81 | **43** | 396 | 203 | 109 | 59 |
| 224x308 | 528 | 279 | 149 | **79** | 737 | 374 | 197 | 104 |
| 252x448 | 894 | 468 | 252 | **133** | 1218 | 620 | 325 | 169 |

**With the accurate `--pool 1 --attn 1`, 8 cores:**

| size | X100 | A100 |
|---|---|---|
| 168x224 | 46 | 67 |
| 224x308 | 98 | 129 |
| 252x448 | 181 | 244 |

**Notes:**
- Scaling is near-linear to 8 cores on both clusters.
- X100 is 1.3-1.4x faster than A100 on this fp16 model: the A100's VLEN 1024 doesn't pay off for these GEMM shapes in
  fp16.
- At 168x224 the accurate path costs only 7% (46 vs 43 ms). At 252x448 it costs 36% (181 vs 133 ms).
- For scale: the DA2 forest model (with its DPT head) was ~400-570 ms at 252x448.

**Choice (for Dima):**
- Resolution vs rate: at 10 Hz, 168x224 fits on 4-8 X100 cores with either attention mode; 224x308 needs 8 X100
  cores.
- The attention mode (accuracy vs up to 36% speed at 252x448).
- The trained head.

## 2. gmpc sampling MPC on the K3 CPU (XPU-RT `runtime/gpu_mpc`)

**Code:** XPU-RT `k3-rocky`, commits `9d9a5f35` (copy of `9e212c76`), `d3162b68` (K3 build) and `bcf0d603`
(placement).
- **Build:** `make k3 CROSS=...` gives a static riscv64 `gmpc_bench_cpu` (rv64gcv_zfh_zvfh). The generic 4-lane
  GCC-vector path (`GMPC_VEC`) is unchanged.
- **Compiler bug:** SpacemiT GCC 14.3 at -O1 and up compiles `(VI)(-x) & mask` to a masked *integer* negate. The
  model's and/or `VSEL` therefore broke `VABS` and every select of a negated value: the first build had a reward error
  of 391% after a single iteration. `VSEL` is now an XOR select on RISC-V. Found with qemu against the replica, before
  any timing was trusted.
- **Phase B:**
  - `VFLOOR` without the per-lane `floorf` libm call (bit-exact, tested on 8e7 values).
  - The clamped height-map index floors are now truncation, and the build uses `-fno-math-errno`.
  - Output is byte-identical to the libm-floor build (`-DGMPC_LIBM_FLOOR`, the phase-A baseline). It is **1.7x
    faster**: c1 on 1 X100 core 317 -> 183 ms, on 8 cores 44.5 -> 26.0 ms; c5 on 1 X100 core 2492 -> 1439 ms.
- **Placement:** `GMPC_CPU_PIN` and `--pin` now place each thread itself (`runtime/k3_place.h`, see 3b). Before
  this, the "A100" runs silently stayed on the X100.

**Configs:** `--hn 5 --nsub 2`, with v4 `GMPC_P` = `17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31..36=jrange`.
`GMPC_CPU_SPIN_US=50`.
- c1 = v4m3 N256 H25 nd4 (main)
- c2 = N256 H25 nd2
- c3 = N512 H25 nd4
- c4 = M1 N512 H16 nd2
- c5 = M2 N2048 H25 nd4

The bench's `GMPC model=...` line prints the CLI defaults (`costv1=0 ...`); the `GMPC_P` values are applied after it.

**A1:** `check_plan.py make --gp GMPC_P` -> board `gmpc_bench_cpu --in/--out` -> `check_plan.py cmp --prec 32`
(fp32 scalar replica). Flat terrain.

| config | K3 nodes max-abs | x86 build | K3 traj max-abs | x86 build | rank corr |
|---|---|---|---|---|---|
| k1 N256 H25 nd1 | 4.6e-6 | 2.5e-6 | 3.3e-5 | 8.4e-5 | 1.0 |
| k3 N512 H25 nd1 | 4.7e-5 | 1.3e-4 | 3.3e-5 | 8.4e-5 | 1.0 |
| k4 N512 H16 nd1 | 1.3e-5 | 9.2e-6 | 3.5e-5 | 3.9e-5 | 1.0 |
| k5 N2048 H25 nd1 | 1.5e-5 | 3.0e-5 | 3.3e-5 | 8.4e-5 | 1.0 |
| c1 | 1.0e-3 | 1.9e-4 | 2.3e-3 | 1.0e-3 | 1.0 |
| c2 | 4.8e-5 | 1.2e-5 | 8.4e-5 | 4.2e-5 | 1.0 |
| c3 | 2.2e-3 | 7.1e-3 | 0.10 | 0.30 | 1.0 |
| c4 | 1.8e-5 | 1.1e-5 | 2.8e-4 | 2.1e-4 | 1.0 |
| c5 | 1.4e-3 | 1.5e-3 | 6.0e-3 | 3.8e-3 | 1.0 |

- **Reading:** one DIAL iteration (k*) isolates the rollout kernel. It is within the 2e-5 bar except at N512, where
  the x86 build misses it too.
- Over 2-4 iterations the softmax update amplifies last-bit differences: FMA contraction on the K3, none in the fp32
  replica. Both builds drift by the same order and keep the sample ranking (rank corr 1.0).
- On rough terrain (c1r) the drift is large even on x86 (traj 6.0, rank 0.68; K3 2.5 / 0.94). That is chaos in the
  contact rollouts, not a port error, so the bar uses flat terrain.
- **Determinism:** output is byte-identical across 1 and 8 threads, X100 and A100, and repeated runs (40 / 40
  repeats).

**A2, back to back** (ms per plan, median of 20; all 8 cells on each cluster pinned; jobs `66d846` X100, `88361e`
A100):

| config | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| c1 N256 H25 nd4 | 183 | 93 | 48 | **26.0** | 710 | 363 | 188 | 101 |
| c2 N256 H25 nd2 | 92 | 47 | 25 | **13.3** | 356 | 182 | 95 | 51 |
| c3 N512 H25 nd4 | 361 | 183 | 94 | **48.6** | 1409 | 713 | 364 | 189 |
| c4 N512 H16 nd2 | 118 | 60 | 31 | **16.3** | 455 | 231 | 119 | 62 |
| c5 N2048 H25 nd4 | 1439 | 721 | 363 | **183** | 5603 | 2819 | 1417 | 716 |

**At a 20 ms period** (50 plans; plan time median / p99 on 8 X100 cores):
- c2: 13.3 / 18.3 ms (fits)
- c4: 16.3 / 21.2 ms (p99 over)
- c1: 25.9 / 34.7 ms, c3: 48.6 ms, c5: 183 ms (all overrun)

Every A100 cell overruns.

**Notes:**
- Scaling is linear to 8 cores. The X100 is **3.9x faster than the A100** per core on this code: branchy, scalar-heavy
  rollouts on 4-wide vectors. The MPC belongs on the X100.
- **For Dima:**
  - Only c2 (and c4, marginally) meets 20 ms, and it takes all 8 X100 cores. The main config c1 needs ~26 ms.
  - Options:
    - A slower MPC rate (c1 at 40 ms on 8 X100, or at ~50 ms on 4).
    - Fewer samples or iterations.
    - The next optimisation: 8-lane vectors for the X100's VLEN 256. That means refactoring the hard-coded 4-sample
      groups in `gmpc_cpu.c` (`l < 4`, `4 * i`, `(N + 4) / 4`).

## 3b. Elevation map on the K3 CPU (XPU-RT `runtime/emap`)

**Code:** XPU-RT `k3-rocky`, commits `7048a6f8` (copy of `9e212c76`), `2e24722d` (K3 build plus RVV) and `bcf0d603`
(placement).
- **Build:** `make k3 CROSS=...`, static, `-ffp-contract=off`.
- **Phase A:** the scalar `row_points` (`K3DEF=-DEMAP_SCALAR`).
- **Phase B:** an RVV 1.0 `row_points`, the NEON block op for op (separate mul/add, true divide, RNE convert),
  VL = the whole row.
- **A100 placement:**
  - The K3 lets a thread onto CPUs 8-15 only after it writes its own TID to `/proc/set_ai_thread`, which
    `GOMP_CPU_AFFINITY`, `taskset` and pthread affinity cannot do (EINVAL; libgomp failed to create its threads).
  - `runtime/k3_place.h` ports ModelBlaster's `mb_placement` from k3-bringup. With `EMAP_CPUS=c0,..` the bench body
    thread places itself on c0, and the OpenMP threads place themselves in a placement-only region at open.
  - Every update re-checks each thread's CPU: 0 misses in all 79 placed runs.
- **Data:** VENTUNO `vq_newcomp/emap_data` frames (106x60, 212x120, 424x240) x configs {61, 101 @ 4 cm; 64, 128 @
  2 cm}. `OMP_WAIT_POLICY=passive`.

**A1:** `emap_check.py` vs `emap_ref`, all 12 configs.
- On both clusters (X100 4 threads, A100 8 threads): `centre_mismatch` 0, `valid_disagree` 0, `cost_frac_diff` 0.
- `h_maxabs` is equal to the VENTUNO NEON dumps' own values in every config: 6e-8 to 4.6e-6, and 6.1e-4 at
  212x120/128.
- The RVV `row_points` is byte-identical to the scalar one, on the board and under qemu at VLEN 256 and 1024.

**A2, back to back** (ms per update, p50 over 5 passes of the recorded sequence; jobs `4d8e43` X100, `88361e` A100):

| image / map | X100 1 | X100 2 | X100 4 | X100 8 | A100 1 | A100 2 | A100 4 | A100 8 |
|---|---|---|---|---|---|---|---|---|
| 106x60 / 61 4 cm | 0.53 | 0.38 | **0.30** | 0.40 | 1.23 | 0.87 | 0.70 | 0.89 |
| 106x60 / 101 4 cm | 1.28 | 0.78 | **0.56** | 0.56 | 3.10 | 1.86 | 1.38 | 1.37 |
| 106x60 / 64 2 cm | 0.72 | 0.48 | **0.37** | 0.53 | 1.59 | 1.07 | 0.85 | 1.07 |
| 106x60 / 128 2 cm | 2.56 | 1.50 | **0.99** | 1.22 | 5.84 | 3.31 | 2.23 | 2.43 |
| 212x120 / 61 4 cm | 0.77 | 0.51 | **0.38** | 0.44 | 1.65 | 1.11 | 0.83 | 0.94 |
| 212x120 / 101 4 cm | 1.50 | 0.91 | 0.62 | **0.59** | 3.50 | 2.09 | 1.47 | 1.44 |
| 212x120 / 64 2 cm | 0.94 | 0.61 | **0.44** | 0.56 | 1.95 | 1.32 | 0.98 | 1.13 |
| 212x120 / 128 2 cm | 2.62 | 1.58 | **1.04** | 1.24 | 6.12 | 3.51 | 2.32 | 2.49 |
| 424x240 / 61 4 cm | 1.72 | 1.02 | 0.65 | **0.58** | 3.36 | 2.10 | 1.33 | 1.20 |
| 424x240 / 101 4 cm | 2.47 | 1.42 | 0.88 | **0.73** | 5.29 | 3.05 | 1.94 | 1.75 |
| 424x240 / 64 2 cm | 1.83 | 1.12 | **0.70** | 0.70 | 3.43 | 2.24 | 1.47 | 1.39 |
| 424x240 / 128 2 cm | 3.53 | 2.07 | **1.29** | 1.37 | 7.79 | 4.46 | 2.79 | 2.78 |

**At 10 Hz** (100 updates released every 100 ms, p50 / p99): all three VENTUNO rate configs stay far below the period
on either cluster.
- X100: 106x60/61 0.33 / 0.55 ms at 4 threads; 212x120/101 0.61 / 2.9 ms at 8 threads; 424x240/128 1.31 / 1.46 ms
  at 4 threads.
- A100: 0.71-2.77 ms p50 at 4 threads.

**RVV vs scalar `row_points`** (1 thread):

| config | X100 | A100 |
|---|---|---|
| 106x60/61 | 1.8x | 1.5x |
| 212x120/101 | 2.1x | 1.8x |
| 424x240/128 | 2.9x | 2.4x |

The RVV `row_points` gives 1.8-2.9x end to end.

**Notes:**
- emap is cheap on the K3: about 1 ms or less on 4 X100 cores in every config.
- 8 X100 threads are no better than 4, and have tails (cluster interference, as in 1a/1b).
- The A100 is 2-2.3x slower than the X100.
- Recommendation: 4 X100 threads.
