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
