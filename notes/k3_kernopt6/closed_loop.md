# K3 kernel pass 6, item 5: closed-loop checks of the opt-in numerics variants

Date 2026-11-28. Workspace `/scratch2/dima/k3_kernopt6/closed_loop/`. Variants: `--epi-mode 5` (fp32 GEMM
epilogue), `--attn 5` (int8 attention with 8-bit Q, kern_attn mode 3), both. Base build k3ir_r2 (d2dcd127).

**Status (update 2026-11-28 evening): closed loop run.** Root-credential launch approved by Dima (Q205). g6e.12xlarge
had no capacity in any us-east-1 AZ for an hour (17:29-18:36Z, never launched), so the runs went to four g6e.4xlarge
hosts (one L40S each, same per-GPU parallelism): rb-k6-st1 / st2 (student people off / on, then SmolVLA K6a5 / K6b5),
rb-k6-sv1 / sv2 (SmolVLA K6ctl / K6e5). All four verified terminated; spend $45.15 (cap $80).

Changes from the prepared plan:
- SmolVLA ran on **D2 15,000 with the D2 mixall IRs** (`k3_fp16/work/svla/L5-8/mixall`, the build the board validation
  below used), not A2: the A2 IR tree (`/scratch/dima/smolvla_gate2_bulk/irs`) is no longer on disk. D2 has no L10 IRs,
  so the 13 held-out episodes with a 10-token instruction were dropped (227 of 240 per arm; job files `svla/jobs/held_K6*_d2.txt`).
- Student hosts needed `pip install ninja` for the fused CUDA twin (bit-equal to eager, faster).

Rule used (not pre-declared for SmolVLA; the student rule is k3_prec's): pass = paired CI contains 0 and its lower bound is
inside the +-0.07 noise floor; fail = CI below 0; otherwise inconclusive. Six SmolVLA comparisons (3 variants x 2 delays),
no multiplicity correction.

## Verdicts

| variant | model | paired diff vs default, all episodes [95 % CI] | subsets | verdict |
|---|---|---|---|---|
| --epi-mode 5 | student int8, people off (128 ep) | -0.008 [-0.023, +0.000] (0.961 vs 0.969) | - | PASS |
| --epi-mode 5 | student int8, people on (128 ep) | +0.023 [-0.008, +0.062] (0.961 vs 0.938) | - | PASS |
| --epi-mode 5 | SmolVLA D2, delay 0 (227 ep) | -0.053 [-0.117, +0.013] | single -0.008, decoy -0.103 [-0.196, -0.009] | INCONCLUSIVE |
| --epi-mode 5 | SmolVLA D2, delay 5 | -0.009 [-0.087, +0.065] | single +0.017, decoy -0.037 | (pass) |
| --attn 5 | SmolVLA D2, delay 0 | -0.026 [-0.084, +0.031] | single -0.017, decoy -0.037 | PASS (lower bound 0.014 past the floor) |
| --attn 5 | SmolVLA D2, delay 5 | -0.004 [-0.058, +0.052] | single +0.017, decoy -0.028 | PASS |
| both | SmolVLA D2, delay 0 | -0.075 [-0.134, -0.013] | single -0.033, decoy -0.121 [-0.206, -0.037] | FAIL |
| both | SmolVLA D2, delay 5 | +0.026 [-0.035, +0.089] | single +0.042, decoy +0.009 | (pass) |

Default K6ctl: 0.517 single / 0.449 decoy at delay 0; 0.358 / 0.336 at delay 5 (delay 5 vs 0: -0.137 [-0.205, -0.066]).
Reading: --attn 5 holds. The two builds with the fp32 epilogue lose decoy episodes at delay 0 (-0.10, -0.12: wrong-gate
and collision outcomes), not at delay 5, and not on single-gate episodes. That pattern is consistent with a real
epilogue effect on gate choice or with chance across six comparisons; a repeat of the delay-0 decoy episodes would
separate them. Tables: `closed_loop/results/k6cl/svla/tables.md`; student: `student/analyze_k6.py` on `runs_aws/rb-k6-st*`.

## Validation of the numerics models (done on garden TITAN RTX and the K3 board)

### fp32 epilogue emulation is bit-exact
`test/test_epi5.py` (`results/test_epi5_bitexact.json`) compares the code against a scalar C reference of
kern_opt.c block_epilogue mode 5, built with `gcc -ffp-contract=off`. The reference does sc = rs*ws, then
(float)acc*sc, then + bias, then addend + y, in that order. The test uses 524,288 elements, with half of the
|acc| values above 2^24, where the int32 -> fp32 conversion rounds.
- k3walk.py, k3twin eager and k3cuda fused kernel: 0 mismatched elements each (with and without addend).
- The default dequantisation differs from mode 5 on 147,765 of the elements, so the test does detect the mode.
- Student twin end to end (64 windows, 5 steps): the fused CUDA path is bit-equal to the eager path for epi 3
  and for epi 5 (`results/test_twin_e2e_epi.json`).

### SmolVLA (k3walk vs board, same inputs)
- Inputs: the 35 records of `obs_L6.bin` on D2 L6 mixall, with the board's temb rows.
- Board run: lock tag k6cl_sv1, held 59 s, k3ir_r2 binary, 8 A100.
- Two checks on the board output: the default output for obs 0 is byte-identical to the kernopt5 R2sv file,
  and two E5 runs gave byte-identical results.
- Files: `closed_loop/results/nv_svla_obs35.json`; board outputs in `closed_loop/board/out/`.

Distances are medians over 35 observations: relative L2 over the whole chunk, and in brackets the max error
over the first 10 actions x 4 dims in PILOT units.

| pair | board vs board | model vs model | model vs board, same config |
|---|---|---|---|
| E5 vs default | 0.076 (0.028) | 0.067 (0.022) | E5: 0.068 (0.022) |
| A5 vs default | 0.065 (0.021) | 0.067 (0.021) | A5: 0.056 (0.020) |
| B5 vs default | 0.075 (0.027) | 0.068 (0.022) | B5: 0.055 (0.019) |
| default | - | - | 0.058 (0.025) |
| attn 1 vs attn 7 (board, reference) | 0.059 (0.029) | - | - |

What the table shows:
- Each variant moves the output by about as much as an fp32 summation-order difference does. The same size of
  difference separates the model from the board on the same build.
- The model reproduces the variant-vs-default distances in distribution.
- The "SmolVLA actions rel L2 0.20" for --epi-mode 5 in numerics_variants.md comes from observation 0 alone.
  On that observation all variants other than the board's E5 lie within 0.014 of each other, and the board's
  E5 lies at 0.20 from all of them. Over 35 observations E5 is no different from A5, B5 or attn 1.

### Student (k3twin vs board, 64 windows, 5 steps, action index 8, max over dims, median over windows)

| | default (epi 3) | epi 5 |
|---|---|---|
| board vs fp32 | 0.0457 | 0.0474 |
| twin vs fp32 | 0.0487 | 0.0447 |
| twin vs board, same mode | 0.0577 | 0.0610 |
| variant vs default | board 0.0559, twin 0.0535 | |

The twin is faithful in distribution, as k3_prec found for the default build. The fp32 epilogue moves the
student about as far as two implementations of the same build differ from each other, and leaves its error vs
fp32 unchanged.

## Prepared runs (ready; need a non-root launch path or approval)
- SmolVLA host: g6e.12xlarge (4 L40S, about $10.5/h, estimated 3-3.5 h, about $35-40).
  - One K3-model server per GPU on the R2 mixall IRs: `svla/servers_k6.sh`, `k3_server.py --epi`.
  - Job files `svla/jobs/held_K6{ctl,e5,a5,b5}.txt`, each with the 240 held-out episodes at delay 0 and at
    delay 5 ticks, paired on the same seeds and episodes.
  - Runner `svla/run_gpu.sh <job> 4 <gpu>`; sync with `aws/sync_svla.sh` (A2 15k checkpoint, A2 mixall IRs,
    land/modelblaster PR8 tree).
  - Analysis: `analyze.py --pairs K6e5:K6ctl ...` then partb_table format; noise floor about +-0.07.
- Student host: g6e.4xlarge, k3_prec's harness.
  - Arms `student/arms/k6_t1.json` (si8_5, si8e5_5); jobs `student/jobs/k6_{off,on}.txt` (64 trails x 2 reps
    each).
  - Sync with `aws/sync_student.sh`; about 4-5 h per people setting, about $27 for both.
  - Pass rule as k3_prec: the paired CI contains 0 and its lower bound is >= -0.05.
  - Ceiling caveat: si8_5 is at 0.98 success in k3_prec, so this check can only detect losses.
- Launch / close: `aws/launch.sh` writes ledger rows to EXPERIMENT_BUDGET.md and riskybird_aws/LEDGER.md and
  sets up the guard and claim dir; `aws/close.sh` terminates and verifies.
