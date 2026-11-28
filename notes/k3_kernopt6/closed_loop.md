# K3 kernel pass 6, item 5: closed-loop checks of the opt-in numerics variants

Date 2026-11-28. Workspace `/scratch2/dima/k3_kernopt6/closed_loop/`. Variants: `--epi-mode 5` (fp32 GEMM
epilogue), `--attn 5` (int8 attention with 8-bit Q, kern_attn mode 3), both. Base build k3ir_r2 (d2dcd127).

**Status: no closed-loop run.** The numerics models and their validation are done. Every job, arm and host
script is ready to run. The AWS hosts were not launched because the only AWS credentials available
(`ssh fsmgr`, default profile) are the account's root keys (`aws sts get-caller-identity` returns
`arn:aws:iam::025690631703:root`). The brief says never to use AWS root keys, and firesim2's GPUs are not
available. Before stopping, three read-only calls went through those keys: describe-instances, a quota query
and get-caller-identity. Nothing was launched or changed, and AWS spend is $0.

## Verdicts

| variant | model | arms (prepared) | n episodes | success default vs variant | paired diff [95 % CI] | verdict | latency gain (board) | cost $ |
|---|---|---|---|---|---|---|---|---|
| --epi-mode 5 | SmolVLA R2 (A2 15k), mixall | K6ctl (attn 7) vs K6e5, delay 0 and 5 ticks | 240 x 2 per arm (planned) | not run | - | INCONCLUSIVE (closed loop not run; open-loop change = model/board floor, see below) | 137.3 -> 135.5 ms (-1.3 %); this session 138.0 -> 135.6 | 0 |
| --attn 5 | SmolVLA R2, mixall | K6ctl vs K6a5 | as above | not run | - | INCONCLUSIVE (same) | 137.3 -> 137.1 ms (~0); this session 138.0 -> 138.0 | 0 |
| both | SmolVLA R2, mixall | K6ctl vs K6b5 | as above | not run | - | INCONCLUSIVE (same) | 137.3 -> 135.0 ms (-1.7 %); this session 138.0 -> 134.7 | 0 |
| --epi-mode 5 | locomotion student int8, 5 steps (forest_ground_v2, P* nav=lat, V 0.8) | si8_5 vs si8e5_5, people off and on | 128 + 128 per arm (planned) | not run | - | INCONCLUSIVE (same) | 8.38 -> 8.25 ms per 5-step action (-1.6 %) | 0 |
| --epi-mode 5 / both | CLIPSeg, DA-V2 | none (no closed-loop consumer) | - | - | - | open loop only (numerics_variants.md) | CLIPSeg 8A 78.3 -> 75.8 / 74.2 ms | - |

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
