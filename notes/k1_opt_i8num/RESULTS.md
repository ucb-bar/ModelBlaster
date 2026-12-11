# k1-envelope track D: opt-in int8 numerics on the K1 IME (2026-12-03, PRELIMINARY)

All variants are opt-in int8_mixed policy JSONs (no model default changed), built as mixed plans (int8 linears on the
IME, fp16 storage elsewhere; DA-V2 also NHWC). Board: K1 cluster 0 (harts 0-3), plan interpreter k3ir_k3 a077f2fb,
--check 0 mismatches on every plan. Latency = back-to-back median, ms at 1 / 2 / 4 harts.

## DA-V2 Metric-Outdoor-Small (ViPlanner depth)
Plan error = ViPlanner waypoint error (cm) vs the fp32 rung at the same size on EVAL-X3 (64 frames, REF seg), host f16
walk of the built IR (the runtime's numerics model). For scale: noise floor 8.5 cm; DA-V2 154 vs 252 rung 13.5 cm.

| variant | policy (calibration) | depth rel-L2 vs fp32 mean / max | plan err mean / p95 / max cm | K1 154x266 ms | K1 252x448 ms |
|---|---|---|---|---|---|
| fp16 (VENTUNO numerics, default) | - | 0.0016 / 0.0055 | 0.15 / 0.3 / 4.8 | 1727 / 1034 / 556 | 6506 / 3417 / 1893 |
| old opt-in i8 (parent) | alpha 0.5, all 103 linears int8 (8 PIL-resized x3 frames) | 0.0166 / 0.065 | 0.77 / 2.5 / 6.2 | 548 / 341 / 199 | 2296 / 1469 / 878 |
| d1 | same policy, 32 EVAL-X3 records (pipeline preprocessing) | 0.0147 / 0.082 | 1.11 / 3.2 / 29.3 (1 frame > 25) | 549 / 342 / 200 | 2387 / 1431 / 870 |
| d2 | d1 + the 12 ViT mlp.fc2 fp16 | 0.0117 / 0.059 | 0.57 / 2.0 / 7.5 | 802 / 454 / 253 | 3036 / 1741 / 1004 |

Board outputs (64 EVAL-X3 records, 154x266, fetched in 128 KB chunks): d1 depth rel-L2 0.0147, plan 0.93 / 3.6 / 19.8 cm;
d2 0.0121, plan 0.76 / 2.5 / 16.9 cm (no frame > 25 cm). Board vs host walk of the same IR: rel-L2 1.2-3 % (fp16 kernel
summation order + per-row int8 requant flips), so the board figures are the ones to quote. Plans (plan / wblob md5):
da2s_d1 203067a9 / db72fa08, da2s_d2 c40013b5 / 2480cd6c, da2_d1 2b354560 / ee00a727, da2_d2 1d562c9d / 9dbfac1e.

## CLIPSeg@160 p4 (segmentation of R2 / R5, grounding)
No int8 recipe existed. SmoothQuant on the FiLM-conditioned decoder breaks it (alpha 0.5 everywhere: class agreement 0.64);
alpha 0 on the decoder fixes it. Class agreement vs the fp32 argmax at 360x640; plan error with REF depth.

| variant | policy (calibration: 32 EVAL-X3 records) | class agreement | plan err mean / p95 / max cm | K1 ms |
|---|---|---|---|---|
| fp16 (default) | - | 0.998 (VENTUNO board) | - | 1507 / 961 / 589 |
| v50d0 (board outputs) | alpha 0.5 vision, alpha_by decoder 0, all 135 linears int8 | 0.976 | 0.57 / 1.5 / 11.7 | 556 / 332 / 221 |
| a0 (host) | alpha 0 everywhere | 0.960 | 0.98 / - / 19.6 | - |
For scale: CLIPSeg@160 vs @352 moves the plan 4.6 cm (vq-light-percep). Plan bdd8aaa4 / da989e16.

## DiffuseLoco students (2 passes, per action)
Host replay of the ddpm loop matches the board (old int8 2.04e-2 host vs 2.06e-2 board). Calibration: denoiser inputs of
windows 0..31; error: per-window rel-L2 of the action vs host fp32 over 64 windows (board, --check 0). Bar: rel-L2 <= 1e-3
or cos >= 0.9999.

| variant | policy | blind ft3 rel-L2 med / max, cos min | perceptive dg5ft3 rel-L2 med / max, cos min | K1 ms 1 / 2 / 4 harts |
|---|---|---|---|---|
| fp16 (default) | - | 1.54e-3 / 1.79e-3, 0.999998 | 1.97e-3 / 2.72e-3, 0.999996 | 48.0 / 32.2 / 20.0 |
| old opt-in i8 | alpha 0.5, head fp16 (smoke calibration) | 2.06e-2 / 2.43e-2, 0.9997 | - | 22.3 / 16.5 / 12.5 |
| c1 | alpha 0.75, head + input_emb fp16 | 1.30e-2 / 1.55e-2, 0.99988 | 1.45e-2 / 2.33e-2, 0.99975 | 22.2 / 16.4 / 12.3 |
| c2 | c1 + FFN linear1 fp16 | 6.68e-3 / 8.4e-3, 0.999965 | 1.02e-2 / 2.16e-2, 0.99978 | 27.8 / 19.5 / 13.8 |
| c3 | c2 + cond_obs_emb + encoder MLP fp16 | 6.06e-3 / 7.73e-3, 0.999972 | 6.60e-3 / 1.25e-2, 0.999922 | 30.1 / 20.8 / 14.2 (dg5 30.2 / 21.2 / 14.5) |
The error is spread over all 65 linears (no layer group dominates); for scale, 2-pass vs 5-pass on the host differs by 3e-2.
Plans: ft3 c1 525b8c46, c2 967dc1f6, c3 3a70a4ab; dg5 c1 8069a08e, c2 f8a01983, c3 6c9edfca.

## DINOv2-S support net (supf_s_224x308): no usable int8 variant
16 recorded frames (calibration 8). Best (alpha 0.5, mlp.fc2 fp16): support height mean 1.6 mm, max 9.2 cm, traversability
max |err| 0.19 (fp16 board: 0.19 mm / 2.1 cm). All-int8 variants: max 12-22 cm, traversability up to 0.67. Not built for
the board. Needs a larger recorded set and per-block sensitivity before any int8 attempt.
