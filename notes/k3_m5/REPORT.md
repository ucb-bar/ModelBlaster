# K3 kernel round m5 (k3-kern-m5): --dc 16 adoption, static per-tensor int8 path (Q481), k3ir_m5 — PRELIMINARY

Provisional until Dima reviews. Approvals: Q453 / Q475 (dc16 adoption + kernel round), Q481 (static int8 scope addition).
Code: ModelBlaster branch k3-kern-m5 (local worktree /scratch2/dima/k3_m5/modelblaster, not pushed), on k3-dconv e817c98c:
a4d5fe71, 387aba54 (this round), 21756083 / 4aa203d1 / 42c39164 (the coordinator's walker commits d31ce30d / 82e6b46c /
e2832c14 cherry-picked), 6399b9c9 (walker reconciliation). Notes, scripts, microbenchmarks: notes/k3_m5/ (exhaustion_log.md).

## Build: k3ir_m5 (md5 dc08f5e3), board /root/dima_k3_m5/bin/k3ir_m5, local board/up/bin/k3ir_m5; md5 list md5_m5.txt
- **Default int8 path byte-identical to k3ir_m4** at every A37 plan width (+ X8 / A8): 71 / 71 identity runs SAME
  (17 family networks, loco, vipl, da2; gates gm5f_g1..g3), --check 0 mismatches in all 40 runs. clip / svla not re-gated
  (no kernel they use changed; the struct change is two pointer-size fields).
- **dc16 (W8A16, opt-in, A100 only):** walker syntax is the coordinator's A43a 'dc NAME 16' + MMTABLE 3 IMPL 1. Kernel
  additions: producer-side plane writes (--dc-pw, default on; byte-identical: CMPV SAME + --dc-check 0 board and Spike).
  Fix kept from this round: dc-skipped ops open no chain in the walker's cut safety (by code reading, without it the dc copy
  marks every unit after the first direct conv unsafe, so a multi-group dc table is refused); board: 6-group MMTABLE 3
  yolov8_nano_sh dc16 table runs, dump = `run --dc 16`.
- **static int8 (s8, opt-in, both kinds, separate plans plans_s8/<net>/s8):** s8_pack.py lowers the A21 static int8 IRs
  (K1 / FireSim builds: 32-sample A8 bank, per-channel weights) to new kinds; kernels kern_s8.c (IME direct conv with
  sliding vmadot, int32 from the bias, fixed-point requantize, A100 table lookups by vrgather). Host k3ir reference = io.npz
  golden on all 5 YOLO rungs; board --check 0 and golden SAME at A1 / A8 / X1 / X8; walker dumps = golden (X8, A8, X1 and a
  job split X100 -> A100). Plan contract as the K1 / FireSim static builds: int8 NCHW input (host quantises the image, scale
  1/127, round half even), int8 NCHW head outputs (host dequantises).

## A17
| candidate | yolov8_nano | _sc | _se | _sf | _sh | DroNet rungs | FastDepth |
|---|---|---|---|---|---|---|---|
| dc16 | pass (Q453) | pass | pass | pass | pass | pass (Q453) | no A17 evidence: not a candidate |
| s8 (k3ir reference on 500 COCO images = board bit-exact) | 16.05 / bar 15.98 PASS | 11.91 / 11.52 PASS | 19.50 / 19.92 FAIL | 22.89 / 23.37 FAIL | 30.55 / 30.63 FAIL | not built | fails (A21 d1 0.7314) |
(acc/a17_s8_*.json; first 16 images also equal the A21 walker's outputs.) Failing networks keep their current path.

## Profiles (walker group profiles, 8 epochs warm 2, final-round groups; profile_raw_m5.json, groups_m5.json)
Models: default = the A37 model lines; `<net>_dc16` (A1-A8, 12 networks: 5 YOLO + 7 DroNet, same groups as the network);
`<net>_s8` (X/A 1-8, yolov8_nano 2 groups [0,48][48,88], _sc 1 group). Tables tabs_m5/, models files models_m5_*.txt,
traces prof_m5/, selection_m5.json (fastest A17-passing build per network and width), full table m5_profile_table.md.

Compact view (m5_summary.md; ms, group-profile sums; vendor = A7 EP fp16 on 8 A100 + X100 main thread):

| network | width | m4 ms | m5 best (build) ms | m5 / m4 | vendor EP fp16 (8 A100) ms | m5 / vendor |
|---|---|---|---|---|---|---|
| mlp_control | X8 | 0.012 | 0.011 (int8 default) | 0.92 | - | - |
| mlp_control | A2 | 0.025 | 0.025 (int8 default) | 1.00 | - | - |
| mlp_control | A8 | 0.026 | 0.026 (int8 default) | 1.00 | - | - |
| mlp_control_sa | X1 | 0.005 | 0.005 (int8 default) | 1.00 | - | - |
| mlp_control_sa | X2 | 0.006 | 0.006 (int8 default) | 1.00 | - | - |
| mlp_control_sa | X4 | 0.006 | 0.006 (int8 default) | 1.00 | - | - |
| mlp_control_sa | X8 | 0.007 | 0.006 (int8 default) | 0.86 | - | - |
| mlp_control_sa | A1 | 0.013 | 0.014 (int8 default) | 1.08 | - | - |
| mlp_control_sa | A2 | 0.014 | 0.013 (int8 default) | 0.93 | - | - |
| mlp_control_sa | A4 | 0.013 | 0.013 (int8 default) | 1.00 | - | - |
| mlp_control_sa | A8 | 0.014 | 0.013 (int8 default) | 0.93 | - | - |
| mlp_control_sd | X8 | 0.011 | 0.011 (int8 default) | 1.00 | - | - |
| mlp_control_sd | A2 | 0.025 | 0.025 (int8 default) | 1.00 | - | - |
| mlp_control_sd | A8 | 0.025 | 0.025 (int8 default) | 1.00 | - | - |
| mlp_control_sf | X8 | 0.031 | 0.03 (int8 default) | 0.97 | - | - |
| mlp_control_sf | A4 | 0.062 | 0.062 (int8 default) | 1.00 | - | - |
| mlp_control_sf | A8 | 0.061 | 0.06 (int8 default) | 0.98 | - | - |
| dronet | X8 | 0.388 | 0.393 (int8 default) | 1.01 | 0.436 | 0.90 |
| dronet | A8 | 0.777 | 0.516 (dc16) | 0.66 | 0.436 | 1.18 |
| dronet_sb | X8 | 0.158 | 0.156 (int8 default) | 0.99 | 0.284 | 0.55 |
| dronet_sb | A1 | 0.658 | 0.329 (dc16) | 0.50 | 0.284 | 1.16 |
| dronet_sb | A8 | 0.251 | 0.248 (int8 default) | 0.99 | 0.284 | 0.87 |
| dronet_sc | X4 | 0.214 | 0.213 (int8 default) | 1.00 | 0.282 | 0.76 |
| dronet_sc | X8 | 0.192 | 0.192 (int8 default) | 1.00 | 0.282 | 0.68 |
| dronet_sc | A2 | 0.665 | 0.396 (dc16) | 0.60 | 0.282 | 1.40 |
| dronet_sc | A8 | 0.346 | 0.309 (dc16) | 0.89 | 0.282 | 1.10 |
| dronet_sd | X4 | 0.313 | 0.314 (int8 default) | 1.00 | 0.35 | 0.90 |
| dronet_sd | X8 | 0.266 | 0.269 (int8 default) | 1.01 | 0.35 | 0.77 |
| dronet_sd | A8 | 0.505 | 0.361 (dc16) | 0.71 | 0.35 | 1.03 |
| dronet_se | X4 | 0.479 | 0.485 (int8 default) | 1.01 | 0.436 | 1.11 |
| dronet_se | X8 | 0.39 | 0.389 (int8 default) | 1.00 | 0.436 | 0.89 |
| dronet_se | A8 | 0.77 | 0.525 (dc16) | 0.68 | 0.436 | 1.20 |
| dronet_sf | X4 | 0.575 | 0.6 (int8 default) | 1.04 | 0.445 | 1.35 |
| dronet_sf | X8 | 0.436 | 0.435 (int8 default) | 1.00 | 0.445 | 0.98 |
| dronet_sf | A8 | 0.931 | 0.608 (dc16) | 0.65 | 0.445 | 1.37 |
| dronet_sg | X4 | 0.73 | 0.831 (int8 default) | 1.14 | 0.537 | 1.55 |
| dronet_sg | X8 | 0.56 | 0.561 (int8 default) | 1.00 | 0.537 | 1.04 |
| dronet_sg | A8 | 1.165 | 0.703 (dc16) | 0.60 | 0.537 | 1.31 |
| yolov8_nano | X8 | 3.281 | 1.65 (s8) | 0.50 | 2.444 | 0.68 |
| yolov8_nano | A8 | 4.157 | 2.087 (s8) | 0.50 | 2.444 | 0.85 |
| yolov8_nano_sc | X8 | 2.414 | 1.19 (s8) | 0.49 | 2.026 | 0.59 |
| yolov8_nano_sc | A8 | 3.04 | 1.654 (s8) | 0.54 | 2.026 | 0.82 |
| yolov8_nano_se | X8 | 4.265 | 4.242 (int8 default) | 0.99 | 2.672 | 1.59 |
| yolov8_nano_se | A8 | 5.24 | 3.334 (dc16) | 0.64 | 2.672 | 1.25 |
| yolov8_nano_sf | X8 | 5.517 | 5.519 (int8 default) | 1.00 | 3.057 | 1.81 |
| yolov8_nano_sf | A8 | 6.818 | 4.08 (dc16) | 0.60 | 3.057 | 1.33 |
| yolov8_nano_sh | X8 | 9.635 | 10.446 (int8 default) | 1.08 | 4.78 | 2.19 |
| yolov8_nano_sh | A8 | 12.705 | 7.322 (dc16) | 0.58 | 4.78 | 1.53 |
| fastdepth | X8 | 29.381 | 29.496 (int8 default) | 1.00 | - | - |
| fastdepth | A8 | 65.856 | 65.548 (int8 default) | 1.00 | - | - |

Readings: s8 halves yolov8_nano / _sc at both kinds and beats the vendor EP (X8 1.65 vs 2.44; _sc 1.19 vs 2.03). dc16
gives 0.58-0.66x of m4 on the A100 for the larger rungs and DroNet, but _se / _sf / _sh stay 1.25 / 1.33 / 1.53x the vendor
at their best width (A8). Default-path rows move only by board noise (same code, byte-identical); two rows moved more
(dronet_sg X4 +14 %, yolov8_nano_sh X8 +8 %): the coordinator's re-profile decides.

## Remaining gaps (evidence in notes/k3_m5/exhaustion_log.md)
- dc16 large rungs: the MAC loop is load-bound through the A100's cluster-shared vector-load path; the vendor stack uses
  per-thread TCM tiles (k3_hwchar: 335 vs 190-236 MAC/ns per core). TCM operands untried: no allocator / locking across the
  several k3ir processes of the ROS 2 arms.
- dc16 epilogue: fp32 silu ~1.9 ns / element on an A100 core; the A100's indexed loads (9.6 ns / byte, epi8b) rule out the
  65536-entry binary16 table; vector stores measured slower than the scalar copies (--dc-vst, off).
- s8 at one core: plane writes cost more than the input pass they replace (A1 nano 8.05 -> 8.36 ms); per-width choice untried.
- s8 for _se / _sf / _sh needs a calibration-policy step (percentile activation calibration, the A11 option; Q371) to pass
  A17: a [?] for Dima, not done.
