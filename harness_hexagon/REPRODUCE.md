# Reproducing the VENTUNO HTP numbers (ModelBlaster kernels vs QNN 2.52)

This branch (`ventuno-htp`) is the build that produced the round-6 paired session below (section 8; the round-5 table is kept after it): ModelBlaster's own Hexagon
v75 NPU kernels (`harness_hexagon/dsp`), the host runtime that walks a plan and dispatches it to the DSP
(`harness_hexagon/src`), the plan builders (`cnn/`, `fd/`, `q8/`, and `harness_k3ir/` for the K3-format transformer
plans), and the replication scripts (`bench/`). No QNN / QAIRT library is used in our path; QNN is only the reference.

The round-6 binary was built from `8da9bc58` (round 5 `db1e7ece` + the FastDepth pad-lane layout `8d692fad` + the per-op-range
hang fix `67cec00c`), merged into this branch. The round-5 binary was built from `db1e7ece`. `52ebea99` adds this file,
`bench/`, and makes the board runner scripts path-configurable (the defaults are the ones used for the measurements).

## 1. Board and software

| item | used for the numbers | where it comes from |
|---|---|---|
| board | Arduino VENTUNO Q: Qualcomm QCS8275, Hexagon v75 HTP (1 core, HMX + HVX, 8 MB VTCM), 4x A78C + 4x A55 | |
| board OS | the vendor Linux image; FastRPC from the stock `qcom-fastrpc` package (`libcdsprpc.so`, `$VQ_CDSPRPC_DIR`) | board |
| Hexagon SDK | 6.4.0.2 (`qaic`, `hexagon-clang`, the FastRPC / dspqueue / HAP headers) | Qualcomm, under its licence; **not in this repo** |
| board compiler | gcc on the board (host binary built in place) | board |
| QNN 2.52 (reference only) | the QNN HTP libraries shipped in the `onnxruntime-qnn` 2.8.0 wheel, with `onnxruntime` and its QNN EP | your own install (`$QNN252_LIB`) |
| QAIRT 2.45 (reference only) | QAIRT 2.45.0 aarch64 libraries and headers on the board; x86 tools for offline contexts | your own install (`$QNN245_LIB`, `$QNN245_DSP`, `$QNN_INC`) |

The SDK headers, the `qaic`-generated stub / skel and the built `libmbhtp_skel.so` are licence-restricted: the build
scripts copy them into `build/` (git-ignored) and onto the board, and they must never be committed.

## 2. Build

Host side (any x86 Linux with the Hexagon SDK):

```
export MBHTP_SDK_ENV=/path/to/sdk_env.sh   # sets HEXAGON_SDK_ROOT, QAIC, HEXCC, HEX_INC, HEX_SOFLAGS (see build_dsp.sh)
harness_hexagon/build_dsp.sh               # -> build/libmbhtp_skel.so (-mv75 -mhvx -mhvx-length=128B -mhmx -O2)
```

Board side: `bench/deploy.sh` does the whole thing. It runs `build_dsp.sh`, stages the host sources (`src/*.c`,
`harness_k3ir/src/kern_ref.c`, the qaic stub, a private copy of the needed SDK headers) and the runner scripts
(`tools/*.sh`, `q8/*.sh`), copies them to `$VQ_STUDY/$BD` on the board and builds the `htp` binary there
(`tools/board_build.sh`: `gcc -O2 -ffp-contract=off ... -lcdsprpc`). It also copies `bench/board/` to `$VQ_STUDY/board`.
`bench/deploy.sh qnn` also builds the QNN reference probe (`ovh` = our runtime + `src/xk_qnn.c`, which loads QNN
contexts through the QNN C API) in `$VQ_STUDY/qref`. This needs the QNN headers on the board (`$QNN_INC`).

Configuration is in `bench/env.sh`. Override any variable in the environment or in `bench/env.local.sh` (not tracked).
The main ones are `VQ_SSH` (the command that opens a shell on the board), `MBHTP_SDK_ENV`, `MBB_WORK` (host work dir),
and the board paths `VQ_STUDY`, `VQ_MODELS`, `FD_IN`, `QNN252_LIB`, `QNN245_LIB`, `QNN_CTX`. Every board access is
one job: `bench/run_b.sh TAG` (a batch script on stdin; log in `$MBB_LOGS/TAG.log`), `bench/sync.sh`, `bench/get.sh`.
Jobs use plain ssh by default. If the board is shared, set `VQ_ARBITER` to an arbiter CLI (`bench/arb.sh`) so that
each measured run is one queued job and nothing else runs on the board during it. Every job refuses to start when
the board root has less than 2 GB free, because a full disk truncates output files.

## 3. Models and plans

The weights are not in this repo. Every plan is rebuilt from the public model plus the repo's tooling.
Rebuilding the four CNN / W8A8 plans with this branch's builders reproduced the measured plans byte for byte
(`.plan` and `.wblob` md5 match the table).

| network | source model | plan builder (this branch) | plan on the board | md5 plan / wblob |
|---|---|---|---|---|
| CLIPSeg 352 | `CIDAS/clipseg-rd64-refined` (HF), image path, `models/clipseg_img.py` | `pipeline/extract_graph.py --model clipseg_img --quant fp32` -> `harness_k3ir/f16_ir.py fused` / `f16` -> `harness_k3ir/pack_ir.py` (harness_k3ir/README.md) | `$VQ_MODELS/clip/f16/pk.*` (+ `mixed/` int8 build for `--check`), input `clip/in1.bin` | |
| DA-V2 | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` at 280x378, `models/da2_small.py` | as CLIPSeg (`--model da2_small`) | `$VQ_MODELS/da2/f16/pk.*`, inputs `da2/in1.bin`, `da2/in13.bin` (13 frames) | |
| student (DiffuseLoco) | the `dlm_fused` student checkpoint (`MB_DLM_CKPT`, `MB_DLM_REPO`), `models/dlm_student.py` | as CLIPSeg (`--model dlm_student`) | `$VQ_MODELS/dlm/f16/pk.*`, `dlm/{win_5,sched_5,temb}.bin` | |
| ViPlanner W8A8 | ViPlanner checkpoint (`MB_VIPL_CKPT`) | `q8/q8_eval.py calib calw stats_calw.pkl`, then `Q8_PHASE_LAYERS=1,2 q8/q8_plan.py stats_calw.pkl S1 plans/p12` | `$D/plans/p12.*`, inputs `$VQ_MODELS/vipl/{in1,acc}.bin`, EVAL-X3 `evalx3.bin` | `aa05b1f0...` / `5416f57b...` |
| YOLOv8n W8A8 | YOLOv8n (ultralytics) exported to fp32 ONNX at 160 (`yolov8_nano.fp32.onnx`) | `cnn/sim_eval.py yolo` (calibration on the 32-sample bank, writes `qm_yolo.pkl`) -> `cnn/cnn_plan.py yolo qm_yolo.pkl plans/yolo_v2` | `$D/plans/yolo_v2.*`, input `plans/yolo_x8.bin` (8 frames) | `6661779912c4...` / `aaf36584b2f9...` |
| DroNet W8A16 | DroNet fp32 ONNX at 112 (`dronet.fp32.onnx`) | `bench/tools/mk_qm16.py qm16_dronet_hr8.pkl 8` (`cnn_q16.QModel16`, headroom 8 from `cnn/cv_hr.py`) -> `cnn/cnn_plan16.py qm16_dronet_hr8.pkl plans/dn16_v2` | `$D/plans/dn16_v2.*`, input `plans/dronet_x8.bin` (8 frames) | `70e70b6847dc...` / `4e7acb1e165e...` |
| FastDepth 224 fp16 | FastDepth trained on NYU (224, skips) -> fp32 ONNX | `harness_k3ir/f16_ir.py cnn` (BN folded, fp32 NCHW "low" IR) -> `fd/fd_plan.py LOW_IR plans/fd16` | `$D/plans/fd16.*`, input `$FD_IN`; NYU val 654 frames `val_all.bin` in `$D` for `fd.sh acc` | `35a401b0310b...` / `cb85be3ca388...` |

The paths of the CNN data (calibration banks, evaluation sets, ONNX) are set by `MBB_CNN_DATA`, `MBB_CNN_ONNX` and
`MBB_CNN_SIM` in `cnn/sim_eval.py`. The ViPlanner frame sets are set in `q8/q8_eval.py` / `q8/vipl_data.py`.
`bench/tools/mk_qm16.py` reconstructs the W8A16 DroNet model. Check the resulting `dn16_v2` md5 against the table.

## 4. Default flags and opt-outs

Defaults of this build (no environment variable needed):
- **Wake dispatch**: the wake scheme (init bit 15) with DSP executor polling of the dspqueue and the host early-wakeup
  packet. Opt-out: `HTP_WAKE=0` (the "old default", arm `ours_oldd`); `HTP_WAKE=0 HTP_XSPIN=0 HTP_EWAKE_US=-1` turns off
  the polling too (arm `ours_noxs`).
- **Student fast paths and mailbox-only dispatch**: `HTP_STU=7c HTP_MBONLY=1` is the default. It is scoped to
  whole-graph ranges. Partial / per-op ranges (ovh probe `--opgran`, `--cuts`) are marked as such: the fast paths are
  off for them and they ring the dspqueue doorbell. Opt-out: `HTP_STU=0 HTP_MBONLY=0` (arm `ours_stu0`).
- **Partial ranges on the mailbox** (`HTP_MBPART=1`, default since round 6). `HTP_MBPART=0` puts partial ranges on the
  plain dspqueue path instead. Round 6 fixed an intermittent hang with tiny back-to-back per-op ranges: the DSP's
  dspqueue take spun on a full 16-entry job ring while holding the lock that the executor, the ring's only consumer,
  needs; it now stops at a full ring and drops already-run mailbox doorbells at take (`67cec00c`). Stress test: 169,980
  per-op ranges (mailbox on / off, queued / unqueued, `--share`, `HTP_XSPIN=0`, `--cuts K`), 0 hangs, outputs identical.
  `HTP_DQOLD=1` restores the old take for A/B only.
- The fp16 HMX variant is opt-in per plan. The runner scripts set it: `clip.sh` / `student.sh` / `fd.sh` set
  `HTP_F16HMX=1`, `dav2.sh` also sets `HTP_SDPA_HMX=1 HTP_BMM_HMX=1`, and `fd.sh` sets `HTP_WPF=0`. Without these
  flags the exact K3 path runs, and its int8 kinds are byte-exact with the reference kernels.
- **ViPlanner**: `HTP_Q8X=0x40805f3 HTP_Q8V=4024574959` (q8 scheduling options and option word; set by
  `board/paired.sh`).
- Spin variant (arm `ours_spin`, reported next to the default): `HTP_SPIN=1 HTP_EXECSPIN=1 HTP_MBOX=1 HTP_FASTTS=1`
  (ViPlanner: `bench_q8.sh latspin`).

Timing protocol for ours: burst power vote (`HTP_PWR=1`, `--power 1`), N = 50 after 5 warm-up, host thread on CPU 3.
The student runs 8 windows x 20 five-step actions and is reported per denoiser step. `RESULT_POWER` is the INA232
board power above idle.

## 5. Running the paired session

```
bench/deploy.sh qnn                 # build + stage ours and the QNN probe
bench/verify.sh r5check             # section 7 first: outputs must match before timing
bench/final_pair.sh fin             # 7 networks x arms x 3 rounds, one board job per arm run, then the table
python3 bench/tab.py fin            # median of the 3 run medians per (net, arm); p99 = median of run p99
```

`board/paired.sh NET ROUND ARM` defines the arms. `final_pair.sh` rotates the arm order per round. The statistic is
the median of the three per-run medians. Run one network or a few arms with
`NETS="vipl yolo" bench/final_pair.sh` or `bench/pair.sh NET "ours q252" 3`.

## 6. The QNN baseline (needs your own QAIRT / onnxruntime-qnn)

The QNN arms run raw QNN contexts through the probe (`board/qref.sh`). The probe binds RAW fp32 client buffers once,
uses the burst perf profile, FastRPC polling at 9999 us, and puts the host thread on CPU 3. Contexts go in `$QNN_CTX`:

| arm | context file | how to make it | libraries |
|---|---|---|---|
| `q252o` | `<net>_252o.bin` | compiled on the board by the ORT QNN EP (QNN 2.52, `htp_graph_finalization_optimization_mode` 3, fp16, burst) and dumped with embed_mode 0: `board/mkctx252.sh NET MODEL.onnx` (uses `board/prof252.py`) | `$QNN252_LIB` |
| `q252` | `<net>_245.bin` | QAIRT 2.45 offline context (qnn-onnx-converter / qnn-context-binary-generator, x86): fp16 for CLIPSeg / DA-V2 / student / DroNet / FastDepth; W8A8 with the same calibration set for YOLOv8n; W8A8 with 16-bit decoder (`w8a8h1.25mix`) for ViPlanner | `$QNN252_LIB` |
| `q245` | `<net>_245.bin` | same context | `$QNN245_LIB` |

For each network, T_252 is the fastest 2.52 arm at matched precision whose build passes the accuracy bar: `q252o`
for the fp16 networks, `q252` for ViPlanner and YOLOv8n, and either for DroNet / FastDepth (equal within 0.1 %).
The QNN W8A8 builds of DroNet and FastDepth fail their accuracy bars, so they are not references.
For per-op profiles and graph dumps, use `board/prof252.py MODEL TAG --prof optrace --json 1`, then
`bench/tools/qhas_sum.py` and `parse_csv.py`. The roofline bounds come from `bench/roofline/workload.py` on those
JSON dumps, and the bound table from `roofline/prof_runs.sh` followed by `roofline/compare.py`.

## 7. Verifying outputs

`bench/verify.sh TAG` runs each step as its own board job:
- **Default path `--check`**: the exact K3 mixed int8 plans of ViPlanner (`mixed_nhwc`), CLIPSeg and DA-V2 are run
  with `--check`. Every int8 kind is compared byte for byte with the reference kernels (`harness_k3ir/src/kern_ref.c`).
  Expected: `check_mismatches=0` (145.3 / 324.1 / 221.5 MB compared).
- **Output md5** of the timed configurations on the evaluation inputs. The outputs are fetched and compared with
  `bench/expected_md5.txt` (md5 and size). These values only hold for the same plans and inputs. The round-5 build
  gave CLIPSeg `683569df...`, DA-V2 `64054fed...`, student `afb40076...`, FastDepth NYU val 654 frames `26b2b94e...`,
  and ViPlanner EVAL-K3 / EVAL-X3 identical to the earlier exact runs. The round-6 build gives the same values (both
  round-6 changes are byte-identical).
- **Simulator compare** for YOLOv8n / DroNet: the board outputs are compared bit-exactly with the integer models
  (`cnn/cmp_board.py`, `cnn/cmp_board16.py`). Set `MBB_PY`, `MBB_QM_YOLO` and `MBB_QM_DN16` to enable it.
  Per-plane dumps come from building the plans with `--dump`.

Accuracy metrics of the final build: YOLOv8n mAP 16.34 (`cnn/sim_eval.py`, COCO subset), DroNet rel-L2 0.0308,
FastDepth NYU val d1 (`fd/fd_score.py`), and ViPlanner waypoint error (`q8/q8_compare.py`).

## 8. Round-6 results (PROVISIONAL)

These numbers are provisional. They depend on decisions that have not been reviewed yet.
Paired session on `8da9bc58`: 3 rotated rounds, one board job per arm run, median of the run medians.
Values are ms per inference, host wall, burst; the student is per denoiser step. "Bound" is the roofline bound
(the capacity-aware bound is in parentheses). Outputs were verified before and after the session.

| network | bound | QNN 2.52 | ours (default) | % of bound | ours / QNN | old default (`HTP_WAKE=0`) | spin flags | output check |
|---|---|---|---|---|---|---|---|---|
| CLIPSeg | 16.32 | 26.04 | 24.77 | 66 | 0.95 | 24.77 | | md5 683569df |
| DA-V2 | 7.82 | 14.36 | 19.61 | 40 | 1.37 | 19.60 | | md5 64054fed |
| student step | 0.289 | 0.463 | 0.364 | 79 | 0.79 | 0.364 | fast paths off: 0.514 | md5 afb40076 |
| ViPlanner | 1.76 (~2.3) | 3.346 | 3.234 | 54 (71) | 0.97 | 3.559 | 3.230 | EVAL-K3 / X3 identical |
| YOLOv8n | 0.076 (0.023) | 0.308 | 0.304 | 25 (8) | 0.99 | 0.528 | 0.310 | simulator bit-exact |
| DroNet W8A16 | 0.012 (0.018) | 0.154 | 0.090 | 13 (20) | 0.58 | 0.150 | 0.090 | simulator bit-exact |
| FastDepth | 1.32 (0.71) | 2.192 | 1.515 | 87 | 0.69 | 1.519 | | 654 frames md5 26b2b94e |

QNN 2.45 in the same session: CLIPSeg 38.88, DA-V2 21.36, student 0.538, ViPlanner 3.488, YOLOv8n 0.356,
DroNet 0.198, FastDepth 2.265. Round 6 against round 5: FastDepth 1.563 -> 1.515 (pad-lane layout for the C = 96 / 144
depthwise kernels), the rest unchanged within run-to-run spread.

## 9. Round-5 results (PROVISIONAL)

These numbers are provisional. They depend on decisions that have not been reviewed yet.
Paired session on `db1e7ece`: 3 rotated rounds, one board job per arm run, median of the run medians.
Values are ms per inference, host wall, burst; the student is per denoiser step. "Bound" is the roofline bound
(the capacity-aware bound is in parentheses).

| network | bound | QNN 2.52 | ours (default) | % of bound | ours / QNN | old default (`HTP_WAKE=0`) | spin flags | output check |
|---|---|---|---|---|---|---|---|---|
| CLIPSeg | 16.32 | 26.01 | 24.80 | 66 | 0.95 | 24.78 | | md5 683569df |
| DA-V2 | 7.82 | 14.35 | 19.62 | 40 | 1.37 | 19.63 | | md5 64054fed |
| student step | 0.289 | 0.460 | 0.368 | 79 | 0.80 | 0.371 | fast paths off: 0.512 | md5 afb40076 |
| ViPlanner | 1.76 (~2.3) | 3.344 | 3.236 | 54 (71) | 0.97 | 3.566 | 3.238 | EVAL-K3 / X3 identical |
| YOLOv8n | 0.076 (0.023) | 0.309 | 0.304 | 25 (8) | 0.98 | 0.524 | 0.310 | simulator bit-exact |
| DroNet W8A16 | 0.012 (0.018) | 0.154 | 0.093 | 13 (19) | 0.60 | 0.149 | 0.092 | simulator bit-exact |
| FastDepth | 1.32 (0.71) | 2.191 | 1.563 | 85 | 0.71 | 1.562 | | 654 frames md5 26b2b94e |

QNN 2.45 (offline contexts on the 2.45 libraries) in the same session: CLIPSeg 38.94, DA-V2 21.31, student 0.537,
ViPlanner 3.490, YOLOv8n 0.356, DroNet 0.198, FastDepth 2.263.
