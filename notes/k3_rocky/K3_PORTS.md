# Handoff for Sam: K3 ports for the dynamic-workload scenarios (2026-12-02)

Goal: run the new scenario workloads on the K3 as a second SoC next to the VENTUNO Q. Scenario 1 is hybrid quadruped locomotion over mixed terrain; scenario 2 is a spoken command while navigating a forest trail. This list was checked against the kernel registry on the pushed `ventuno-scenarios` branches and against the tracker. Nothing new has been run on K3 yet, so the "should already work" items are expectations, not results.

## Where to start
- **ModelBlaster** `ventuno-scenarios` = `acb68f8799db134bcbb3fdacd043cf1f8b1684ab` (ucb-bar/ModelBlaster, public).
- **XPU-RT** `ventuno-scenarios` = `9e212c76ace45c816537f804da0f27cc9a386f09` (ucb-bar/XPU-RT, public); its README names the matching ModelBlaster commit.
- **Merge notes:** `/scratch2/dima/push_ventuno_2026-12-02/MERGE_LOG.md`.
  - **Important:** new op kinds (`TOPK`, `ROW_GATHER`, `MSDA`, `WATTN`) were inserted before the K3 int8 kinds in `harness_k3ir/src/k3ir.h`, so **K3 int8 plans packed before this merge must be re-packed.**
  - The K1/K3 fp16 2x upsample path is on by default and has never run on FireSim.
- **Coverage tool** (local branch `mb-agent-tooling` in `/scratch2/dima/mb_tooling/ModelBlaster`, not pushed yet): `tools/coverage_matrix.py query --model <model> ` lists, per backend, the ops that fall back to the CPU reference. K3 probes run on Spike with IME. Use it before each port.
- **Board rules:** all K3 runs go through your arbiter. Real-time runs only via `k3_rt_run.sh`; no SCHED_FIFO for kernel work.

## Acceptance for every port
1. **Golden check vs the fp32 host reference** (`--check`): int8 kinds byte-exact against the reference, fp16 at rel-L2 ≤ 1e-3 or cosine ≥ 0.9999, with the same thresholds used on VENTUNO.
2. **Latency and energy** on K3, back to back and at the scenario rate, with a per-op profile.
3. **Closed-loop check for numerics changes:** any numerics that differ from the validated reference (new quantisation, fewer denoising steps) need a closed-loop check before use.
4. **Report back to Dima:** plan md5s, latency, accuracy, and any kernel gaps found.

## Priorities

### P1: locomotion policies (cheap; needed by both locomotion tracks)
| model | source | expected status on K3 | VENTUNO reference |
|---|---|---|---|
| **PPO teacher** (stairs/rubble; the best learned controller) | weights `/scratch2/dima/loco_stairs_teacher/weights/tea_free_1250.pt`; obs layout in `.../code/go1stairs.py`, `policies.py` | small MLP (linear + ELU): export + golden check | ported: 0.03 ms NPU (`HTP_ELU=1`), 0.02 ms on one A78C (fp16), 0.37 ms fp32 NEON; ELU needs `ir_fixups` before packing |
| **Perceptive stairs student** dg5 ft3 (DiffuseLoco architecture, 232-dim obs = 45 proprio + 187 height scan) | ONNX `/scratch2/dima/loco_stairs_teacher/export/dlm_stairs_dg5_ft3_ddpm2.onnx` (+ `_sched.bin`, `.json`); MB `models/dlm_student.py` | same architecture as the blind student already supported on K3: re-export, golden check | 0.68 ms per action on the NPU (2-pass, hoisted; measured: vq-ports job 1de5ea, and again on real windows by vq-stairs-port); NEON 4 A78C 3.3 ms |

### P2: VENTUNO MPC engine (gmpc) on RVV: the big scenario-1 item
- **Source:** XPU-RT `runtime/gpu_mpc` (CPU backend `src/gmpc_cpu.c`, generated full-order Go1 model in `gmpc_gen.h`, host shim `tools/gmpc_py_shim.c`).
- **The CPU backend** is C with GCC vector extensions (`-DGMPC_VEC`), written for NEON and x86. It needs an RVV build plus an 8-core thread team (fork-join over samples).
- **Configs to measure:**
  - M3 = N256 H25 D4 (the main hard-terrain mode, 50 Hz target);
  - M2 = N256 H25 D2;
  - N512 H25 D4.
- **Reference:** VENTUNO 4x A78C 15.1 ms (M3); CPU+GPU split 8.4 ms. The earlier K3 estimate was ~150 ms for the old heavy config and 12-24 ms for light ones.
- **Validation:** plans must match the host replica (`scripts/check_plan.py`; it matched to 2e-5 on VENTUNO). The planner itself is deterministic, so bitwise repeatability is expected.

### P3: perception for the new locomotion track
| model | source | expected status on K3 | VENTUNO reference |
|---|---|---|---|
| **DINOv2-S/14 + traversability head** | MB `models/dinov2_trav.py` | standard ViT ops (patch conv, linear, layer norm, SDPA, GELU), the same families CLIPSeg/SmolVLA use on K3: export at a fixed resolution (position embedding resized offline), golden check, fp16 IME speed pass | 5.5 ms (168x224), 9.2 ms (224x308), 15.0 ms (252x448), burst clocks |
| **Elevation map (emap)** | XPU-RT `runtime/emap` | C/OpenMP with NEON paths: add a scalar/RVV path | 0.5-2.7 ms on one A78C at 10 Hz |

### P4: language scenario pieces
| model | source | expected status on K3 | VENTUNO reference |
|---|---|---|---|
| **Speech front end** (Silero VAD, whisper.cpp decoder) | XPU-RT `runtime/speech` (third-party fetched by `scripts/fetch_third_party.sh`) | CPU code; whisper.cpp has RISC-V vector support, so mostly a build | VAD 0.29 ms/frame; tiny.en 0.52 s on 4 A78C |
| **Qwen2.5-1.5B parser**, W8A8-SmoothQuant | MB `models/qwen_parser.py`; spec `/scratch2/dima/lang_event/onnx/qwen2.5-1.5b_parser_spec.json` | LLM kinds exist on K3 (RMS norm, half RoPE, SiLU-mul, int8 dequant linear) from SmolVLA's backbone. Needs the greedy-decode driver used on VENTUNO and a memory check (~1.5 GB int8). Known issue: int8 `lm_head` NaN lanes when fused-quantise linears share an input; workaround in `qwen_parser.py` | 412 ms median on the NPU |
| **Whisper tiny.en encoder** | MB `models/whisper_tiny_enc.py` | conv1d + transformer; check the wide conv1d (k3 at width 1500-3000). It fell back on the NPU, and the coverage probe shows the same at width 3000 | 1.5 ms (3 s window) on the NPU |

### P5: later or optional
| model | source | notes |
|---|---|---|
| **DINOv2-B** | MB `models/dinov2_trav.py` | after S; 24.3 ms on the NPU |
| **Support-surface model** (traversable ground height under vegetation) | in design (loco-vision track) | port once the architecture is fixed |
| **Grounding-DINO-tiny** | MB `models/gdino.py`; ONNX `/scratch2/dima/lang_event/onnx/gdino_tiny.onnx` | needs new K3 kernels: `MSDA` (multi-scale deformable attention), `TOPK`, `ROW_GATHER`, `WATTN` exist only in `kern_ref.c`; unequal-length cross-attention also falls back on K3. **Low priority:** CLIPSeg is the chosen grounder. Only needed as a comparison point |

## Already supported on K3 (no action needed)
CLIPSeg (incl. the 160 px rung, and the language grounder), Depth Anything V2, ViPlanner, SmolVLA (fp16 IME `--hime`: 335 ms), and the DiffuseLoco blind student.

## Known K3 coverage gaps worth fixing on the way (from the coverage probes)
- Padding (reflect and constant) and nearest upsampling lower to `gather` and **fall back to the CPU on every backend**. This matters for segmentation decoders.
- fp32 depthwise convolution falls back on K3 (the fp16 path has a kernel).
- Unequal-length attention falls back on K3 (fine on the NPU and GPU).
- `attention` and `layer_norm_noaffine` have no reference kernel at all.

## Contacts and paths
- **Scenario context:** `/scratch2/dima/loco_hybrid/SCENARIO_SPEC.md`, `/scratch2/dima/loco_hybrid/PLAN.md`; language state: `/scratch/dima/riskybot_dissertation/docs/handoff/language_tasks_handoff_2026-12-02.md`.
- **VENTUNO port reports:** `/scratch2/dima/vq_newcomp/REPORT.md` (emap, speech, student), `/scratch2/dima/vq_gpu_mpc/REPORT.md` (gmpc), `/scratch2/dima/loco_vision/LIT.md` (DINOv2 choice).
- **Questions:** to Dima.
