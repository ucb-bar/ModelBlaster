# k3-rocky: K3 model-porting plan

Plan for porting the models of the next K3 scenario, based on Dima's handoff `K3_PORTS.md` (2026-12-02, copied next to
this file). **Scope: model porting only.** Sim, environment, XPU-RT specs and closed-loop runs come later.

"Rocky" is scenario 1 of `/scratch2/dima/loco_hybrid/SCENARIO_SPEC.md`: Go1 hybrid locomotion over the mixed course
(rough, rubble, gravel, stairs, beam, gaps). Its ports come first (P1-P3). The handoff's scenario 2 (language) items
are listed at the end, deferred.

## Base

`k3-rocky` branches from the K3 forest work in both repos: ModelBlaster `k3-forest-sim` (`c75e2cbc`) and XPU-RT
`k3-forest-sim` (`3ed66aa7`). The plan-interpreter runtime (`interp/`, binary `mb-interp_k3`), its kernels and the
board flow are the ones the forest models were tuned and run with. The `ventuno-scenarios` commits the handoff names
are reference only. A port takes the single source it needs from there (below); the branch is not merged.

### Sources to bring over, per port

| port | needs | on k3-forest-sim? | how |
|---|---|---|---|
| PPO teacher | `models/mlp_generic.py` + weights | yes | new model file on top |
| stairs student | `models/dlm_student.py` + ONNX | yes | as is (cond_dim check below) |
| gmpc | XPU-RT `runtime/gpu_mpc` | no | `git checkout origin/ventuno-scenarios -- runtime/gpu_mpc` |
| DINOv2-S trav | MB `models/dinov2_trav.py` | no | `git checkout origin/ventuno-scenarios -- models/dinov2_trav.py` (plus any helper it imports) |
| emap | XPU-RT `runtime/emap` | no | `git checkout origin/ventuno-scenarios -- runtime/emap` |

Each copy is its own commit, naming the source commit (MB `acb68f87`, XPU-RT `9e212c76`). Don't copy runtime or
kernel changes from `ventuno-scenarios`. In particular, the K3 op-kind enum there has 4 extra kinds (`TOPK`,
`ROW_GATHER`, `MSDA`, `WATTN`) ahead of the int8 kinds. Copying it would shift the int8 kind ids and break every
packed forest plan. None of the rocky ports needs those kinds.

## Ground rules

1. **Board access.** All K3 work goes through the arbiter (`arbiter submit k3 ...`). Kernel work and investigation
   run without real-time priority. SCHED_FIFO only for real schedules or end-to-end profiling, through `k3_rt_run.sh`
   (`/scratch2/dima/k3_watch/k3_rt_run.sh`; `/root/dima_k3_watch/` on the board).
2. **Coverage first.** Before each port, run `tools/coverage_matrix.py query --model <model> --backend k3_x100
   --backend k3_a100` from `/scratch2/dima/mb_tooling/ModelBlaster` (Dima's local branch `mb-agent-tooling`). It
   lists the ops that fall back to the CPU reference or are refused. It probes with that checkout's runtime, so
   confirm every gap it reports against this branch's `interp/` with `--check` before acting on it.
3. **Don't regress forest.** The forest plans in `/scratch2/sam/forestdog_data/k3` run on this branch's binary. After
   any change under `interp/`, re-run their `--check` before committing.

## Acceptance for every port (from the handoff)

| # | check | pass bar | tool |
|---|---|---|---|
| A1 | golden vs the fp32 host reference | int8 kinds byte-exact; fp16 rel-L2 <= 1e-3 or cosine >= 0.9999 | `mb-interp ... --check` (CHECK_MISMATCH = 0); `ref_walk.py feed/compare`, `tools/host_gate.sh`; `make spike_ime` + `tools/spike_gate.sh` before the board |
| A2 | latency and energy on the K3 | back to back and at the scenario rate, with a per-op profile | `mb-interp run --iters N --warm W --prof`, X100 (`--cpus 0-7 --backend x100`) and A100 (`--cpus 8-15 --backend a100`) |
| A3 | closed-loop check for numerics changes | only if the numerics differ from the validated reference (new quantisation, fewer denoising steps) | environment phase; flag it in the report |
| A4 | report to Dima | plan md5s, latency, accuracy, kernel gaps found | `notes/k3_rocky/REPORT.md` (one section per port) |

## Phase 0: tooling (short; the forest work already exercised it)

1. `make host` and `make spike_ime` in `interp/` with `CROSS` from `forestdog_data/my_env.sh`. The forest
   `mb-interp_k3` already builds.
2. Set up the coverage tool (ground rule 2), run `extract` once, and keep the K3 matrix.
3. Create `notes/k3_rocky/REPORT.md` with the A1-A4 template.

## Phase 1 (P1): locomotion policies, cheap, needed by both locomotion tracks

### 1a. PPO teacher (stairs/rubble; the best learned controller)
- **Source:** `/scratch2/dima/loco_stairs_teacher/weights/tea_free_1250.pt`. `code/policies.py:Teacher` is an rsl_rl
  actor: observation normaliser (`(x - mean) / (std + 1e-2)`), then an ELU MLP. Observation layout in
  `code/go1stairs.py`.
- **Work:** add `models/go1_ppo_teacher.py` on `mlp_generic.py` (linear + ELU). Fold the normaliser into the first
  linear, or keep it on the host, and record which. Extract fp32, then pack.
- **Checks:** A1 on fp32 (too small for int8 to be worth a numerics change). A2 on one X100 core and on the pool;
  dispatch overhead will dominate. Expected: a fraction of a ms.

### 1b. Perceptive stairs student, dg5 ft3, 2-step DDPM
- **Source:** `/scratch2/dima/loco_stairs_teacher/export/dlm_stairs_dg5_ft3_ddpm2.onnx` with `_sched.bin` and
  `.json`. Signature `x [1,16,12], temb [1,256], cond [1,8,232] -> eps [1,16,12]` (cond = 45 proprio + 187 height
  scan), timesteps [1, 0], weights md5 `ec0a2ecb`.
- **Work:** same architecture as the blind forest student (cond 45, `loco/` in forestdog_data). Check that
  `models/dlm_student.py:build_from` takes `cond_dim` from the checkpoint (it documents `[1, 8, 45]`); parameterise it
  if it doesn't. Extract and pack, then run `mb-interp ddpm` with a new `win` / `sched_2` / `temb` set (the forest
  student uses `win_5`, `sched_5`).
- **Checks:** A1, plus an action check against the ONNX on held-out observations (max-abs on eps and on the action).
  A2: per action and at 50 Hz; compare with the forest student (median 10 ms response at 20 ms in the CP-SAT run). A3
  applies (2 steps, new cond), so flag it. The VENTUNO blind 2-pass student is 0.67 ms on the NPU.

## Phase 2 (P2): MPC engine (gmpc) on RVV, the big scenario-1 item

- **Source:** XPU-RT `runtime/gpu_mpc` (brought over). CPU backend `src/gmpc_cpu.c`: GCC vector extensions,
  `V = 4 x float` under `-DGMPC_VEC` (NEON / x86), pthreads with per-worker affinity. Model `src/gmpc_gen.h`; host shim
  `tools/gmpc_py_shim.c`; validator `scripts/check_plan.py`.
- **Work:**
  1. A K3 cross rule building `build/gmpc_bench_cpu` with the SpacemiT toolchain. The Makefile header names
     `make cpu`, but there is no such rule.
  2. Vector width: first the generic vector-extension path as is (4 x float at VLEN 256), then V = 8 on the X100
     (VLEN 256) and wider on the A100 (VLEN 1024). `V` is the only knob.
  3. An 8-core fork-join team over samples (0-7 or 8-15). The pthread team and affinity already exist; check that the
     waits block (futex or condvar, not an unbounded spin), as `k3_rt_run.sh` needs later.
- **Configs:**

  | name (handoff) | N | H | D | target |
  |---|---|---|---|---|
  | M3 | 256 | 25 | 4 | 50 Hz, main hard-terrain mode |
  | M2 | 256 | 25 | 2 | |
  | - | 512 | 25 | 4 | |

  **Open question for Dima:** `SCENARIO_SPEC.md` lists other configs (M1 N512 H16 Nd2; M2 N2048 H25 Nd4 every
  100 ms). Measure both sets until the scenario settles.
- **Checks:** plans match the host replica through `check_plan.py` (VENTUNO 2e-5), and runs repeat bit for bit. A2 per
  plan, back to back and at 50 Hz. References: VENTUNO 4x A78C 15.1 ms (M3), CPU+GPU split 8.4 ms; earlier K3
  estimate ~150 ms for the old heavy config, 12-24 ms for the light ones.

## Phase 3 (P3): perception for the new locomotion track

### 3a. DINOv2-S/14 + traversability head
- **Source:** `models/dinov2_trav.py` (brought over). Standard ViT ops (patch conv, linear, layer norm, SDPA, GELU),
  the families CLIPSeg already runs on this branch (the forest `clipq` plan, with fused IME attention).
- **Work:** export at fixed resolutions, with the position embedding resized offline: 168x224 first, then 224x308 and
  252x448. Run the coverage query; the head may use padding or nearest upsample, which fall back. Build int8_mixed,
  then fp16 (`f16_ir.py f16`) as the speed pass, reusing the attention modes the CLIPSeg plan uses.
- **Checks:** A1 per build, A2 per resolution. VENTUNO: 5.5 / 9.2 / 15.0 ms (burst clocks).

### 3b. Elevation map (emap)
- **Source:** XPU-RT `runtime/emap` (brought over), `src/emap_cpu.c`: OpenMP, NEON paths under `EMAP_NEON` (aarch64
  only), scalar scatter into per-thread cells.
- **Work:** a scalar path, then RVV next to `EMAP_NEON`, and a K3 cross rule. Check OpenMP in the SpacemiT
  toolchain; fall back to pthreads if its libgomp is missing.
- **Checks:** output equal to the x86 build on recorded depth frames (binning exact, back-projection within a
  tolerance to agree on). A2 at 10 Hz on one and four cores. VENTUNO: 0.5-2.7 ms on one A78C.

## K3 coverage gaps to expect (from the handoff's probes; fix only when a port hits one)

- Padding (reflect, constant) and nearest upsample lower to `gather` and fall back to the CPU on every backend (likely
  in 3a's head).
- fp32 depthwise conv falls back on K3 (the fp16 path has a kernel).
- Unequal-length attention falls back on K3.
- `attention` and `layer_norm_noaffine` have no reference kernel.

## Order and rough sizing

| step | size | notes |
|---|---|---|
| Phase 0 | half a day | |
| 1a PPO teacher | half a day | |
| 1b stairs student | 1 day | |
| 2 gmpc RVV | 3-5 days | the biggest; XPU-RT C, can run in parallel with the MB ports |
| 3a DINOv2-S | 2-3 days | more if the head hits gaps |
| 3b emap | 1-2 days | XPU-RT C, parallel |

## Deferred: scenario 2 (language), handoff P4/P5

| item | source (ventuno-scenarios) | expected work |
|---|---|---|
| speech front end (Silero VAD, whisper.cpp) | XPU-RT `runtime/speech` | a build; whisper.cpp has RISC-V vector support |
| Qwen2.5-1.5B parser, W8A8 SmoothQuant | MB `models/qwen_parser.py`; spec `/scratch2/dima/lang_event/onnx/qwen2.5-1.5b_parser_spec.json` | greedy-decode driver; ~1.5 GB int8 memory check; int8 `lm_head` NaN-lane workaround |
| Whisper tiny.en encoder | MB `models/whisper_tiny_enc.py` | wide conv1d (1500-3000) falls back |
| DINOv2-B | `dinov2_trav.py` | after S |
| support-surface model | in design | once the architecture is fixed |
| Grounding-DINO-tiny | MB `models/gdino.py` | needs MSDA/TOPK/ROW_GATHER/WATTN kernels; low priority |

## Later (the environment phase)

The rocky sim (`/scratch2/dima/loco_hybrid/sim`, the Isaac mixed course), XPU-RT specs and mode tables for M0/M1/M2,
closed-loop A3 checks, and the arms (static-full, static-light, reactive, proactive, oracle). The forest periodic
serving on this branch is the starting point for K3 in the loop.

## References

Handoff `K3_PORTS.md`; merge notes `/scratch2/dima/push_ventuno_2026-12-02/MERGE_LOG.md`; scenario
`/scratch2/dima/loco_hybrid/SCENARIO_SPEC.md`, `PLAN.md`; VENTUNO reports `/scratch2/dima/vq_newcomp/REPORT.md`
(emap, speech, student), `/scratch2/dima/vq_gpu_mpc/REPORT.md` (gmpc), `/scratch2/dima/loco_vision/LIT.md` (DINOv2).
Questions go to Dima.
