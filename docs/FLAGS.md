# ModelBlaster flags

Generated from `tools/flags/registry.yaml` by `tools/flags_registry.py md`; do not edit by hand. CI (`tools/flags_registry.py check`) fails when the code reads an environment variable or `-D` switch that is not in the registry.

Numerics: **byte-identical** = outputs unchanged against the default; **changes** = opt-in numerics (bounded error, reviewed per model, needs a closed-loop check before a deployed model uses it); **instrumentation**, **debug** (A/B or bisection only), **build**, **compile** (IR generation), **tooling**, **external** (another tool's variable), **unknown** (not classified yet: check the code before relying on it).

Totals: build 17, byte-identical 29, changes 17, compile 274, debug 102, external 16, instrumentation 61, tooling 74, unknown 232.

## MB

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MB` | env | /scratch2/dima/k3_stacks/modelblaster | unknown | htp | 71795327 |  |
| `MB_AAP_VEC_MIN` | define | 8 | unknown | rvv | e18bbb2e | ifndef MB_AAP_VEC_MIN |
| `MB_ABLATE_POLL_S` | env | 0.5 | compile | compile | 582463d1 |  |
| `MB_ABLATE_ROOT` | env |  | compile | compile | 582463d1 |  |
| `MB_ACC_FLUSH` | define | 16 | unknown | compile | 582463d1 | ifndef MB_ACC_FLUSH |
| `MB_ACC_HALF` | define | 0 | unknown | compile | 582463d1 | ifndef MB_ACC_HALF |
| `MB_BIG_GPU_TESTS` | env |  | compile | compile | 582463d1 |  |
| `MB_BLIS_F1` | define | 0.5 | unknown | runtime | 8efc0592 | ifndef MB_BLIS_F1 |
| `MB_BLIS_F2` | define | 0.5 | unknown | runtime | 8efc0592 | ifndef MB_BLIS_F2 |
| `MB_BLIS_FC` | define | 0.0 | unknown | runtime | 8efc0592 | ifndef MB_BLIS_FC |
| `MB_BN_S8_LUT_MIN` | define | 128 | unknown | gemmini_q31 | c510a476 | ifndef MB_BN_S8_LUT_MIN |
| `MB_BN_S8_NHWC_LUT_MIN` | define | 256 | unknown | gemmini, gemmini_q31, gemmini_q31_rvv | e9a17bed | ifndef MB_BN_S8_NHWC_LUT_MIN |
| `MB_BN_S8_NHWC_MAX_C` | define | 128 | unknown | gemmini, gemmini_q31, gemmini_q31_rvv | e9a17bed | ifndef MB_BN_S8_NHWC_MAX_C |
| `MB_BUF_ALIGN64` | env |  | compile | compile | e9a17bed |  |
| `MB_BUILD_CACHE` | env |  | compile | compile | 582463d1 |  |
| `MB_BUILD_UNITS` | env | 1 | compile | compile | 582463d1 |  |
| `MB_CACHE_BESIDE_REJECTED` | env | 1 | compile | compile | 582463d1 |  |
| `MB_CALIB_BANK` | env |  | unknown | compile | 201afdad |  |
| `MB_CC_ACT` | env | gelu | compile | compile | efa661cd |  |
| `MB_CF16_FLAT_OB_RULE` | define |  | unknown | rvv_f16 | 8758f46b | ifdef MB_CF16_FLAT_OB_RULE |
| `MB_CF16_KB_G` | define |  | unknown | rvv_f16 | c34f206a | ifdef MB_CF16_KB_G |
| `MB_CF16_KB_SZ` | define | 256 | unknown | rvv_f16 | cbd69a5e | ifndef MB_CF16_KB_SZ |
| `MB_CF16_L1W` | define | 16384 | unknown | rvv_f16 | 8758f46b |  |
| `MB_CF16_NOKB` | define |  | unknown | rvv_f16 | cbd69a5e | ifndef MB_CF16_NOKB |
| `MB_CF16_OCT` | define | 4 | unknown | rvv_f16 | 24a8fa6a |  |
| `MB_CF16_OCVEC` | define |  | unknown | rvv_f16, scripts | fe528552 | ifdef MB_CF16_OCVEC |
| `MB_CF16_OCV_MINIC` | define | 512 | unknown | rvv_f16 | b6784835 | ifndef MB_CF16_OCV_MINIC |
| `MB_CF16_OCV_POOL` | define | (2u << 20) | unknown | rvv_f16 | fe528552 | ifndef MB_CF16_OCV_POOL |
| `MB_CF16_OCV_SLOTS` | define | 64 | unknown | rvv_f16 | fe528552 | ifndef MB_CF16_OCV_SLOTS |
| `MB_CLIPSEG_IMAGES` | env |  | compile | compile | 21ec611e |  |
| `MB_CLIPSEG_P3_INPUTS` | env | /scratch2/kris/vq_loop/models/clip/in | compile | compile | 0b4ec14c |  |
| `MB_CLIPSEG_P3_UNROLL` | env | 1 | compile | compile | 0b4ec14c | 0: batch-5 decoder exactly as the export |
| `MB_CLIPSEG_PROMPT` | env | a dirt path | compile | compile | 21ec611e |  |
| `MB_CLIPSEG_PROMPTS` | env | a dirt path/forest floor/a tree/a person | unknown | compile | c75e2cbc |  |
| `MB_CLIP_IMAGES` | env |  | compile | compile | 3a40f2c6 |  |
| `MB_CLIP_PROMPTS` | env | p4 | compile | compile | 3a40f2c6 |  |
| `MB_CLIP_SIZE` | env | 224 | compile | compile | 3a40f2c6 |  |
| `MB_CL_DEVICE` | env |  | compile | compile | 582463d1 |  |
| `MB_CL_DEVICE_TYPE` | env |  | compile | compile | b9f7104b |  |
| `MB_CL_FP16` | env |  | compile | compile | 582463d1 |  |
| `MB_CL_OPTS` | env |  | compile | compile | 582463d1 |  |
| `MB_CL_PLATFORM` | env |  | compile | compile | 582463d1 |  |
| `MB_CL_STD` | env |  | compile | compile | 582463d1 |  |
| `MB_CL_STD_DEFAULT` | define | "auto" | unknown | compile | 582463d1 | ifndef MB_CL_STD_DEFAULT |
| `MB_CONC_TIMEOUT_S` | env |  | compile | compile | 582463d1 |  |
| `MB_CONV_F16_MAX_TAPS` | define | 256 | unknown | rvv_f16 | 9224f517 |  |
| `MB_CONV_SPLIT_AXIS` | env |  | compile | compile | 7cea765d |  |
| `MB_CONV_TILE` | define | 4 | unknown | ime, riscv, rvv, rvv_f16, rvv_x60 | 54e32eea |  |
| `MB_CORE_X100` | define |  | unknown | rvv_f16 | c34f206a | if !defined(MB_CORE_X100) && (!defined(__riscv_v_min_vlen) \|\| __riscv_v_min_vlen < 1024) |
| `MB_CP_ACT` | env | gelu | compile | compile | efa661cd |  |
| `MB_DA2_ALPHA` | env | 0.5 | compile | compile | 21ec611e |  |
| `MB_DA2_CONVQ` | env | 1 | compile | compile | 21ec611e | DPT head convs as int8 linears (int8_mixed.conv_as_linear) |
| `MB_DA2_FD_INPUTS` | env | /scratch2/kris/vq_loop/models/da2/in | compile | compile | 0b4ec14c |  |
| `MB_DA2_H` | env | 280 | compile | compile | 21ec611e |  |
| `MB_DA2_IMAGES` | env |  | compile | compile | 21ec611e |  |
| `MB_DA2_W` | env | 378 | compile | compile | 21ec611e |  |
| `MB_DATA_ALIGN64K` | env |  | compile | compile | 8dfb194c |  |
| `MB_DLMO_ONNX` | env | /scratch2/dima/loco_stairs_teacher/expor | unknown | compile | 977120ce |  |
| `MB_DLM_ALPHA` | env | 0.5 | compile | compile | 21ec611e |  |
| `MB_DLM_CKPT` | env |  | compile | compile | 21ec611e |  |
| `MB_DLM_DATA` | env |  | compile | compile | 21ec611e |  |
| `MB_DLM_INT8` | env |  | compile | compile | 21ec611e |  |
| `MB_DLM_POLICIES` | env |  | compile | compile | 21ec611e |  |
| `MB_DLM_REPO` | env |  | compile | compile | 21ec611e |  |
| `MB_DRIFT_ATOL` | env |  | compile | compile | bd1f4598 |  |
| `MB_DTRAV_H` | env | 224 | compile | compile | 28f255f5 |  |
| `MB_DTRAV_HEAD` | env |  | compile | compile | 28f255f5 |  |
| `MB_DTRAV_IMAGES` | env |  | compile | compile | 28f255f5 |  |
| `MB_DTRAV_REPO` | env | facebook/dinov2-small | compile | compile | 28f255f5 |  |
| `MB_DTRAV_W` | env | 308 | compile | compile | 28f255f5 |  |
| `MB_DW3_NORING` | define |  | unknown | rvv_f16 | 39dac82f |  |
| `MB_DW5_NOUNROLL` | define |  | unknown | rvv_f16 | 74ea2757 | ifndef MB_DW5_NOUNROLL |
| `MB_DW_NO_S2SEG` | define |  | unknown | rvv_f16 | 7e3dd9ce |  |
| `MB_DW_NO_SLIDE5` | define |  | unknown | rvv_f16 | fe528552 | ifndef MB_DW_NO_SLIDE5 |
| `MB_EDGE_POLL_NS` | define | 100000 | unknown | harness_microros | 83738163 | ifndef MB_EDGE_POLL_NS |
| `MB_ELU_MEMO_MIN` | define | 32 | unknown | rvv | f206506b | ifndef MB_ELU_MEMO_MIN |
| `MB_ENABLE_FUSION` | env | 0 | compile | compile | dfe69b07 |  |
| `MB_EXPORT_CONDITIONING` | env |  | compile | compile | 582463d1 |  |
| `MB_EXPORT_LOCK` | env | /tmp/krisd/export_walk.lock | compile | compile | 582463d1 |  |
| `MB_EXPORT_LOCK_GB` | env | 4 | compile | compile | 582463d1 |  |
| `MB_EXTRA_PYTHONPATH` | env |  | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_FD_A18_TESTS` | env |  | compile | compile | 8dfce781 |  |
| `MB_FD_BASELINE_IR` | env |  | compile | compile | 8dfce781 |  |
| `MB_FIRESIM_LOADMEM` | env |  | compile | validation | 5d979780 |  |
| `MB_FIRESIM_LOADMEM_ARGS` | env |  | compile | validation | 5d979780 |  |
| `MB_FORCE_IGEMM` | define |  | unknown | ime, riscv, rvv, rvv_x60 | df2f52fd | if defined(MB_FORCE_IGEMM) |
| `MB_FP16_ISLANDS` | env |  | compile | compile | a3aa4e56 |  |
| `MB_FUSED_CALIB_PKL` | env |  | compile | compile | 8c5c506d |  |
| `MB_FUSED_FP16_FC` | env | 1 | compile | compile | ee41f5b4 |  |
| `MB_FUSED_HYBRID` | env | 1 | compile | compile | d428f31b |  |
| `MB_FUSED_LOWDIM_FLOAT` | env | 0 | compile | compile | 8c5c506d |  |
| `MB_FUSION_TARGET` | env |  | compile | compile | 6a6a8556 |  |
| `MB_FX_TRACER` | env |  | instrumentation | compile | 582463d1 |  |
| `MB_GANG_SPIN_ITERS` | define | 20000 | unknown | runtime | aa4279fe |  |
| `MB_GATES_NO_SYSTEMD` | env |  | compile | compile | 582463d1 | no user bus (ssh): prlimit |
| `MB_GDP_SHAPES` | env | small | instrumentation | compile | f5c23198 |  |
| `MB_GD_ALPHA` | env | 0.5 | compile | compile | f5c23198 |  |
| `MB_GD_EXTRA` | env | 0 | compile | compile | f5c23198 |  |
| `MB_GD_FRAME` | env | 0 | compile | compile | f5c23198 |  |
| `MB_GD_FUSE2` | env | 1 | compile | compile | e31e9e50 |  |
| `MB_GD_GNMM` | env | 1 | compile | compile | f5c23198 |  |
| `MB_GD_HF_HOME` | env | /scratch2/dima/lang_event/hf | compile | compile | f5c23198 |  |
| `MB_GD_KEEP` | env |  | compile | compile | f5c23198 |  |
| `MB_GD_MSDASMX` | env | 1 | compile | compile | 97a3fc57 |  |
| `MB_GD_PART` | env | image | compile | compile | f5c23198 |  |
| `MB_GD_T` | env | 16 | compile | compile | f5c23198 |  |
| `MB_GD_WATTN` | env | 1 | compile | compile | f5c23198 |  |
| `MB_GELU_MEMO_MIN` | define | 256 | unknown | rvv, rvv_f16 | c0555a02 | ifndef MB_GELU_MEMO_MIN |
| `MB_GEM_PHASE_TRACE` | define |  | instrumentation | gemmini, gemmini_q31, gemmini_q31_rvv | e3119b1f | if defined(MB_GEM_PHASE_TRACE) && defined(CONFIG_PRINTK) |
| `MB_GRAPH_CONCURRENCY` | env |  | compile | compile | 582463d1 |  |
| `MB_HALFWAY_POLL_S` | env | 1.0 | compile | compile | 582463d1 |  |
| `MB_HIMAX_DATASET` | env |  | compile | scripts | 5524c48d |  |
| `MB_HWDESC` | env |  | unknown | k3ir | 8efc0592 |  |
| `MB_HWDESC_NOSYSFS` | env |  | unknown | k3ir | 8efc0592 |  |
| `MB_IFP_4K` | define |  | unknown | ime | bd2d9ac5 | ifdef MB_IFP_4K |
| `MB_IFP_BATCH` | define | 8 | unknown | ime | 7f424794 |  |
| `MB_IFP_NOEPI` | define |  | unknown | ime | 7f424794 | if MB_IFP_BATCH > 0 && !defined(MB_IFP_QOUTER) && !defined(MB_IFP_NOEPI) |
| `MB_IFP_NO_SATN` | define |  | unknown | ime | bd2d9ac5 | ifndef MB_IFP_NO_SATN |
| `MB_IFP_PLANE_MARGIN` | define |  | unknown | ime | bd2d9ac5 | ifdef MB_IFP_PLANE_MARGIN |
| `MB_IFP_PROF` | define |  | instrumentation | ime | 7f424794 | ifdef MB_IFP_PROF   /* bench-only phase timers (rdtime, 24 MHz): pack, tiles + epilogue, compaction, calls |
| `MB_IFP_QB` | define | 128 | unknown | ime | 7f424794 | ifndef MB_IFP_QB |
| `MB_IFP_QOUTER` | define |  | unknown | ime | 7f424794 | if MB_IFP_BATCH > 0 && !defined(MB_IFP_QOUTER) && !defined(MB_IFP_NOEPI) |
| `MB_IFP_TILES_ONLY` | define |  | unknown | ime | 7f424794 | ifdef MB_IFP_TILES_ONLY   /* bench-only: time the tiles without their epilogue (output not written) |
| `MB_IFP_ZIP` | define | 1 | unknown | ime | 7f424794 | ifndef MB_IFP_ZIP |
| `MB_IGEMM_1X1` | define |  | unknown | ime, riscv, rvv, rvv_x60 | df2f52fd | if !defined(MB_IGEMM_1X1) \|\| (MB_IGEMM_1X1 == 0) |
| `MB_IME_PROF` | define |  | instrumentation | ime_k3_a100 | e65c5cf4 |  |
| `MB_INFRA_AWARE` | env | 1 | compile | compile | 582463d1 |  |
| `MB_INFRA_RETRY` | env | 1 | compile | compile | 582463d1 |  |
| `MB_INGEST_FUSED` | env | 1 | compile | compile | 582463d1 |  |
| `MB_INPUT_MAX_ABS` | env |  | compile | compile | b9f7104b |  |
| `MB_INT8_CALIB_POLICY` | env | max | compile | compile | 527a2cf5 |  |
| `MB_INT8_CAT_SHARED_SCALE` | env | 0 | unknown | compile | f5c0b511 |  |
| `MB_INT8_CLAMP_AWARE_RANGES` | env | 0 | compile | compile | 8960da72 |  |
| `MB_INT8_DUMP_ACTIVATIONS` | env |  | instrumentation | compile | 527a2cf5 |  |
| `MB_INT8_FUSE_ATTENTION` | env | 0 | compile | compile | 527a2cf5 |  |
| `MB_INT8_GELU_AWARE_RANGES` | env | 0 | compile | compile | 527a2cf5 |  |
| `MB_INT8_GOLDEN_C_FLOAT` | env | 0 | unknown | compile, k3ir | 527a2cf5 |  |
| `MB_INT8_PC_DEPTHWISE` | env | 0 | compile | compile | 8960da72 |  |
| `MB_K3_LUT_MEMO_N` | define | 128 | unknown | rvv_k3, rvv_k3_a100 | 7cea765d |  |
| `MB_KB_PYTHON` | env |  | compile | compile | 582463d1 |  |
| `MB_KB_RISCV` | env | 1 | compile | compile | 7cea765d |  |
| `MB_KB_RISCV_CACHE` | env |  | compile | compile | 7cea765d |  |
| `MB_KB_ROOT` | env |  | compile | compile | 582463d1 |  |
| `MB_LP_H` | env | 256 | compile | compile | 3a40f2c6 |  |
| `MB_LP_IMAGES` | env | /scratch2/dima/vq_light_percep/data/x3_p | compile | compile | 3a40f2c6 |  |
| `MB_LP_NET` | env | segf_cs | compile | compile | 3a40f2c6 |  |
| `MB_LP_W` | env | 448 | compile | compile | 3a40f2c6 |  |
| `MB_LSTM_MAX_HIDDEN` | define | 1024 | unknown | rvv | b098d860 | ifndef MB_LSTM_MAX_HIDDEN |
| `MB_LSTM_Q_MAX_HIDDEN` | define | 1024 | unknown | gemmini_q31, gemmini_q31_rvv, rvv | b9f7104b |  |
| `MB_MAX_RCL_TIMERS` | define | 4 | unknown | harness_microros | 46a6bce6 | ifndef MB_MAX_RCL_TIMERS |
| `MB_MUL_C1_S8_LUT_MIN` | define | 32 | unknown | gemmini_q31 | c510a476 |  |
| `MB_MUL_S8_TABLE_MIN` | define | 512 | unknown | gemmini_q31 | c510a476 |  |
| `MB_NET_COUNT` | define |  | unknown | harness_microros | 46a6bce6 | elif MB_NET_COUNT <= MB_MAX_RCL_TIMERS |
| `MB_NN_CKPT` | env |  | unknown | compile | 857e0793 |  |
| `MB_NN_CODE` | env | /scratch2/dima/k1_newnets/code | unknown | compile | 857e0793 |  |
| `MB_NN_H` | env | 128 | unknown | compile | 857e0793 |  |
| `MB_NN_IMAGES` | env | /scratch2/dima/vq_light_percep/data/x3_p | unknown | compile | 857e0793 |  |
| `MB_NN_NET` | env | fastdepth | unknown | compile | 857e0793 |  |
| `MB_NN_W` | env | 224 | unknown | compile | 857e0793 |  |
| `MB_NO_BN_FOLDING` | env | 0 | compile | compile | 707d9a77 |  |
| `MB_NO_FP16_PRELUDE` | define |  | unknown | compile | 582463d1 | ifdef MB_NO_FP16_PRELUDE |
| `MB_N_BUF_SETS` | define |  | unknown | harness_xpurt | 540e0357 |  |
| `MB_OPENCL_ARCH` | env |  | compile | compile | 582463d1 |  |
| `MB_OPENCL_CXX` | env | g++ | compile | compile | 582463d1 |  |
| `MB_OPENCL_F16_MATH` | env | auto | compile | compile | 582463d1 |  |
| `MB_OT` | define | 8 | unknown | compile | 582463d1 | ifndef MB_OT |
| `MB_PATH_EXCLUDE` | env |  | compile | compile | 582463d1 |  |
| `MB_PK` | env | f"{_GARDEN_RT}/riscv64-unknown-elf/bin/p | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_PK_DIR` | env | /scratch2/dima/loco_hybrid/sim/parkour_t | compile | compile | 24436b94 |  |
| `MB_PK_NET` | env | enc | compile | compile | 24436b94 |  |
| `MB_PLATFORM_POSIX` | define |  | build | harness_xpurt, runtime | bf1f8211 | * modelblaster_pool and every TU build with -DMB_PLATFORM_POSIX, which |
| `MB_POSIX_TICKS_PER_SEC` | define | 24000000ull | build | runtime | 2c142617 | ifndef MB_POSIX_TICKS_PER_SEC |
| `MB_PRECISION_POLICY` | env | off | compile | compile | 582463d1 |  |
| `MB_PRESEED_RECOVER` | env |  | compile | compile | dfe69b07 |  |
| `MB_PRUNE_DEAD` | env |  | compile | compile | 582463d1 |  |
| `MB_PY` | env | sys.executable | tooling | tools | 6d1e6327 | agent tooling (tools/README.md, Environment) |
| `MB_QEMU_A78_CPU` | env | cortex-a76 | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_QEMU_AARCH64` | env | shutil.which("qemu-aarch64 | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_QEMU_RISCV64` | env | shutil.which("qemu-riscv64 | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_QWEN_ALPHA` | env | 0.65 | compile | compile | d7ba7b43 |  |
| `MB_QWEN_DIR` | env | /scratch2/dima/vq_ports/ext_qwen/Qwen2.5 | compile | compile | d7ba7b43 |  |
| `MB_QWEN_GOLDEN_K` | env | 1 | compile | compile | d7ba7b43 |  |
| `MB_QWEN_GROUP` | env | 0 | compile | compile | d7ba7b43 |  |
| `MB_QWEN_HEAD_CAT` | env | 0 | compile | compile | 5c84f735 |  |
| `MB_QWEN_HEAD_CHUNKS` | env | 4 | compile | compile | 5c84f735 |  |
| `MB_QWEN_INT8` | env |  | compile | compile | d7ba7b43 |  |
| `MB_QWEN_LAYERS_TOTAL` | env |  | compile | compile | d7ba7b43 |  |
| `MB_QWEN_N` | env | 7 | compile | compile | d7ba7b43 |  |
| `MB_QWEN_PART` | env | block | compile | compile | d7ba7b43 |  |
| `MB_QWEN_REAL` | env |  | compile | compile | d7ba7b43 |  |
| `MB_QWEN_S` | env | 512 | compile | compile | d7ba7b43 |  |
| `MB_QWEN_T` | env | 32 | compile | compile | d7ba7b43 |  |
| `MB_RECURRENT_CLASS` | env |  | compile | compile | 582463d1 |  |
| `MB_REF_LIB` | env |  | compile | compile | 644a298b |  |
| `MB_REGION_DEAD_MOVE` | env | 1 | compile | compile | 582463d1 |  |
| `MB_REGION_LOOP` | env |  | compile | compile | 582463d1 |  |
| `MB_REGION_MAX_MEMBERS` | env |  | compile | compile | 582463d1 |  |
| `MB_REGION_SEED_PARALLEL` | env | 1 | compile | compile | 582463d1 |  |
| `MB_REGION_SLOTS` | env |  | compile | compile | 582463d1 |  |
| `MB_REGION_WINDOWS` | env |  | compile | compile | 582463d1 |  |
| `MB_REQUIRE_NHWC` | env |  | compile | compile | e9a17bed |  |
| `MB_RVV_CROSS` | env | _GARDEN_CROSS | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_RVV_KERNEL_MARCH` | env |  | compile | compile | 1d1a3c1a |  |
| `MB_SATURN_L2_SHARE` | define | 0 | unknown | rvv | a0ef091e |  |
| `MB_SEG_ARCH` | env | large | unknown | compile | 84ea04df |  |
| `MB_SEG_CKPT` | env |  | unknown | compile | 84ea04df |  |
| `MB_SEG_HW` | env | 180x320 | unknown | compile | 84ea04df |  |
| `MB_SEG_IMAGES` | env | /scratch2/dima/vq_light_percep/data/x3_p | unknown | compile | 84ea04df |  |
| `MB_SENT_ON_SUCCESS` | env | 1 | compile | compile | 582463d1 |  |
| `MB_SENT_RETRY_MAX` | env | 2 | compile | compile | 582463d1 |  |
| `MB_SHARD_FACTOR` | env | 1 | compile | compile | bc0845a3 |  |
| `MB_SIG_LUT_MIN` | define | 16 | unknown | rvv | b9f7104b |  |
| `MB_SMOLVLA_CAL` | env |  | compile | scripts | 5524c48d |  |
| `MB_SMOLVLA_CALIB` | env |  | compile | compile | ea73957f |  |
| `MB_SMOLVLA_FRAMES` | env |  | compile | scripts | 5524c48d |  |
| `MB_SMOLVLA_HOIST_KV` | env | 1 | compile | compile | 742631ea |  |
| `MB_SMOLVLA_IMG` | env | 256 | compile | compile | 644a298b |  |
| `MB_SMOLVLA_INPUTS` | env |  | compile | compile | 644a298b |  |
| `MB_SMOLVLA_INT8` | env |  | compile | compile | ea73957f |  |
| `MB_SMOLVLA_IR_ROOT` | env |  | compile | scripts | 5524c48d |  |
| `MB_SMOLVLA_LANG` | env | 16 | compile | compile | 644a298b |  |
| `MB_SMOLVLA_LAYERS` | env |  | compile | compile | 644a298b |  |
| `MB_SMOLVLA_MODEL` | env | lerobot/smolvla_base | compile | compile | fc417ddb | fine-tuned checkpoint path from the environment |
| `MB_SMOLVLA_PART` | env | vision | compile | compile | 644a298b |  |
| `MB_SMOLVLA_REAL` | env |  | compile | compile | 644a298b |  |
| `MB_SMOLVLA_STEPS` | env | 5 | compile | compile | ea73957f |  |
| `MB_SMOLVLA_TEST_REAL` | env |  | compile | compile | 644a298b |  |
| `MB_SMOLVLA_VLAYERS` | env |  | compile | compile | 644a298b |  |
| `MB_SMTIME_LIB` | env | /scratch/dima/spike_ime/build/libsmtime. | tooling | tools | 1d05c0f2 | K3 IME extension for Spike |
| `MB_SM_BUDGET_POLICY` | env |  | compile | compile | 582463d1 |  |
| `MB_SOFTMAX_MAX_K` | define | 1024 | unknown | rvv, rvv_f16 | f8db3e8d | ifndef MB_SOFTMAX_MAX_K |
| `MB_SOL_BENCH` | env |  | compile | compile | 582463d1 |  |
| `MB_SOL_BOUND` | env |  | compile | compile | 582463d1 |  |
| `MB_SOL_GATE` | env | off | compile | compile | 582463d1 |  |
| `MB_SOL_GOLDEN_MARGIN` | env |  | compile | compile | 582463d1 |  |
| `MB_SOL_REF` | env |  | compile | compile | 582463d1 |  |
| `MB_SOL_SLOT_FRAC` | env |  | compile | compile | 582463d1 |  |
| `MB_SOL_TOLERANCE` | env |  | compile | compile | 582463d1 |  |
| `MB_SPIKE` | env | f"{_GARDEN_RT}/bin/spike | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_SPIKE_ISA` | env | rv64gcv_zicntr_zicbop_zicboz_zfh_zvfh_zb | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_SP_T` | env | S | compile | compile | 6d82a8e3 |  |
| `MB_STRICT_SHAPES` | env |  | instrumentation | compile | 582463d1 |  |
| `MB_SUP_DEC` | env |  | unknown | compile | 68566aec | trained decoder (code/train_heads.py support_dec_*.pt) |
| `MB_SUP_GRID` | env | 26,21 | unknown | compile | d1d48ad6 |  |
| `MB_SUP_H` | env | 224 | unknown | compile | d1d48ad6 |  |
| `MB_SUP_IMAGES` | env |  | unknown | compile | d1d48ad6 |  |
| `MB_SUP_REPO` | env | facebook/dinov2-small | unknown | compile | d1d48ad6 |  |
| `MB_SUP_RES` | env | 0.10 | unknown | compile | d1d48ad6 |  |
| `MB_SUP_W` | env | 308 | unknown | compile | d1d48ad6 |  |
| `MB_TACIT_HW` | define |  | unknown | harness | b9f7104b | if defined(MB_TACIT_HW) |
| `MB_TACIT_TRACE_BUF` | define | 0x90000000UL | instrumentation | harness | b9f7104b | ifndef MB_TACIT_TRACE_BUF |
| `MB_TACIT_TRACE_MODEL` | define |  | instrumentation | harness | 4196d27a | if defined(MB_TACIT_TRACE_MODEL) |
| `MB_TEA_CKPT` | env | /scratch2/dima/loco_stairs_teacher/weigh | unknown | compile | 977120ce |  |
| `MB_TEA_DATA` | env |  | unknown | compile | 977120ce |  |
| `MB_TEA_NORM` | env | div | unknown | compile | 977120ce |  |
| `MB_TENSOR_FIDELITY_BANKS` | env |  | compile | compile | 8cb5cc2d |  |
| `MB_TEST_ARCH` | env | 75 | compile | compile | 582463d1 |  |
| `MB_TEST_KEEP` | env |  | compile | compile | 582463d1 |  |
| `MB_TEST_LLM_LOG` | env |  | compile | compile | 582463d1 |  |
| `MB_TEST_SECRET_TOKEN` | env |  | compile | compile | 582463d1 |  |
| `MB_TEST_TMP` | env | tempfile.gettempdir( | compile | compile | 582463d1 |  |
| `MB_TL_DEFINE_STORAGE` | define |  | unknown | runtime | b9f7104b |  |
| `MB_TL_MAX_EV` | define | 256 | unknown | runtime | b9f7104b | ifndef MB_TL_MAX_EV |
| `MB_TL_MAX_HARTS` | define | 2 | unknown | runtime | b9f7104b | ifndef MB_TL_MAX_HARTS |
| `MB_TL_SYNC_ROUNDS` | define | 8 | unknown | runtime | b9f7104b | ifndef MB_TL_SYNC_ROUNDS |
| `MB_TOOLING_OUT` | env | /tmp/mb_tooling_out | tooling | tools | 1d05c0f2 | agent tooling (tools/README.md, Environment) |
| `MB_TORCH_PYTHON` | env |  | compile | compile | 582463d1 |  |
| `MB_TORCH_SRC` | env |  | compile | compile | 582463d1 |  |
| `MB_UPS_F16_NODUP2` | define |  | unknown | rvv_f16 | cbd69a5e | ifndef MB_UPS_F16_NODUP2 |
| `MB_VERIFY_CACHE_DIR` | env |  | unknown | compile | 58bb3a3d |  |
| `MB_VERIFY_JOBS` | env | 1 | unknown | compile | 58bb3a3d |  |
| `MB_VIPL_ALPHA` | env | 0.0 | compile | compile | dffb782a |  |
| `MB_VIPL_CKPT` | env | /scratch2/dima/k3_stacks/dl/viplanner/mo | unknown | compile, htp | dffb782a |  |
| `MB_VIPL_FOLD_DEPTH` | env | 1 | compile | compile | dffb782a |  |
| `MB_VIPL_INPUTS` | env |  | compile | compile | dffb782a |  |
| `MB_VIPL_SAMPLE` | env | 16 | compile | compile | dffb782a |  |
| `MB_VIPL_SEM_HW` | env | 180x320 | unknown | compile | ac23e47b |  |
| `MB_VIPL_SPIKE` | env |  | compile | compile | dffb782a |  |
| `MB_VIPL_UP` | env | nearest | unknown | compile | ac23e47b |  |
| `MB_VK_ALLOW_CPU` | env |  | compile | compile | 644a298b |  |
| `MB_VK_ASYNC_COMPUTE` | env |  | compile | compile | 644a298b |  |
| `MB_VK_CHUNK_MB` | env |  | compile | compile | 644a298b |  |
| `MB_VK_DEVICE` | env |  | compile | compile | 644a298b |  |
| `MB_VK_DIRECT_CONV` | env |  | compile | compile | 644a298b |  |
| `MB_VK_DQ_TILE` | env | 0 | compile | compile | c4e48c62 |  |
| `MB_VK_ELIDE` | env | 1 | compile | compile | c4e48c62 |  |
| `MB_VK_FLUSH` | env |  | compile | compile | 644a298b |  |
| `MB_VK_GEMM` | env |  | compile | compile | 644a298b |  |
| `MB_VK_INT_DOT` | env |  | compile | compile | 644a298b |  |
| `MB_VK_LIB` | env | DEFAULT_LIB | compile | compile | 644a298b |  |
| `MB_VK_MEM` | env |  | compile | compile | 644a298b |  |
| `MB_VK_NOVEC` | env |  | compile | compile | 644a298b |  |
| `MB_VK_NO_INT_DOT` | env |  | compile | compile | 644a298b |  |
| `MB_VK_PACK` | env | 1 | compile | compile | 644a298b |  |
| `MB_VK_SKINNY` | env |  | compile | compile | 644a298b |  |
| `MB_VK_SKINNY_KU` | env |  | compile | compile | 644a298b |  |
| `MB_VK_SKINNY_KW` | env |  | compile | compile | 644a298b |  |
| `MB_VK_SKINNY_S8_NC` | env |  | compile | compile | c4e48c62 |  |
| `MB_VK_SKINNY_WG` | env |  | compile | compile | 644a298b |  |
| `MB_VK_SPLITK` | env |  | compile | compile | 644a298b |  |
| `MB_VK_SPLITK_WG` | env |  | compile | compile | 644a298b |  |
| `MB_VK_TIMEOUT_S` | env | 120 | compile | compile | 644a298b |  |
| `MB_VK_VERBOSE` | env |  | instrumentation | compile | 644a298b |  |
| `MB_WENC_CLIPS` | env |  | compile | compile | 4123e56c |  |
| `MB_WENC_CONV` | env | conv | compile | compile | 4123e56c | conv: nn.Conv1d; lin: the two convolutions as shifted-slice concat + linear |
| `MB_WENC_T` | env | 150 | compile | compile | 4123e56c |  |
| `MB_X60_SILU_SLOTS` | define | 128 | unknown | rvv_x60 | d249d451 |  |
| `MB_ZVT_MIN_N` | define | 8 | unknown | zvt | 0d7772ab |  |
| `MB_ZVT_TMAX` | define | 128 | unknown | zvt | 0d7772ab |  |

## HTP

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `HTP_ATT_TINY` | env |  | unknown | htp | 428c2958 |  |
| `HTP_BMM_HMX` | env | 0 | changes | htp | 0539e479 | bmm_strided / matmul on HMX fp16 (bounded); dav2.sh sets it |
| `HTP_C16DDR` | env | 0 | changes | htp | 24436b94 | vq-ports: stride-2 conv16 phase planes in DDR (NPU instead of the CPU reference) |
| `HTP_CHECK_KINDS` | env |  | debug | htp | f5c23198 | vq-lang-gd: check only these kinds (comma separated names); others run on the NPU |
| `HTP_CPU_KINDS` | env |  | debug | htp | 6948092f |  |
| `HTP_DAV4_ARENA_KB` | env | 3072u | unknown | htp | f87d1ed0 |  |
| `HTP_DAV4_DBG` | env | 0 | debug | htp | 384f746d | debug bits 1.. |
| `HTP_DAV4_DUMP` | env |  | instrumentation | htp | f87d1ed0 |  |
| `HTP_DAV4_NOADD2` | env |  | unknown | htp | 96d941eb |  |
| `HTP_DAV4_NOARENA` | env |  | unknown | htp | f87d1ed0 |  |
| `HTP_DAV4_NOS2D` | env |  | unknown | htp | 384f746d |  |
| `HTP_DQOLD` | env | 0 | debug | htp | 67cec00c | pre-fix dspqueue take (C595 A/B only) |
| `HTP_ELU` | env | 0 | changes | htp | 24436b94 | vq-ports: elu / relu6 on HVX (bounded, vexp) instead of the CPU reference |
| `HTP_EPI_SERIAL` | env | 0 | debug | htp | 85b4fd32 | fp32 instead of binary16 transcendental epilogues (debug) |
| `HTP_EPI_SF` | env | 0 | debug | htp | 85b4fd32 |  |
| `HTP_EWAKE_US` | env | 1000 | byte-identical | htp | bd25f170 | early-wakeup packet lead before htp_wait_release (us); -1 off |
| `HTP_F16HMX` | env | 0 (the exact K3 path; clip.sh / student. | changes | htp | 692ef143 | fp16 HMX kernel variant (linears, convs, fusions): bounded error vs the exact path; per plan, set by the runner scripts |
| `HTP_FD_ACC` | env |  | unknown | htp | 3805de7d | 1: separate vmpy / vadd (faster than vmpyacc: 249 vs 305 us on dec5) |
| `HTP_FD_CPU` | env |  | unknown | htp | 3805de7d |  |
| `HTP_FD_DBG` | env | 0 | debug | htp | 3805de7d | debug: 1 no compute, 2 no output DMA |
| `HTP_FD_DF` | env | 1 | unknown | htp | b021f97e | dataflow schedule (n2 bit 21; HTP_FD_DF=0: step loop) |
| `HTP_FD_DWR` | env | 0 | unknown | htp | b021f97e |  |
| `HTP_FD_EPU` | env | 16 | unknown | htp | f6c17f72 |  |
| `HTP_FD_EXPMB` | env | 5.0 * 1048576 | unknown | htp | c010c302 |  |
| `HTP_FD_HMXDW` | env | 0 | changes | htp | 87bb94f7 | opt-in HMX depthwise for the FastDepth decoder (fp32 sums, one rounding) |
| `HTP_FD_KTRIM` | env | 0 | unknown | htp | 4319df6d |  |
| `HTP_FD_NB` | env |  | unknown | htp | f6c17f72 |  |
| `HTP_FD_NOCASTF` | env |  | debug | htp | f6c17f72 |  |
| `HTP_FD_NOEXP` | env |  | debug | htp | c010c302 |  |
| `HTP_FD_NOFUSE` | env |  | debug | htp | 3805de7d |  |
| `HTP_FD_NOHEAD` | env |  | debug | htp | 3805de7d | the head: HVX dot kind MBH_FDH |
| `HTP_FD_NOHEADF` | env |  | debug | htp | 3805de7d |  |
| `HTP_FD_NORELU6` | env |  | debug | htp | 3805de7d |  |
| `HTP_FD_NOSKIP` | env |  | debug | htp | b3240235 |  |
| `HTP_FD_NOSTEM` | env |  | debug | htp | 3805de7d |  |
| `HTP_FD_NOTILE` | env |  | debug | htp | 4319df6d |  |
| `HTP_FD_NOWPF` | env |  | debug | htp | b021f97e |  |
| `HTP_FD_PKU` | env | 16 << 8 | unknown | htp | f6c17f72 |  |
| `HTP_FD_R0` | env |  | unknown | htp | f6c17f72 |  |
| `HTP_FD_SEG` | env |  | unknown | htp | f6c17f72 |  |
| `HTP_FD_STEMR` | env | 16 | unknown | htp | f6c17f72 | pipelined stem: output rows per band (0: serial) |
| `HTP_FD_STEMTR` | env | 0 | unknown | htp | b021f97e | debug: stem per-step trace (an FDX row) |
| `HTP_FD_TL` | env | -1 | unknown | htp | b021f97e |  |
| `HTP_FORCE_CPU` | env |  | debug | htp | 6ce935cf |  |
| `HTP_FWD` | env | 1 | byte-identical | htp | 57333f3f | VTCM output forwarding in WPF ranges (0 off) |
| `HTP_HANDOFF` | env | 1 | byte-identical | htp | 57333f3f | output handoff in WPF ranges (0 off); forced off by the 2d76c3ef guard where it was nondeterministic |
| `HTP_HANDOFF_FORCE` | env | 0 | debug | htp | 2d76c3ef | skip the WPF handoff guard (reproduces the nondeterminism; repro only) |
| `HTP_HOIST` | env | 0 | byte-identical | htp | 411c4200 | vq-dlm-resident DDPM loop hoisting (md5 identical on 64 windows) |
| `HTP_LDBG` | env |  | debug | htp | 6948092f |  |
| `HTP_LIN_MINM` | env |  | debug | htp | 6948092f |  |
| `HTP_LLM_DBG` | env | 0 | debug | htp | 5c84f735 |  |
| `HTP_LLM_DUMP` | env |  | instrumentation | htp | 5c84f735 |  |
| `HTP_LLM_HEADFIRST` | env |  | debug | htp | 5c84f735 |  |
| `HTP_LNFUSE` | env | 1 | byte-identical | htp | 428c2958 | layer norm in the fp16 HMX linear epilogue (same arithmetic as the HVX norm) |
| `HTP_LSTAT` | env |  | instrumentation | htp | 97304b2e |  |
| `HTP_LSTAT_OP` | env |  | instrumentation | htp | eae9d39b | one op alone (its inputs from the run above) |
| `HTP_MBDIAG` | env |  | instrumentation | htp | 67cec00c | r6-hang: executor state block (C595) |
| `HTP_MBDL` | env |  | unknown | htp | d9181ee9 |  |
| `HTP_MBONLY` | env | 1 | byte-identical | htp | b6255692 | mailbox-only dispatch for whole-graph ranges (r5-stu default) |
| `HTP_MBPART` | env | 1 | byte-identical | htp | 67cec00c | partial / per-op ranges on the mailbox (round-6 default) |
| `HTP_MBRECOVER` | env |  | debug | htp | 67cec00c |  |
| `HTP_MSDA_DBG` | env | 0 | debug | htp | 815b47cd | timing experiments only |
| `HTP_MSDA_VX` | env |  | unknown | htp | 815b47cd | 1: table path (faster: 14.7 vs 20.9 ms) |
| `HTP_NOATT` | env |  | debug | htp | 85b4fd32 |  |
| `HTP_NOCONVK` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NOCONVRES` | env |  | debug | htp | 211b3e86 |  |
| `HTP_NOCONVT16` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NODWC` | env |  | debug | htp | 24436b94 |  |
| `HTP_NOEPI` | env |  | debug | htp | 692ef143 |  |
| `HTP_NOFUSE` | env |  | debug | htp | ae6e1a1d |  |
| `HTP_NOI2C` | env |  | debug | htp | eae9d39b |  |
| `HTP_NOLINP` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NOLNF` | env |  | debug | htp | 211b3e86 |  |
| `HTP_NOLSADD` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NOMMW` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NOMSDA` | env |  | debug | htp | f5c23198 |  |
| `HTP_NONORM4` | env | 0 | debug | htp | 6708ee46 | four-row interleaved norm off (byte-identical either way) |
| `HTP_NOP1HI` | env |  | debug | htp | 211b3e86 |  |
| `HTP_NOPATCH` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NOPWC` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NORSZH` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NOSDPAIO` | env |  | debug | htp | 6708ee46 |  |
| `HTP_NOSIN` | env | 20 | debug | htp | f5c23198 | vq-lang-gd: rsqrt on HVX (3 Newton steps) |
| `HTP_NOSPIN` | env |  | debug | htp | af71d25c |  |
| `HTP_NOWATTN` | env |  | debug | htp | f5c23198 |  |
| `HTP_NOWT32` | env |  | debug | htp | 10055d8a | direct Q^T / V^T tiles (data movement only) */            /* pass-1 maxima from the hi key limb (bounded class) |
| `HTP_NO_GLUE` | env |  | debug | htp | 6948092f |  |
| `HTP_OPS` | env | 1 << 30 | debug | htp | 6948092f | debug: NPU only for ops < N |
| `HTP_PAD_MB` | env |  | debug | htp | 97304b2e | debug: large-arena effects |
| `HTP_PROF` | env |  | instrumentation | htp | 6948092f |  |
| `HTP_PWR` | env | 1 (burst) | byte-identical | htp | 6948092f | HAP power vote |
| `HTP_Q8ARENA_CUTS` | env |  | unknown | htp | cd23601e |  |
| `HTP_Q8ARENA_DUMP` | env |  | instrumentation | htp | 2eb988f0 |  |
| `HTP_Q8ARENA_KB` | env | rtbit ? 5120 : 3584 | unknown | htp | 2eb988f0 |  |
| `HTP_Q8DIRONLY` | env |  | debug | htp | 2eb988f0 | debug: direct read on one op |
| `HTP_Q8RT_L2` | env | 0 | unknown | htp | 68b8de27 | layer 2 on RT: measured ~0 gain (Tpr = 2 HMX waste) |
| `HTP_Q8STAT` | env |  | instrumentation | htp | 64003339 | reset the q8 counters (timed loop) |
| `HTP_Q8V` | env | 4024574959 (ViPlanner, set by board/pair | unknown | htp | 6414fd7c | q8 option word |
| `HTP_Q8X` | env | 0x40805f3 (ViPlanner, set by board/paire | unknown | htp | 2eb988f0 | q8 (static W8A8) scheduling options |
| `HTP_REUSE` | env | 0 | byte-identical | htp | c772f5d5 | arena liveness reuse (prepares twice; falls back to distinct tensors when decisions differ) |
| `HTP_RSTAT` | env |  | instrumentation | htp | 428c2958 |  |
| `HTP_RSTAT_SEQ` | env |  | instrumentation | htp | b6255692 | r4-stu: the per-step range series |
| `HTP_SDPA_HMX` | env | 0 | changes | htp | eae9d39b | sdpa on HMX fp16 (bounded, rel-L2 8.2e-4 vs 7.5e-4 on DA-V2); dav2.sh sets it |
| `HTP_SDPA_KV_HVX` | env |  | unknown | htp | 18d88bdb |  |
| `HTP_SDPA_NOKC` | env | 0 | debug | htp | eae9d39b | key centring off (debug) |
| `HTP_SDPA_NOPIPE` | env | 1 | debug | htp | 85b4fd32 |  |
| `HTP_SDPA_SFEXP` | env | 0 | debug | htp | 85b4fd32 |  |
| `HTP_SDPA_VIAKV` | env | 0 | changes | htp | 51eae0bf | vq-ports: equal-length sdpa through the explicit-stride HMX attention (mbh_attn16); the unequal-length path always uses it |
| `HTP_SHAPES` | env |  | instrumentation | htp | eae9d39b | shape line for per-shape attribution |
| `HTP_SPIN` | env | 0 | byte-identical | htp | 23f800a1 | spin variant (arm ours_spin) |
| `HTP_STU` | env | 0x7c | byte-identical | htp | 24384174 | student fast-path flag bits (r5-stu default; 0 opts out) |
| `HTP_TF_ADSTAT` | env |  | instrumentation | htp | a1177a5d | r3 mbh_attn16d counters (they reuse the linear slots) |
| `HTP_TF_ATT1P` | env |  | unknown | htp | 0337b642 | opt-in single-pass scores (numerics change) |
| `HTP_TF_CONVNB` | env | 4 | unknown | htp | c02dbcac |  |
| `HTP_TF_CONVNBG` | env | 0 | unknown | htp | f93ca178 | generic conv16 |
| `HTP_TF_LN2P` | env |  | unknown | htp | f93ca178 | opt-in two-pass fused layer norm (numerics change) |
| `HTP_TF_NOATTD` | env |  | debug | htp | a1177a5d | r3: one continuous pipeline per op (mbh_attn16d, byte-identical) |
| `HTP_TF_NOATTF` | env |  | debug | htp | dfb91be2 |  |
| `HTP_TF_NOBAND` | env |  | debug | htp | c02dbcac |  |
| `HTP_TF_NOCONVTV` | env |  | debug | htp | 9870c39a |  |
| `HTP_TF_NOKC` | env |  | debug | htp | dfb91be2 | experiment: no key centring (one key limb; numerics change) |
| `HTP_TF_NOLINX` | env |  | debug | htp | dfb91be2 |  |
| `HTP_TF_NOLN4` | env |  | debug | htp | c02dbcac | fused layer norms one row at a time (ln_rows4 off) |
| `HTP_TF_NOLNFA` | env |  | debug | htp | dfb91be2 |  |
| `HTP_TF_NOMERGE` | env |  | debug | htp | b52fcd53 |  |
| `HTP_TF_NOP1HI` | env |  | debug | htp | dfb91be2 |  |
| `HTP_TF_NOPIPE` | env |  | debug | htp | dfb91be2 | cross-group pipelined mbh_attn16c (byte-identical) |
| `HTP_TF_NOR4` | env |  | debug | htp | e8266dd8 | r4-clip: old softmax exp / sums and transposes (opt-out) |
| `HTP_TF_NOWES` | env |  | debug | htp | dfb91be2 |  |
| `HTP_TF_NOWT32` | env |  | debug | htp | dfb91be2 |  |
| `HTP_TF_PFSKIP` | env |  | unknown | htp | a4d2348f |  |
| `HTP_TF_R4K0` | env |  | unknown | htp | e8266dd8 | r4-clip: old key mean / centring |
| `HTP_TF_R4T0` | env |  | unknown | htp | e8266dd8 | r4-clip: old output DMA order (all in the tail) |
| `HTP_TF_R4Z0` | env |  | unknown | htp | e8266dd8 | r4-clip: old staging zeroing / DMA order |
| `HTP_TF_RCSWAP` | env |  | unknown | htp | 6ecf3a41 |  |
| `HTP_TF_RZMM` | env |  | unknown | htp | f93ca178 | opt-in: byte-identical, measured break-even (1.19 vs 1.22 ms) |
| `HTP_TF_VERBOSE` | env |  | instrumentation | htp | c02dbcac |  |
| `HTP_TIMEOUT_MS` | env | 20000 | byte-identical | htp | ae6e1a1d | host wait timeout |
| `HTP_TRACE` | env |  | instrumentation | htp | 428c2958 | one more step with per-op DSP stamps (probe 23) |
| `HTP_TRACE_GAP_US` | env | 0 | instrumentation | htp | 24384174 | host gap before each run |
| `HTP_TRACE_IO` | env |  | instrumentation | htp | 24384174 |  |
| `HTP_TRACE_LOOP` | env | -1 | instrumentation | htp | 24384174 |  |
| `HTP_TRACE_N` | env | 5 | instrumentation | htp | 24384174 |  |
| `HTP_UNITTRACE` | env |  | instrumentation | htp | 784189f7 |  |
| `HTP_UNITTRACE_EXEC` | env | 40 | instrumentation | htp | 784189f7 |  |
| `HTP_UNITTRACE_MB` | env | 256 | instrumentation | htp | 784189f7 |  |
| `HTP_UNITTRACE_OUT` | env | unittrace | instrumentation | htp | 784189f7 |  |
| `HTP_VERBOSE` | env |  | instrumentation | htp | 6948092f |  |
| `HTP_VOWN` | env | 1 | byte-identical | htp | 9f8a69b0 | VTCM owner tracking across graphs (init bit 28 when 0) |
| `HTP_WAKE` | env | 1 (on since 2026-11-30, Q273 / Q377) | byte-identical | htp | 5e0aa23a | wake dispatch scheme (init bit 15); 0 = the old default |
| `HTP_WAKE_LEAD_US` | env | 50 | byte-identical | htp | 5e0aa23a | pre-wake lead before a release (us) |
| `HTP_WAKE_US` | env | 0 (kernel default 100) | byte-identical | htp | 5e0aa23a | worker spin window of the wake scheme (us) |
| `HTP_WORKERS` | env | 4 | byte-identical | htp | 6948092f | HVX worker threads |
| `HTP_WPF` | env | on when HTP_F16HMX=1 and the graph is de | byte-identical | htp | 428c2958 | cross-op weight prefetch ring; per graph HTP_WPF_<tag>; nondeterminism with output handoff + fused HMX attention + M > 32 linears is guarded (2d76c3ef) |
| `HTP_WPF_CAP` | env |  | unknown | htp | 428c2958 | prefetch descriptor chunk / bytes in flight |
| `HTP_WPF_CHUNK` | env |  | unknown | htp | 428c2958 | prefetch descriptor chunk / bytes in flight |
| `HTP_WPF_KB` | env | 4096 | byte-identical | htp | 428c2958 | prefetch ring size (KB); per graph HTP_WPF_KB_<tag> |
| `HTP_XSPIN` | env | 1 | byte-identical | htp | bd25f170 | DSP executor polling of the dspqueue (init bit 14); 0 opts out |

## MODELBLASTER

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MODELBLASTER_ACT_PERCENTILE` | env |  | compile | compile | 1c54da6d |  |
| `MODELBLASTER_AI_CPUS` | define | "" | build | harness_linux, harness_xpurt, k3ir, runtime, scripts | 2a37f69b | .o -lm -lpthread |
| `MODELBLASTER_AI_THREAD_PATH` | env |  | unknown | runtime | 2a37f69b |  |
| `MODELBLASTER_BOARD_FLOCK` | env |  | compile | scripts, validation | a746b46f |  |
| `MODELBLASTER_BOARD_IDLE` | env |  | compile | validation | a746b46f |  |
| `MODELBLASTER_BOARD_LOCK` | env |  | compile | scripts | e65c5cf4 |  |
| `MODELBLASTER_CPU` | env |  | unknown | harness_linux | f5698ad6 |  |
| `MODELBLASTER_CURATED_VERIFY` | env | 1 | compile | compile | 62e7b7e1 |  |
| `MODELBLASTER_DISABLE_UNMANGLED` | define |  | build | harness_xpurt | 1c54da6d |  |
| `MODELBLASTER_DRONET_CALIB` | env |  | compile | compile | b9f7104b |  |
| `MODELBLASTER_DRONET_CHANNELS` | env | 3 | compile | compile | b9f7104b |  |
| `MODELBLASTER_DRONET_CKPT` | env |  | compile | compile | 1c54da6d |  |
| `MODELBLASTER_DRONET_INPUT` | env | 112 | compile | compile | c49d2101 |  |
| `MODELBLASTER_EXTRA_CMAKE_ARGS` | env |  | compile | compile | f74cb944 |  |
| `MODELBLASTER_FASTDEPTH_CALIB` | env |  | compile | compile | ac87ee69 |  |
| `MODELBLASTER_FASTDEPTH_CKPT` | env |  | compile | compile | b4afc935 |  |
| `MODELBLASTER_FASTDEPTH_DECODER_CH` | env | 64 | compile | compile | 4ca938fd |  |
| `MODELBLASTER_FASTDEPTH_DRONET_INPUT` | env | 128 | compile | compile | 5d1cacf0 |  |
| `MODELBLASTER_FASTDEPTH_INPUT` | env | 128 | compile | compile | 4ca938fd |  |
| `MODELBLASTER_FASTDEPTH_MIXED` | env | 0 | compile | compile | 8dfce781 |  |
| `MODELBLASTER_FASTDEPTH_NYU_DIR` | env |  | compile | compile | 8960da72 |  |
| `MODELBLASTER_FASTDEPTH_PRETRAINED` | env | 0 | compile | compile | b4afc935 |  |
| `MODELBLASTER_FASTDEPTH_SKIPS` | env | 0 | compile | compile | b4afc935 |  |
| `MODELBLASTER_FASTDEPTH_WIDTH_MULT` | env | 0.25 | compile | compile | 4ca938fd |  |
| `MODELBLASTER_FUSED_CKPT` | env | _CKPT | compile | compile | 0c1a619b |  |
| `MODELBLASTER_GATENET_CALIB` | env |  | unknown | compile | 2ba6bc17 |  |
| `MODELBLASTER_GATENET_CKPT` | env | _CKPT | unknown | compile | 2ba6bc17 |  |
| `MODELBLASTER_GEMMINI_CONFIG` | env | default16x16 | compile | compile | 5d979780 |  |
| `MODELBLASTER_GEMMINI_LIB` | env | _GEMMINI_LIB_FALLBACK | compile | compile | 1c54da6d |  |
| `MODELBLASTER_GEMMINI_Q31_ACC_SCALE` | define |  | build | gemmini, gemmini_q31, gemmini_q31_rvv | 1c54da6d | ifdef MODELBLASTER_GEMMINI_Q31_ACC_SCALE |
| `MODELBLASTER_GEMMINI_SPIKE` | env |  | compile | compile | 1c54da6d |  |
| `MODELBLASTER_IME2_TILES` | env | 1 | compile | compile | 7cea765d |  |
| `MODELBLASTER_ITERS` | env |  | unknown | harness_linux | 6302a74b |  |
| `MODELBLASTER_K1_CPU` | env |  | compile | validation | f5698ad6 |  |
| `MODELBLASTER_K1_HOST` | env | k1 | compile | scripts | f5698ad6 |  |
| `MODELBLASTER_K1_REMOTE_ROOT` | env | /root/mb_k1 | compile | scripts | f5698ad6 |  |
| `MODELBLASTER_K3_SHARD_TILES` | env | 1 | compile | compile | 7cea765d |  |
| `MODELBLASTER_LOCAL_FLOCK` | env |  | compile | validation | a746b46f |  |
| `MODELBLASTER_MLP_CONTROL_CKPT` | env | _DEFAULT_CKPT | compile | compile | 1c54da6d |  |
| `MODELBLASTER_MLP_HIDDEN` | env | 256,128,64 | compile | compile | c49d2101 |  |
| `MODELBLASTER_MOBILENETV2_INPUT` | env | 96 | compile | compile | 1c54da6d |  |
| `MODELBLASTER_MOBILENETV2_NUM_CLASSES` | env | 1000 | compile | compile | 1c54da6d |  |
| `MODELBLASTER_MOBILENETV2_WIDTH_MULT` | env | 0.25 | compile | compile | 1c54da6d |  |
| `MODELBLASTER_OCTO_ATTN` | env | sdpa | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_BRIDGE` | env |  | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_CKPT` | env |  | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_GN` | env | native | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_GOAL` | env | 0 | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_LAYERS` | env | 12 | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_MASK_NEG` | env | 10.0 | compile | compile | 44b5c3c4 |  |
| `MODELBLASTER_OCTO_NORM` | env | 1 | compile | compile | 77196e8f |  |
| `MODELBLASTER_OCTO_PART` | env | full | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_PRIMARY` | env | 256 | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_SPLITFC` | env | 0 | compile | compile | fe5ee473 |  |
| `MODELBLASTER_OCTO_TIME` | env | fourier | compile | compile | 77196e8f |  |
| `MODELBLASTER_OCTO_WINDOW` | env | 2 | compile | compile | 8226f0fa |  |
| `MODELBLASTER_OCTO_WRIST` | env | 128 | compile | compile | 8226f0fa |  |
| `MODELBLASTER_PIN_HART` | define | 1 | build | harness | a33b974f | ifndef MODELBLASTER_PIN_HART |
| `MODELBLASTER_PLATFORM_LINUX` | define |  | build | harness_linux, k3ir, runtime, scripts | 2c142617 |  |
| `MODELBLASTER_POOL_THREADS` | env |  | unknown | harness_linux, harness_xpurt | 1c54da6d |  |
| `MODELBLASTER_PROFILE_ITERS` | define | 1 | instrumentation | harness | b9f7104b | ifndef MODELBLASTER_PROFILE_ITERS |
| `MODELBLASTER_RACE_PLANNER_CALIB` | env |  | unknown | compile | 2ba6bc17 |  |
| `MODELBLASTER_RACE_PLANNER_CKPT` | env | _CKPT | unknown | compile | 2ba6bc17 |  |
| `MODELBLASTER_REMOTE_WRAP` | env |  | compile | validation | aa4279fe |  |
| `MODELBLASTER_RVV_IHWOC_WEIGHTS` | define |  | build | ime, rvv_x60 | 1c54da6d | if defined(MODELBLASTER_RVV_IHWOC_WEIGHTS) |
| `MODELBLASTER_SMOLVLA_DEVICE` | env | _DEFAULT_DEVICE | compile | compile | 253a2ca6 |  |
| `MODELBLASTER_SMOLVLA_IMAGE_HW` | env |  | compile | compile | 253a2ca6 |  |
| `MODELBLASTER_SMOLVLA_MODEL_ID` | env |  | compile | compile | 253a2ca6 |  |
| `MODELBLASTER_SMOLVLA_PROMPT_LEN` | env |  | compile | compile | 253a2ca6 |  |
| `MODELBLASTER_SSH_CONFIG` | env |  | compile | scripts, validation | 2a37f69b |  |
| `MODELBLASTER_USE_POOL` | define |  | build | harness_linux, harness_xpurt | 1c54da6d |  |
| `MODELBLASTER_VINT_ALL_INT8` | env |  | compile | compile | 7cea765d |  |
| `MODELBLASTER_VINT_CFG` | env | _DEFAULT_CFG | compile | compile | 1c54da6d |  |
| `MODELBLASTER_VINT_CKPT` | env | _DEFAULT_CKPT | compile | compile | 1c54da6d |  |
| `MODELBLASTER_VINT_GOALS` | env | 1 | compile | compile | b9f7104b |  |
| `MODELBLASTER_VINT_OBS_DATASET` | env |  | compile | compile | 1c54da6d |  |
| `MODELBLASTER_VINT_VARIANT` | env | stateless | compile | compile | b9f7104b |  |
| `MODELBLASTER_VITFLY_MODELS` | env | vitfly/models | compile | compile | 388a4993 |  |
| `MODELBLASTER_XPURT_STREAM` | define |  | build | harness_xpurt | ffefb56c |  |
| `MODELBLASTER_XPURT_TRACE` | define |  | instrumentation | harness_xpurt | 1c54da6d |  |
| `MODELBLASTER_YOLOV8N_CALIB_DIR` | env |  | compile | compile | f6db403c |  |
| `MODELBLASTER_YOLOV8N_CALIB_IMAGE` | env |  | compile | compile | f6db403c |  |
| `MODELBLASTER_YOLOV8N_INPUT` | env | 160 | compile | compile | 1c54da6d |  |
| `MODELBLASTER_YOLOV8N_NC` | env | 80 | compile | compile | 1c54da6d |  |
| `MODELBLASTER_YOLOV8N_PRETRAINED` | env | 1 | compile | compile | 1c54da6d |  |
| `MODELBLASTER_YOLOV8N_WEIGHTS` | env | STOCK_WEIGHTS | compile | compile | 644fe217 |  |
| `MODELBLASTER_YOLOV8WD_WEIGHTS_DIR` | env | /scratch2/dima/hw_suite/wp1/yolo/weights | unknown | compile | 3211e7d0 |  |
| `MODELBLASTER_YOLOV8X_WEIGHTS` | env | yolov8x.pt | compile | compile | 21ec611e |  |
| `MODELBLASTER_ZVT_SPIKE` | env |  | compile | compile | 2657f3b5 |  |

## AOCL

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `AOCL_ANYDEV` | env | CL_DEVICE_TYPE_GPU, 1, &aocl_dev, NULL | debug | adreno | bce84500 |  |
| `AOCL_CACHE` | env | home ? home : "/tmp | unknown | adreno | 76cf8db5 |  |
| `AOCL_CL_OPTS` | env |  | unknown | adreno | 76cf8db5 |  |
| `AOCL_CNN` | env | 0 | unknown | adreno | 8b8cf914 | fused CNN path for the whole graph (aocl_cnn.c) |
| `AOCL_CNN_BUF` | env |  | unknown | adreno | 8b8cf914 |  |
| `AOCL_CNN_HCH` | env |  | unknown | adreno | 8b8cf914 |  |
| `AOCL_CNN_HM` | env |  | unknown | adreno | 8b8cf914 |  |
| `AOCL_CNN_LWS` | env |  | unknown | adreno | 8b8cf914 |  |
| `AOCL_CNN_MERGE` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_CNN_MERGE_MAXP` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_CNN_NOFUSE` | env |  | unknown | adreno | 8b8cf914 |  |
| `AOCL_CNN_OB2` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_CNN_OCFAST` | env |  | unknown | adreno | 8b8cf914 |  |
| `AOCL_CNN_PU4` | env |  | unknown | adreno | 34886939 |  |
| `AOCL_CNN_ROLL` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_CNN_STEM` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_CNN_TP` | env |  | unknown | adreno | 8b8cf914 |  |
| `AOCL_CNN_TUNE` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_CNN_TUNED` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_CNN_VERBOSE` | env |  | instrumentation | adreno | 8b8cf914 |  |
| `AOCL_CONV` | env | im2col8 + convg | changes | adreno | e4c1ff18 | conv variant: h = convh (implicit GEMM), i = im2col image + gemm8 (different summation order) |
| `AOCL_CPU_KINDS` | env |  | debug | adreno | 76cf8db5 |  |
| `AOCL_CPU_UPS` | env | prep_ups(G, op, o | debug | adreno | bce84500 |  |
| `AOCL_FLUSH_FIRST` | env | 0 | unknown | adreno | 0becc01d |  |
| `AOCL_I2C_MB` | env | 96 | byte-identical | adreno | a619ae6c | im2col scratch (MB) |
| `AOCL_KEEPWARM_MS` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_KINFO` | env |  | instrumentation | adreno | 8b8cf914 | per-fibre footprint: the A623 reports registers as private memory |
| `AOCL_NOBMM2` | env | 0 | debug | adreno | 76cf8db5 |  |
| `AOCL_NOBMMI` | env | 0 | debug | adreno | 1342e6d2 |  |
| `AOCL_NOCACHE` | env | fopen(path, "rb | debug | adreno | 76cf8db5 |  |
| `AOCL_NOCOAL` | env | 0 | byte-identical | adreno | 3568ae8a | drop -qcom-enable-aggressive-coalescing (same numerics) |
| `AOCL_NOCONVH` | env | 0 | debug | adreno | 76cf8db5 |  |
| `AOCL_NOCONVTS4` | env |  | debug | adreno | 684d6fba |  |
| `AOCL_NOGEMM8` | env | 0 | debug | adreno | 76cf8db5 |  |
| `AOCL_NOTRANS` | env | 0 | byte-identical | adreno | 57cb6659 | vq-ports tiled transpose off (byte-identical either way) |
| `AOCL_PERF_HINT` | env | unset | byte-identical | adreno | cb4097c9 | cl_qcom_perf_hint context property (high / normal / low) |
| `AOCL_PERIOD_MS` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_PLATFORM` | env |  | unknown | adreno | 76cf8db5 |  |
| `AOCL_PREWARM_MS` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_PROF` | env |  | instrumentation | adreno | 76cf8db5 |  |
| `AOCL_REC` | env | 0 | byte-identical | adreno | 76cf8db5 | whole-graph replay through cl_qcom_recordable_queues |
| `AOCL_S8_INLINE_EPI` | env | 0 | unknown | adreno | 07ba714c |  |
| `AOCL_SDPA_NAIVE` | env | 0 | debug | adreno | e4c1ff18 | one-kernel sdpa (A/B) |
| `AOCL_SHAPES` | env |  | instrumentation | adreno | 6b732585 | op parameters + launch geometry of every kernel |
| `AOCL_SM2` | env | 0 | changes | adreno | 8e8c08e0 | vq-offload sub-group softmax rows (exp * 1/sum) |
| `AOCL_SPLITK` | env | 0 | changes | adreno | 1342e6d2 | split-K GEMM (different summation order) |
| `AOCL_VERBOSE` | env |  | instrumentation | adreno | 76cf8db5 |  |
| `AOCL_WAIT` | env |  | unknown | adreno | 0becc01d |  |
| `AOCL_WARM_US` | env | 200 | unknown | adreno | 0becc01d |  |

## K3

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `K3_ATTN_DBG` | env |  | debug | k3ir | 7009d5ce |  |
| `K3_ATTN_PB` | env |  | debug | k3ir | 1149b8c6 |  |
| `K3_ATTN_PF` | env |  | debug | k3ir | c0485e82 |  |
| `K3_ATTN_PH` | env |  | debug | k3ir | c0485e82 |  |
| `K3_BIL_DBG` | env |  | debug | k3ir | f0d392e5 |  |
| `K3_DCONV_DBG` | env |  | debug | k3ir | 6736c8a2 |  |
| `K3_DC_DBG` | env |  | debug | k3ir | 8c743e93 |  |
| `K3_DC_LIST` | env |  | instrumentation | k3ir | 8c743e93 |  |
| `K3_DC_PROF` | env |  | instrumentation | k3ir | 8c743e93 |  |
| `K3_EPIK1_DBG` | env |  | unknown | k3ir | 3279fd33 |  |
| `K3_GEMM_DBG` | env |  | debug | k3ir | 20e709af |  |
| `K3_GEMM_SHAPES` | env |  | instrumentation | k3ir | f9a418fa |  |
| `K3_HIO_DBG` | env |  | debug | k3ir | 5bf97be5 | idle-opt A100 IME GEMM timing decomposition (renamed from K3_HIME_DBG in the consolidated branch; the k3_a100ime --hime path uses --hime-dbg) |
| `K3_HSMM_DBG` | env |  | debug | k3ir | 6d5d81fb |  |
| `K3_I2CQ_DBG` | env |  | debug | k3ir | 11699589 |  |
| `K3_I2CQ_GRP` | env |  | debug | k3ir | 92c4cc55 |  |
| `K3_I2PX_DBG` | env |  | debug | k3ir | 877a50f9 |  |
| `K3_I2PX_PH` | env |  | debug | k3ir | 12e81277 |  |
| `K3_KO_DBG` | env |  | unknown | k3ir | 3279fd33 |  |
| `K3_LAY_SKIPK` | env |  | debug | k3ir | 12e81277 | probe (k3_kernopt10): ",K1,K2," not packed |
| `K3_NO_IME` | define |  | build | k3ir | e461730e | harness_k3ir build without the IME kernels (make spike); int8 GEMMs exact either way |
| `K3_OPINFO` | env |  | instrumentation | k3ir | 190b7fe9 | k3_kernopt9: operand shapes for the per-op tables |
| `K3_Q8_PROF` | env |  | unknown | k3ir | ee07ccfd |  |
| `K3_Q8_TICK_MHZ` | env | 24.0 | unknown | k3ir | c3fe2bec |  |
| `K3_S8_PROF` | env |  | instrumentation | k3ir | a4d5fe71 |  |
| `K3_SDPA_PROF` | env |  | unknown | k3ir | bcd0d558 |  |
| `K3_SILU_FAST_DBG` | env |  | debug | k3ir | 8c743e93 |  |
| `K3_SPIKE` | define |  | build | k3ir | 82687699 | harness_k3ir build for Spike + pk with the K3 IME extension (single thread, no TCM / AI DMA) |
| `K3_T2_DBG` | env |  | debug | k3ir | 88791845 |  |
| `K3_X34_DBG` | env |  | debug | k3ir | 9d64eee8 |  |

## KERNELBLASTER

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `KERNELBLASTER_BUILD_CACHE` | env | os.environ.get("MB_BUILD_CACHE",  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_BUILD_CACHE_MAX_GB` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_BUILD_CACHE_NEG_TTL` | env | 3600 | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_BUILD_CACHE_STATS_DIR` | env |  | instrumentation | compile | 582463d1 |  |
| `KERNELBLASTER_CLOCK_GUARD` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_EXPERIMENT_INGEST` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_EXPERIMENT_PROMPT` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_EXPERIMENT_RECORD` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_GPU_FLOCK` | env | 1 | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_GPU_LOCK_DIR` | env | /dev/shm | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_MULTISLOT_ROLLOUT_ACCEPT` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_MULTISLOT_ROLLOUT_RESYNC` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_MULTITURN` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_MULTITURN_BUDGET` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_NCU_CLOCK_CONTROL` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_REMOTE_BUILD` | env |  | tooling | compile | 582463d1 |  |
| `KERNELBLASTER_SEED_MINED` | env |  | tooling | compile | 582463d1 |  |

## CLI

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `--attn` | cli | 0 | changes | k3ir |  | k3ir: 1 fused fp32 attention (byte-identical to the unfused chain); 3 / 6 int8 IME attention with 16-bit P (6: 16-bit Q too: numerics change); 5 / 7 auto by key |
| `--check` | cli | off | instrumentation | k3ir |  | k3ir / htp: every exact kind recomputed with the reference C, compared byte for byte |
| `--dconv` | cli | off | changes | k3ir |  | k3ir: int8 GEMMs of convs as direct convs (opt-in numerics) |
| `--epi-f32` | cli | 0 | changes | k3ir |  | k3ir NEON: fp32 epilogue (not --check exact) |
| `--f16-epi` | cli | 1 | byte-identical | k3ir |  | k3ir: fp16 outputs stored from the int8 GEMM epilogue (0: fp32 view + conversion pass) |
| `--f16-math` | cli | 0 | changes | k3ir |  | k3ir NEON: fp16 FMLA attention / bmm |
| `--fuse-rowq` | cli | off | byte-identical | k3ir |  | k3ir: row op + quantize fusion |
| `--hime` | cli | off | changes | k3ir |  | k3ir (K3): fp16 GEMMs on IME (opt-in numerics) |
| `--neon-gemm` | cli | 0 | debug | k3ir |  | k3ir NEON: timing probes (outputs wrong) |
| `--neon-lut` | cli | 1 | changes | k3ir |  | k3ir NEON: 0 = vector math instead of binary16 tables (exactness off) |
| `--pool` | cli | 0 (dynamic) | byte-identical | k3ir |  | k3ir: static-split dispatch |
| `--prof` | cli | off | instrumentation | k3ir |  | k3ir / htp / aocl: per-op profile |
| `--spin-log2` | cli | 22 | byte-identical | k3ir |  | k3ir: idle-worker spin budget |

## FIRESIM

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `FIRESIM_ENV` | env |  | tooling | microbench, optimize, runtime, validation | 38bc6c74 |  |
| `FIRESIM_FAULT_SETTLE` | env | 5.0 | tooling | validation | f2067496 |  |
| `FIRESIM_PROJECT` | env | modelblaster | tooling | validation | 4d261edf |  |
| `FIRESIM_QUEUE` | env | 0 | tooling | validation | 94956966 |  |
| `FIRESIM_QUEUE_BIN` | env |  | tooling | validation | 94956966 |  |
| `FIRESIM_QUEUE_PRIORITY` | env | 5 | tooling | validation | 94956966 |  |
| `FIRESIM_QUEUE_TIMEOUT` | env |  | tooling | validation | 0ac7a718 |  |
| `FIRESIM_ROOT` | env |  | tooling | microbench, optimize, runtime, scripts, validation | 38bc6c74 |  |
| `FIRESIM_SKIP_INFRASETUP` | env | 0 | tooling | validation | f2067496 |  |
| `FIRESIM_SLOT` | env |  | tooling | microbench, optimize, runtime, validation | 38bc6c74 |  |
| `FIRESIM_TIMEOUT` | env | 1800 | tooling | optimize | 20ce9333 |  |
| `FIRESIM_TRANSPORT` | env | fq | tooling | optimize | dfe69b07 |  |
| `FIRESIM_WORKLOAD_NAME` | env |  | tooling | validation | ed6d9ce5 |  |

## FQ

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `FQ_DIR` | env | /home/ubuntu/fpga_queue | tooling | optimize | dfe69b07 |  |
| `FQ_HOST` | env | ubuntu@3.88.218.39 | tooling | optimize | dfe69b07 |  |
| `FQ_HW_CONFIG` | env |  | tooling | optimize | dfe69b07 |  |
| `FQ_KEY` | env |  | tooling | optimize | dfe69b07 |  |
| `FQ_MAX_PARALLEL` | env | 6 | tooling | optimize | dfe69b07 |  |
| `FQ_REMOTE_ROOT` | env | /home/ubuntu/r | tooling | optimize | dfe69b07 |  |
| `FQ_SOCKET` | env |  | tooling | optimize | dfe69b07 |  |
| `FQ_STAGGER` | env | 12 | tooling | optimize | dfe69b07 |  |
| `FQ_TIMEOUT` | env | 3000 | tooling | optimize | dfe69b07 |  |
| `FQ_TREE` | env | /home/ubuntu/chipyard-rose | tooling | optimize | dfe69b07 |  |

## G16

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `G16_HOIST` | env |  | unknown | adreno | 6a17f90a | opt-in: see the header |
| `G16_IMPL` | env |  | unknown | adreno | c7dae0f6 |  |
| `G16_INFO_ONLY` | env |  | instrumentation | adreno | d90ff8ff |  |
| `G16_NOFAIL` | env |  | debug | adreno | d90ff8ff |  |
| `G16_OPTS` | env |  | unknown | adreno | d90ff8ff |  |
| `G16_PERF` | env |  | unknown | adreno | d90ff8ff |  |
| `G16_PROF` | env |  | instrumentation | adreno | c7dae0f6 |  |
| `G16_WAIT` | env |  | unknown | adreno | c7dae0f6 |  |

## KB

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `KB_FAULT` | env |  | tooling | compile | 582463d1 | SIGKILL inside the 2nd LLM call of the first half |
| `KB_KNOWLEDGE` | env |  | tooling | compile | 582463d1 |  |
| `KB_KNOWLEDGE_SEED_DIR` | env |  | tooling | compile | 582463d1 |  |
| `KB_STOP_WITH_PARENT` | env |  | tooling | compile | 582463d1 | KernelBlaster children stop when this process dies |
| `KB_TELEMETRY` | env | 1 | tooling | compile | 582463d1 |  |
| `KB_TEST_EVAL_LOG` | env |  | tooling | compile | 582463d1 |  |
| `KB_TEST_LLM_LOG` | env |  | tooling | compile | 582463d1 |  |
| `KB_TRACE` | env |  | instrumentation | compile | 582463d1 |  |

## MBB

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MBB_CNN_DATA` | env | /scratch2/dima/vsros_sweep/a9_ventuno | tooling | htp | 52ebea99 | cal banks a15/, eval sets a17/, yolo_eval/ |
| `MBB_CNN_ONNX` | env | /scratch2/dima/vsros_sweep/a7_riscv/onnx | tooling | htp | 52ebea99 |  |
| `MBB_CNN_SIM` | env | /scratch2/dima/ventuno_qnn252/cnn/sim | tooling | htp | 52ebea99 |  |
| `MBB_JSON` | env | os.path.join(os.environ.get("MBB_WORK",  | tooling | htp | 52ebea99 |  |
| `MBB_LOGS` | env | P + "/logs | tooling | htp | 52ebea99 |  |
| `MBB_TABLE` | env | P + "/final/paired_table.txt | tooling | htp | 52ebea99 |  |
| `MBB_WL` | env | P + "/roofline/wl.json | tooling | htp | 52ebea99 |  |
| `MBB_WORK` | env | os.path.expanduser("~/ventuno_bench | tooling | htp | 52ebea99 |  |

## XPURT

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `XPURT_COMPACT_APER` | env |  | compile | compile | dafdcba4 |  |
| `XPURT_COMPACT_KEEP_FULL` | env |  | compile | compile | dafdcba4 | validation build: compact block, then the full per-entry trace |
| `XPURT_COMPACT_TRACE` | env |  | instrumentation | compile | dafdcba4 | vsros fig510 compact trace (coordinator [D]) |
| `XPURT_DEBUG_PROGRESS` | env |  | unknown | compile | c10424d5 | vsros fig510 hang localisation: DEBUG ONLY (prints in the run window) |
| `XPURT_DEBUG_WATCHDOG` | env |  | unknown | compile | e84667fc | vsros fig510 hang localisation, DEBUG ONLY |
| `XPURT_PY` | env |  | compile | scripts | 51b9b47c |  |
| `XPURT_ROOT` | env | str(Path(__file__ | compile | benchmarks, scripts | 2c104fb2 |  |
| `XPURT_TICKS_PER_SEC` | define | CONFIG_SYS_CLOCK_HW_CYCLES_PER_SEC | unknown | runtime | 2c142617 |  |

## NEON

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `NEON_ASMALL` | env |  | unknown | neon_a78 | ab6ae965 |  |
| `NEON_ATTN16` | env | 0 | changes | neon_a78 | 443df911 | fp16 attention arithmetic on NEON (opt-in numerics) |
| `NEON_H16` | env |  | unknown | neon_a78 | ab6ae965 |  |
| `NEON_HKB` | env |  | unknown | neon_a78 | ab6ae965 |  |
| `NEON_NOCONVTNOV` | env |  | debug | neon_a78 | 443df911 | (OC >= 4: col2im_range over channels is faster) |
| `NEON_NOHCONV` | env |  | debug | neon_a78 | e73019d3 |  |
| `NEON_NORELUFUSE` | env |  | debug | neon_a78 | 443df911 |  |

## FAKE

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `FAKE_EFFECT` | env | 1 | tooling | compile | 582463d1 |  |
| `FAKE_FAIL` | env |  | tooling | compile | 582463d1 |  |
| `FAKE_GPU` | env | NVIDIA TITAN RTX | tooling | compile | 582463d1 |  |
| `FAKE_SALT` | env |  | tooling | compile | 582463d1 |  |
| `FAKE_SLEEP_UNLESS` | env |  | tooling | compile | 582463d1 |  |
| `FAKE_USD_PER_CALL` | env | 0.01 | tooling | compile | 582463d1 |  |

## MBH

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MBH_FIXED_CORNERS` | define |  | unknown | htp | beeed1c6 | ifdef MBH_FIXED_CORNERS |
| `MBH_UNITTRACE` | define |  | instrumentation | htp | 784189f7 | skel built with the HMX / HVX unit-trace recorder (default skel unchanged) |
| `MBH_UT_X_DMA` | define |  | instrumentation | htp | 2b99fd9b | if defined(MBH_UNITTRACE) && defined(MBH_UT_X_DMA) |
| `MBH_UT_X_HMX` | define |  | instrumentation | htp | 2b99fd9b | if defined(MBH_UNITTRACE) && defined(MBH_UT_X_HMX) |
| `MBH_UT_X_PAUSE` | define |  | instrumentation | htp | 2b99fd9b | if defined(MBH_UNITTRACE) && defined(MBH_UT_X_PAUSE) |
| `MBH_UT_X_TASK` | define |  | instrumentation | htp | 2b99fd9b | if defined(MBH_UNITTRACE) && defined(MBH_UT_X_TASK) |

## XK

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `XK_AOCL` | define |  | build | k3ir | 1344a4d2 |  |
| `XK_HTP` | define |  | build | k3ir | 1344a4d2 |  |
| `XK_HTP_POWER` | env | 1 | build | k3ir | 1344a4d2 |  |
| `XK_ORT` | define |  | build | k3ir | 07af5f36 |  |
| `XK_ORT_EP` | define |  | unknown | k3ir |  | Runtime / SpaceMIT EP (backends/k3/xk_ort.cpp, -DXK_ORT_EP), dynamically linked with g++, as a30_k3 |
| `XK_QNN` | define |  | build | k3ir | f567f6ca |  |

## XNAV

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `XNAV_CKPT` | env | /scratch2/dima/planner_port/dl/xnavdp/x- | unknown | compile | 58b09b80 |  |
| `XNAV_EMB` | env | 2 | unknown | compile | 58b09b80 | 0 dingo, 1 unitree_g1, 2 unitree_go2 |
| `XNAV_PART` | env | step_ft | unknown | compile | 58b09b80 |  |
| `XNAV_S` | env | 8 | unknown | compile | 58b09b80 |  |
| `XNAV_SA` | env |  | unknown | compile | 58b09b80 | opt-in: per-sample self-attention as ONE block-diagonal masked attention |
| `XNAV_SAMPLE` | env |  | unknown | compile | 58b09b80 |  |

## MIXCHECK

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MIXCHECK_CACHE` | env | /scratch2/dima/k3_mixcheck/cache | unknown | k3ir | 0a0397a8 |  |
| `MIXCHECK_GROUPS` | env | f"{A9}/work/groups.json | unknown | k3ir | 0a0397a8 |  |
| `MIXCHECK_MATRIX` | env | /scratch2/dima/k3_dconv/results/matrix_t | unknown | k3ir | 0a0397a8 |  |
| `MIXCHECK_OUT` | env | /scratch2/dima/k3_mixcheck/results | unknown | k3ir | 0a0397a8 |  |
| `MIXCHECK_SPEED` | env |  | unknown | k3ir | 0a0397a8 |  |

## OMNI

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `OMNI_CKPT` | env | /scratch2/dima/planner_port/dl/omnivla/o | unknown | compile | 58b09b80 |  |
| `OMNI_PART` | env | enc | unknown | compile | 58b09b80 |  |
| `OMNI_POOL` | env |  | unknown | compile | b0371afb | opt-in: spatial means and the SE gate broadcast as linears (NPU kinds) |
| `OMNI_SAMPLE` | env |  | unknown | compile | 58b09b80 |  |
| `OMNI_VENDOR` | env | /scratch2/dima/planner_eval/vendor/omniv | unknown | compile | 58b09b80 |  |

## UB

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `UB_BIN` | env |  | unknown | adreno | 6b732585 |  |
| `UB_INFO` | env |  | unknown | adreno | a619ae6c | register footprint / wave size of any kernel, no launch |
| `UB_MASK` | env | 0xffff | unknown | adreno | 6b732585 |  |
| `UB_N` | env | 256, mask = getenv("UB_MASK | unknown | adreno | 6b732585 |  |

## LB

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `LB_IMGH` | env | 2048 | unknown | adreno | d90ff8ff |  |
| `LB_IMGW` | env | 1024, IH = getenv("LB_IMGH | unknown | adreno | d90ff8ff |  |
| `LB_N` | env | 256 | unknown | adreno | d90ff8ff |  |

## MIXPLAN

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MIXPLAN_EXACT_DC` | env | 0 | unknown | k3ir | 68223e04 |  |
| `MIXPLAN_IR` | env | f"{A21}/build/k1/{m}/int8 | unknown | k3ir | 68223e04 |  |
| `MIXPLAN_STASH` | env | f"{A21}/work/{m}/stash_pc.npz | unknown | k3ir | 68223e04 |  |

## OVH

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `OVH_EWAKE_US` | env | -1 | instrumentation | htp | 6ce935cf |  |
| `OVH_IO` | env |  | instrumentation | htp | 6ce935cf |  |
| `OVH_XSPIN` | env |  | instrumentation | htp | 6ce935cf |  |

## Q8

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `Q8_CONTRIB_FRAMES` | env |  | unknown | htp | 375a39e4 | e.g. "0:24:2" (subset of the set's frames, for speed) |
| `Q8_CONTRIB_NOTRAIL` | env |  | unknown | htp | 375a39e4 |  |
| `Q8_PHASE_LAYERS` | env | 1 | unknown | htp | 840dfd04 | stride-1 3x3 layers on the phase layout |

## AWS

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `AWS_BEARER_TOKEN_BEDROCK` | env |  | external | benchmarks, compile | 71795327 |  |
| `AWS_REGION` | env | DEFAULT_REGION | external | compile | 71795327 |  |

## HF

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `HF_HOME` | env |  | external | compile | 253a2ca6 |  |
| `HF_HUB_OFFLINE` | env |  | compile | compile | f5c23198 |  |

## K3IR

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `K3IR_K1` | env |  | unknown | k3ir | 946bb21a |  |
| `K3IR_TCM_LOCKDIR` | env |  | unknown | k3ir | 967bbf1b | default: the working directory |

## SPIKE

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `SPIKE_TIMEOUT` | env | 300 | compile | compile | 843e9998 |  |
| `SPIKE_VERIFY_TIMEOUT` | env |  | compile | compile | 843e9998 |  |

## VQ

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `VQ_A9` | env |  | unknown | k3ir | 1344a4d2 | vsros A9: our own kernels on every kind (neon, htp, aocl), not QNN / reference kernels |
| `VQ_A9_CORES` | env |  | unknown | k3ir | 83a9c8a7 |  |

## A21

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `A21_WALK_THREADS` | env |  | unknown | k3ir | 68223e04 |  |

## BENCH

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `BENCH_TARGET_GFLOPS` | env | 0 | tooling | compile | b4f71492 |  |

## CB

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `CB_TP` | env |  | unknown | adreno | a619ae6c |  |

## CC

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `CC` | env | cc | external | compile | f5698ad6 |  |

## CHIPYARD

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `CHIPYARD` | env |  | compile | validation | b9f7104b |  |

## CROSS

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `CROSS` | env |  | external | compile, scripts | f5698ad6 |  |

## CUDA

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `CUDA_VISIBLE_DEVICES` | env |  | compile | compile | 582463d1 |  |

## CXX

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `CXX` | env | g++ | external | compile | 582463d1 |  |

## EMAP

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `EMAP_CPUS` | env |  | unknown | k3ir | 9cfaf7e3 |  |

## FD

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `FD_THREADS` | env | 8 | unknown | htp | f350cc79 |  |

## GB

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `GB_SVM` | env |  | unknown | adreno | e4c1ff18 | A and C as coarse-grained SVM (what aocl uses for tensors) |

## GEMINI

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `GEMINI_MODEL` | env | gemini-2.5-flash | compile | benchmarks | 3018f1c2 |  |

## GLSLC

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `GLSLC` | env | glslc | external | compile | 644a298b |  |

## HOME

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `HOME` | env |  | external | adreno | 38bc6c74 |  |

## HOST

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `HOST_CC` | env | cc | external | compile | 71795327 |  |

## IISWC

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `IISWC_ROOT` | env | /nonexistent | compile | compile | 527a2cf5 |  |

## LEROBOT

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `LEROBOT_ROOT` | env |  | external | scripts | 253a2ca6 |  |

## MBHTP

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MBHTP_SDK_ENV` | env | /scratch/dima/ventuno/hexagon/sdk_env.sh | tooling | tools | 6948092f | agent tooling (tools/README.md, Environment) |

## MM

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MM_LLM_TRACE` | env |  | unknown | k3ir | 9cfaf7e3 | gate runs only: the job's tokens on stdout |

## MODEL

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `MODEL` | env | DEFAULT_MODEL | compile | compile | 71795327 |  |

## NHWC

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `NHWC_TRANSPOSE_IN` | env | 1 | unknown | k3ir | e256abc5 | NCHW-sourced KxK int8 convs |

## NVCC

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `NVCC_APPEND_FLAGS` | env |  | compile | compile | 582463d1 | compiler environment |

## OMP

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `OMP_NUM_THREADS` | env | 6 | external | htp | 582463d1 |  |

## PROFILE

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `PROFILE_HW_NAME` | env |  | instrumentation | validation | 2a37f69b |  |

## PY

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `PY` | env |  | external | scripts | 4b3cb1a6 |  |

## PYTHONPATH

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `PYTHONPATH` | env |  | external | compile, tools | f2396975 |  |

## RISCV

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `RISCV` | env |  | external | compile, scripts, validation | 388a4993 |  |

## RMW

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `RMW_IMPLEMENTATION` | env | (default | unknown | k3ir | 978dc47e |  |

## SEGNET

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `SEGNET_DIR` | env | /scratch2/dima/k1_lightrung/seg | unknown | compile | 84ea04df |  |

## SOL

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `SOL_BLOB_ROOT` | env |  | tooling | compile | 582463d1 |  |

## SU

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `SU_ASR_CPUS` | env |  | unknown | k3ir | 9cfaf7e3 |  |

## TMPDIR

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `TMPDIR` | env |  | external | compile | 582463d1 |  |

## USER

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `USER` | env | ? | external | benchmarks | 34f55a19 |  |

## VULKAN

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `VULKAN_INCLUDE` | env |  | compile | compile | 644a298b |  |

## ZCS

| flag | kind | default | numerics | backends | since | description |
|---|---|---|---|---|---|---|
| `ZCS_ROOT` | env | os.path.dirname(os.path.dirname(os.path. | compile | scripts | 388a4993 |  |
