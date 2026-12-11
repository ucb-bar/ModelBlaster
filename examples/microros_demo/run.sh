#!/usr/bin/env bash
# microros_demo — fixed-HW per-network ROS-node baseline runtime.
#
# Each network is one ROS node pinned to one hart with one rclc executor
# + one rmw session. No per-op scheduling: each network runs its full
# dispatch graph sequentially through whichever backend is assigned to
# its hart. Used as a baseline to compare against xpurt_demo's per-op
# scheduler.
#
# Env:
#   MODELS         comma list of 2..UROS_MAX_NETS (default 8) networks
#                  (default: dronet,yolov8_nano). >3 engages the generated
#                  per-network table + per-hart executor in harness_microros.
#   BACKENDS       comma list of HW backends to BUILD (default: gemmini_q31,rvv)
#   PIN_BACKENDS   comma list — which backend each network's executor
#                  uses for kernels (parallel to MODELS, default
#                  matches MODELS positionally to the first len(MODELS)
#                  entries of BACKENDS).
#   PIN_HARTS      comma list — which hart each network pins to.
#                  Default 0,1.
#   PERIODS_MS     comma list — timer period per network (0 = one-shot).
#                  Default 50,0.
#   QUANT          quant mode (default: int8). Must match what's
#                  generated under each model's <quant>/generated/<bs>/.
#   MODELBLASTER_POOL_THREADS  modelblaster_pool worker count (default: 1).
#                  Baseline is sequential; >1 turns on intra-op parallel
#                  IF the kernels emit parallel_<op> primitives.
#   FORCE_REGEN    {0,1}  re-run each model's run.sh first (default: 1).
#                  Set 0 to re-use existing artifacts (faster iteration).
#   MICROROS_BROKER_HART  hart for the broker (default: highest CPU).
#   RUNNER         {spike,firesim} default spike.
#   STOP_AFTER     {build,""} default "". "build" stops after west build
#                  and prints the ELF path, so an external submitter (e.g.
#                  the F2 fq queue) can run it instead of the local U250
#                  firesim_runner. Mirrors xpurt_demo/run.sh's STOP_AFTER.
#
# Pre-reqs (from repo root):
#   source scripts/activate_conda.sh && conda activate zephyr
#   source scripts/set_envvars_sdk.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export PATH="/usr/bin:${PATH}"

MODELS="${MODELS:-dronet,yolov8_nano}"
BACKENDS="${BACKENDS:-gemmini_q31,rvv}"
PIN_BACKENDS="${PIN_BACKENDS:-${BACKENDS}}"
PIN_HARTS="${PIN_HARTS:-0,1}"
PERIODS_MS="${PERIODS_MS:-50,0}"
QUANT="${QUANT:-int8}"
QUANTS="${QUANTS:-}"
MODELBLASTER_POOL_THREADS="${MODELBLASTER_POOL_THREADS:-1}"
FORCE_REGEN="${FORCE_REGEN:-1}"
RUNNER="${RUNNER:-spike}"
STOP_AFTER="${STOP_AFTER:-}"

case "${RUNNER}" in
    spike)
        BOARD_TARGET="spike_riscv64"
        ;;
    firesim)
        BOARD_TARGET="chipyard_riscv64/rocketchip_virt_riscv64"
        ;;
    *)
        echo "ERROR: unsupported RUNNER=${RUNNER} (expected spike|firesim)" >&2
        exit 1
        ;;
esac

EXAMPLE_DIR="${MICROROS_EXAMPLE_DIR:-${REPO_ROOT}/examples/microros_demo}"
GEN_DIR="${EXAMPLE_DIR}/${QUANT}/generated"
BUILD_TAG="$(echo "${BACKENDS}" | tr ',' '_')"
if [[ "${RUNNER}" == "firesim" ]]; then
    BUILD_TAG="${BUILD_TAG}_firesim"
fi
BUILD_DIR="${EXAMPLE_DIR}/${QUANT}/build/${BUILD_TAG}"
mkdir -p "${GEN_DIR}" "${BUILD_DIR%/*}"

IFS=',' read -ra MODEL_LIST   <<< "${MODELS}"
IFS=',' read -ra BACKEND_LIST <<< "${BACKENDS}"
IFS=',' read -ra PIN_BS_LIST  <<< "${PIN_BACKENDS}"
IFS=',' read -ra PIN_HART_LIST <<< "${PIN_HARTS}"
IFS=',' read -ra PERIOD_LIST  <<< "${PERIODS_MS}"

# >3 networks go through harness_microros's GENERATED per-network table and
# per-hart executor (MICROROS_NET_TABLE). The ceiling is the rmw session cap:
# networks are grouped by hart, and at most LOOPBACK_MAX_SESSIONS=4 distinct
# harts may be used. <=3 networks still build the legacy NET_A/NET_B/NET_C
# path unchanged.
UROS_MAX_NETS="${UROS_MAX_NETS:-8}"
if [[ ${#MODEL_LIST[@]} -lt 2 || ${#MODEL_LIST[@]} -gt ${UROS_MAX_NETS} ]]; then
    echo "ERROR: microros_demo supports 2..${UROS_MAX_NETS} networks; got ${#MODEL_LIST[@]}" >&2
    exit 1
fi

# Resolve per-model quant list (parallel to MODELS).
if [[ -n "${QUANTS}" ]]; then
    IFS=',' read -ra QUANT_LIST <<< "${QUANTS}"
    if [[ "${#QUANT_LIST[@]}" -ne "${#MODEL_LIST[@]}" ]]; then
        echo "ERROR: QUANTS must have one entry per MODELS (got ${#QUANT_LIST[@]} vs ${#MODEL_LIST[@]})" >&2
        exit 1
    fi
else
    QUANT_LIST=()
    for _ in "${MODEL_LIST[@]}"; do
        QUANT_LIST+=("${QUANT}")
    done
fi

for arr in PIN_BS_LIST PIN_HART_LIST PERIOD_LIST; do
    declare -n a="${arr}"
    if [[ ${#a[@]} -ne ${#MODEL_LIST[@]} ]]; then
        echo "ERROR: ${arr} length ${#a[@]} != MODELS length ${#MODEL_LIST[@]}" >&2
        exit 1
    fi
done

# 1) Stage each (model, backend) pair's per-target artifacts. We need
# every backend's generated/<bs>/{model.c,kernels.c,weights.c} to exist
# under each model's example dir before we hand the harness MODEL_DIRS_BASE.
# Mirrors xpurt_demo's loop verbatim.
for idx in "${!MODEL_LIST[@]}"; do
    m="${MODEL_LIST[$idx]}"
    m_quant="${QUANT_LIST[$idx]}"
    for bs in "${BACKEND_LIST[@]}"; do
        if [[ "${FORCE_REGEN}" == "1" ]]; then
            echo "[microros_demo] regen ${m}/${bs} (quant=${m_quant})"
            TARGET="${bs}" QUANT="${m_quant}" \
            BACKEND=llm OPTIMIZE=0 FORCE_REGEN=1 \
            GLOBAL_CURATED_DIR="${REPO_ROOT}/kernels" \
                bash "${REPO_ROOT}/examples/${m}/run.sh"
        fi
        gen="${REPO_ROOT}/examples/${m}/${m_quant}/generated/${bs}"
        for f in model.c kernels.c weights.c model.h test_io.h buffers.c; do
            if [[ ! -f "${gen}/${f}" ]]; then
                echo "ERROR: ${gen} missing ${f} (run with FORCE_REGEN=1 or run modelblaster/examples/${m}/run.sh first)" >&2
                exit 1
            fi
        done
    done
done

# 2) Assemble harness CMake args.
MODEL_NAMES=""
MODEL_DIRS_BASE=""
for idx in "${!MODEL_LIST[@]}"; do
    m="${MODEL_LIST[$idx]}"
    m_quant="${QUANT_LIST[$idx]}"
    MODEL_NAMES="${MODEL_NAMES};${m}"
    MODEL_DIRS_BASE="${MODEL_DIRS_BASE};${REPO_ROOT}/examples/${m}/${m_quant}/generated"
done
MODEL_NAMES="${MODEL_NAMES#;}"
MODEL_DIRS_BASE="${MODEL_DIRS_BASE#;}"

PIN_BACKENDS_LIST="$(IFS=';'; echo "${PIN_BS_LIST[*]}")"
PIN_HARTS_LIST="$(IFS=';'; echo "${PIN_HART_LIST[*]}")"
PERIODS_LIST="$(IFS=';'; echo "${PERIOD_LIST[*]}")"
# Integer milliseconds cannot express wl_sweep's tight_loop (0.048 ms) or
# bimodal (0.032 ms): they truncate to 0, which main.c reads as ONE-SHOT, so the
# harness silently runs a different workload than the one it was asked for.
# Convert to integer MICROSECONDS here -- bash has no float arithmetic, and
# CMake's math() is integer-only, so do it in python where it is exact.
PERIODS_US_LIST="$(python3 -c "
import sys
print(';'.join(str(int(round(float(v)*1000))) for v in sys.argv[1].split(';')))
" "${PERIODS_LIST}")"

WEST_CMAKE_ARGS=(
    "-DMODEL_BACKENDS=${BACKENDS}"
    "-DMODEL_NAMES=${MODEL_NAMES}"
    "-DMODEL_DIRS_BASE=${MODEL_DIRS_BASE}"
    "-DMODEL_PIN_BACKENDS=${PIN_BACKENDS_LIST}"
    "-DMODEL_PIN_HARTS=${PIN_HARTS_LIST}"
    "-DMODEL_PERIODS_MS=${PERIODS_LIST}"
    "-DMODEL_PERIODS_US=${PERIODS_US_LIST}"
    "-DMODELBLASTER_POOL_THREADS=${MODELBLASTER_POOL_THREADS}"
)
# hw-suite P4-fs (opt-in): extra whitespace-separated CMake args (e.g. -DEXTRA_DTC_OVERLAY_FILE=..., -DZEPHYR_EXTRA_MODULES=...);
# unset = unchanged.
if [[ -n "${MICROROS_EXTRA_CMAKE:-}" ]]; then
    read -ra _mx_extra <<< "${MICROROS_EXTRA_CMAKE}"
    WEST_CMAKE_ARGS+=("${_mx_extra[@]}")
fi
if [[ -n "${MICROROS_BROKER_HART:-}" ]]; then
    WEST_CMAKE_ARGS+=("-DMICROROS_BROKER_HART=${MICROROS_BROKER_HART}")
fi

# OPT-IN: per-network instance counts (the wl_sweep spec's num_instances) and
# a cross-network precedence edge. Unset => the build is unchanged.
#   INSTANCES=2,2          parallel to MODELS
#   EDGE=fastdepth,dronet_sf   producer,consumer (must both be in MODELS)
#   MICROROS_EDGE_MODE=1|2 1 = k_sem rendezvous, 2 = ROS pub/sub (default)
if [[ -n "${INSTANCES:-}" ]]; then
    IFS=',' read -ra INST_LIST <<< "${INSTANCES}"
    if [[ ${#INST_LIST[@]} -ne ${#MODEL_LIST[@]} ]]; then
        echo "ERROR: INSTANCES length ${#INST_LIST[@]} != MODELS length ${#MODEL_LIST[@]}" >&2
        exit 1
    fi
    WEST_CMAKE_ARGS+=("-DMODEL_INSTANCES=$(IFS=';'; echo "${INST_LIST[*]}")")
fi
if [[ -n "${EDGE:-}" ]]; then
    IFS=',' read -ra EDGE_LIST <<< "${EDGE}"
    if [[ ${#EDGE_LIST[@]} -ne 2 ]]; then
        echo "ERROR: EDGE must be '<from>,<to>'; got '${EDGE}'" >&2
        exit 1
    fi
    WEST_CMAKE_ARGS+=("-DMODEL_EDGE=$(IFS=';'; echo "${EDGE_LIST[*]}")")
fi
# hw-suite FireSim P3 (opt-in): EDGES=a,b;c,d;... = several edges (MODEL_EDGES); EDGE must be the first pair.
if [[ -n "${EDGES:-}" ]]; then
    WEST_CMAKE_ARGS+=("-DMODEL_EDGES=$(echo "${EDGES}" | tr ',' ';')")
fi
for _v in MICROROS_EDGE_MODE MICROROS_INSTANCE_WINDOW \
          MICROROS_WINDOW_DEADLINE_MS MICROROS_EDGE_WAIT_MS \
          MICROROS_EDGE_SPIN_MS NET_A_MAX_ITERS ROS_TRACE_MAX \
          MB_MAX_RCL_TIMERS MICROROS_COMPACT_TRACE MICROROS_COMPACT_KEEP_FULL MICROROS_COMPACT_APER \
          MICROROS_MAX_NETS; do
    if [[ -n "${!_v:-}" ]]; then
        WEST_CMAKE_ARGS+=("-D${_v}=${!_v}")
    fi
done
# fs-su (opt-in): extra objects / flags for the final link (the su unit code, objs/<tag>/fsu_units.o); unset = unchanged
if [[ -n "${EXTRA_LDFLAGS:-}" ]]; then
    WEST_CMAKE_ARGS+=("-DEXTRA_LDFLAGS=${EXTRA_LDFLAGS}")
fi
# run_graph_b interrupt-mask debug knob (default MICROROS_MASK_TIMER).
# See modelblaster/harness_microros/src/main.c::run_graph_b.
for _knob in MICROROS_FORCE_NET_TABLE \
             MICROROS_MASK_ALL MICROROS_MASK_TIMER MICROROS_MASK_IPI MICROROS_MASK_EXT \
             MICROROS_SINGLE_EXECUTOR MICROROS_NO_BROKER MICROROS_NO_MICROROS \
             MICROROS_NO_PUBLISH MICROROS_SKIP_TRACE MICROROS_NO_LOCK_A \
             MICROROS_NO_FPREGS_C MICROROS_2EXEC_BC \
             MICROROS_2EXEC_FIRE_FAST MICROROS_2EXEC_NORCLC \
             MICROROS_2EXEC_FUSE_BC MICROROS_FUSE_BC_NO_C; do
    if [[ "${!_knob:-0}" == "1" ]]; then
        WEST_CMAKE_ARGS+=("-D${_knob}=ON")
    fi
done

# 3) Per-backend kernel cflags (same plumbing as xpurt_demo).
for bs in "${BACKEND_LIST[@]}"; do
    BS_UPPER="$(echo "${bs}" | tr '[:lower:]' '[:upper:]')"
    KERNEL_CFLAGS=$(python -c "
from modelblaster.pipeline.backends import get
b = get('${bs}')
print(';'.join(b.resolved_kernel_cflags('${REPO_ROOT}')))
")
    if [[ -n "${KERNEL_CFLAGS}" ]]; then
        WEST_CMAKE_ARGS+=("-DMODELBLASTER_KERNEL_CFLAGS_${BS_UPPER}=${KERNEL_CFLAGS}")
    fi
done

# 4) Per-target overlay (same as xpurt_demo). FireSim Q31 uses the
# dual-gemmini config; spike uses spike_quad.conf.
WEST_BUILD_EXTRA=()
if [[ "${RUNNER}" == "firesim" ]]; then
    if [[ -n "${FIRESIM_CONF:-}" ]]; then
        EXTRA_CONF="${REPO_ROOT}/harness/backends/${FIRESIM_CONF}"
    elif [[ ",${BACKENDS}," == *,gemmini,* || ",${BACKENDS}," == *,gemmini_q31,* ]]; then
        EXTRA_CONF="${REPO_ROOT}/harness/backends/firesim_chipyard_dual_gemmini.conf"
    else
        EXTRA_CONF="${REPO_ROOT}/harness/backends/firesim_chipyard.conf"
    fi
elif [[ "${RUNNER}" == "spike" ]]; then
    EXTRA_CONF="${REPO_ROOT}/harness/backends/${SPIKE_CONF:-spike_quad.conf}"
fi
if [[ -z "${EXTRA_CONF:-}" || ! -f "${EXTRA_CONF}" ]]; then
    echo "ERROR: per-target overlay not found (RUNNER=${RUNNER}, EXTRA_CONF=${EXTRA_CONF:-<unset>})" >&2
    exit 1
fi
# MICROROS_EXTRA_CONF appends a second Kconfig overlay (e.g.
# harness_microros/overlays/edge_pubsub.conf, which raises
# CONFIG_MICROROS_SUBSCRIBERS for the pub/sub edge). Kept as an overlay so
# prj.conf stays exactly as every other cell in the campaign builds it.
EXTRA_CONF_LIST="${EXTRA_CONF}"
if [[ -n "${MICROROS_EXTRA_CONF:-}" ]]; then
    if [[ ! -f "${MICROROS_EXTRA_CONF}" ]]; then
        echo "ERROR: MICROROS_EXTRA_CONF not found: ${MICROROS_EXTRA_CONF}" >&2
        exit 1
    fi
    EXTRA_CONF_LIST="${EXTRA_CONF};${MICROROS_EXTRA_CONF}"
fi
WEST_BUILD_EXTRA+=(-DEXTRA_CONF_FILE="${EXTRA_CONF_LIST}")

# hw-suite H22f (opt-in): an explicit ZEPHYR_MODULES list (needed when ZEPHYR_BASE points at a Zephyr worktree outside the
# west workspace, e.g. fs-su's patched zephyr_fix; west module discovery fails there). Unset = unchanged.
if [[ -n "${ZEPHYR_MODULES_OVR:-}" ]]; then
    WEST_CMAKE_ARGS+=("-DZEPHYR_MODULES=${ZEPHYR_MODULES_OVR}")
fi
# 5) west build.
echo "[microros_demo] west build (BACKENDS=${BACKENDS}, MODELS=${MODELS})"
if [[ -n "${ZEPHYR_MODULES_OVR:-}" ]]; then
    # hw-suite H22f (opt-in): ZEPHYR_BASE outside the west workspace (west has no 'build' command there): the same
    # pristine configure + build west build does, as plain cmake + ninja. Unset = the west build below, unchanged.
    rm -rf "${BUILD_DIR}"
    cmake -GNinja -B "${BUILD_DIR}" -S harness_microros -DBOARD="${BOARD_TARGET}" "${WEST_CMAKE_ARGS[@]}" "${WEST_BUILD_EXTRA[@]}"
    ninja -C "${BUILD_DIR}"
else
west build -p -b "${BOARD_TARGET}" harness_microros \
    --build-dir "${BUILD_DIR}" \
    -- "${WEST_CMAKE_ARGS[@]}" "${WEST_BUILD_EXTRA[@]}"
fi

# 6) Run.
if [[ "${STOP_AFTER}" == "build" ]]; then
    echo "[microros_demo] STOP_AFTER=build — elf=${BUILD_DIR}/zephyr/zephyr.elf"
    exit 0
fi
echo "[microros_demo] ${RUNNER} run"
if [[ "${RUNNER}" == "spike" ]]; then
    SPIKE_BIN="${SPIKE_BIN:-}"
    if [[ -z "${SPIKE_BIN}" ]]; then
        if [[ ",${BACKENDS}," == *,gemmini,* || ",${BACKENDS}," == *,gemmini_q31,* ]]; then
            # gemmini ROCC ops → chipyard spike with --extension=gemmini
            SPIKE_BIN="${MODELBLASTER_GEMMINI_SPIKE:-/scratch2/dima/chipyard-fsim/.conda-env/riscv-tools/bin/spike}"
            export LD_LIBRARY_PATH="${MODELBLASTER_GEMMINI_LIB_DIR:-/scratch2/dima/chipyard-fsim/.conda-env/riscv-tools/lib}:${LD_LIBRARY_PATH:-}"
        fi
    fi
    SPIKE_CMD=()
    if [[ -n "${SPIKE_BIN}" ]]; then
        SPIKE_CMD+=("${SPIKE_BIN}")
    else
        SPIKE_CMD+=(spike)
    fi
    SPIKE_CMD+=(-p"${SPIKE_HARTS:-4}")
    _has_gemmini=0
    _has_rvv=0
    [[ ",${BACKENDS}," == *,gemmini,*    || ",${BACKENDS}," == *,gemmini_q31,* ]] && _has_gemmini=1
    [[ ",${BACKENDS}," == *,rvv,*        || ",${BACKENDS}," == *,V256D128_rvv,* || ",${BACKENDS}," == *,V512D256_rvv,* ]] && _has_rvv=1
    if [[ "${_has_gemmini}" == "1" ]]; then
        SPIKE_CMD+=(--extension=gemmini)
    fi
    if [[ "${_has_rvv}" == "1" ]]; then
        SPIKE_CMD+=(--isa=rv64gcv_zicntr)
    elif [[ "${_has_gemmini}" == "1" ]]; then
        SPIKE_CMD+=(--isa=rv64gc_zicntr)
    fi
    SPIKE_CMD+=("${BUILD_DIR}/zephyr/zephyr.elf")
    echo "[microros_demo] ${SPIKE_CMD[*]}"
    timeout "${SPIKE_TIMEOUT:-900}" "${SPIKE_CMD[@]}"
else
    FIRESIM_FLAGS=()
    [[ -n "${FIRESIM_ROOT:-}"   ]] && FIRESIM_FLAGS+=("--firesim-root=${FIRESIM_ROOT}")
    [[ -n "${FIRESIM_ENV:-}"    ]] && FIRESIM_FLAGS+=("--firesim-env=${FIRESIM_ENV}")
    [[ -n "${FIRESIM_SLOT:-}"   ]] && FIRESIM_FLAGS+=("--firesim-slot=${FIRESIM_SLOT}")
    [[ -n "${FIRESIM_TIMEOUT:-}" ]] && FIRESIM_FLAGS+=("--timeout=${FIRESIM_TIMEOUT}")
    python -m modelblaster.validation.firesim_runner \
        --elf "${BUILD_DIR}/zephyr/zephyr.elf" \
        --io  "${REPO_ROOT}/examples/${MODEL_LIST[0]}/${QUANT_LIST[0]}/generated/io.npz" \
        --models "${MODELS}" \
        --quant "${QUANT_LIST[0]}" \
        "${FIRESIM_FLAGS[@]}"
fi
