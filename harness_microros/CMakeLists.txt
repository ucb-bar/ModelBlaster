# SPDX-License-Identifier: Apache-2.0
#
# micro-ROS baseline harness — fixed-HW per-network ROS nodes.
#
# Each network = one rclc executor pinned to one hart with one rmw
# session over the in-target loopback broker (lib/microros_local). Each
# thread runs its full dispatch graph SEQUENTIALLY through the backend
# the network is assigned to (no cross-kind routing) — this is the
# fixed-HW counterpart to harness_xpurt, used as a baseline to compare
# against the xpurt scheduler.
#
# Reuses harness_xpurt's per-(model, backend) OBJECT lib infrastructure
# verbatim (compile each model.c + kernels.c per backend with backend-
# rename -D flags so symbols don't collide). Drops xpurt_main.c +
# dispatch_table.c; replaces them with a hand-rolled src/main.c that
# spins one rclc executor per network.
#
# Pass:
#   -DMODEL_BACKENDS=<bs1>,<bs2>,...        comma list of HW backends to
#                                          BUILD into the binary. Must
#                                          cover every PIN_BACKEND below.
#   -DMODEL_NAMES=name1;name2;...           cmake-list of constituent networks
#   -DMODEL_DIRS_BASE=<base1>;<base2>;...   parallel cmake-list of per-quant
#                                          base dirs. Each must contain a
#                                          <backend>/ subdir for every
#                                          backend in MODEL_BACKENDS.
#   -DMODEL_PIN_BACKENDS=<bs1>;<bs2>;...    parallel cmake-list — which
#                                          backend each network's executor
#                                          should run kernels through.
#                                          Surfaced to main.c via
#                                          per-network -D flags.
#   -DMODEL_PIN_HARTS=<n1>;<n2>;...         hart IDs to pin each network's
#                                          executor to. Broker pins to the
#                                          highest available hart in
#                                          MICROROS_BROKER_HART (default
#                                          MP_MAX_NUM_CPUS-1).
#   -DMODEL_PERIODS_MS=<p1>;<p2>;...        timer period (0 = one-shot).
#                                          Periodic networks run the full
#                                          model graph every period_ms;
#                                          zero means run once and publish
#                                          /done.
#   -DMODELBLASTER_KERNEL_CFLAGS_<BS>=...         per-backend kernel cflags
#                                          (same as harness_xpurt).

cmake_minimum_required(VERSION 3.20.0)

if(NOT DEFINED MODEL_BACKENDS)
    set(MODEL_BACKENDS "scalar")
endif()
string(REPLACE "," ";" MODEL_BACKENDS "${MODEL_BACKENDS}")

foreach(v MODEL_NAMES MODEL_DIRS_BASE MODEL_PIN_BACKENDS MODEL_PIN_HARTS MODEL_PERIODS_MS)
    if(NOT DEFINED ${v})
        message(FATAL_ERROR "harness_microros requires -D${v}")
    endif()
endforeach()
list(LENGTH MODEL_NAMES _n_names)
list(LENGTH MODEL_DIRS_BASE _n_bases)
list(LENGTH MODEL_PIN_BACKENDS _n_pinbs)
list(LENGTH MODEL_PIN_HARTS _n_pinharts)
list(LENGTH MODEL_PERIODS_MS _n_periods)
# Networks beyond 3 are served by the GENERATED per-network table + per-hart
# executor (see "N-network table" near the bottom of this file and the
# MICROROS_NET_TABLE block in src/main.c). The ceiling here is now the rmw
# session/node cap, not the hand-written NET_A/NET_B/NET_C glue: at most
# LOOPBACK_MAX_SESSIONS (4) DISTINCT HARTS may be used, and the networks are
# grouped by hart, so 8 networks over <=4 harts is expressible.
if(NOT DEFINED MICROROS_MAX_NETS)
    set(MICROROS_MAX_NETS 8)
endif()
if(_n_names LESS 2 OR _n_names GREATER ${MICROROS_MAX_NETS})
    message(FATAL_ERROR
        "harness_microros supports 2..${MICROROS_MAX_NETS} networks; got ${_n_names}")
endif()

# Decided here, used by the ROS_TRACE_MAX / MICROROS_INSTANCE_WINDOW
# target_compile_definitions further down; the table itself is generated near
# the bottom of this file, after the staging dir exists.
set(_want_net_table 0)
if(_n_names GREATER 3 OR MICROROS_FORCE_NET_TABLE)
    set(_want_net_table 1)
    # A 4+-network family always puts more than one network on some hart, so
    # the legacy "first network to finish closes the window for everyone" rule
    # would truncate most of the workload. The table path needs the union rule.
    set(MICROROS_INSTANCE_WINDOW 1)
    # Give the trace room: these families dispatch more per run than the 2-3
    # network ones the 4096 default was sized for, and emit_trace_block() now
    # declares a run INVALID rather than quietly clamping.
    if(NOT DEFINED ROS_TRACE_MAX)
        set(ROS_TRACE_MAX 16384)
    endif()
endif()
foreach(_pair _n_bases _n_pinbs _n_pinharts _n_periods)
    if(NOT ${_pair} EQUAL ${_n_names})
        message(FATAL_ERROR
            "MODEL_NAMES (${_n_names}) and ${_pair} (${${_pair}}) "
            "must have equal length")
    endif()
endforeach()

# Reuse harness_multi's vendored POSIX-affinity patch (same Zephyr issue
# as harness_xpurt + harness_multi). Idempotent — applies once per tree.
set(_AFFINITY_PATCH "${CMAKE_CURRENT_LIST_DIR}/../harness_multi/zephyr_patches/posix-affinity.patch")
set(_ZEPHYR_TREE "$ENV{ZEPHYR_BASE}")
if(EXISTS "${_AFFINITY_PATCH}" AND IS_DIRECTORY "${_ZEPHYR_TREE}")
    execute_process(
        COMMAND git -C "${_ZEPHYR_TREE}" apply --reverse --check "${_AFFINITY_PATCH}"
        RESULT_VARIABLE _patch_already_applied
        OUTPUT_QUIET ERROR_QUIET)
    if(NOT _patch_already_applied EQUAL 0)
        execute_process(COMMAND git -C "${_ZEPHYR_TREE}" apply "${_AFFINITY_PATCH}"
            RESULT_VARIABLE _ok)
        if(NOT _ok EQUAL 0)
            message(FATAL_ERROR "harness_microros: failed to apply affinity patch")
        endif()
    endif()
endif()

# Stack each requested backend's prj.conf overlay (identical pattern to
# harness_xpurt). Plus a microros.conf for the executor + broker bits.
set(CONF_FILE "prj.conf")
foreach(_bs IN LISTS MODEL_BACKENDS)
    set(_BACKEND_CONF "${CMAKE_CURRENT_LIST_DIR}/backends/${_bs}.conf")
    if(EXISTS "${_BACKEND_CONF}")
        list(APPEND CONF_FILE "${_BACKEND_CONF}")
    endif()
endforeach()

# micro-ROS module + local broker module must be on ZEPHYR_EXTRA_MODULES
# BEFORE find_package(Zephyr) so the find_package step picks up the
# zephyr_library_named()'d targets and links them automatically.
set(_REPO_ROOT_ABS "${CMAKE_CURRENT_LIST_DIR}/../..")
list(APPEND ZEPHYR_EXTRA_MODULES
    "${_REPO_ROOT_ABS}/third-party/micro_ros_zephyr_module/modules/libmicroros"
    "${_REPO_ROOT_ABS}/lib/microros_local")

# rcl/rcutils still poke at __STDC_WANT_LIB_EXT1__ helpers; setting it
# to 0 mirrors samples/micro_ros_local's main.
add_compile_definitions(__STDC_WANT_LIB_EXT1__=0)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(modelblaster_harness_microros)

# modelblaster_pool: same parallel-for backend the model code expects.
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../runtime/modelblaster_pool"
                 modelblaster_pool_build)

# Stage per-model headers under <build>/modelblaster_microros/<name>_model.h
# so main.c #include lines line up regardless of MODEL_DIRS_BASE.
set(_STAGE_DIR "${CMAKE_CURRENT_BINARY_DIR}/modelblaster_microros")
file(MAKE_DIRECTORY "${_STAGE_DIR}")

list(GET MODEL_BACKENDS 0 _PRIMARY_BS)

# Build per-(model, backend) OBJECT libs the same way harness_xpurt does
# — see harness_xpurt/CMakeLists.txt for the rationale (-D rename flags
# so externally-visible symbols don't alias across backends; weights +
# buffers shared across backends as a single TU per model).
math(EXPR _last "${_n_bases} - 1")
foreach(_i RANGE ${_last})
    list(GET MODEL_NAMES ${_i} _name)
    list(GET MODEL_DIRS_BASE ${_i} _base)

    set(_primary_dir "${_base}/${_PRIMARY_BS}")
    foreach(_required model.h test_io.h)
        if(NOT EXISTS "${_primary_dir}/${_required}")
            message(FATAL_ERROR "MODEL_DIRS_BASE[${_i}]/${_PRIMARY_BS}='${_primary_dir}' missing ${_required}")
        endif()
    endforeach()
    configure_file("${_primary_dir}/model.h"   "${_STAGE_DIR}/${_name}_model.h"   COPYONLY)
    # test_io.h's own `#include "model.h"` must be rewritten to the staged,
    # per-model-prefixed name: COPYONLY does not rewrite contents, and the
    # staging dir is shared by every model, so plain "model.h" resolves to
    # nothing (fatal error: model.h: No such file or directory) and would
    # collide between models even if it did. Same rewrite harness_xpurt does.
    file(READ "${_primary_dir}/test_io.h" _test_io_contents)
    string(REPLACE "#include \"model.h\"" "#include \"${_name}_model.h\""
           _test_io_contents "${_test_io_contents}")
    file(WRITE "${_STAGE_DIR}/${_name}_test_io.h" "${_test_io_contents}")

    foreach(_bs IN LISTS MODEL_BACKENDS)
        set(_backend_dir "${_base}/${_bs}")
        foreach(_required model.c kernels.c weights.c)
            if(NOT EXISTS "${_backend_dir}/${_required}")
                message(FATAL_ERROR "MODEL_DIRS_BASE[${_i}]/${_bs}='${_backend_dir}' missing ${_required}")
            endif()
        endforeach()

        set(_graph_json "${_base}/graph.json")
        if(NOT EXISTS "${_graph_json}")
            message(FATAL_ERROR "MODEL_DIRS_BASE[${_i}]='${_base}' missing graph.json (needed by backend_rename)")
        endif()
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${_REPO_ROOT_ABS}"
                python -m modelblaster.pipeline.backend_rename
                    --ir "${_graph_json}"
                    --backend "${_bs}"
                    --separator ";"
            OUTPUT_VARIABLE _rename_flags
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _rename_rc)
        if(NOT _rename_rc EQUAL 0)
            message(FATAL_ERROR "backend_rename.py failed for ${_name}/${_bs}")
        endif()
        set(_rename_defs "")
        foreach(_flag IN LISTS _rename_flags)
            string(REGEX REPLACE "^-D" "" _kv "${_flag}")
            list(APPEND _rename_defs "${_kv}")
        endforeach()

        set(_obj_tgt "modelblaster_microros_${_name}_${_bs}_objs")
        add_library(${_obj_tgt} OBJECT
            "${_backend_dir}/model.c" "${_backend_dir}/kernels.c"
            "${_backend_dir}/weights.c")
        target_include_directories(${_obj_tgt} PRIVATE "${_backend_dir}")
        target_link_libraries(${_obj_tgt} PRIVATE zephyr_interface)
        target_link_libraries(${_obj_tgt} PRIVATE modelblaster_pool)
        target_compile_definitions(${_obj_tgt} PRIVATE
            MODELBLASTER_USE_POOL=1
            MODELBLASTER_DISABLE_UNMANGLED=1)
        if(_rename_defs)
            target_compile_definitions(${_obj_tgt} PRIVATE ${_rename_defs})
        endif()

        set(_cflags_var "MODELBLASTER_KERNEL_CFLAGS_${_bs}")
        string(TOUPPER "${_cflags_var}" _cflags_var)
        if(DEFINED ${_cflags_var} AND NOT "${${_cflags_var}}" STREQUAL "")
            set_source_files_properties("${_backend_dir}/kernels.c"
                TARGET_DIRECTORY ${_obj_tgt}
                PROPERTIES COMPILE_OPTIONS "${${_cflags_var}}")
        endif()

        message(STATUS "harness_microros: ${_name}/${_bs} -> ${_obj_tgt}")
    endforeach()

    # buffers + test_io — single TU per model (cross-backend dispatches in
    # one network must read each other's writes through one buffer storage).
    # weights are per-backend and live in the ${_obj_tgt} lib above: the
    # packed layouts differ per backend (gemmini OIHW vs rvv IHWOC), so a
    # single shared copy silently fed one backend the other's layout.
    # generate_skeleton.py::_weight_name() bakes the backend into every
    # weight symbol, so no -D rename is needed for them (which is why
    # backend_rename.py has no --weights-header flag: passing one aborted
    # every harness_microros configure).

    if(NOT EXISTS "${_primary_dir}/buffers.c")
        message(FATAL_ERROR
            "MODEL_DIRS_BASE[${_i}]/${_PRIMARY_BS}='${_primary_dir}' missing buffers.c")
    endif()
    set(_buffers_tgt "modelblaster_microros_${_name}_buffers_obj")
    add_library(${_buffers_tgt} OBJECT "${_primary_dir}/buffers.c")
    target_include_directories(${_buffers_tgt} PRIVATE "${_primary_dir}")
    target_link_libraries(${_buffers_tgt} PRIVATE zephyr_interface)

    if(EXISTS "${_primary_dir}/test_io.S")
        set(_test_io_tgt "modelblaster_microros_${_name}_test_io_obj")
        add_library(${_test_io_tgt} OBJECT "${_primary_dir}/test_io.S")
        set_source_files_properties("${_primary_dir}/test_io.S"
            PROPERTIES LANGUAGE ASM)
        target_include_directories(${_test_io_tgt} PRIVATE "${_primary_dir}")
        target_link_libraries(${_test_io_tgt} PRIVATE zephyr_interface)
    endif()
endforeach()

# Hand-rolled main.c — supports 2 or 3 networks (NET_C gated by
# MICROROS_3NET). The per-network -D flags below let main.c reference
# each network's symbols + pinning without cmake-list parsing in C.
target_sources(app PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src/main.c")
target_include_directories(app PRIVATE "${_STAGE_DIR}")
target_compile_definitions(app PRIVATE MODELBLASTER_DISABLE_UNMANGLED=1)

# Surface MODEL_NAMES + per-model pinning to main.c via -D flags.
# NET_A + NET_B are always present; NET_C is conditional (3 models).
list(GET MODEL_NAMES         0 _n0)
list(GET MODEL_NAMES         1 _n1)
list(GET MODEL_PIN_BACKENDS  0 _pb0)
list(GET MODEL_PIN_BACKENDS  1 _pb1)
list(GET MODEL_PIN_HARTS     0 _ph0)
list(GET MODEL_PIN_HARTS     1 _ph1)
list(GET MODEL_PERIODS_MS    0 _pm0)
    list(GET MODEL_PERIODS_US    0 _pu0)
list(GET MODEL_PERIODS_MS    1 _pm1)
    list(GET MODEL_PERIODS_US    1 _pu1)
string(TOUPPER "${_n0}" _N0_UP)
string(TOUPPER "${_n1}" _N1_UP)
string(TOUPPER "${_pb0}" _PB0_UP)
string(TOUPPER "${_pb1}" _PB1_UP)
target_compile_definitions(app PRIVATE
    NET_A_NAME=\"${_n0}\"
    NET_A_NAME_C=${_n0}
    NET_A_NAME_UP=${_N0_UP}
    NET_A_BACKEND=${_pb0}
    NET_A_BACKEND_UP=${_PB0_UP}
    NET_A_HART=${_ph0}
    NET_A_PERIOD_MS=${_pm0}
    NET_A_PERIOD_US=${_pu0}
    NET_B_NAME=\"${_n1}\"
    NET_B_NAME_C=${_n1}
    NET_B_NAME_UP=${_N1_UP}
    NET_B_BACKEND=${_pb1}
    NET_B_BACKEND_UP=${_PB1_UP}
    NET_B_HART=${_ph1}
    NET_B_PERIOD_MS=${_pm1}
    NET_B_PERIOD_US=${_pu1})

if(_n_names GREATER_EQUAL 3)
    list(GET MODEL_NAMES         2 _n2)
    list(GET MODEL_PIN_BACKENDS  2 _pb2)
    list(GET MODEL_PIN_HARTS     2 _ph2)
    list(GET MODEL_PERIODS_MS    2 _pm2)
    list(GET MODEL_PERIODS_US    2 _pu2)
    string(TOUPPER "${_n2}" _N2_UP)
    string(TOUPPER "${_pb2}" _PB2_UP)
    target_compile_definitions(app PRIVATE
        MICROROS_3NET=1
        NET_C_NAME=\"${_n2}\"
        NET_C_NAME_C=${_n2}
        NET_C_NAME_UP=${_N2_UP}
        NET_C_BACKEND=${_pb2}
        NET_C_BACKEND_UP=${_PB2_UP}
        NET_C_HART=${_ph2}
        NET_C_PERIOD_MS=${_pm2}
        NET_C_PERIOD_US=${_pu2})
endif()

# --- OPT-IN: per-network instance counts + a cross-network precedence edge.
#
# Both default to unset, in which case main.c falls back to NET_A_MAX_ITERS
# and MICROROS_EDGE_MODE=0 and the binary is behaviourally identical to what
# this harness built before. Only the depth families need them.
#
#   -DMODEL_INSTANCES=<n1>;<n2>;...   the spec's per-network num_instances.
#   -DMODEL_EDGE=<from>;<to>          model NAMES (must be in MODEL_NAMES) of
#                                     a `{"from":..,"to":..}` spec edge.
#   -DMICROROS_EDGE_MODE=1|2          1 = k_sem rendezvous, 2 = ROS pub/sub
#                                     on the producer's /<net>/done topic
#                                     (default when MODEL_EDGE is given).
if(DEFINED MODEL_INSTANCES)
    list(LENGTH MODEL_INSTANCES _n_inst)
    if(NOT _n_inst EQUAL _n_names)
        message(FATAL_ERROR
            "MODEL_INSTANCES length ${_n_inst} != MODEL_NAMES length ${_n_names}")
    endif()
    list(GET MODEL_INSTANCES 0 _i0)
    list(GET MODEL_INSTANCES 1 _i1)
    target_compile_definitions(app PRIVATE
        NET_A_INSTANCES=${_i0}
        NET_B_INSTANCES=${_i1})
    if(_n_names GREATER_EQUAL 3)
        list(GET MODEL_INSTANCES 2 _i2)
        target_compile_definitions(app PRIVATE NET_C_INSTANCES=${_i2})
    endif()
    message(STATUS "harness_microros: instances=${MODEL_INSTANCES}")
endif()

set(_uros_instance_window 0)
if(DEFINED MICROROS_INSTANCE_WINDOW)
    set(_uros_instance_window ${MICROROS_INSTANCE_WINDOW})
endif()

if(DEFINED MODEL_EDGE AND NOT "${MODEL_EDGE}" STREQUAL "")
    list(LENGTH MODEL_EDGE _n_edge)
    if(NOT _n_edge EQUAL 2)
        message(FATAL_ERROR "MODEL_EDGE must be '<from>;<to>', got '${MODEL_EDGE}'")
    endif()
    list(GET MODEL_EDGE 0 _edge_from)
    list(GET MODEL_EDGE 1 _edge_to)
    list(FIND MODEL_NAMES "${_edge_from}" _edge_from_idx)
    list(FIND MODEL_NAMES "${_edge_to}"   _edge_to_idx)
    if(_edge_from_idx LESS 0 OR _edge_to_idx LESS 0)
        message(FATAL_ERROR
            "MODEL_EDGE '${_edge_from}'->'${_edge_to}' not both in MODEL_NAMES='${MODEL_NAMES}'")
    endif()
    if(NOT DEFINED MICROROS_EDGE_MODE)
        set(MICROROS_EDGE_MODE 2)
    endif()
    # An edge under the legacy window rule would let the CONSUMER close the
    # window and kill its own producer; main.c #errors on the combination.
    set(_uros_instance_window 1)
    target_compile_definitions(app PRIVATE
        MICROROS_EDGE_FROM=${_edge_from_idx}
        MICROROS_EDGE_TO=${_edge_to_idx}
        MICROROS_EDGE_MODE=${MICROROS_EDGE_MODE})
    message(STATUS "harness_microros: edge ${_edge_from}(${_edge_from_idx}) -> "
                   "${_edge_to}(${_edge_to_idx}) mode=${MICROROS_EDGE_MODE}")
endif()

# hw-suite FireSim P3 (opt-in): several pub/sub edges on the NET_TABLE path. -DMODEL_EDGES=<from>;<to>;<from>;<to>...
# (model NAMES; MODEL_EDGE must name the first pair, so every single-edge define stays as before). Needs
# -DMICROROS_NET_EDGE=1 in the C flags (run.sh EDGES=). Unset = unchanged.
if(DEFINED MODEL_EDGES AND NOT "${MODEL_EDGES}" STREQUAL "")
    list(LENGTH MODEL_EDGES _n_edges2)
    math(EXPR _n_edges "${_n_edges2} / 2")
    math(EXPR _n_odd "${_n_edges2} % 2")
    if(_n_odd OR _n_edges LESS 1 OR NOT DEFINED MODEL_EDGE)
        message(FATAL_ERROR "MODEL_EDGES must be <from>;<to> pairs (and MODEL_EDGE its first pair), got '${MODEL_EDGES}'")
    endif()
    set(_ef "")
    set(_et "")
    math(EXPR _elast "${_n_edges} - 1")
    foreach(_k RANGE ${_elast})
        math(EXPR _a "2 * ${_k}")
        math(EXPR _b "2 * ${_k} + 1")
        list(GET MODEL_EDGES ${_a} _efn)
        list(GET MODEL_EDGES ${_b} _etn)
        list(FIND MODEL_NAMES "${_efn}" _efi)
        list(FIND MODEL_NAMES "${_etn}" _eti)
        if(_efi LESS 0 OR _eti LESS 0)
            message(FATAL_ERROR "MODEL_EDGES pair '${_efn}'->'${_etn}' not both in MODEL_NAMES")
        endif()
        list(APPEND _ef ${_efi})
        list(APPEND _et ${_eti})
    endforeach()
    string(REPLACE ";" "," _efs "${_ef}")
    string(REPLACE ";" "," _ets "${_et}")
    target_compile_definitions(app PRIVATE
        MICROROS_NET_EDGES=${_n_edges}
        "MICROROS_NET_EDGE_FROM_LIST=${_efs}"
        "MICROROS_NET_EDGE_TO_LIST=${_ets}")
    message(STATUS "harness_microros: ${_n_edges} edges from {${_efs}} to {${_ets}}")
endif()

target_compile_definitions(app PRIVATE
    MICROROS_INSTANCE_WINDOW=${_uros_instance_window})

# ROS_TRACE_MAX was reachable only by editing src/main.c, which is why every
# campaign ran at the 4096 default whatever the workload asked for. It is a
# build knob now so a workload whose dispatch count exceeds the default can be
# given room instead of silently losing rows (main.c::emit_trace_block now
# refuses to call such a run valid).
foreach(_kv MICROROS_WINDOW_DEADLINE_MS MICROROS_EDGE_WAIT_MS
            MICROROS_EDGE_SPIN_MS NET_A_MAX_ITERS ROS_TRACE_MAX
            MB_MAX_RCL_TIMERS MICROROS_COMPACT_TRACE MICROROS_COMPACT_KEEP_FULL MICROROS_COMPACT_APER)
    if(DEFINED ${_kv})
        target_compile_definitions(app PRIVATE ${_kv}=${${_kv}})
    endif()
endforeach()

if(DEFINED MICROROS_BROKER_HART)
    target_compile_definitions(app PRIVATE
        MICROROS_BROKER_HART=${MICROROS_BROKER_HART})
endif()

# Pass-through for the run_graph_b interrupt-mask debug knob. One of:
#   MICROROS_MASK_ALL     irq_lock — no interrupts in run_graph_b
#   MICROROS_MASK_TIMER   only mie.MTIE cleared (default)
#   MICROROS_MASK_IPI     only mie.MSIE cleared
#   MICROROS_MASK_EXT     only mie.MEIE cleared
foreach(knob MICROROS_MASK_ALL MICROROS_MASK_TIMER MICROROS_MASK_IPI MICROROS_MASK_EXT
             MICROROS_SINGLE_EXECUTOR MICROROS_NO_BROKER MICROROS_NO_MICROROS
             MICROROS_NO_PUBLISH
             MICROROS_NO_LOCK_A MICROROS_NO_FPREGS_C MICROROS_SKIP_TRACE
             MICROROS_2EXEC_BC MICROROS_2EXEC_FIRE_FAST
             MICROROS_2EXEC_NORCLC MICROROS_2EXEC_FUSE_BC
             MICROROS_FUSE_BC_NO_C)
    if(${knob})
        target_compile_definitions(app PRIVATE ${knob}=1)
    endif()
endforeach()

# --- per-model test-input binders -------------------------------------------
#
# main.c binds each network's state struct with a single `.input = ...`, which
# a MULTI-INPUT model's state struct has no member for (fused_full at int8
# declares input0/input1/input2, and the build dies with "'model_fused_full_
# state_t' has no member named 'input'"). Arity cannot be inferred from the
# model name -- it is a property of the (quant, backend) being built, since
# fused_full has ONE input at fp16 and THREE at int8 -- so it is read from the
# STAGED model.h above, the header that is actually compiled. Same source of
# truth the XPU-RT generator uses (generate_xpurt_main._model_input_members).
execute_process(
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${_REPO_ROOT_ABS}"
        python -m modelblaster.pipeline.emit_microros_binders
            --stage-dir "${_STAGE_DIR}"
            --names "${MODEL_NAMES}"
            --out "${_STAGE_DIR}/net_input_binders.h"
    RESULT_VARIABLE _binders_rc
    ERROR_VARIABLE _binders_err)
if(NOT _binders_rc EQUAL 0)
    message(FATAL_ERROR "emit_microros_binders.py failed: ${_binders_err}")
endif()

# Generate two tiny header shims (net_a_includes.h / net_b_includes.h)
# that pull in the per-network model.h + test_io.h. We can't do
# `#include STR(NET_A_NAME_C##_model.h)` directly because token-paste
# doesn't run inside #include's argument expansion.
file(WRITE  "${_STAGE_DIR}/net_a_includes.h"
     "#include \"${_n0}_model.h\"\n#include \"${_n0}_test_io.h\"\n")
file(WRITE  "${_STAGE_DIR}/net_b_includes.h"
     "#include \"${_n1}_model.h\"\n#include \"${_n1}_test_io.h\"\n")
if(_n_names GREATER_EQUAL 3)
    file(WRITE "${_STAGE_DIR}/net_c_includes.h"
         "#include \"${_n2}_model.h\"\n#include \"${_n2}_test_io.h\"\n")
endif()

# --- N-network table (>3 networks) ------------------------------------------
#
# Everything per-network in src/main.c is a distinct C type and symbol
# (model_<name>_state_t, MODEL_<NAME>_DISPATCH_FNS_<BS>, ...), so there is
# nothing for C to loop over -- which is exactly why NET_A/NET_B/NET_C were
# hand-written and 3 was the ceiling. Generate that glue here instead, from the
# same lists that already produce net_a_includes.h.
#
# Only engaged when there are MORE than 3 networks (or when
# MICROROS_FORCE_NET_TABLE is set, for an A/B comparison against the legacy
# path at 2-3 networks). At <=3 networks the default build is bit-for-bit the
# legacy one, so no published cell can move.
if(_want_net_table)
    set(_DECLS "${_STAGE_DIR}/net_table_decls.h")
    set(_BODIES "${_STAGE_DIR}/net_table_bodies.h")
    set(_CONT "\\")

    file(WRITE "${_DECLS}"
         "/* @generated by harness_microros/CMakeLists.txt -- do not edit. */\n"
         "#define MB_NET_COUNT ${_n_names}\n\n")
    file(WRITE "${_BODIES}"
         "/* @generated by harness_microros/CMakeLists.txt -- do not edit. */\n\n")

    set(_INIT_LINES "")
    set(_CB_LIST "")
    set(_AUDIT_LIST "")
    math(EXPR _nlast "${_n_names} - 1")
    foreach(_i RANGE ${_nlast})
        list(GET MODEL_NAMES        ${_i} _tn)
        list(GET MODEL_PIN_BACKENDS ${_i} _tb)
        list(GET MODEL_PIN_HARTS    ${_i} _th)
        list(GET MODEL_PERIODS_US   ${_i} _tp)
        if(DEFINED MODEL_INSTANCES)
            list(GET MODEL_INSTANCES ${_i} _ti)
        else()
            set(_ti 30)   # NET_A_MAX_ITERS, the historical global default
        endif()
        string(TOUPPER "${_tn}" _TN_UP)
        string(TOUPPER "${_tb}" _TB_UP)

        file(APPEND "${_DECLS}"
"/* net ${_i}: ${_tn} on hart ${_th} via ${_tb} (period ${_tp} us, ${_ti} instances) */
#include \"${_tn}_model.h\"
#include \"${_tn}_test_io.h\"
static model_${_tn}_state_t  mb_s_${_i};
static model_${_tn}_output_t mb_out_${_i}[MODEL_${_TN_UP}_OUTPUT_SIZE];
extern const model_${_tn}_dispatch_fn
	MODEL_${_TN_UP}_DISPATCH_FNS_${_TB_UP}[MODEL_${_TN_UP}_OP_COUNT];
void model_${_tn}_reset_profile_${_tb}(void);

")
        file(APPEND "${_BODIES}"
"MB_NET_RUN_GRAPH(${_i}, \"${_tn}\", ${_TN_UP}, ${_TB_UP}, ${_tn}, ${_tb})
MB_NET_TIMER_CB(${_i})

")
        string(APPEND _INIT_LINES
"	MB_NET_INIT(${_i}, \"${_tn}\", ${_tn}, ${_TN_UP}, ${_tb}, ${_th}, ${_tp}, ${_ti}); ${_CONT}\n")
        string(APPEND _CB_LIST "	mb_timer_cb_${_i},\n")
        string(APPEND _AUDIT_LIST "&mb_ctx[${_i}], ")
    endforeach()

    file(APPEND "${_BODIES}"
"static const rcl_timer_callback_t mb_timer_cbs[MB_NET_COUNT] = {
${_CB_LIST}};

#define MB_NET_TABLE_INIT do { ${_CONT}
${_INIT_LINES}} while (0)

#define MB_NET_AUDIT_LIST ${_AUDIT_LIST}
")

    target_compile_definitions(app PRIVATE MICROROS_NET_TABLE=1)
    message(STATUS "harness_microros: NET_TABLE path, ${_n_names} networks, "
                   "ROS_TRACE_MAX=${ROS_TRACE_MAX}")
endif()

if(DEFINED MODELBLASTER_POOL_THREADS)
    target_compile_definitions(app PRIVATE
        MODELBLASTER_POOL_THREADS=${MODELBLASTER_POOL_THREADS})
endif()

# Link every (model, backend) + the per-model weights/buffers/test_io.
foreach(_name ${MODEL_NAMES})
    foreach(_bs IN LISTS MODEL_BACKENDS)
        target_link_libraries(app PRIVATE modelblaster_microros_${_name}_${_bs}_objs)
    endforeach()
    target_link_libraries(app PRIVATE modelblaster_microros_${_name}_buffers_obj)
    if(TARGET modelblaster_microros_${_name}_test_io_obj)
        target_link_libraries(app PRIVATE modelblaster_microros_${_name}_test_io_obj)
    endif()
endforeach()
target_link_libraries(app PRIVATE modelblaster_pool)

# Same RISC-V gp-relative relax fix as harness_xpurt.
zephyr_link_libraries(-Wl,--no-relax)

message(STATUS "harness_microros: backends=${MODEL_BACKENDS}")
message(STATUS "harness_microros: ${_n0} -> ${_pb0} on hart ${_ph0} (period ${_pm0}ms)")
message(STATUS "harness_microros: ${_n1} -> ${_pb1} on hart ${_ph1} (period ${_pm1}ms)")
if(_n_names GREATER_EQUAL 3)
    message(STATUS "harness_microros: ${_n2} -> ${_pb2} on hart ${_ph2} (period ${_pm2}ms)")
endif()
