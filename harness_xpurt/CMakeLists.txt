# SPDX-License-Identifier: Apache-2.0
#
# Schedule-driven multi-network harness with HETEROGENEOUS backends.
#
# Each model is compiled once per HW backend (e.g. scalar + rvv) into a
# separate OBJECT library. The externally-visible symbols of model.c +
# kernels.c get suffixed via -D renames (see modelblaster/pipeline/backend_rename.py)
# so both copies can link into one binary without collision. The walker
# (xpurt_main.c) dispatches per entry by matching the entry's core_kind to
# one of the per-backend dispatch tables.
#
# Pass:
#   -DMODEL_BACKENDS=scalar,rvv             comma list of HW backends to build
#                                          for. Must cover every core_kind
#                                          appearing in the schedule.
#   -DMODEL_NAMES=name1;name2;...           cmake-list of constituent networks
#   -DMODEL_DIRS_BASE=<base1>;<base2>;...   parallel cmake-list of per-quant
#                                          base dirs. Each must contain a
#                                          <backend>/ subdir (with model.c,
#                                          kernels.c, weights.c) for every
#                                          backend in MODEL_BACKENDS, plus a
#                                          graph.json for the renamer.
#   -DMODELBLASTER_KERNEL_CFLAGS_<BS>=...         optional cflags for that backend's
#                                          kernels.c (e.g. -march=rv64gcv).
#                                          Applied to each (model, backend)
#                                          OBJECT lib.
#   -DXPURT_SCHEDULE_C=<path>               generated dispatch_table.c
#   -DXPURT_MAIN_C=<path>                   generated xpurt_main.c
#   -DXPURT_INCLUDE_DIR=<path>              dir holding the .h files
#   -DMODELBLASTER_XPURT_TRACE=ON                 (optional) enable trace capture

cmake_minimum_required(VERSION 3.20.0)

if(NOT DEFINED MODEL_BACKENDS)
    set(MODEL_BACKENDS "scalar")
endif()
# MODEL_BACKENDS arrives as a comma list (matches the CLI other tools take);
# convert to a CMake list for foreach() iteration.
string(REPLACE "," ";" MODEL_BACKENDS "${MODEL_BACKENDS}")

foreach(v MODEL_NAMES MODEL_DIRS_BASE XPURT_SCHEDULE_C XPURT_MAIN_C XPURT_INCLUDE_DIR)
    if(NOT DEFINED ${v})
        message(FATAL_ERROR "harness_xpurt requires -D${v}")
    endif()
endforeach()
list(LENGTH MODEL_NAMES _n_names)
list(LENGTH MODEL_DIRS_BASE _n_bases)
if(NOT _n_names EQUAL _n_bases)
    message(FATAL_ERROR
        "MODEL_NAMES and MODEL_DIRS_BASE must have equal length "
        "(${_n_names} vs ${_n_bases})")
endif()

# Vendored POSIX-affinity patch (same as harness_multi).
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
            message(FATAL_ERROR "harness_xpurt: failed to apply affinity patch")
        endif()
    endif()
endif()

# Stack every requested backend's prj.conf overlay. Order doesn't matter
# (each overlay enables a separate Kconfig). RVV is a strict superset of
# scalar at the ISA level so a binary built with rvv.conf still runs
# scalar-only kernels correctly.
set(CONF_FILE "prj.conf")
foreach(_bs IN LISTS MODEL_BACKENDS)
    set(_BACKEND_CONF "${CMAKE_CURRENT_LIST_DIR}/backends/${_bs}.conf")
    if(EXISTS "${_BACKEND_CONF}")
        list(APPEND CONF_FILE "${_BACKEND_CONF}")
    endif()
endforeach()

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(modelblaster_harness_xpurt)

# Parallel-for pool: modelblaster/runtime/modelblaster_pool. See
# modelblaster/harness_multi/CMakeLists.txt for the migration rationale.
set(_REPO_ROOT_ABS "${CMAKE_CURRENT_LIST_DIR}/../..")
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../runtime/modelblaster_pool"
                 modelblaster_pool_build)

# Stage per-model headers under <build>/modelblaster_xpurt/<name>_model.h
# matching harness_multi's convention so xpurt_main.c #include lines line up.
# The header is backend-agnostic (struct types & macros are identical across
# backends) — pick the first backend's copy.
set(_STAGE_DIR "${CMAKE_CURRENT_BINARY_DIR}/modelblaster_xpurt")
file(MAKE_DIRECTORY "${_STAGE_DIR}")

list(GET MODEL_BACKENDS 0 _PRIMARY_BS)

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
    # test_io.h's own `#include "model.h"` (needed by its arity-agnostic
    # model_{mid}_run_test() wrapper, which references model_{mid}_output_t)
    # must be rewritten to the staged, per-model-prefixed header name --
    # COPYONLY doesn't rewrite file contents, and multiple models'
    # unqualified model.h would otherwise collide in this shared staging dir.
    file(READ "${_primary_dir}/test_io.h" _test_io_contents)
    string(REPLACE "#include \"model.h\"" "#include \"${_name}_model.h\""
           _test_io_contents "${_test_io_contents}")
    file(WRITE "${_STAGE_DIR}/${_name}_test_io.h" "${_test_io_contents}")

    # Per-(model, backend) OBJECT lib over model.c + kernels.c, with -D
    # renames so the externally-visible symbols don't collide across
    # backends. Weights are backend-suffixed at codegen by
    # generate_skeleton.py's _weight_name() and linked per backend below.
    foreach(_bs IN LISTS MODEL_BACKENDS)
        set(_backend_dir "${_base}/${_bs}")
        foreach(_required model.c kernels.c weights.c)
            if(NOT EXISTS "${_backend_dir}/${_required}")
                message(FATAL_ERROR "MODEL_DIRS_BASE[${_i}]/${_bs}='${_backend_dir}' missing ${_required}")
            endif()
        endforeach()

        # Drive backend_rename.py to compute the -D flags. We emit them as
        # a CMake-list (semicolon-separated) so we can splice straight into
        # target_compile_definitions.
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
        # backend_rename emits "-Dold=new;-Dold2=new2;..." — strip the
        # leading -D from each before handing to target_compile_definitions
        # (which prepends -D itself).
        set(_rename_defs "")
        foreach(_flag IN LISTS _rename_flags)
            string(REGEX REPLACE "^-D" "" _kv "${_flag}")
            list(APPEND _rename_defs "${_kv}")
        endforeach()

        set(_obj_tgt "modelblaster_${_name}_${_bs}_objs")
        add_library(${_obj_tgt} OBJECT
            "${_backend_dir}/model.c" "${_backend_dir}/kernels.c")
        target_include_directories(${_obj_tgt} PRIVATE "${_backend_dir}")
        target_link_libraries(${_obj_tgt} PRIVATE zephyr_interface)
        target_link_libraries(${_obj_tgt} PRIVATE modelblaster_pool)
        # MODELBLASTER_DISABLE_UNMANGLED keeps the unmangled aliases out of these
        # TUs (multi-model linking would alias-collide otherwise).
        target_compile_definitions(${_obj_tgt} PRIVATE
            MODELBLASTER_USE_POOL=1
            MODELBLASTER_DISABLE_UNMANGLED=1)
        if(_rename_defs)
            target_compile_definitions(${_obj_tgt} PRIVATE ${_rename_defs})
        endif()

        # Per-backend kernel cflags. Applied only to kernels.c (model.c
        # doesn't use intrinsics; keeping the flag scoped avoids surprises).
        set(_cflags_var "MODELBLASTER_KERNEL_CFLAGS_${_bs}")
        string(TOUPPER "${_cflags_var}" _cflags_var)
        if(DEFINED ${_cflags_var} AND NOT "${${_cflags_var}}" STREQUAL "")
            set_source_files_properties("${_backend_dir}/kernels.c"
                TARGET_DIRECTORY ${_obj_tgt}
                PROPERTIES COMPILE_OPTIONS "${${_cflags_var}}")
        endif()

        message(STATUS "harness_xpurt: ${_name}/${_bs} -> ${_obj_tgt}")
    endforeach()

    # Per-backend weights — one OBJECT lib per (model, backend), NOT a
    # single shared copy. The old comment here ("all copies are
    # identical") is wrong: different backends can pack the SAME logical
    # tensor in different physical layouts (e.g. RVV's IHWOC vs scalar's
    # native OIHW — see generate_skeleton.py's _backend_pack_weight).
    # Picking one "primary" backend's weights.c for every backend to
    # share made every non-primary backend's kernels silently read weight
    # data through the wrong layout — a deterministic wrong-answer bug
    # (root-caused via dronet: max_abs_err=51, reproduced identically
    # regardless of which kernel algorithm ran, since the kernel was
    # never the problem). generate_skeleton.py's _weight_name() now bakes
    # the backend into every weight symbol (e.g. ..._weight_q_rvv vs
    # ..._weight_q_scalar), so each backend's own model.c/kernels.c
    # already reference their own backend's symbols — link each backend's
    # own weights.c accordingly.
    foreach(_bs IN LISTS MODEL_BACKENDS)
        set(_backend_dir "${_base}/${_bs}")
        set(_weights_tgt "modelblaster_${_name}_${_bs}_weights_obj")
        add_library(${_weights_tgt} OBJECT "${_backend_dir}/weights.c")
        target_include_directories(${_weights_tgt} PRIVATE "${_backend_dir}")
        target_link_libraries(${_weights_tgt} PRIVATE zephyr_interface)
        target_compile_definitions(${_weights_tgt} PRIVATE MODELBLASTER_DISABLE_UNMANGLED=1)
    endforeach()

    # Intermediate-buffer storage — also single OBJECT lib per model, NOT
    # per backend. Without this, each per-backend model.c TU would carry
    # its own private file-static `buf_*` and cross-backend dispatches
    # within one network would read zeroed scratch (caused dronet output
    # corruption on FireSim where rvv ran maxpool1 but scalar's
    # conv_modules.3 read its own backend's `buf_maxpool1`). model.c's
    # extern declarations resolve against this single TU's definitions.
    if(NOT EXISTS "${_primary_dir}/buffers.c")
        message(FATAL_ERROR
            "MODEL_DIRS_BASE[${_i}]/${_PRIMARY_BS}='${_primary_dir}' missing buffers.c — "
            "regenerate the skeleton with the latest modelblaster/pipeline/generate_skeleton.py")
    endif()
    set(_buffers_tgt "modelblaster_${_name}_buffers_obj")
    add_library(${_buffers_tgt} OBJECT "${_primary_dir}/buffers.c")
    target_include_directories(${_buffers_tgt} PRIVATE "${_primary_dir}")
    target_link_libraries(${_buffers_tgt} PRIVATE zephyr_interface)

    # test_io.S — same per-model rationale as weights/buffers; one TU
    # per model (not per backend) since test_input/test_golden are
    # backend-agnostic. .incbin pulls test_input.bin / test_golden.bin
    # into rodata at link time (avoids cc1 OOM on kernelbench-scale
    # decimal const arrays).
    if(EXISTS "${_primary_dir}/test_io.S")
        set(_test_io_tgt "modelblaster_${_name}_test_io_obj")
        add_library(${_test_io_tgt} OBJECT "${_primary_dir}/test_io.S")
        set_source_files_properties("${_primary_dir}/test_io.S"
            PROPERTIES LANGUAGE ASM)
        target_include_directories(${_test_io_tgt} PRIVATE "${_primary_dir}")
        target_link_libraries(${_test_io_tgt} PRIVATE zephyr_interface)
    endif()
endforeach()

# hw-suite fs-moonshine: opt-in early placement of arch_secondary_cpu_init (see early_text.ld) for images whose app
# code exceeds reset.S's +-1 MiB JAL reach. Default off: every other build links exactly as before.
if("$ENV{XPURT_EARLY_TEXT}" STREQUAL "1")
    zephyr_linker_sources(ROM_START ${CMAKE_CURRENT_LIST_DIR}/early_text.ld)
endif()

# Schedule-driven app: xpurt_main.c + the dispatch table .c.
target_sources(app PRIVATE "${XPURT_MAIN_C}" "${XPURT_SCHEDULE_C}")
target_include_directories(app PRIVATE "${_STAGE_DIR}" "${XPURT_INCLUDE_DIR}")
target_compile_definitions(app PRIVATE MODELBLASTER_DISABLE_UNMANGLED=1)

if(DEFINED MODELBLASTER_POOL_THREADS)
    target_compile_definitions(app PRIVATE MODELBLASTER_POOL_THREADS=${MODELBLASTER_POOL_THREADS})
endif()

# Optional trace collection. When ON, the schedule-driven main records
# each entry's actual start/end mtime-cycle window and prints a
# parseable CSV block at the end. Host-side `modelblaster/scripts/plot_xpurt_trace.py`
# reads it and renders a Gantt timeline overlaying XPU-RT's prediction.
if(MODELBLASTER_XPURT_TRACE)
    target_compile_definitions(app PRIVATE MODELBLASTER_XPURT_TRACE=1)
endif()

# Optional mcycle timeline (runtime/mb_timeline.h). When ON, the generated main records per-entry
# claim/deps/start/end/give stamps, frame start/done and a cross-hart alignment, and kernels may log
# their own events with MB_TL_EV. Defined on zephyr_interface so it reaches
# the app AND every per-(model, backend) kernel OBJECT lib. Read back over JTAG; nothing is printed.
if(MB_TIMELINE)
    zephyr_compile_definitions(MB_TIMELINE=1)
    zephyr_include_directories("${CMAKE_CURRENT_LIST_DIR}/../runtime")
    message(STATUS "harness_xpurt: MB_TIMELINE=ON")
endif()

# Link every (model, backend) OBJECT lib + each backend's own weights
# OBJECT lib + the per-model buffers OBJECT lib into the final binary.
# Weights are per-backend (see where _weights_tgt is declared above);
# buffers are shared across all backends of one model — see the comment
# where that target is declared.
foreach(_name ${MODEL_NAMES})
    foreach(_bs IN LISTS MODEL_BACKENDS)
        target_link_libraries(app PRIVATE modelblaster_${_name}_${_bs}_objs)
        target_link_libraries(app PRIVATE modelblaster_${_name}_${_bs}_weights_obj)
    endforeach()
    target_link_libraries(app PRIVATE modelblaster_${_name}_buffers_obj)
    if(TARGET modelblaster_${_name}_test_io_obj)
        target_link_libraries(app PRIVATE modelblaster_${_name}_test_io_obj)
    endif()
endforeach()
target_link_libraries(app PRIVATE modelblaster_pool)

# Same RISC-V gp-relative relax fix as harness_multi.
zephyr_link_libraries(-Wl,--no-relax)

message(STATUS "harness_xpurt: backends=${MODEL_BACKENDS} models=${MODEL_NAMES}")
message(STATUS "harness_xpurt: xpurt_main=${XPURT_MAIN_C}")
message(STATUS "harness_xpurt: dispatch_table=${XPURT_SCHEDULE_C}")

# --- co-residency crash-test: extra FC preemptor sources (added out-of-band) ---
if(DEFINED XPURT_FC_SOURCES)
  target_sources(app PRIVATE ${XPURT_FC_SOURCES})
endif()
if(DEFINED XPURT_FC_INCLUDE)
  target_include_directories(app PRIVATE ${XPURT_FC_INCLUDE})
endif()
