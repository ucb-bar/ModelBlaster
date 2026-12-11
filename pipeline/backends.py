"""HW-target backend registry.

Each Backend is a self-contained description of how to build, run, and
verify kernels for a particular RISC-V target variant. Adding a new target
(gemmini, rocc accelerator, custom ISA extension) means dropping a new
Backend entry here plus a `<name>.conf` and `optimization_guide_<name>.md`.

The Backend object intentionally stays declarative — the orchestrators
(generate_kernels, profile_kernel) read its fields and route accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import os as _os

# racing-opt GateNet / race_planner lowering (ported from fidelity-sched-variants b0487f16): opt-in. With
# MB_RACING_LOWERING=1 the rvv and gemmini targets take the racing build settings (vsetvl-strategy=simple, the
# gemmini_rvv include dir, the float-scale libgemmini extlib for Spike, 1 MiB im2col pad); unset, they are unchanged.
_RACING_LOWERING = _os.environ.get("MB_RACING_LOWERING", "0") == "1"


# Verify routing.
#   "host_ctypes": compile candidate as a host .so (x86) and call via ctypes
#                  for per-shape numerical compare against the reference. Fast.
#   "spike_harness": cross-compile the candidate into the full Zephyr harness,
#                  run on spike, compare model output to the PyTorch golden.
#                  Required for backends that use target-specific intrinsics
#                  (RVV, custom extensions) which the host toolchain can't
#                  build or run.
VERIFY_HOST_CTYPES = "host_ctypes"
VERIFY_SPIKE_HARNESS = "spike_harness"
#: Cross-compile the candidate for the target ISA and check that it BUILDS;
#: do not execute it. For a backend whose intrinsics the host cannot compile
#: and whose ISA no available simulator runs usefully, this is the strongest
#: check available before the board -- and declaring it is much safer than
#: declaring host_ctypes, which cannot compile the candidate either but
#: reports that as a verify FAILURE. Four such failures exhaust the retry
#: budget and the generator falls back to the seed, emitting the SCALAR
#: reference under `source: seed` in a build labelled for a vector target.
#: That is the silent-scalar regression this backend's own comments warn
#: about, arrived at from the other direction.
VERIFY_CROSS_COMPILE = "cross_compile"


@dataclass(frozen=True)
class Backend:
    name: str
    description: str
    # Extra C compile flags applied ONLY to kernels.c (so we don't perturb
    # Zephyr's own build). Empty for scalar (matches the toolchain default).
    kernel_cflags: tuple[str, ...] = ()
    # Headers prepended to kernels.c above `#include "kernels.h"`.
    kernel_includes: tuple[str, ...] = ()
    # Per-backend prj.conf overlay file under modelblaster/harness/backends/.
    # Conventionally named "<name>.conf". Empty string means "no overlay".
    prj_conf_overlay: str = ""
    # Args appended to the spike command line (e.g. --isa=rv64gcv_zicntr).
    spike_args: tuple[str, ...] = ()
    # Optimization guide markdown file under modelblaster/pipeline/prompts/.
    optimization_guide: str = "optimization_guide_scalar.md"
    # Curated-kernel lineage. A backend that is a VARIANT of another (a
    # different -march of the same ISA family) shares its hand-written kernels,
    # which live at <global_curated_dir>/<name>/<name>_<op>_<algo>.c.
    #
    # Without this a new variant silently gets NOTHING: the probe finds no
    # kernels/<variant>/ directory, every op falls back to the scalar reference
    # implementation, and the build still succeeds. Measured when rvv_x60 was
    # added -- DroNet came out at 195 ms against RVV's 113 ms, and the picks
    # file said `source=reference` for all 8 ops. A number produced that way is
    # not an RVV measurement at all, and nothing about the build says so.
    curated_aliases: tuple[str, ...] = ()
    # How verify is performed.
    verify_method: str = VERIFY_HOST_CTYPES
    # Per-backend verify-tolerance overrides for the spike-harness end-to-
    # end model golden compare. None means "use the dtype-derived default
    # from runner_common._select_tolerance". Set non-None when this backend
    # produces values that differ from the PyTorch golden by more than the
    # default tolerance for *known structural reasons* — e.g. gemmini's
    # float-scale requantize differs from the PyTorch Q0.31 reference by
    # ~1-3 LSBs per int8 output. Used by generate_kernels._verify and
    # build_and_run.
    atol_override: float | None = None
    rtol_override: float | None = None

    def resolved_kernel_cflags(self, repo_root: str) -> tuple[str, ...]:
        """kernel_cflags with `<repo_root>` and `<gemmini_config>`
        placeholders substituted.

        `<repo_root>` -> absolute repo root.
        `<gemmini_config>` -> env MODELBLASTER_GEMMINI_CONFIG, default
        "default16x16". Used by the gemmini backends so a single source
        tree can build against any snapshotted gemmini_params.h variant
        in modelblaster/cores/gemmini/include/per_config/<name>/.
        """
        import os
        gem_cfg = os.environ.get("MODELBLASTER_GEMMINI_CONFIG", "default16x16")
        out = []
        for f in self.kernel_cflags:
            f = f.replace("<repo_root>", repo_root)
            f = f.replace("<gemmini_config>", gem_cfg)
            # MB_RVV_KERNEL_MARCH (scheduled builds only): -march for the plain
            # rvv backend's kernels.c. A mixed int8/fp16 network generated with
            # TARGET=rvv (auto-promoted to rvv_f16 at codegen) is linked as the
            # rvv backend; on a Saturn tile with Zvfh (quad hetero SoC harts 2-3)
            # its fp16 kernels need e.g. rv64gcv_zfh_zvfh. Unset: unchanged.
            if self.name == "rvv" and f.startswith("-march=") and os.environ.get("MB_RVV_KERNEL_MARCH"):
                f = "-march=" + os.environ["MB_RVV_KERNEL_MARCH"]
            out.append(f)
        return tuple(out)


SCALAR = Backend(
    name="scalar",
    description="rv64imafdc scalar baseline. Host-verifiable.",
    optimization_guide="optimization_guide_scalar.md",
    verify_method=VERIFY_HOST_CTYPES,
    prj_conf_overlay="scalar.conf",
)


RVV = Backend(
    name="rvv",
    description="rv64gcv with vector extension intrinsics (riscv_vector.h).",
    kernel_cflags=(
        "-march=rv64gcv",
        # racing-opt: one vsetvli per vector instruction (no unit-stride access under a
        # vtype whose SEW != EEW; see GEMMINI_RVV). Measured: the racing planner on
        # the rvv target hung on FireSim with the default vsetvl fusion (job 4144).
        *(("--param=vsetvl-strategy=simple",) if _RACING_LOWERING else ()),   # racing-opt, opt-in
        "-mabi=lp64d",
        # Tells universal (non-target-affined) algorithms that conv2d
        # weights are IHWOC-packed. Target-specific RVV algorithms
        # unconditionally assume IHWOC (declared via weight_layout field).
        "-DMODELBLASTER_RVV_IHWOC_WEIGHTS=1",
        # runtime/mb_hwdesc.h (per-target cache rows + BLIS block sizes) for
        # kernels/rvv/rvv_linear_s8_rvv_blis.c; an include path only, no
        # codegen change.
        "-isystem<repo_root>/runtime",
    ),
    kernel_includes=("<riscv_vector.h>",),
    prj_conf_overlay="rvv.conf",
    spike_args=("--isa=rv64gcv_zicntr",),
    optimization_guide="optimization_guide_rvv.md",
    verify_method=VERIFY_SPIKE_HARNESS,
)


# SpaceMiT K1 / X60. Kept separate from RVV rather than changing it, because
# every FireSim/Spike measurement in this repo was taken against RVV's
# -march=rv64gcv and must stay reproducible.
#
# Two differences, both load-bearing:
#
#   1. `zvl256b`. The X60 has VLEN=256. Plain -march=rv64gcv leaves VLEN
#      unspecified, so the compiler must assume the 128-bit minimum and cannot
#      fold a 256-bit vsetvli -- it emits strip-mined loops for a length it
#      already knows. The Codex kernel prompts in this project were written
#      against rv64gcv_zvl256b, so a kernel generated for that target was being
#      compiled for a narrower one.
#
#   2. verify_method. RVV verifies through a Spike harness, which cannot run
#      zvl256b usefully and is not where these kernels execute anyway. On the
#      K1 the composed model is verified ON THE BOARD, bit-exact against the
#      PyTorch golden, by the MODELBLASTER_VERIFY marker the generated main
#      emits -- a stronger check than per-kernel verification because it tests
#      the composition, not just each kernel in isolation. So per-kernel verify
#      is declared unavailable here rather than pointed at the wrong simulator.
RVV_X60 = Backend(
    name="rvv_x60",
    description="SpaceMiT X60: rv64gcv with VLEN=256 (zvl256b). Verified on "
                "the board, not in Spike.",
    kernel_cflags=(
        # zfh + zvfh are in the board's own /proc/cpuinfo isa string
        # (rv64imafdcv_..._zfh_zfhmin_..._zvfh_zvfhmin_...), so declaring them
        # here describes the hardware rather than requesting an emulation. They
        # matter only for a model with an fp16 island -- fused_full's fp16 tail
        # is the first one on this backend -- but without them every _Float16
        # operation in a curated kernel becomes a libgcc softfloat call and the
        # fp16 vector intrinsics (vfmacc.vv f16, vfredusum.vs f16) will not
        # compile at all, so the kernel silently falls back to scalar. Adding
        # extensions cannot change codegen for the int8/fp32 kernels that do not
        # mention _Float16.
        # zicbop: the X60 implements Zicbop (K1 board benches execute prefetch.r and
        # gain from it). Without it GCC compiles __builtin_prefetch to nothing, which
        # silently dropped every prefetch of the fp16 conv kernels in-model (a3816afe's
        # board binary has 0 prefetch.r). prefetch.r is an ORI-x0 hint, and no other
        # curated kernel calls __builtin_prefetch, so nothing else changes.
        "-march=rv64gcv_zvl256b_zfh_zvfh_zicbop",
        "-mabi=lp64d",
        "-DMODELBLASTER_RVV_IHWOC_WEIGHTS=1",
        # Where mb_rvv_vxrm_compat.h lives. Same <repo_root> placeholder
        # mechanism gemmini and saturn_opu use for their vendored headers, so
        # the Backend stays repo-relative and serializable.
        "-I<repo_root>/kernels/rvv",
    ),
    # The compat header must follow <riscv_vector.h>: it rewrites intrinsic
    # names, so the real declarations have to be in scope first. It bridges the
    # RVV intrinsics v1.0 API the curated kernels are written against onto the
    # GCC 13.2 cross-toolchain, which predates the explicit-vxrm argument.
    # Without it both curated conv kernels fail to compile and every conv
    # silently falls back to the scalar reference.
    kernel_includes=("<riscv_vector.h>", '"mb_rvv_vxrm_compat.h"'),
    prj_conf_overlay="rvv.conf",
    spike_args=("--isa=rv64gcv_zicntr",),
    optimization_guide="optimization_guide_rvv.md",
    # Same ISA family as rvv, just with VLEN pinned -- so it inherits every
    # curated kernel in kernels/rvv/. The X60 also has zvfh, so the fp16
    # kernels in kernels/rvv_f16/ apply; they come second, so an op with a
    # kernels/rvv/ kernel keeps it and only fp16 ops gain a vector kernel.
    curated_aliases=("rvv", "rvv_f16"),
    # NOT host_ctypes. The host is x86 and cannot compile `vint32m4_t` or
    # `__riscv_vle8_v_i8m1`, so host_ctypes verify fails on every candidate
    # with "unknown type name" -- which the generator reads as the LLM being
    # wrong, retries four times, and then falls back to the seed. The result
    # is the scalar reference emitted as an rvv_x60 kernel: precisely the
    # 195ms-vs-113ms DroNet regression described at the top of this file,
    # reached through the verify path instead of the curated-lookup path.
    # Cross-compiling catches what is actually catchable here (bad
    # intrinsics, wrong vector types, wrong vtype width) and leaves numeric
    # correctness to the on-board golden compare, which is where this
    # backend's docstring already says correctness is established.
    verify_method=VERIFY_CROSS_COMPILE,
)


# SpaceMiT K3 (X100 + A100). Cloned from rvv_x60: same curated kernels
# (alias `rvv` -> kernels/rvv), same IHWOC weight layout, same cross-compile
# verify. Every curated kernel's `target_affinity` lists this name next to
# rvv_x60 -- the picker matches it by exact name, so a missing entry would
# silently fall back to the scalar reference.
#
# `zvl256b` is a LOWER BOUND on VLEN, so one binary is legal on both core types:
# the X100 has VLEN=256 (vlenb=32) and the A100 has VLEN=1024 (vlenb=128).
# CAVEAT: the A100 is deliberately treated as X100-ISA-only for now. Its
# correctness depends on every kernel being VL-agnostic (vsetvl-driven, no
# hard-coded 256-bit lane count); that is NOT proven by construction and is
# checked by golden runs pinned to the A100 harts.
RVV_K3 = Backend(
    name="rvv_k3",
    description="SpaceMiT K3: rv64gcv zvl256b (X100 VLEN=256; the A100's "
                "VLEN=1024 is covered by the zvl256b lower bound). Verified "
                "on the board.",
    # The X60's -march without zicbop (added for the K1 X60 only): the K3 keeps the
    # -march it was built and verified with.
    # MB_CORE_X100 (idle-opt, 2026-12-02): the X100 compiles with the X60's flags, so kernels that need a per-core shape
    # rule (rvv_f16 IC-blocked 1x1 on large planes: K1 / A100 gain, X100 loses) tell the two apart by this define. No
    # kernel reads it except those rules; every other kernel compiles to the same code. ime_k3_x100 inherits it.
    kernel_cflags=tuple(
        "-march=rv64gcv_zvl256b_zfh_zvfh" if f.startswith("-march=") else f
        for f in RVV_X60.kernel_cflags) + ("-DMB_CORE_X100",),
    kernel_includes=RVV_X60.kernel_includes,
    prj_conf_overlay=RVV_X60.prj_conf_overlay,
    spike_args=RVV_X60.spike_args,
    optimization_guide=RVV_X60.optimization_guide,
    curated_aliases=RVV_X60.curated_aliases,
    verify_method=RVV_X60.verify_method,
)


# SpaceMiT K3 A100 cores ONLY (CPUs 8-15, VLEN=1024). Same kernels as rvv_k3
# (alias `rvv`), but built at zvl1024b. WHY a separate backend instead of the
# zvl256b lower bound: GCC at zvl256b may emit whole-register spills
# (vs1r.v / vl1r.v) into stack slots sized for VLEN=256, which overrun on a
# VLEN=1024 core. Compiling at zvl1024b sizes those slots for 1024. The flip
# side: this code is ILLEGAL on the X100 (VLEN=256 < 1024), so it must only
# ever run on harts 8-15 (enforced by validation/board_config.py and
# verify_kernel_on_board.py). Tuned A100 kernels go in kernels/rvv_k3_a100/
# as rvv_k3_a100_<op>_<algo>.c; everything else falls back to kernels/rvv.
RVV_K3_A100 = Backend(
    name="rvv_k3_a100",
    description="SpaceMiT K3 A100: rv64gcv zvl1024b (VLEN=1024). Illegal on "
                "the X100; falls back to the shared rvv kernels.",
    kernel_cflags=tuple(
        "-march=rv64gcv_zvl1024b_zfh_zvfh" if f.startswith("-march=") else f
        for f in RVV_X60.kernel_cflags),
    kernel_includes=RVV_X60.kernel_includes,
    prj_conf_overlay=RVV_X60.prj_conf_overlay,
    spike_args=RVV_X60.spike_args,
    optimization_guide=RVV_X60.optimization_guide,
    curated_aliases=("rvv",),
    verify_method=RVV_X60.verify_method,
)


# SpaceMiT K3 A100 IME (smt.vmadot int8, 8x16x8 tile at VLEN=1024). A100 cores
# only (CPUs 8-15): illegal on the X100. Same flags as rvv_k3_a100 (zvl1024b);
# the vmadot is emitted via `.insn r 0x2b, 3, 0x71` (the cross GCC rejects the
# mnemonic). Hand-written IME kernels live in kernels/ime_k3_a100/ as
# ime_k3_a100_<op>_ime_vmadot_8x16x8.c; the lineage is ime_k3_a100 ->
# rvv_k3_a100 -> rvv, so every op without an IME kernel falls through to the
# tuned A100 RVV kernels and then the shared rvv set. Conv weight layout is
# inherited from `rvv` (IHWOC) through that lineage.
IME_K3_A100 = Backend(
    name="ime_k3_a100",
    description="SpaceMiT K3 A100: zvl1024b RVV + IME int8 vmadot 8x16x8. "
                "Illegal on the X100; falls back to rvv_k3_a100 then rvv.",
    kernel_cflags=RVV_K3_A100.kernel_cflags + (
        "-I<repo_root>/kernels/ime_k3_a100",),
    kernel_includes=RVV_K3_A100.kernel_includes,
    prj_conf_overlay=RVV_K3_A100.prj_conf_overlay,
    spike_args=RVV_K3_A100.spike_args,
    optimization_guide=RVV_K3_A100.optimization_guide,
    curated_aliases=("rvv_k3_a100", "rvv", "rvv_f16"),   # rvv_f16: see ime_k3_x100
    verify_method=RVV_K3_A100.verify_method,
)


# SpaceMiT K3 X100 IME (smt.vmadot int8, 4x8x4 tile at VLEN=256). X100 cores
# (CPUs 0-7). Cloned from rvv_k3 (zvl256b, IHWOC conv weights, cross-compile
# verify); the vmadot is emitted as `.insn r 0x2b, 3, 0x71`. Hand-written X100
# kernels (k3-work TASK-014 conv2d_s8, measured faster than rvv_k3 in
# yolov8_nano by TASK-015) live in kernels/ime_k3_x100/ as
# ime_k3_x100_<op>_<algo>.c; every other op (linear_s8 included: our X100
# linear lost to rvv on batch-1 layers) falls through to rvv_k3: the K3 tuned
# kernels in kernels/rvv_k3/ (TASK-017 simple layers), then the shared rvv set. No `ime` alias: the
# K1 kernels in kernels/ime/ are not used on the K3. The conv kernel takes
# build-time "MBX100TW" weight tiles (pipeline/k3_weight_tiles.py) or plain IHWOC.
IME_K3_X100 = Backend(
    name="ime_k3_x100",
    description="SpaceMiT K3 X100: zvl256b RVV + IME int8 vmadot 4x8x4. "
                "X100 cores only; falls back to rvv_k3 then rvv.",
    kernel_cflags=RVV_K3.kernel_cflags,
    kernel_includes=RVV_K3.kernel_includes,
    prj_conf_overlay=RVV_K3.prj_conf_overlay,
    spike_args=RVV_K3.spike_args,
    optimization_guide=RVV_K3.optimization_guide,
    # rvv_f16 too: lineage is not transitive, and without it every fp16 island op of a mixed model
    # (ViNT) fell back to the scalar reference (conv2d_f16 279 ms of 431 on X100 cpu 0).
    curated_aliases=("rvv_k3", "rvv", "rvv_f16"),
    verify_method=RVV_K3.verify_method,
)


# fp16 variants: same shape as scalar/rvv but with Zfh (and Zvfh on rvv)
# enabled. The Kconfig overlay (scalar_f16.conf / rvv_f16.conf) tells
# Zephyr to context-switch the half-precision register state and tells
# target_riscv.cmake to append _zfh / _zvfh to the global -march. For
# rvv we additionally pin kernel_cflags to a march that includes the
# vector half-prec extension — the per-source -march would otherwise
# preempt the Kconfig-driven global -march and kernels.c would lose
# Zvfh.
SCALAR_F16 = Backend(
    name="scalar_f16",
    description="rv64imafdc + Zfh scalar half-precision.",
    optimization_guide="optimization_guide_scalar.md",
    verify_method=VERIFY_HOST_CTYPES,
    prj_conf_overlay="scalar_f16.conf",
    # Default spike ISA is rv64gc (no Zfh) — fadd.h / fcvt.h.s would
    # fault as illegal instruction. Pass an explicit isa so the
    # simulator decodes Zfh.
    spike_args=("--isa=rv64gc_zicntr_zfh",),
)


RVV_F16 = Backend(
    name="rvv_f16",
    description="rv64gcv + Zfh + Zvfh (vector half-precision).",
    kernel_cflags=(
        "-march=rv64gcv_zfh_zvfh",
        "-mabi=lp64d",
        # Same contract as the plain rvv backend: conv2d_s8's
        # target-affined algorithms declare weight_layout="ihwoc", so the
        # skeleton packs conv2d_s8 weights IHWOC on this backend too and
        # the universal (non-affined) reference impls must be told. Note
        # the flag is only read by the ops whose reference_impl tests it
        # (conv2d_s8 / conv2d_silu_s8 / conv2d_pool_s8) -- the fp16 conv
        # ops declare weight_layout="oihw" and are packed OIHW, which is
        # why the packing is resolved per-op in generate_skeleton rather
        # than once per backend.
        "-DMODELBLASTER_RVV_IHWOC_WEIGHTS=1",
    ),
    kernel_includes=("<riscv_vector.h>",),
    prj_conf_overlay="rvv_f16.conf",
    spike_args=("--isa=rv64gcv_zicntr_zfh_zvfh",),
    optimization_guide="optimization_guide_rvv.md",
    verify_method=VERIFY_SPIKE_HARNESS,
)


# Saturn OPU (Outer Product Unit) — integer matrix MAC engine layered on
# top of the V opcode. Encoded as custom .insn r 0x57 ops (no extra
# -march extension needed); the actual decode happens in Saturn HW via
# the OuterProductSequencer / OuterProductUnit modules. See
#   modelblaster/cores/saturn_opu/include/saturn_opu.h
# for the asm-macro programming model and
#   modelblaster/notes/saturn_opu_backend.md
# for design notes and current status.
#
# Stage 1 is integer-only (i8 x i8 -> i32 accumulator via VOPACC). FP
# variants (opuMxParams / fp8 / fp16 OPU) will land behind separate
# backend names once that path is validated.
#
# Build requirements:
#   - Saturn bitstream / verilator with VectorParams.opuParams (e.g.
#     chipyard `REFV256D128DualRocketSaturnOPUGemmini32x32Q31WsConfig`
#     or one of the Shuttle-side `OPUV*ShuttleConfig` classes from
#     chipyard/OPUConfigs.scala on the saturn opu-fp8 branch).
#   - rv64gcv toolchain — no Zfh/Zvfh needed for integer OPU.
#
# Spike status: upstream spike does NOT decode the OPU custom
# instructions today. Building this backend's elf and running it on
# stock spike will trap as illegal instruction on the first VOPACC.
# The verify path is therefore FireSim-only (or a custom spike fork);
# the spike_args field stays empty as a load-bearing marker, and
# spike_runner.py / generate_kernels._verify treat empty spike_args +
# verify_method=VERIFY_SPIKE_HARNESS as "spike unsupported, skip verify"
# (TODO once that flag exists; until then, set BACKEND=reference + a
# curated kernel and run on FireSim directly via run.sh RUNNER=firesim).
# SpaceMiT K1 IME (Integrated Matrix Extension), reached through the
# `smt.vmadot` custom instruction. Layered ON TOP of rvv_x60 rather than
# replacing it: only matmul can use the MAC unit, so every other op in a model
# still needs the RVV kernels, which is what `curated_aliases` is for.
#
# Four facts, all MEASURED on the board rather than read off a datasheet,
# because the datasheet was wrong about two of them (see docs section 9):
#
#   1. The micro-tile is 4x4x8 and HARDWARE-FORCED. The MAC table is indexed
#      by vl*SEW, not VLEN: at VLEN=256, SEW=8, vl=32 gives M x N x K = 4x4x8.
#      K is pinned at 8; a deeper reduction is a LOOP of vmadots.
#   2. It ACCUMULATES: vd += A . B^T, verified by issuing the same operands
#      twice and watching the results double. That is what makes the K-loop
#      possible.
#   3. The 16 int32 results land row-major across the pair (vd, vd+1):
#      element e is C[e/4][e%4]. Measured by
#      scripts/k1_ime_accumulator_probe.c.
#   4. CLUSTER 0 ONLY. Harts 4-7 do not implement the instruction and exit
#      132 (SIGILL). Any machine config that places ime work on CPU_E, or that
#      asks for {"cpu_p": 8}, produces a schedule that cannot run.
#
# No new -march is needed: the instruction is emitted as a `.insn` and
# assembles under plain rv64gcv_zvl256b on both installed toolchains. There is
# no `xsmtvdot` march string for either compiler.
IME = Backend(
    name="ime_x60",
    description=(
        "SpaceMiT K1 IME int8 matrix engine (smt.vmadot, 4x4x8 micro-tile) "
        "layered on rv64gcv with VLEN=256. Cluster 0 only."
    ),
    kernel_cflags=(
        "-march=rv64gcv_zvl256b_zfh_zvfh",
        "-mabi=lp64d",
        "-DMODELBLASTER_RVV_IHWOC_WEIGHTS=1",
        "-I<repo_root>/kernels/rvv",
        # runtime/mb_hwdesc.h for kernels/ime/ime_linear_s8_ime_blis.c (include path only)
        "-isystem<repo_root>/runtime",
    ),
    kernel_includes=("<riscv_vector.h>", '"mb_rvv_vxrm_compat.h"'),
    prj_conf_overlay="rvv.conf",
    spike_args=("--isa=rv64gcv_zicntr",),
    optimization_guide="optimization_guide_rvv.md",
    # Load-bearing, and the ORDER matters. "ime" first so the vmadot kernels
    # in kernels/ime/ are found; "rvv" second because IME can only serve
    # matmul and every other op in the model falls through to the RVV curated
    # set. Without the rvv fallback a green ime build measures the SCALAR
    # reference for all of them and reports it as an IME number.
    #
    # The backend is `ime_x60` (matching the profile tree's rvv_x60 / scalar
    # convention, which is what the scheduler's combo_hw swap keys on) while
    # the kernels live in kernels/ime/ -- the alias is what bridges the two,
    # exactly as rvv_x60 reaches kernels/rvv/. "rvv_f16" last, as on rvv_x60:
    # the X60 has zvfh, so fp16 ops get vector kernels instead of the scalar
    # reference.
    # k1_kernels (2026-12-01): "rvv_x60" after "ime", so the K1-only RVV kernels in kernels/rvv_x60/ (silu memo,
    # separable SPPF maxpool, flat concat / upsample, pixel-vectorised conv2d_s8_pc, ...) serve every op the IME
    # kernels do not, as they do on rvv_x60 itself; before, an ime_x60 build fell through to the generic rvv set.
    curated_aliases=("ime", "rvv_x60", "rvv", "rvv_f16"),
    # Same reasoning as rvv_x60: the host is x86 and no simulator models
    # smt.vmadot, so generation cross-compiles and the board settles numerics.
    verify_method=VERIFY_CROSS_COMPILE,
)


RVV_OPU = Backend(
    name="rvv_opu",
    description=(
        "rv64gcv + Saturn OPU integer matrix engine (i8×i8→i32 via "
        "VOPACC custom .insn). Layered on the V extension; OPU custom "
        "instructions encoded as .insn r 0x57 + custom funct fields."
    ),
    kernel_cflags=(
        "-march=rv64gcv",
        "-mabi=lp64d",
        # Vendored OPU header location. Same `<repo_root>` placeholder
        # convention as gemmini; resolved_kernel_cflags() substitutes
        # at build time.
        "-isystem<repo_root>/cores/saturn_opu/include",
        # Marker for kernels that want to gate code on "OPU available".
        "-DMODELBLASTER_SATURN_OPU=1",
        # NOTE: deliberately does NOT carry MODELBLASTER_RVV_IHWOC_WEIGHTS
        # forward from the plain rvv backend. That flag tells
        # universal (non-target-affined) kernels to assume IHWOC
        # packing, but the skeleton only packs weights when an
        # rvv_opu-affined conv2d algorithm declares weight_layout=ihwoc.
        # Until that algorithm exists, weights stay OIHW and the
        # universal scalar fallback expects OIHW. When the first OPU
        # conv2d_s8 algorithm lands, decide whether OPU wants IHWOC
        # (probably yes, since OPU benefits from contiguous K-stride
        # input loads) and add the flag back then alongside the
        # AlgorithmCandidate.weight_layout = "ihwoc" declaration.
    ),
    kernel_includes=("<riscv_vector.h>", "\"saturn_opu.h\""),
    prj_conf_overlay="rvv_opu.conf",
    # Custom OPU-extension spike, built from
    # hw/chipyard/toolchains/riscv-tools/riscv-isa-sim/customext/saturn_opu.cc.
    # `--extension=saturn_opu` loads the libcustomext.so that registers
    # VOPACC / OPMVINBCAST / VMV_VR / VMV_RV decoders. _run_lib.sh
    # routes this backend at the OPU-built spike via MODELBLASTER_OPU_SPIKE
    # (mirror of MODELBLASTER_GEMMINI_SPIKE).
    spike_args=("--extension=saturn_opu", "--isa=rv64gcv_zicntr"),
    optimization_guide="optimization_guide_rvv.md",
    verify_method=VERIFY_SPIKE_HARNESS,
)


# zvt backend: RVV + the draft RISC-V vector-matrix tile extension (Zvt), as
# implemented in upstream riscv-isa-sim 72958551 ("Add Zvt support"). Same
# programming model the Saturn OPU is moving to (VME). Unlike rvv_opu this
# needs no customext: it is a stock upstream spike (built from
# riscv-software-src/riscv-isa-sim >= 72958551), selected via
# MODELBLASTER_ZVT_SPIKE in _run_lib.sh.
#
# Tile context: the harness opts its kernel thread in with
# arch_riscv_zvt_enable() (ucb-bar/zephyr branch zvt-matrix-context,
# CONFIG_RISCV_ISA_EXT_ZVT), so tile state survives preemption and the
# kernels need no irq_lock. Kernels must keep each tile computation in ONE
# asm block -- a compiler vsetvli in between clears mtype.
ZVT = Backend(
    name="zvt",
    description=(
        "rv64gcv + Zvt draft vector-matrix tile extension (vtmms i8xi8->i32 "
        "tile MAC, vtfmm fp). Encoded via .insn/.word from zvt_insn.h; runs "
        "on upstream spike with --isa=..._zvtbase_zvt32t_zvt8e_zvti8i32mm."
    ),
    kernel_cflags=(
        "-march=rv64gcv",
        "-mabi=lp64d",
        "-isystem<repo_root>/cores/zvt/include",
        "-DMODELBLASTER_ZVT=1",
        # Like rvv_opu: no IHWOC flag until a zvt conv2d algorithm declares
        # its weight layout.
    ),
    kernel_includes=("<riscv_vector.h>", "\"zvt_insn.h\""),
    prj_conf_overlay="zvt.conf",
    # TE=32 tiles (zvt32t) with VLEN=128 gives 32x32 int8 tiles; must match
    # CONFIG_RISCV_ZVT_TE in harness/backends/zvt.conf.
    spike_args=("--isa=rv64gcv_zicntr_zvtbase_zvt32t_zvt8e_zvti8i32mm_zvtfmm",),
    optimization_guide="optimization_guide_rvv.md",
    verify_method=VERIFY_SPIKE_HARNESS,
    # Fall back to the curated RVV kernels for ops with no zvt algorithm.
    curated_aliases=("zvt", "rvv"),
)


# Gemmini integer accelerator (chipyard's default int8 RoCC config —
# DIM=16, elem_t=int8, acc_t=int32). Stage 1 is RoCC-only; ReRoCC
# variants will be added later behind separate target names.
#
# kernel_cflags: rv64gc_zicntr (no V — gemmini ops are custom RoCC
# instructions, not vector). The -isystem points at the vendored
# headers under modelblaster/cores/gemmini/include/. -DGEMMINI_ROCC tells
# the gemmini.h header to take the RoCC code paths (vs ReRoCC).
#
# CMake substitutes `<repo_root>` at build time when injecting these
# into the kernel TU's COMPILE_OPTIONS — see harness CMakeLists.txt
# MODELBLASTER_KERNEL_CFLAGS handling.
GEMMINI = Backend(
    name="gemmini",
    description=(
        "rv64imafdc + Gemmini int8 RoCC accelerator (chipyard default "
        "config, DIM=16). Tiled int8 conv/matmul via tiled_conv_auto / "
        "tiled_matmul_auto."
    ),
    kernel_cflags=(
        "-march=rv64imafdc",
        "-mabi=lp64d",
        # Per-config gemmini_params.h must come FIRST so its
        # `include/gemmini_params.h` shadows any default in
        # cores/gemmini/include/. <gemmini_config> resolves from env
        # MODELBLASTER_GEMMINI_CONFIG (default: "default16x16").
        # See modelblaster/validation/config_matrix.json for the
        # canonical list.
        # NOTE: no "modelblaster/" segment. Every other <repo_root> entry in
        # this table -- the two below, and kernels/rvv above -- is relative to
        # the modelblaster directory, so this one must be too. It carried an
        # extra "modelblaster/" and therefore expanded to a path that does not
        # exist, which GCC ignores silently: the per-config header was never
        # actually selected and every gemmini build fell through to whatever
        # cores/gemmini/include/gemmini_params.h happened to be. That is a
        # dangerous way to fail, because the fallthrough header can describe a
        # different mesh or a different mvin-scale type than the hardware.
        "-isystem<repo_root>/cores/gemmini/include/per_config/<gemmini_config>",
        # Two more include paths:
        #   .../include — so kernels.c's `#include "gemmini.h"` resolves
        #   .../        — so gemmini.h's `#include "include/gemmini_params.h"`
        #                 and `#include "rocc-software/src/xcustom.h"` resolve.
        # The asymmetric layout is gemmini-rocc-tests' upstream convention.
        "-isystem<repo_root>/cores/gemmini/include",
        "-isystem<repo_root>/cores/gemmini",
        "-DGEMMINI_ROCC",
        "-DBAREMETAL",
        # Tells gemmini-target kernels — including the scalar reference
        # fallback — that conv2d weights have been pre-packed to flat
        # HWIO ([KH*KW*IC, OC]) at codegen time by
        # generate_skeleton.py::_backend_pack_weight. Without this
        # define, kernels read OIHW and produce garbage when handed an
        # HWIO blob. Other backends (scalar/rvv) leave weights in OIHW,
        # so the define is gemmini-only.
        "-DMODELBLASTER_GEMMINI_HWIO_WEIGHTS=1",
        # racing-opt isolated targets: the Gemmini-only conv2d_s8_pc_x kernel
        # (kernels/gemmini/) shares kernels/gemmini_rvv/mb_loopconv_impl.h, which
        # builds without V (scalar twins of its RVV helpers).
        *(("-isystem<repo_root>/kernels/gemmini_rvv", "-DMB_GEM_IM2C_PAD_BYTES=1048576")
          if _RACING_LOWERING else ()),
    ),
    kernel_includes=("\"gemmini.h\"",),
    prj_conf_overlay="gemmini.conf",
    # Chipyard's spike with --extension=gemmini decodes the custom RoCC
    # opcode (XCUSTOM_ACC=3) and routes the instructions through
    # libgemmini.so. The modelblaster-flow spike binary doesn't ship that
    # extension; spike_runner.py picks the chipyard spike via
    # MODELBLASTER_GEMMINI_SPIKE env when this backend is selected.
    # racing-opt isolated targets: the float-scale (DefaultGemminiConfig) functional
    # model, as for gemmini_rvv -- chipyard spike's built-in libgemmini is a Q31
    # build (RPATH wins over LD_LIBRARY_PATH), so native fp32-scaled stores were
    # wrong on Spike for this target.
    spike_args=((("--extlib=/scratch/dima/rose-infra/RoSE/experiments/racing_int8/opt/gemmini_fp32_lib/libgemmini.so",)
                 if _RACING_LOWERING else ())
                + ("--extension=gemmini", "--isa=rv64gc_zicntr")),
    optimization_guide="optimization_guide_scalar.md",
    verify_method=VERIFY_SPIKE_HARNESS,
    # The gemmini_im2col_full_C algorithm (validated May 2026) drains raw
    # int32 accumulators and applies Q0.31 requantize in scalar — bit-exact
    # with the PyTorch golden (max_abs_err=0 on Saturn RTL FireSim).
    # The legacy gemmini_tiled_conv algorithm uses float-scale mvout and
    # drifts ~6 LSBs through dronet's 9 conv layers; atol=8 covers that
    # path if it gets picked by the cache probe. See
    # modelblaster/notes/gemmini_extension_plan.md "Stage 1.5" section.
    atol_override=8.0,
    rtol_override=0.0,
)


# Variant of GEMMINI that targets the bit-exact Q0.31 mvout requantize path.
# Picked when running on a Q31GemminiRocketConfig bitstream / verilator OR on
# chipyard spike with libgemmini.so.q31 swapped in for libgemmini.so. Flips
# acc_scale_t from f32 to int32 in the codegen and tells gemmini-target
# kernels to fold (output_multiplier, output_shift) into a single Q0.31
# scale. See gemmini_q31_acc_scale_validated memory entry for status.
#
# To use:
#   1. Replace modelblaster/cores/gemmini/include/gemmini_params.h with the
#      Q31-emitted header (modelblaster/cores/gemmini/include/gemmini_params_q31.h
#      or copy from chipyard verilog gen output).
#   2. cp libgemmini.so.q31 → libgemmini.so in the spike lib dir
#      (or set MODELBLASTER_GEMMINI_LIB_DIR to a dir that has libgemmini.so.q31
#      renamed to libgemmini.so).
#   3. TARGET=gemmini_q31 modelblaster/examples/<m>/run.sh ...
#
# SPLIT (2026-08-28, correctness campaign): this used to be ONE Backend
# that quietly turned into a fused Gemmini+Saturn(RVV) target the moment
# `v` was added to kernel_cflags — every "gemmini_q31" number on record
# up to that point (5.222x, 3,411,130 cycles, 155x-off-baseline) was
# really "Gemmini+RVV vs RVV", not a statement about Gemmini alone. It is
# now two backends:
#   - GEMMINI_Q31      — PURE Gemmini. rv64imafdc, no `v`. Gemmini kernels
#                        only for the ops Gemmini actually covers
#                        correctly (conv2d_s8, add_s8, linear_s8); every
#                        other op is scalar reference. This is the honest
#                        "what does Gemmini alone do" measurement,
#                        coverage gap included.
#   - GEMMINI_Q31_RVV  — the fused target. Same Gemmini kernels for
#                        conv2d_s8/add_s8/linear_s8 PLUS `v` + the RVV
#                        kernels for the ops Gemmini doesn't (efficiently)
#                        cover. All the previously-reported wins live
#                        here now, correctly labeled.
# Both targets pick ONLY bit-exact algorithms for conv2d_s8/maxpool2d_s8/
# relu_s8 — see kernels/gemmini_q31/archive/ for the two kernels
# (gemmini_tiled_conv_pool, gemmini_resadd_relu) that turned out to
# declare accuracy_class=bit_exact and are not (experiments/
# kernel_opt_log.jsonl ids 1100-1108).
GEMMINI_Q31 = Backend(
    name="gemmini_q31",
    description=(
        "PURE Gemmini on the Q0.31 acc_scale bitstream variant: no `v`, "
        "no RVV fallback kernels. Gemmini kernels for conv2d_s8 "
        "(gemmini_im2col_full_C — bit-exact; gemmini_tiled_conv is NOT "
        "offered here, see its header), add_s8 and linear_s8; every "
        "other op (batchnorm2d_s8, maxpool2d_s8, relu_s8, sigmoid_s8) is "
        "scalar reference_impl. Used after chipyard rebuilds with "
        "Q31GemminiRocketConfig. For the fused Gemmini+RVV target, see "
        "GEMMINI_Q31_RVV below."
    ),
    kernel_cflags=GEMMINI.kernel_cflags + (
        # Tells gemmini_conv2d_s8_gemmini_tiled_conv.c to fold (mult, shift)
        # into a single Q0.31 scale instead of computing a float scale via
        # ldexpf. Required when acc_scale_t is int32 (Q31 gemmini config).
        # (gemmini_tiled_conv isn't actually selected by this target's
        # curated dir any more — see its header for why — but the define
        # is harmless to carry and keeps the TU consistent if it's ever
        # re-offered.)
        "-DMODELBLASTER_GEMMINI_Q31_ACC_SCALE=1",
    ),
    kernel_includes=GEMMINI.kernel_includes,
    prj_conf_overlay=GEMMINI.prj_conf_overlay,
    spike_args=GEMMINI.spike_args,
    optimization_guide=GEMMINI.optimization_guide,
    verify_method=GEMMINI.verify_method,
    # Both conv2d_s8 (gemmini_im2col_full_C) and add_s8/linear_s8
    # (gemmini_resadd / gemmini_tiled_matmul, both verified bit-exact in
    # isolation, kernel_opt_log id 1102/1103) are now exact, and every
    # other op is scalar reference (exact by construction). Tight atol —
    # this target should verify at max_abs_err=0.
    atol_override=1.0,
    rtol_override=0.0,
)


# Fused Gemmini+Saturn(RVV) target: same acc_scale_t=int32 Q0.31 bitstream
# as GEMMINI_Q31, but with `v` added so ops Gemmini doesn't (efficiently)
# cover fall back to the proven RVV kernels instead of scalar. This is
# where every previously-reported "gemmini_q31" speed number now lives —
# see the SPLIT note above GEMMINI_Q31 for why it moved.
#
# kernel_cflags: unlike GEMMINI, this is NOT rv64imafdc — see exp
# 310/312 (kernel_opt_log.jsonl). Every op with no Gemmini kernel
# (batchnorm2d_s8, and — by triage — maxpool2d_s8/relu_s8/linear_s8,
# which measure SLOWER on Gemmini than on RVV) was silently falling
# back to SCALAR, not RVV, because GEMMINI.kernel_cflags carries no
# `v`. exp 310 proved hart 1 (where main.c pins execution once
# CONFIG_RISCV_ISA_EXT_V is defined — see harness/src/main.c) still
# has a working Gemmini RoCC port on the SatGemDualSmall bitstream,
# so adding `v` does not strand the accelerator. `<repo_root>` is
# substituted the same way as GEMMINI's isystem paths.
GEMMINI_Q31_RVV = Backend(
    name="gemmini_q31_rvv",
    description=(
        "Fused Gemmini+Saturn(RVV) on the Q0.31 acc_scale bitstream: "
        "Gemmini kernels for conv2d_s8/add_s8, RVV kernels (kernels/rvv/"
        "*_direct.c, unmodified) for batchnorm2d_s8/maxpool2d_s8/"
        "relu_s8/linear_s8. All of it verified bit-exact (kernel_opt_log "
        "id 1105+); this is the fast headline configuration."
    ),
    kernel_cflags=tuple(
        "-march=rv64imafdcv" if f == "-march=rv64imafdc" else f
        for f in GEMMINI.kernel_cflags
    ) + (
        "-DMODELBLASTER_GEMMINI_Q31_ACC_SCALE=1",
        # The load-once conv0 fast path (f3ca727,
        # kernels/gemmini_q31_rvv/conv2d_pool_s8_gemmini_tiled_conv_pool_nhwc.c
        # -> #include "conv2d_pool_loadonce.h") is a sibling-header split
        # across two files in kernels/gemmini_q31_rvv/. generate_kernels'
        # curated-kernel merge TEXT-COPIES the .c body into the model's
        # generated kernels.c (renaming kernel_* -> kernel_*_dronet), so
        # the copy lands in examples/<model>/<quant>/generated/<target>/ --
        # a different directory from the original curated source. A quoted
        # #include only falls back to searching the directory of the file
        # being COMPILED, and the generated kernels.c's directory has no
        # such header, so without this the build fails with
        # "conv2d_pool_loadonce.h: No such file or directory" (every
        # curated candidate for this backend fails to verify, including
        # ones that never call the load-once path, because the merged
        # kernels.c always carries this #include once conv2d_pool_s8 has
        # been curated-selected for an earlier op in the same file).
        "-isystem<repo_root>/kernels/gemmini_q31_rvv",
    ),
    # + riscv_vector.h so the RVV fallback kernels (batchnorm2d_s8,
    # maxpool2d_s8, relu_s8, linear_s8 — kernels/gemmini_q31_rvv/)
    # compile alongside gemmini.h's RoCC macros in the same kernels.c TU.
    kernel_includes=GEMMINI.kernel_includes + ("<riscv_vector.h>",),
    # gemmini_q31.conf carries the rvv.conf V stanza (EAGER context
    # switch + CONFIG_RISCV_V_KERNEL_ONLY) on top of GEMMINI's overlay.
    # NOTE (same caveat as GEMMINI.prj_conf_overlay elsewhere in this
    # file): this field is not read by examples/_run_lib.sh's firesim
    # path today — that path selects harness/backends/
    # firesim_chipyard_dual_gemmini_q31.conf directly by GEN_TARGET name
    # (dual_gemmini.conf's SMP/UART stanza + this same V stanza). Kept
    # here for documentation / future wiring.
    prj_conf_overlay="gemmini_q31.conf",
    # `v` added to the isa string so RUNNER=spike / curated_verify's
    # nested spike-harness builds can decode the RVV fallback kernels'
    # intrinsics alongside --extension=gemmini's RoCC decode. Spike
    # itself is single-hart-with-everything (unlike the FPGA's hart-0
    # lacks V / hart-1 has V split), so this combination is expected to
    # "just work", but as of this change it had not been separately
    # regression-tested against a V-containing curated kernel — only
    # against the FPGA hardware run (see kernel_opt_log.jsonl id 800+).
    spike_args=("--extension=gemmini", "--isa=rv64gcv_zicntr"),
    optimization_guide=GEMMINI.optimization_guide,
    verify_method=GEMMINI.verify_method,
    # conv2d_s8 now uses gemmini_im2col_full_C (RVV-vectorized, exact)
    # instead of the drifting gemmini_tiled_conv — see kernels/
    # gemmini_q31_rvv/gemmini_q31_rvv_conv2d_s8_gemmini_im2col_full_C.c.
    # Every op in this target's curated set (kernels/gemmini_q31_rvv/)
    # is bit-exact; tight atol.
    atol_override=1.0,
    rtol_override=0.0,
)


# racing-opt (2026-11-12): fused Gemmini+Saturn(RVV) target for the FLOAT-scale
# DefaultGemminiConfig bitstream (fixed3 dual Rocket + Saturn V256/D128 + Gemmini
# 16x16; both harts carry V and a Gemmini RoCC). The bit-exact Gemmini kernels on
# this target never use Gemmini's float acc_scale on the data path: conv drains
# raw int32 accumulators (loop_conv_ws, then a full-width mvout) and requantises
# per output channel with integer RVV (vsmul/vssra RNU). Inherits every `gemmini`
# curated kernel (curated_aliases) for ops that have no gemmini_rvv kernel.
GEMMINI_RVV = Backend(
    name="gemmini_rvv",
    description=(
        "Fused Gemmini+Saturn(RVV) on the float-scale DefaultGemminiConfig "
        "bitstream: Gemmini loop_conv_ws conv with raw int32 drain + RVV "
        "integer per-channel requantize, NHWC activations, RVV glue."
    ),
    kernel_cflags=tuple(
        "-march=rv64imafdcv" if f == "-march=rv64imafdc" else f
        for f in GEMMINI.kernel_cflags
    ) + ("-isystem<repo_root>/kernels/rvv", "-isystem<repo_root>/kernels/gemmini_rvv",
         # One vsetvli per vector instruction: GCC's default vsetvl fusion runs
         # unit-stride loads/stores under a vtype whose SEW != EEW (legal RVV,
         # e.g. vle16 under e32m8), which this Saturn build's history treats as a
         # spike-invisible hazard (rvv_conv2d_s8_rvv_vsmul_vnclip.c noipa note).
         "--param=vsetvl-strategy=simple"),
    kernel_includes=GEMMINI.kernel_includes + ("<riscv_vector.h>",),
    prj_conf_overlay="gemmini_q31.conf",
    curated_aliases=("gemmini",),
    # The chipyard spike's built-in libgemmini is a Q31 (int32 acc_scale) build and
    # its RPATH wins over LD_LIBRARY_PATH, so a float-scale (DefaultGemminiConfig)
    # functional model has to be loaded explicitly. Built from chipyard's
    # libgemmini sources with the DefaultGemminiConfig params (racing-opt round 2;
    # needed for the native-scaling conv path, harmless for raw int32 drains).
    spike_args=("--extlib=/scratch/dima/rose-infra/RoSE/experiments/racing_int8/opt/gemmini_fp32_lib/libgemmini.so",
                "--extension=gemmini", "--isa=rv64gcv_zicntr"),
    optimization_guide=GEMMINI.optimization_guide,
    verify_method=GEMMINI.verify_method,
    atol_override=0.0,
    rtol_override=0.0,
)


# RVV_HETERO: same kernel codegen as plain RVV (kernels/rvv/*, no
# Saturn OP-V custom instructions) but with a kernel-only-V Kconfig
# overlay so the binary BOOTS on a heterogeneous bitstream where hart 0
# doesn't have V (the GemminiAndOPUShuttleConfig case). Used to test
# Dima's qrb-image kernel set on the existing OPU FireSim bitstream
# without rebuilding the bitstream.
# MBP -- the four-instruction packed-integer extension on hart 0 of the PYNQ-Z1
# big.LITTLE Rocket SoC.  Spec: fpga/pynq-z2/docs/PEXT_SPEC.md in the iiswc-tutorial
# repo; contract header: fpga/pynq-z2/sw/pext.h there.  Four R-type ops in custom-0
# (0x0b), funct7=0: DOT8 (f3=0), MAX8 (f3=1), QMUL (f3=2), CLIP8 (f3=3).
#
# NO NEW -march, FOR THE SAME REASON AS ime_x60.  No assembler knows these mnemonics,
# so pext.h emits every op with GAS's `.insn r` directive.  That assembles under the
# board's own -march=rv64imac_zicsr_zifencei with no extension string at all, which is
# also what keeps the exact multilib match the Zephyr SDK selects
# (rv64imac_zicsr_zifencei/lp64/medany).  So this backend's kernel_cflags carry ONE
# flag: the switch that turns the header's software model into real encodings.
#
# THE HEADER LIVES OUTSIDE THIS TREE.  pext.h belongs to the SoC, not to ModelBlaster,
# and the app that builds for this target supplies the -I.  Nothing here hardcodes a
# path into a sibling repo.  For the host-ctypes verify below, put the header's
# directory on CPATH.
#
# verify_method=HOST_CTYPES, and that is not a compromise: pext.h compiles both ways
# and MB_PEXT_HW defaults to 0 off-target, so the host builds the bit-identical
# SOFTWARE MODEL of all four instructions and runs it against the reference oracle at
# x86 speed.  That is the check PEXT_SPEC.md section 4 relies on, and it is stronger
# than cross_compile_verify (which only proves the file builds).  Contrast rvv_x60,
# which declares cross_compile because the host cannot compile `vint32m4_t` at all --
# an inline-asm `.insn` has no such problem, and neither does the C model.
#
# HETEROGENEITY.  The unit exists ONLY on hart 0.  A kernel built with MB_PEXT_HW=1
# takes an illegal-instruction trap on hart 1, so any thread running one must be pinned
# with k_thread_cpu_pin(tid, 0).  That is the same "must be pinned or it traps" contract
# cores/chipyard_quad_hetero_gemmini_q31.json already states for RVV and Gemmini; the
# registry entry for this SoC is chipyard_pynqz1_biglittle_pext.json.
PEXT = Backend(
    name="pext",
    description=(
        "rv64imac + MBP packed-integer extension (DOT8/MAX8/QMUL/CLIP8 in "
        "custom-0, emitted as .insn) on hart 0 of the PYNQ-Z1 big.LITTLE "
        "Rocket. Hart 1 does not implement it; kernels must be pinned."
    ),
    kernel_cflags=("-DMB_PEXT_HW=1",),
    optimization_guide="optimization_guide_scalar.md",
    verify_method=VERIFY_HOST_CTYPES,
    # Every curated kernel for this target is bit-exact by construction: the
    # accelerated path recomputes the reference expression in the same rounding
    # mode, and every shape it cannot accelerate falls through to the reference
    # expression verbatim. A drifting kernel here would be a bug, not a trade.
    atol_override=0.0,
    rtol_override=0.0,
)


# MBP plus the INTEGER nonlinearities of fpga/pynq-z2/sw/int_nonlin.c.
#
# WHY IT IS A SEPARATE BACKEND AND NOT A FLAG ON `pext`.  The pext backend declares
# atol_override = rtol_override = 0.0, and it means it: every curated kernel for it
# recomputes the reference expression in the same rounding mode and every shape it
# cannot accelerate falls through to the reference verbatim.  The integer softmax,
# layer norm, GELU and matmul requantise CANNOT be bit-exact against a reference
# written in `expf`, `double` and `roundf`, and they do not claim to be.  Shipping them
# under `pext` would mean widening that backend's tolerance for every op it has, which
# would retire the strongest claim in this project.  So they get their own name, its
# tolerance is the MEASURED worst int8 output difference rather than a round number,
# and `pext` is unchanged.
#
# WHAT THE TOLERANCE IS AND WHERE IT COMES FROM.  Lab B20 (scripts/40_rocket_int_nonlin.sh)
# measures each replacement on the silicon against the reference expression compiled into
# the same image, and reports the worst int8 OUTPUT difference, because that is all a
# downstream layer can see:
#
#     softmax_s8    32.9x   2 LSB  (1 LSB for the reference's own p/scale_out encoding)
#     layernorm_s8  16.6x   1 LSB
#     gelu_s8      262x     1 LSB, and its ENTIRE 256-value input domain enumerated
#     matmul_s8 requantise tail   6.6x   1 LSB
#
# 2 LSB on a 255-level encoding is 0.8% of full scale, on a quantity the next layer
# immediately requantises.  `--max-accuracy-class bit_exact` still tightens the
# convolution and fully-connected kernels back to atol 0 on this backend, because that
# filter only ever tightens.
#
# curated_aliases = ("pext",) so this backend inherits every pext kernel rather than
# needing a second copy of them -- and, per backend_lineage's own docstring, inherits
# the conv weight layout decision with them.  Without it every op would silently fall
# back to the scalar reference and the build would still report success.
PEXT_NL = Backend(
    name="pext_nl",
    description=(
        "rv64imac + MBP (as `pext`) plus the integer softmax / layer norm / GELU / "
        "matmul-requantise kernels of fpga/pynq-z2/sw/int_nonlin.c. Same hart-0 "
        "pinning contract as pext; numeric_drift on the four nonlinear ops, bounded "
        "and measured at 1-2 int8 LSB."
    ),
    kernel_cflags=("-DMB_PEXT_HW=1",),
    optimization_guide="optimization_guide_scalar.md",
    verify_method=VERIFY_HOST_CTYPES,
    curated_aliases=("pext",),
    atol_override=2.0,
    rtol_override=0.0,
)


RVV_HETERO = Backend(
    name="rvv_hetero",
    description=(
        "Plain RVV (rv64gcv) kernels with rvv_opu-style kernel-only V "
        "Kconfig overlay. For HETEROGENEOUS bitstreams where hart 0 lacks "
        "V and would otherwise trap on Zephyr's V context init."
    ),
    kernel_cflags=RVV.kernel_cflags,
    kernel_includes=RVV.kernel_includes,
    prj_conf_overlay="rvv_hetero.conf",
    spike_args=RVV.spike_args,
    optimization_guide=RVV.optimization_guide,
    verify_method=RVV.verify_method,
)


# Gemmini Q0.31 on a shell with NO hardware fp32, i.e. the FP16-only scalar FPU
# of RocketArty200TDroneGemminiSaturnFp16At35Config.
#
# THE ONLY DIFFERENCE IS THE ABSENCE OF -march/-mabi. GEMMINI_Q31 pins
# rv64imafdc/lp64d, which is not something Gemmini needs -- gemmini.h mentions
# float five times and all five are in comments, and the Q0.31 per-config
# gemmini_params.h is integer throughout -- it is a default inherited from the
# hard-float bitstreams. On a shell whose FPU implements only Zfh those flags
# are not merely unnecessary, they are wrong twice over: they let gcc emit
# fp32 the hardware cannot execute, and lp64d cannot be linked against a Zephyr
# image built without the FPU.
#
# Omitting them lets kernels.c inherit the image's own -march/-mabi, whatever
# Zephyr derived from CONFIG_FPU. That is correct on every shell rather than one
# of them: hard-float image, hard-float kernels; soft-float image, soft-float
# kernels; and the ABI can no longer disagree with the rest of the link.
#
# curated_aliases is load-bearing. Without it a variant finds no curated kernels
# and every op silently falls back to the scalar reference while the build
# reports success -- see backend_lineage's docstring, which records that trap
# and a second one costing max_abs_err=57.
GEMMINI_Q31_SOFTFP = Backend(
    name="gemmini_q31_softfp",
    description=(
        "Gemmini Q0.31 with no -march/-mabi of its own, so kernels inherit the "
        "image's float ABI. For shells with an FP16-only or absent scalar FPU, "
        "where GEMMINI_Q31's rv64imafdc/lp64d is unbuildable."
    ),
    kernel_cflags=tuple(
        f for f in GEMMINI_Q31.kernel_cflags
        if not f.startswith(("-march=", "-mabi="))
    ),
    kernel_includes=GEMMINI_Q31.kernel_includes,
    prj_conf_overlay=GEMMINI_Q31.prj_conf_overlay,
    spike_args=GEMMINI_Q31.spike_args,
    optimization_guide=GEMMINI_Q31.optimization_guide,
    verify_method=GEMMINI_Q31.verify_method,
    atol_override=GEMMINI_Q31.atol_override,
    rtol_override=GEMMINI_Q31.rtol_override,
    curated_aliases=("gemmini_q31",),
)


# The combined Gemmini + Saturn shell's target, and the integer shell's.
#
# gemmini_q31_rvv pins -march=rv64imafdcv -mabi=lp64d. Neither arty200t shell
# that carries Saturn implements that:
#
#   RocketArty200TDroneGemminiSaturnFp16At35Config
#       riscv,isa "rv64imafcbv..._zve64d_zvfh_zfh..." -- but the scalar FPU is
#       WithRocketFPU16 (Zfh only, misa.F = misa.D = 0) and Saturn is
#       robotMpcParams (fp16-only vector). The image is CONFIG_FPU=n, lp64.
#   RocketArty200TDroneGemminiSaturnIntAt40Config
#       riscv,isa "rv64imafdcb..._zve64x..." -- full scalar FPU, but Saturn is
#       intOnlyParams: integer vector only (zve64x, no "v", no vector FP).
#
# What both shells run is integer vector: zve64x. Dima's riskybird-integer-dronet
# commits made every DroNet kernel on this target integer-only for exactly that
# (2c037e8, 3053d80, 49f5786), and his FPGA runs -- including 10b50ba's 13.31
# fps on the FP16 shell -- were built by overriding MODELBLASTER_KERNEL_CFLAGS
# with "-march=rv64imac_zve64x -mabi=lp64" rather than with this table's flags.
# These two variants put that override in the table.
#
# WHY NOT "v". rv64imacv + lp64 looks like the soft-float vector target and is
# not one: GCC expands "v" to zve64d, which implies "d" and "f".
#     riscv64-zephyr-elf-gcc 14.3 -march=rv64imacv -mabi=lp64 -Q --help=target
#       -march= rv64imafdcv_zicsr_zve32f_..._zve64d_..._zvl128b
# -mabi=lp64 only changes the calling convention; float arithmetic still
# compiles to fadd.s/fcvt/flw, which trap on a shell with misa.F = 0. zve64x
# implies nothing floating-point (rv64imac_zve32x_zve64x_zvl32b_zvl64b), so a
# kernel that reaches for vector FP fails to COMPILE instead of trapping.
#
# The soft-float variant is verified on spike with a CONFIG_FPU=n harness image
# (profile_kernel._west_build follows the kernel's -mabi), so the object that is
# gated is the object that runs.
_GEMMINI_Q31_RVV_NO_ISA = tuple(
    f for f in GEMMINI_Q31_RVV.kernel_cflags
    if not f.startswith(("-march=", "-mabi="))
)

# FP16-only scalar FPU (Fp16At35): integer vector, soft-float ABI.
GEMMINI_Q31_RVV_SOFTFP = Backend(
    name="gemmini_q31_rvv_softfp",
    description=(
        "Gemmini Q0.31 + Saturn integer RVV, rv64imac_zve64x / lp64: no scalar "
        "or vector FP at all. For the combined arty200t shell, whose scalar FPU "
        "implements only Zfh (image CONFIG_FPU=n)."
    ),
    kernel_cflags=("-march=rv64imac_zve64x", "-mabi=lp64") + _GEMMINI_Q31_RVV_NO_ISA,
    kernel_includes=GEMMINI_Q31_RVV.kernel_includes,
    prj_conf_overlay=GEMMINI_Q31_RVV.prj_conf_overlay,
    spike_args=GEMMINI_Q31_RVV.spike_args,
    optimization_guide=GEMMINI_Q31_RVV.optimization_guide,
    verify_method=GEMMINI_Q31_RVV.verify_method,
    atol_override=GEMMINI_Q31_RVV.atol_override,
    rtol_override=GEMMINI_Q31_RVV.rtol_override,
    curated_aliases=("gemmini_q31_rvv",) + tuple(GEMMINI_Q31_RVV.curated_aliases),
)

# Full scalar FPU + integer-only Saturn (IntAt40): hard-float, integer vector.
# The -march matches the shell's riscv,isa (rv64imafdc + zve64x) instead of
# claiming "v", which would also permit vector FP the shell does not have.
GEMMINI_Q31_RVV_ZVE64X = Backend(
    name="gemmini_q31_rvv_zve64x",
    description=(
        "Gemmini Q0.31 + Saturn integer RVV, rv64imafdc_zve64x / lp64d. For the "
        "integer arty200t shell: full scalar FPU, integer-only vector unit."
    ),
    kernel_cflags=("-march=rv64imafdc_zve64x", "-mabi=lp64d") + _GEMMINI_Q31_RVV_NO_ISA,
    kernel_includes=GEMMINI_Q31_RVV.kernel_includes,
    prj_conf_overlay=GEMMINI_Q31_RVV.prj_conf_overlay,
    spike_args=GEMMINI_Q31_RVV.spike_args,
    optimization_guide=GEMMINI_Q31_RVV.optimization_guide,
    verify_method=GEMMINI_Q31_RVV.verify_method,
    atol_override=GEMMINI_Q31_RVV.atol_override,
    rtol_override=GEMMINI_Q31_RVV.rtol_override,
    curated_aliases=("gemmini_q31_rvv",) + tuple(GEMMINI_Q31_RVV.curated_aliases),
)


# patches/0102.  The decoupled RoCC engine (iiswc-tutorial ROCC_DECOUPLED.md section 8): a
# RoCC on hart 1 of bitstream 0x5A5A0010 whose linear_s8 and 1-D conv2d_s8 kernels are the
# engine, driven from hart 0 through a hart-1 worker (fpga/pynq-z2/sw/roccmoon/mbxr_rt.h).
# Everything else is pext_nl's, and the engine's kernels fall back to pext's curated MBP
# kernels for shapes the engine does not take -- so lineage is (roccmoon, pext_nl, pext).
# The engine kernels are bit_exact: checked against kernel_linear_s8's reference by the RTL
# testbench (tb_mbxr.cpp), in the SoC's RTL (samples/roccmoon_rtl_sim) and on the board.
# The tolerance is pext_nl's, for pext_nl's integer nonlinear kernels.
ROCCMOON = Backend(
    name="roccmoon",
    description=(
        "pext_nl on hart 0 plus the decoupled RoCC engine on hart 1 (bitstream "
        "0x5A5A0010) for linear_s8 and 1-D conv2d_s8: 64-byte fill with three "
        "outstanding, planar BRAM scratchpad, 32 MAC/cycle, result drain. Falls back to "
        "the curated MBP kernels. The engine paths are bit_exact."
    ),
    kernel_cflags=("-DMB_PEXT_HW=1",),
    optimization_guide="optimization_guide_scalar.md",
    verify_method=VERIFY_HOST_CTYPES,
    curated_aliases=("pext_nl", "pext"),
    atol_override=2.0,
    rtol_override=0.0,
)

BACKENDS: dict[str, Backend] = {
    SCALAR.name: SCALAR,
    RVV.name: RVV,
    RVV_X60.name: RVV_X60,
    RVV_K3.name: RVV_K3,
    RVV_K3_A100.name: RVV_K3_A100,
    IME_K3_A100.name: IME_K3_A100,
    IME_K3_X100.name: IME_K3_X100,
    RVV_HETERO.name: RVV_HETERO,
    SCALAR_F16.name: SCALAR_F16,
    RVV_F16.name: RVV_F16,
    RVV_OPU.name: RVV_OPU,
    ZVT.name: ZVT,
    IME.name: IME,
    GEMMINI.name: GEMMINI,
    GEMMINI_Q31.name: GEMMINI_Q31,
    GEMMINI_Q31_SOFTFP.name: GEMMINI_Q31_SOFTFP,
    GEMMINI_Q31_RVV.name: GEMMINI_Q31_RVV,
    GEMMINI_RVV.name: GEMMINI_RVV,
    GEMMINI_Q31_RVV_SOFTFP.name: GEMMINI_Q31_RVV_SOFTFP,
    GEMMINI_Q31_RVV_ZVE64X.name: GEMMINI_Q31_RVV_ZVE64X,
    PEXT.name: PEXT,
    PEXT_NL.name: PEXT_NL,
    ROCCMOON.name: ROCCMOON,
}


def backend_lineage(name: str) -> tuple[str, ...]:
    """`name` followed by the backends it inherits behaviour from.

    A backend VARIANT (a different -march of the same ISA family) must inherit
    every per-backend decision its parent makes, not just curated kernels. Two
    such decisions have already been found the hard way by adding rvv_x60:

      * curated kernel lookup -- without inheritance every op silently fell
        back to the scalar reference while the build reported success;
      * conv weight layout -- `_conv_weight_layout_for_backend` matches
        `target_affinity` exactly, so the variant emitted OIHW weights while
        its own -DMODELBLASTER_RVV_IHWOC_WEIGHTS told the kernel they were
        IHWOC. That is not a crash, it is max_abs_err=57.

    Both failures are silent and produce a plausible number, so the lineage
    belongs in one place that every per-backend lookup consults.
    """
    b = BACKENDS.get(name)
    if b is None:
        return (name,)
    return (name,) + tuple(b.curated_aliases)


def affined(target_affinity, name: Optional[str]) -> bool:
    """Is an algorithm with this target_affinity affined to backend `name`?

    True when `name` OR anything it inherits from (backend_lineage) is listed.
    Every per-backend affinity test goes through here, for the reason
    backend_lineage's docstring gives: a variant that differs from its parent
    only in -march/-mabi must make every decision its parent makes. With exact
    matching, gemmini_q31_rvv_softfp on DroNet's NHWC graph found no NHWC
    kernels (act_layout native=0 shim=10), packed conv2d_pool_s8 weights OIHW,
    and every Gemmini kernel failed verify at max_abs_err=94 -- while the same
    C under gemmini_q31_rvv verified at 3.
    """
    if not target_affinity or not name:
        return False
    return bool(set(backend_lineage(name)) & set(target_affinity))


def get(name: str) -> Backend:
    if name not in BACKENDS:
        raise SystemExit(
            f"unknown target backend: {name}. "
            f"Available: {sorted(BACKENDS)}"
        )
    return BACKENDS[name]
