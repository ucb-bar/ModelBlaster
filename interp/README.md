# interp: the ModelBlaster plan interpreter (mb-interp)

The plan interpreter runs packed ModelBlaster IR plans at run time (as opposed to the codegen executor, which runs
generated per-dispatch C). It was called k3ir (directory `harness_k3ir`, binary `k3ir`); the old names stay valid
for one release: `../harness_k3ir` is a symlink to this directory, every `build/mb-interp_<target>` also gets a
`build/k3ir_<target>` symlink, and `compat/k3ir.h` maps the old API names (`k3x_*`, `k3mm_*`, the generic `k3_*`
types and runtime functions) to the `mbpi_` ones. Unchanged on purpose: machine-read output tokens (the `K3IR`
banner, `RESULT`, `MMMODEL`, `UNIT`, `OPTIME` lines), the TCM lock files `.k3ir_tcm_cpu<N>.lock` and
`K3IR_TCM_LOCKDIR` (shared with running old binaries on a board), the `k3ir_group` profile names that mm_tools.py
writes into XPU-RT profile trees, and the as-deployed A9 records in `ros2/` and `vsros_a9_board/`.

## Layout

```
core/            mb_interp.c (loader, prepare, run / feed / chunk / ddpm / bench drivers, thread pools),
                 mb_interp.h (the mbpi_ API), mb_interp_mm.c (the legacy interpreter walker, `mm`; its successor is
                 the canonical walker, XPU-RT runtime/walker), rowinv.c
backends/ref/    portable reference kernels (the numerics model), kern_stub.c for hosts
backends/k3/     SpacemiT K3 back end: X100 and A100 paths (RVV, IME), fp16 / attention / direct conv / static int8
backends/neon/   hook: VENTUNO Q NEON kernels (on the ventuno-xpurt line, moved here at its rebase)
backends/htp/    hook: Hexagon v75 NPU (and Adreno OpenCL) accelerator kinds
compat/          k3ir.h (deprecated, one release)
tests_mm/, tools/, *.py   walker tests, gate scripts, plan tools (pack_ir.py, f16_ir.py, nhwc_ir.py, ref_walk.py, mm_tools.py)
```

A standalone runtime that executes ModelBlaster IRs (`graph.json` + `weights.npz`, the mbir format of
`gpu_eval/`) on the SpacemiT K3 (8 X100 cores at VLEN 256, 8 A100 AI cores at VLEN 1024 with the IME
matrix extension). It runs int8_mixed IRs (int8 linears with fp32 islands, `pipeline/int8_mixed.py`),
fp32 IRs, and the fp16 / mixed int8 + fp16 builds that `f16_ir.py` derives from them.

## Build

```
make host                     # build/mb-interp_host: x86, reference kernels only (the numerics model of the C kernels)
make k3    CROSS=<prefix>     # static riscv64 binary for the K3 (IME + RVV kernels)
make spike CROSS=<prefix>     # static riscv64, reference + RVV kernels, no IME, no thread spawn (Spike + pk)
make spike_ime CROSS=<prefix> # static riscv64, IME + RVV kernels, no thread spawn (Spike + pk + K3 IME extension)
```

`CROSS` is the prefix of a riscv64 glibc toolchain with static libraries (default
`riscv64-unknown-linux-gnu-`; the SpacemiT toolchain v1.1.2 was used for the K3). The fp16 sources build
with Zfh + Zvfh, which both K3 core kinds implement.

## From a model to a plan

1. IR: `pipeline/extract_graph.py --model M --quant fp32|int8 --out-dir DIR` (`--quant int8` uses the
   model's `get_int8_mixed_policy()`; see docs/vulkan_amd.md, "int8 SmolVLA").
2. Optional fp16 / mixed builds (`f16_ir.py`): `fused` (fp32 IR with the runtime's fusions), `f16`
   (fused fp32 IR -> fp16 build; int8_mixed IR -> mixed build), `cnn` (classic CNN extract -> runtime
   kinds), `check`, `golden-inputs`.
3. `pack_ir.py IR_DIR OUT_PREFIX` writes `OUT_PREFIX.{plan,wblob,cblob,names.json}`.

## Run

```
mb-interp run P.plan P.wblob P.cblob --in INPUT.bin [--iters N --warm W] [--out OUT.bin]
mb-interp feed P.plan P.wblob P.cblob --feed FEED.bin --dump DUMP.bin       # every op on its reference inputs
mb-interp chunk V.plan V.wblob V.cblob  PF.plan PF.wblob PF.cblob  S.plan S.wblob S.cblob \
           --obs obs_L6.bin --temb temb.bin --steps 5 [--nobs 1] [--out acts.bin]   # SmolVLA chunk
mb-interp ddpm P.plan P.wblob P.cblob --win WIN.bin --sched SCHED.bin --temb TEMB.bin  # diffusion student loop
mb-interp bench ...                                                         # kernel / dispatch microbenchmarks
```

Placement and kernels:

| flag | meaning |
| --- | --- |
| `--cpus 0-7 --backend x100` / `--cpus 8-15 --backend a100` | pool CPUs and kernel family |
| `--cpus2 8-15 --place-graphs vision=1` / `--place-ops` | second pool (two clusters) and graph- or op-level placement |
| `--pool 1`, `--pool2 1` | static-split dispatch (0 = dynamic) for pool 0 / pool 1 |
| `--fuse-rowq` | row op + quantize fusion (byte-identical) |
| `--attn 1` | fused fp32 attention (byte-identical to the unfused chain) |
| `--attn 3`, `--attn 6` | fused int8 IME attention with 16-bit P (6: 16-bit Q too); a numerics change |
| `--attn 5`, `--attn 7` | auto: int8 (3 / 6) when the key set has `--attn-i8-min` (128) or more keys, else fp32 |
| `--f16-epi 1` (default) | fp16 outputs stored from the int8 GEMM epilogue (0: fp32 view + conversion pass) |
| `--spin-log2 N` | idle-worker spin budget (2^N iterations, default 22) |
| `--vstore`, `--prefetch`, `--mtail`, `--no-epilogue`, `--epi-mode`, `--no-cbozero`, `--vperm` | kernel A/B switches |
| `--prof` | per-op profile |

## Verify

- `--check`: every exact kind (int8 kinds, exact fp16 kinds) is recomputed with the reference C and
  compared byte for byte (`check_mismatches` in the RESULT line, `CHECK_MISMATCH` lines).
- `--attn-check`: fused attention compared against the unfused chain (`ATTN_CHECK` line).
- Isolation gate on the host: `ref_walk.py feed` writes a feed from the CPU reference walk,
  `mb-interp feed` dumps every op's output, `ref_walk.py compare` requires int8 kinds byte-equal to the walk
  and fp32 ops within the per-slot bound. `tools/host_gate.sh` runs this; `tools/spike_gate.sh` runs the
  Spike build at VLEN 1024 and 256 and compares its dump with the host's (`dumpdiff.py`).
- `chunk_summary.py`: open-loop SmolVLA action error against the fp32 PyTorch chunk.
- `tools/macs.py`, `tools/plandump.py`: MAC counts and op listing of a plan.

- IME kernels without the board: `make spike_ime` builds the full K3 kernel set (vmadot, smt.vpack) with
  `-DK3_SPIKE` (single thread, no TCM / AI DMA / placement) for Spike + pk with the K3 IME extension library
  (`/scratch/dima/spike_ime`: `libsmtime.so`, ISA `..._zvl1024b_xsmtime` for the A100 kernels,
  `_zvl256b_xsmtime` for the X100 kernels, plus `--misaligned`). Its `scripts/k3ir_spike_ime.sh run -b
  build/mb-interp_spike_ime [-c BOARD_OUT] -- <mb-interp args>` runs a `--check` (per op in `feed` mode, or a whole
  model) and optionally compares `--out` with a board output byte for byte. Validated 2026-11-29 against the
  board probes (layout, signedness, smt.vpack maps) and the A9 board outputs: ViPlanner, CLIPSeg A100 / X100
  and DA-V2 byte-identical; the student and SmolVLA outputs differ in fp32 ops that Spike does not compute like
  the board (see the spike_ime RESULTS.md), so for those use `--check` (exact kinds vs the reference C), not a
  board comparison. Functional only, no timing.

The gate scripts read `tools/env.sh` (`PY`, `SPIKE`, `PK`, `SPIKE_ISA`, `MBPI_OUT`, formerly `K3IR_OUT`; all overridable).
