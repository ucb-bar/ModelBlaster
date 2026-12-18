# preview/consolidated

One branch with the ModelBlaster preview work for every target (K1, K3, VENTUNO Q, FireSim). Built with merges only.
No source branch was rebased, and no force-push was used.

**Status (2026-12-04): validated on host, Spike, qemu and one batched gate per board.** Each output below is an
`--out` md5 of a consolidated binary, equal to the source branch's binary on the same plan and input.

| Where | What | Result |
|---|---|---|
| host | builds host / k3 / k3ort / k1noime / spike / spike_ime / arm / tools/dryrun; pytest; make check-flags / check-tools | all link; pytest 1220 passed, 0 failed; gates pass |
| Spike + K3 IME | K1 ViPlanner q8 / lite (x100); K3 A100 yolo16 fp16 (IME default), forest vipl | e38aee92 / 2a50f9a1; 4cfe4725, 8f883d37 (= preview/k3) |
| K3 board | forest vipl, yolo16, da2_16 (--attn 6), static-int8 YOLO (re-packed), X100 and A100, vs preview/k3 | 8 / 8 pairs identical; s8 YOLO = golden 61d9c758 |
| K1 board | ViPlanner q8 / lite, DA-V2 154, CLIPSeg 160, support net, vs the K1 line's binary | 5 / 5 identical (q8 e38aee92 / lite 2a50f9a1) |
| VENTUNO board | static NEON build: ViPlanner q8 / lite, yolo16, forest vipl, da2, vs preview/b1-a78c and preview/ventuno | identical to b1-a78c on all 5, and to ventuno on the 3 plans it supports (no q8 kinds there) |
| FireSim | codegen with the production curated library (mlp_control_sa rvv, dronet gemmini_q31, fastdepth rvv) vs hw-yolo-firesim 523e3642; dronet gemmini_q31 on a U250 | generated code identical; U250 PASSED, VERIFY equal to Spike |

Not gated: the VENTUNO native walker builds (`make ventuno` / `ventuno_a9`: QNN, htp, aocl) on the board, the htp DSP skel,
`k3su` / `k3ort` on the board.

## Merged branches

| Order | Source | Tip |
|---|---|---|
| base | preview/common | e12f9a19 |
| 1 | preview/ventuno-planner | 98a139c7 |
| 2 | preview/b1-npu-corners | beeed1c6 |
| 3 | preview/b1-a78c | 00b297f6 |
| 4 | preview/ventuno-vtcm | 18ffee72 |
| 5 | preview/ventuno | 61ffda3f |
| 6 | preview/k1 | fbeeec3b |
| 7 | preview/firesim | 48916f58 |
| 8 | preview/k3 | 9cfaf7e3 |
| 9 | preview/k3-dc16 | e2832c14 (content was already present) |
| 10 | preview/k3-mixcheck-models | c963421c (old layout, ported) |
| 11 | preview/k3-ort | 07d85a83 |
| 12 | k1-optab | 4b736f20 (content was already present) |
| 13 | k1-vipl-dconv | 70d931b8 (dbd6a6e9 q8-depiv default on the K1, 2d3a0980 q8-gout, 70d931b8 --pool 2) |
| 14 | hw-suite-k3-h9 | 79b07369 (mb-interp su spec words) |
| 15 | suite-ports-vq-a12su | 3a68b5fc (VENTUNO su form; the same feature was already present) |
| 16 | hw-yolo-firesim | 523e3642 (H8f gemmini_tiled_conv: identity-matmul transposes, 1x1 as tiled_matmul, 1280 KiB workspace + row bands; a numeric_drift candidate, picked only under the opt-in MB_DRIFT_ATOL) |
| 17 | vq-yolo-htp-on-rtgantt | f2a127e0 (VENTUNO static W8A8 HTP YOLO, format 4, opt-in; 103d8421 group-LOAD data share; adf81cad / f2a127e0 board-found fixes: group-cut RESTORE resets its own weight-request count, share-mode LOAD always reloads; gated by the vq-yolo-htp agent on its branch, not by this branch's VENTUNO gate) |

Already contained, so no merge was needed: hw-yolo-firesim 2f655199 (before H8f), uros-tuned-overhead 943c4a6c, vq-yolo-htp
64ff1df9 (includes 32578e13), suite-ports-p6-k1 f5c0b511, suite-ports-p6-vq 0f328a28.

## Layout

The plan interpreter uses the `interp/` layout of the K3 line:
- `core/`: mb_interp.c, mb_interp_mm.c (the multi-model walker), rowinv.c.
- `backends/k3`: K3 / K1 RVV + IME kernels, kern_q8.c, and the SpacemiT-EP ORT unit.
- `backends/ref`: the reference kernels.
- `backends/neon`: the VENTUNO A78C / A55 kernels.
- `backends/vq`: VENTUNO QNN / ORT C-API units.

Generic names are `mbpi_*`; the K3 back end's knobs keep `k3_`.

Deprecated, for one release:
- `harness_k3ir` is a symlink to `interp`.
- `interp/src/` holds symlinks under the old file names (`k3ir.h` = `compat/k3ir.h`, plus `mb_interp.h`, `k3ir.c`, `k3mm.c`,
  `kern_*.c`, `xk_*`), so `harness_k3ir/src/...` paths keep working.
- Each `build/mb-interp_<t>` also gets a `build/k3ir_<t>` link.

A script that copies `harness_k3ir/src/k3ir.h` into a staging directory must now also copy `mb_interp.h`. The
harness_hexagon / harness_adreno scripts in this repo already do.

## Semantic conflicts and how they were combined

Each target keeps its source line's default.

1. **`kern_q8.c` defaults.** b1-a78c added the NEON SDOT kernels (`k3_q8k = -1` on NEON). k1-vipl-dconv added the K1 q8
   levers. Both are kept: every lever is declared for the NEON build and for the reference build, and the NEON build
   keeps its auto default.
2. **A100 fp16 IME GEMM.** The K3 line's `kern_hime.c` is `--hime`. Its default is 1 on the K3, and 0 on the K1
   (`k3_is_k1`) and on non-riscv builds. The older idle-opt implementation, which the K1 / VENTUNO line carried, is kept
   renamed as an opt-in: `--hio`, `--hio-check` / `-sc` / `-tm` / `-tcm` / `-own` / `-pkv` / `-bt`, `K3_HIO_DBG`; it is off
   by default. `--hio N` turns `--hime` off for that run.
3. **Walker model and unit types.** The VENTUNO / K1 types (`q*` QNN, `hrun`, `grun`, `ort`) and the K3 types (`su`,
   `llm`) sit side by side. Slot layout: harts 0-23, with VENTUNO proxy harts at 16-23 and lanes at 24 + h. Version-2
   tables that use lane labels 16 + h are still read as lanes.
4. **`--check` exactness.** The K1 RLUT ops are checked as exact, and so are the K3 exact kinds unless they ran on the IME.
5. **`tools/dc_walk.walk`.** Both chain-subset parameter sets are accepted (`nchw_ok` / `only` and `ops` / `one_by_one`),
   each with its default unchanged.
6. **Two ORT units.** The VENTUNO ONNX Runtime C-API unit is `-DXK_ORT` with `model NAME ort ONNX INPUT.raw`. The K3
   SpacemiT-EP unit is `-DXK_ORT_EP` with `model NAME ort 0 0 ONNX INPUT.bin`, built by `make k3ort`. preview/k3-ort
   linked it unconditionally, so its own `make k3` did not link.
7. **Op-kind enum order.** The K1 / VENTUNO order is used: the vq-lang-gd kinds come before the static-int8 s8 kinds.
   **Static-int8 s8 plans packed by the K3 line** (`s8_pack.py` on preview/k3, k3-dc16 or k3-mixcheck) **must be re-packed**
   with this tree's `interp/s8_pack.py`: their conv_s8 .. dq_s8 ids are 4 lower. Plans without s8 kinds are unaffected.

Some builds did not link on their own source branch. Flag stubs fix them, with no kernel change:
- preview/k1: `make host`, `make k1noime`, `make spike`.
- preview/k3-ort: `make host`, `make k3`.
- the tools/dryrun x86 build.

## Builds (from `interp/`)

```sh
CROSS=<spacemit-toolchain-linux-glibc-x86_64-v1.1.2>/bin/riscv64-unknown-linux-gnu-
make host                      # x86, reference kernels               -> build/mb-interp_host
make k3        CROSS=$CROSS    # K3 (X100 + A100 IME); also runs on the K1 X60 harts 0-3 with --backend x100
make k1noime   CROSS=$CROSS    # K1 cluster 1 (no IME)
make k3su      CROSS=$CROSS SU=<libsuite_units dir>   # K3 walker with su / llm units
make k3ort     CROSS=$CROSS ORTEP=<ORT 1.24.2 + SpaceMIT EP include/ lib/>
make spike     CROSS=$CROSS    # Spike, no IME
make spike_ime CROSS=$CROSS    # Spike + the K3 IME extension library
make arm                       # VENTUNO static aarch64 (cross, NEON kernels)
make ventuno                   # on the VENTUNO board: NEON + QNN (+ ORT when its headers are present)
make ventuno_a9 HX=<htp staging> AO=<harness_adreno>   # on the board: NEON + htp + aocl walker
```

FireSim codegen is unchanged in how it is invoked (`pipeline/`, `examples/*/run.sh`). The verify cache and parallel
prefetch are opt-in (`MB_VERIFY_CACHE_DIR`, `MB_VERIFY_JOBS`). Some generic rvv_f16 kernels now carry byte-identical
idle-opt paths from the K1 line (for example the scale-2 upsample); FireSim timing may differ from preview/firesim until
it is re-measured.
