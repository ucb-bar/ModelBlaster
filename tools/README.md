# tools/: porting and gate tooling

These tools are for agents and people porting models across the ModelBlaster backends. Everything here runs on the
build host: no board and no vendor SDK are needed. HTP / Adreno placement comes from x86 builds of the board runtimes'
own preparation code, and the K3 / NEON kernels run under emulators. Board runs are optional and go through Sam's
arbiter.

| tool | what it does |
|---|---|
| `coverage_matrix.py extract` | Builds the static matrix of op kind x storage x constraints x backend from the preparation code (guards with file:line, flags, fingerprints), plus the curated kernels of the codegen pipeline. |
| `coverage_matrix.py probe` | Compiles synthetic single ops through the real path, places them with each backend's own preparation code, and checks the known-gap expectations. |
| `coverage_matrix.py query` | Given `--model` (registered name, bench `.py`, `.onnx`), `--plan` or `--ops`: per backend, the ops that fall back to the CPU, or the stage that refuses the model. |
| `mb_port.py MODEL --backend B` | Runs compile, the host golden check (reference vs fp32, emulated backend vs reference with `--check`), placement and fallbacks, per-op roofline estimates, memory and a manifest, and writes `report.json`. `--board-job` writes an arbiter job and `--ingest` reads its results. |
| `fuzz_kernels.py` | Shape fuzz per kernel family plus the regression cases R1-R5 (`--full`, `--only`, `--backend`). |
| `flags_registry.py` | The flag contracts (`flags/registry.yaml`, `docs/FLAGS.md`) and the CI check. |
| `manifest_check.py` | Compares this host's toolchains with `MANIFEST.yaml`. |
| `dryrun/` | `mb_htp_dry` and `mb_aocl_dry`: the HTP / Adreno preparation on x86 against stub device libraries. |

`make check` (repo root) runs the gate. See `docs/CONTRIBUTING_AGENTS.md`.

## Backends and how each is exercised

| backend | placement | numerics without a board |
|---|---|---|
| `ref` | all ops on the CPU reference | `harness_k3ir` host build (kern_ref.c) |
| `k3_x100`, `k3_a100` | `k3ir --prof` under Spike | Spike + the K3 IME extension (`libsmtime.so`), `--check` |
| `neon_a78` | `k3ir --prof` under `qemu-aarch64 -cpu cortex-a76` | qemu-user, `--check` |
| `htp` | `tools/dryrun/mb_htp_dry` (`--variant default` / `f16hmx`) | none: use the board |
| `adreno` | `tools/dryrun/mb_aocl_dry` | none: use the board |

Emulated runs are functional only. Their times say nothing about the boards, and emulated numerics do not replace a
board check of the HTP / Adreno kernels. qemu-user 8.2.2 is a system package on garden; the tools never build or
fetch an emulator.

## Environment
| variable | default (garden) | used for |
|---|---|---|
| `MB_TOOLING_OUT` | `/tmp/mb_tooling_out` | All generated files: IRs, plans, reports, fuzz cases. Never inside the repo. |
| `MB_RVV_CROSS` | SpacemiT toolchain v1.1.2 prefix | K3 builds (`make spike_ime`, `make k3`) |
| `MB_SPIKE`, `MB_PK`, `MB_SMTIME_LIB` | chipyard-fsim spike / pk, `/scratch/dima/spike_ime/build/libsmtime.so` | K3 emulation |
| `MB_QEMU_AARCH64`, `MB_QEMU_A78_CPU` | `/usr/bin/qemu-aarch64`, `cortex-a76` | NEON emulation |
| `MB_EXTRA_PYTHONPATH` | unset | Extra Python packages, e.g. `onnx` / `onnx2torch` for `.onnx` models |
| `MBHTP_SDK_ENV` | `/scratch/dima/ventuno/hexagon/sdk_env.sh` | DSP skel build for HTP board jobs (`--board-job`) |

## Examples
```
export MB_TOOLING_OUT=/scratch2/$USER/mb_out
python tools/coverage_matrix.py query --model segformer.onnx --numerics fp16 --dim batch=1
python tools/coverage_matrix.py query --ops "conv1d:C=384,OC=384,T=3000,k=3,p=1;sdpa:H=8,S=60,T=40,D=32"
python tools/mb_port.py whisper_tiny_enc --backend htp --numerics fp16      # MB_WENC_T, HF_HOME as the model needs
python tools/mb_port.py yolo.onnx --backend neon_a78 --numerics mixed --board-job
ARBITER_AGENT=me /scratch2/sam/arbiter/bin/arbiter submit qcom -f $MB_TOOLING_OUT/port/.../board/job.sh -p 2 -t 1200
python tools/mb_port.py --ingest $MB_TOOLING_OUT/port/yolo_neon_a78_mixed
python tools/fuzz_kernels.py --full --jobs 6
```

## Known limits
- The static matrix lists guard conditions as source text. For a concrete plan, use `query` (exact placement).
- K3 placement needs a Spike run of the whole plan, which is slow for large models. HTP / Adreno placement takes
  seconds.
- The ONNX front end converts with onnx2torch and traces with ModelBlaster's FX path. Dynamic shapes in the graph
  (e.g. a Pad whose sizes are computed) are refused at extraction. Export with static shapes or write a
  `models/NAME.py`.
- Latency estimates are roofline lower bounds from the peaks recorded in the repo (HTP, NEON, Adreno). K3 has no
  recorded peak, so it reports MACs only.
