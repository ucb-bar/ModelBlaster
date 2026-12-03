# Contributing from an agent branch

This is how a branch written by an agent, human-reviewed or not, gets into `main` (or `ventuno-scenarios`). The tools
are in `tools/` (see `tools/README.md`).

## Before you start a port
- `tools/coverage_matrix.py query --model M --numerics fp16` lists the ops each backend leaves on the CPU reference
  and the stage that refuses the model, if any. `M` is a registered `models/NAME`, a bench `.py` or an `.onnx`.
  Do this before writing kernels: most new models hit one to three gaps.
- `docs/FLAGS.md` lists every flag with its default and numerics class. Do not rely on a flag marked `unknown`
  without reading the code.

## The gate (all host-only; `make check`, CI `agent-gate`)
1. **Flags.** Every new environment variable or `-D` switch is in `tools/flags/registry.yaml`, with its default,
   numerics class, backends and a one-line description. Run `tools/flags_registry.py bootstrap`, edit the entry,
   then run `tools/flags_registry.py md`.
2. **Coverage.** `make check-coverage` must still run. If you add a kernel, add a probe or fuzz case that reaches it.
3. **Fuzz and regressions.** `tools/fuzz_kernels.py` passes:
   - the reference C agrees with fp32 and with the IR walk;
   - the emulated K3 / NEON kernels pass `--check` and agree with the reference;
   - the HTP / Adreno preparation succeeds;
   - the R1-R5 regression cases hold.

   A new kernel family gets fuzz cases, and a fixed bug gets a regression case.
4. **Golden checks.** `tools/mb_port.py MODEL --backend B` for each model the change touches. The report shows the
   reference accuracy against fp32 and the emulated backend against the reference. Use `--board-job` plus the
   arbiter for the board run, then `--ingest`.
5. **Byte-identical defaults.** A change that is not opt-in must leave the default outputs unchanged: identical
   plan / IR md5s, `--check` 0 mismatches and identical board output md5s on the deployed plans
   (`harness_hexagon/bench/verify.sh`, `expected_md5.txt`). Put the evidence (md5s, object diffs) in the commit
   message.
6. **Numerics changes are opt-in.**
   - Put the change behind a flag registered as `changes`.
   - State the error bound measured against fp32.
   - Before a deployed model uses it, run a closed-loop check: the task metric in the robot loop, not only
     rel-L2.
   - Accuracy or reliability trade-offs go to the reviewer as a decision.
7. **Toolchains.** Builds use the entries of `tools/MANIFEST.yaml` (`make manifest`). Record a deviation in the
   commit message.

## Keeping branches small
- One topic per branch, based on the current `main` / `ventuno-scenarios`. Rebase rather than merging other agent
  branches into yours.
- Separate commits for kernel numerics, defaults, tooling and docs. A kernel fix gets its own commit with
  byte-identity evidence.
- Open the PR (or hand over for review) when the gate passes, not at the end of a campaign. Do not keep long-lived
  branches.
- Generated data (IRs, plans, logs, reports, weights) stays outside the repo (`MB_TOOLING_OUT`). Commit scripts,
  small fixtures and docs only.
- Board work goes only through the arbiter (`/scratch2/sam/arbiter/README.md`): one run per job, and world-readable
  staging directories.
