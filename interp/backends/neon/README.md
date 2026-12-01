# NEON back end (VENTUNO Q: Cortex-A78C x4 + A55 x4, Armv8.2-A + dotprod + fp16)

`kern_neon.c`: the AArch64 NEON kernels of the CPU kinds (B = A78C, L = A55), selected with `--backend neon`
(`mbpi_backend == BK_NEON`): int8 / fp32 GEMMs and convs (sdot, fmla micro-kernels), fused attention, span gathers.
The mm walker splits their loops dynamically over a team (`--team-dyn`, default on `--platform vq`).
`neon_stub.c`: the K3 back end's entry points and knobs that the core references, stubbed for aarch64 builds.
Build targets: `arm` (static cross build on garden), `ventuno` / `ventuno_a9` (board-native) in ../../Makefile.
