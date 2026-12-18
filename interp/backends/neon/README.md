# NEON back end (hook)

The AArch64 NEON kernels of the VENTUNO Q (A78C / A55: `kern_neon.c`, `neon_stub.c`, `BK_NEON`) live on the
ventuno-xpurt line (ModelBlaster main e108f141, harness_k3ir/src) and move here when that line is rebased onto the
plan-interpreter layout: same entry points as backends/k3 (`k3_opt_prepare` / `k3_opt_run` style hooks behind
`mbpi_backend`), build target `ventuno` / `arm` in ../../Makefile.
