# src/ (deprecated shim, consolidated branch)

Symlinks under the pre-rename file names (harness_k3ir/src/*), so consumers that still use the old paths
(harness_hexagon / harness_adreno deploy scripts, tools/dryrun, tools/mbtool, XPU-RT walker builds on the K1 /
VENTUNO lines) keep working: `harness_k3ir` is a symlink to `interp`, so `harness_k3ir/src/k3ir.h` is
`compat/k3ir.h` (old names as macros over `core/mb_interp.h`, also linked here as `mb_interp.h`). New code uses
`core/`, `backends/<target>/` and the `mbpi_` names. Removed together with the `harness_k3ir` symlink.
