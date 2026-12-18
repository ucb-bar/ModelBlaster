# fs-nets curated delta (hw-suite H14f FireSim units, 2026-12-04)

The FireSim builds of lraspp_seg (f16mr2), cosplace_r18 (int8) and viplanner (c3, f16v) used the curated snapshot
/scratch/dima/hw_suite_fs_nets/curated = fs-kernels curated_fsk (ModelBlaster fs-kernels 6bffb29e drop) with these
rvv_f16 files replaced (Saturn copies: `#define MB_CORE_SATURN` where present; every new path bit-exact, old paths via
-DMB_DW_NO_S2G / -DMB_CF16_NO_S2G / -DMB_LIN_NVEC_SIMPLE / -DMB_POOL_CVEC_SIMPLE). They are kept here, not in
kernels/rvv_f16, because the new stride-2 paths of the ow_vec kernels are default-on and untested on K1 / K3.
kernels/rvv_f16 carries the two fs-nets-only algorithms (linear_f16 nvec_exact, adaptive_avg_pool2d_f16 cvec_exact) at
the same versions.
