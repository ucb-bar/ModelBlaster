"""Copy the MB_IFP_CORE section of kernels/ime/ime_conv2d_s8_pc_ime_vmadot_flat16x8.c verbatim into
kernels/ime/ime_conv2d_s8_ime_vmadot_flat16x8.c (the per-tensor twin), so the two copies cannot drift.
Run from the repository root: python3 notes/k1_kernels/sync_ime_core.py"""
import re
pc_p = "kernels/ime/ime_conv2d_s8_pc_ime_vmadot_flat16x8.c"
pt_p = "kernels/ime/ime_conv2d_s8_ime_vmadot_flat16x8.c"
a, b = "/* The core below (through mb_ifp_conv)", "#endif /* MB_IFP_CORE */"
pc, pt = open(pc_p).read(), open(pt_p).read()
core = pc[pc.index(a):pc.index(b) + len(b)]
pt = pt[:pt.index(a)] + core + pt[pt.index(b) + len(b):]
open(pt_p, "w").write(pt)
print("synced", len(core), "bytes")
