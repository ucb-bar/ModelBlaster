#!/bin/bash
# port_interp.sh INTERP_MB_TREE [BASE]: apply this branch's NEON binary16 work (kern_neon.c, rowinv.c, the --neon-h16 /
# --neon-hkb flags) to a ModelBlaster tree in the plan-interpreter layout (interp/backends/neon, interp/core; e.g. the
# interp-integration tree the XPU-RT walker builds against, MB=... of runtime/walker/Makefile). The diffs against BASE
# (default ventuno-xpurt, the neon-a78 kernels both layouts share) are renamed to the interp API (mbpi_ names) and
# patched in (fuzz 3: the header comment names the other layout). Then: make -C XPU-RT/runtime/walker arm MB=INTERP_MB_TREE (or ventuno_a9 on the board).
set -euo pipefail
T=$1; BASE=${2:-ventuno-xpurt}
R=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
REN='s/\bk3_graph\b/mbpi_graph/g; s/\bk3_op\b/mbpi_op/g; s/\bk3_tensor\b/mbpi_tensor/g; s/\bk3_ptr\b/mbpi_ptr/g;
     s/\bk3_esz\b/mbpi_esz/g; s/\bk3_parallel\b/mbpi_parallel/g; s/\bk3_pool_size\b/mbpi_pool_size/g;
     s/\bk3_range_fn\b/mbpi_range_fn/g; s/\bk3_ref_run\b/mbpi_ref_run/g; s/\bk3_cur_team\b/mbpi_cur_team/g;
     s/\bk3mm_team_size\b/mbpi_team_size/g; s#"k3ir.h"#"mb_interp.h"#'
git -C "$R" diff "$BASE" -- harness_k3ir/src/kern_neon.c | sed "$REN" | sed 's#harness_k3ir/src/##g' | (cd "$T/interp/backends/neon" && patch -p1 -F 3)
git -C "$R" diff "$BASE" -- harness_k3ir/src/rowinv.c | sed "$REN" | sed 's#harness_k3ir/src/##g' | (cd "$T/interp/core" && patch -p1 -F 3)
python3 - "$T/interp/core/mb_interp.c" <<'P'
import sys
p = sys.argv[1]; s = open(p).read()
a = '''      extern int k3_neon_fuse_mode; k3_neon_fuse_mode = atoi(argval(argc, argv, "--neon-fuse", "1")); }'''
b = '''      extern int k3_neon_fuse_mode; k3_neon_fuse_mode = atoi(argval(argc, argv, "--neon-fuse", "1"));
      extern int k3_neon_h16, k3_neon_hkb; k3_neon_h16 = atoi(argval(argc, argv, "--neon-h16", "0"));
      k3_neon_hkb = atoi(argval(argc, argv, "--neon-hkb", "0")); }'''
assert s.count(a) == 1, "mb_interp.c: setup_flags anchor not found"
open(p, "w").write(s.replace(a, b))
P
echo "port_interp: patched $T/interp (kern_neon.c, rowinv.c, mb_interp.c)"
