"""parallel_conv2d_s8_pc (A25 / Q373): the OC-split pool wrapper is bit-identical
to the serial call, for every thread count, on the host.

The wrapper text is taken from generate_skeleton._emit_parallel_wrappers (what a
build emits), compiled natively against the conv2d_s8_pc reference_impl and a mock
pool whose parallelize_1d runs the shards in REVERSE order (so a shard that
reads or writes another shard's channels shows up). Also checks that a backend
where conv2d_s8_pc weights are not OIHW gets no pool path.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)

MOCK_POOL = r"""
#include <stddef.h>
typedef void *modelblaster_pool_t;
static size_t mock_threads = 1;
static size_t modelblaster_pool_get_threads_count(modelblaster_pool_t p) { (void)p; return mock_threads; }
static void modelblaster_pool_parallelize_1d(modelblaster_pool_t p, void (*fn)(void *, size_t),
                                             void *ctx, size_t n, int flags) {
    (void)p; (void)flags;
    for (size_t i = n; i-- > 0;) fn(ctx, i);
}
"""

MAIN = r"""
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
static unsigned long long rs = 88172645463325252ull;
static unsigned rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (unsigned)(rs >> 11); }
int main(void) {
    static int8_t in[1 << 16], w[1 << 17], o1[1 << 17], o2[1 << 17];
    static int32_t b[512], m[512], sh[512];
    long bad = 0, tot = 0;
    for (int k = 0; k < 200; k++) {
        int IC = 1 + rnd() % 40, IH = 1 + rnd() % 14, IW = 1 + rnd() % 14, OC = 1 + rnd() % 130;
        int K = 1 + 2 * (rnd() % 2), S = 1 + rnd() % 2, P = K / 2;
        int OH = (IH + 2 * P - K) / S + 1, OW = (IW + 2 * P - K) / S + 1;
        if (OH <= 0 || OW <= 0 || IC * IH * IW > (1 << 16) || OC * IC * K * K > (1 << 17) || OC * OH * OW > (1 << 17)) continue;
        for (int i = 0; i < IC * IH * IW; i++) in[i] = (int8_t)rnd();
        for (int i = 0; i < OC * IC * K * K; i++) w[i] = (int8_t)rnd();
        for (int i = 0; i < OC; i++) { b[i] = (int)(rnd() % 20001) - 10000; m[i] = 0x40000000 + (int)(rnd() & 0x3fffffff); sh[i] = (int)(rnd() % 12) - 1; }
        kernel_conv2d_s8_pc_t(in, w, b, o1, 1, IC, IH, IW, OC, K, K, S, S, P, P, 0, 0, 1, m, sh, -128, 127);
        for (size_t T = 1; T <= 6; T++) {
            mock_threads = T;
            memset(o2, 0x5a, (size_t)OC * OH * OW);
            parallel_conv2d_s8_pc((void *)1, in, w, b, o2, 1, IC, IH, IW, OC, K, K, S, S, P, P, 0, 0, 1, m, sh, -128, 127);
            for (int i = 0; i < OC * OH * OW; i++) { tot++; if (o1[i] != o2[i]) bad++; }
        }
    }
    printf("RESULT mismatches=%ld total=%ld\n", bad, tot);
    return bad != 0;
}
"""


@unittest.skipUnless(shutil.which("gcc") or shutil.which("cc"), "no host C compiler")
class ConvPcPoolWrapper(unittest.TestCase):

    def test_wrapper_matches_serial_for_every_thread_count(self):
        from modelblaster.pipeline.generate_skeleton import _emit_parallel_wrappers
        from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
        wrap = _emit_parallel_wrappers("t", {"conv2d_s8_pc"}, "scalar")
        self.assertIn("modelblaster_pool_parallelize_1d(pool, parallel_conv2d_s8_pc_fn", wrap)
        wrap = wrap.replace('#include "modelblaster_pool.h"', MOCK_POOL)
        ref = re.sub(r"\bkernel_conv2d_s8_pc\b", "kernel_conv2d_s8_pc_t",
                     KERNEL_SPECS["conv2d_s8_pc"].reference_impl)
        src = ("#include <stdint.h>\n#include <stddef.h>\n#define MODELBLASTER_USE_POOL 1\n"
               + ref + wrap + MAIN)
        cc = shutil.which("gcc") or shutil.which("cc")
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "t.c"), "w").write(src)
            subprocess.run([cc, "-O2", "-o", os.path.join(d, "t"), os.path.join(d, "t.c")],
                           check=True, capture_output=True)
            r = subprocess.run([os.path.join(d, "t")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("mismatches=0", r.stdout)

    def test_non_oihw_backend_gets_no_pool_path(self):
        from modelblaster.pipeline.generate_skeleton import (
            _emit_parallel_wrappers, _conv_weight_layout_for_op)
        for be in ("gemmini_q31", "ime_k3_a100", "rvv_x60", "rvv"):
            if _conv_weight_layout_for_op("conv2d_s8_pc", be) in (None, "oihw"):
                continue
            wrap = _emit_parallel_wrappers("t", {"conv2d_s8_pc"}, be)
            pool_arm = wrap.split("static inline void parallel_conv2d_s8_pc(")[1]
            self.assertNotIn("#ifdef MODELBLASTER_USE_POOL", pool_arm, be)


if __name__ == "__main__":
    unittest.main()
