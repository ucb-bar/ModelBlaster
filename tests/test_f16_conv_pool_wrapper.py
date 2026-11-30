"""parallel_conv2d_f16 / parallel_depthwise_conv2d_f16 (C569, k1a27 shard mode): the
output-channel pool wrappers are bit-identical to the serial call for every thread count.

The wrapper text is what generate_skeleton._emit_parallel_wrappers emits, compiled against a
mock pool whose parallelize_1d runs the shards in REVERSE order (a shard that touches another
shard's channels shows up), with (1) the reference kernels on the host and (2) the curated
rvv_f16 kernels on spike at VLEN 256 (their internal path selection -- packed rows, flat 1x1
tiles, stride-2 parity split, depthwise packed/2-row/oc_vec -- must give the same per-channel
results on any channel slice). Also checks the contract export.
"""
from __future__ import annotations

import json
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

RT = "/scratch2/dima/chipyard-fsim/.conda-env/riscv-tools"
SPIKE = os.environ.get("MB_SPIKE", f"{RT}/bin/spike")
PK = os.environ.get("MB_PK", f"{RT}/riscv64-unknown-elf/bin/pk")
RVCC = os.environ.get("MB_RVCC", "/scratch2/dima/misc_sw/merlin/riscv-tools-spacemit/"
                      "spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-gcc")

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
static unsigned long long rs = 88172645463325252ull;
static unsigned rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (unsigned)(rs >> 11); }
static _Float16 in[1 << 16], w[1 << 16], b[512], o1[1 << 17], o2[1 << 17];
int main(void) {
    long bad = 0, tot = 0;
    for (int k = 0; k < NCASES; k++) {
        int IC = 1 + rnd() % 48, IH = 1 + rnd() % 30, IW = 1 + rnd() % 30, OC = 1 + rnd() % 70;
        int K = 1 + 2 * (rnd() % 2), S = 1 + rnd() % 2, P = (rnd() & 1) ? K / 2 : 0;
        if (k % 3 == 0) { K = 3; S = 1 + (k % 2); P = 1; IH = IW = 2 * (2 + rnd() % 7); }
        int OH = (IH + 2 * P - K) / S + 1, OW = (IW + 2 * P - K) / S + 1;
        if (OH <= 0 || OW <= 0 || IC * IH * IW > (1 << 16) || OC * IC * K * K > (1 << 16) || OC * OH * OW > (1 << 17)) continue;
        for (int i = 0; i < IC * IH * IW; i++) in[i] = (_Float16)(((int)(rnd() % 2001) - 1000) / 997.0f);
        for (int i = 0; i < OC * IC * K * K; i++) w[i] = (_Float16)(((int)(rnd() % 2001) - 1000) / 3001.0f);
        for (int i = 0; i < OC; i++) b[i] = (_Float16)(((int)(rnd() % 2001) - 1000) / 1999.0f);
        const _Float16 *bb = (k & 3) == 3 ? NULL : b;
        kernel_conv2d_f16_t(in, w, bb, o1, 1, IC, IH, IW, OC, K, K, S, S, P, P, 1, 1);
        for (size_t T = 1; T <= 7; T++) {
            mock_threads = T; memset(o2, 0x5a, sizeof(_Float16) * OC * OH * OW);
            parallel_conv2d_f16((void *)1, in, w, bb, o2, 1, IC, IH, IW, OC, K, K, S, S, P, P, 1, 1);
            tot += OC * OH * OW; bad += memcmp(o1, o2, sizeof(_Float16) * OC * OH * OW) != 0;
        }
        /* depthwise: C = IC channels, weight [C, K, K] */
        int C = IC;
        int DOH = OH, DOW = OW;
        kernel_depthwise_conv2d_f16_t(in, w, bb, o1, 1, C, IH, IW, C, K, K, S, S, P, P);
        for (size_t T = 1; T <= 7; T++) {
            mock_threads = T; memset(o2, 0x5a, sizeof(_Float16) * C * DOH * DOW);
            parallel_depthwise_conv2d_f16((void *)1, in, w, bb, o2, 1, C, IH, IW, C, K, K, S, S, P, P);
            tot += C * DOH * DOW; bad += memcmp(o1, o2, sizeof(_Float16) * C * DOH * DOW) != 0;
        }
    }
    printf("RESULT bad_cases=%ld total=%ld\n", bad, tot);
    return bad != 0;
}
"""


def _source(kernels: dict[str, str]) -> str:
    from modelblaster.pipeline.generate_skeleton import _emit_parallel_wrappers
    wrap = _emit_parallel_wrappers("t", {"conv2d_f16", "depthwise_conv2d_f16"}, "rvv_x60")
    assert "modelblaster_pool_parallelize_1d(pool, parallel_conv2d_f16_fn" in wrap
    assert "modelblaster_pool_parallelize_1d(pool, parallel_depthwise_conv2d_f16_fn" in wrap
    wrap = wrap.replace('#include "modelblaster_pool.h"', MOCK_POOL)
    body = ""
    for op, src in kernels.items():
        body += re.sub(r"\bkernel_" + op + r"\b", "kernel_" + op + "_t", src) + "\n"
    return ("#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n#include <math.h>\n"
            "#define MODELBLASTER_USE_POOL 1\n" + body + wrap)


class F16ConvPoolWrapper(unittest.TestCase):

    @unittest.skipUnless(shutil.which("gcc"), "no host C compiler")
    def test_host_reference_kernels(self):
        from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
        src = _source({op: KERNEL_SPECS[op].reference_impl for op in ("conv2d_f16", "depthwise_conv2d_f16")})
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "t.c"), "w").write(src + "#define NCASES 150\n" + MAIN)
            subprocess.run(["gcc", "-O1", "-o", os.path.join(d, "t"), os.path.join(d, "t.c"), "-lm"],
                           check=True, capture_output=True)
            r = subprocess.run([os.path.join(d, "t")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("bad_cases=0", r.stdout)

    @unittest.skipUnless(all(os.path.exists(p) for p in (SPIKE, PK, RVCC)), "no RISC-V GCC / spike / pk")
    def test_spike_curated_rvv_f16_kernels(self):
        k = os.path.join(REPO, "kernels", "rvv_f16")
        src = _source({
            "conv2d_f16": open(os.path.join(k, "rvv_f16_conv2d_f16_ow_vec.c")).read(),
            "depthwise_conv2d_f16": open(os.path.join(k, "rvv_f16_depthwise_conv2d_f16_ow_vec.c")).read(),
        })
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "t.c"), "w").write(src + "#define NCASES 60\n" + MAIN)
            subprocess.run([RVCC, "-O2", "-march=rv64gcv_zvl256b_zfh_zvfh_zicbop", "-mabi=lp64d", "-static",
                            "-o", os.path.join(d, "t"), os.path.join(d, "t.c"), "-lm"],
                           check=True, capture_output=True)
            r = subprocess.run([SPIKE, "--isa=rv64gcv_zicntr_zihpm_zba_zbb_zbs_zfh_zvfh_zicbop_zvl256b", PK,
                                os.path.join(d, "t")], capture_output=True, text=True, timeout=3000)
        self.assertIn("bad_cases=0", r.stdout, r.stdout[-2000:] + r.stderr[-2000:])

    def test_contract_lists_the_f16_convs(self):
        from modelblaster.pipeline import generate_skeleton as gs
        contract = json.load(open(os.path.join(REPO, "cores", "codegen_contract.json")))
        self.assertEqual(contract["rules"]["shareable_ops"]["ops"], gs.shareable_ops())
        for op in ("conv2d_f16", "depthwise_conv2d_f16"):
            self.assertIn(op, gs.shareable_ops())
            self.assertIn(op, contract["rules"]["runtime_sliceable_ops"]["ops"])


if __name__ == "__main__":
    unittest.main()
